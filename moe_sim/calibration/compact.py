"""Consolidate device and Graph service across observed production kernels."""

from collections import Counter, defaultdict
from copy import deepcopy
from statistics import median

from moe_sim.analysis.archive_replay import INDEPENDENT_ROUTE_GRAPHS, metrics, stage_measurements
from moe_sim.calibration import read_rows
from moe_sim.kernel.production import lower_kernels
from moe_sim.microarch import file_digest
from moe_sim.simulator.production import RESOURCE_ORDER, projection_factors, replay
from moe_sim.workload.archive import COUNTS, compact_cases


def with_shared_tensor(base):
    profile = deepcopy(base)
    services = [*profile["services"].values(), profile["nvfp4_wide_w13"]["service"],
                profile["nvfp4_m64_w13"]["service"]]
    count = 0
    for service in services:
        old = service.get("multipliers")
        if old is not None and len(old) == 4:
            _, *non_tensor = projection_factors(service)
            service["resource_factors"] = dict(zip(RESOURCE_ORDER[1:], non_tensor, strict=True))
            service.pop("multipliers")
            count += 1
    return profile, count


def graph_controls(paths):
    manifest = {c["id"]: c for suite in ("compact_primitive", "compact_pdl_small") for c in compact_cases(suite)}
    samples = defaultdict(list)
    normalized = defaultdict(list)
    measurements = defaultdict(list)
    excluded = {}
    seen = set()
    for path in paths:
        for row in read_rows(path):
            case = row["case"]
            key = case["id"]
            if manifest.get(key) != case or key in seen or row["status"] != "ok":
                raise ValueError(f"invalid PDL control {key}")
            seen.add(key)
            traces = {}
            for variant in row["pdl_control"]:
                trace = variant["trace"]
                stages = lower_kernels([e["name"] for e in trace], row["route"]["boundary"])
                traces[variant["enable_pdl"]] = (stages, trace, median(variant["samples_us"]))
            if not all(v["comparable_output"] for v in row["pdl_control"]):
                excluded[key] = "non-equivalent output"
                continue
            on, on_trace, on_us = traces[True]
            off, off_trace, off_us = traces[False]
            if [s.kind for s in on] != [s.kind for s in off] or (
                [s.symbol for s in on if s.tile] != [s.symbol for s in off if s.tile]
            ):
                excluded[key] = "changed projection or stage order"
                continue
            measurements[case["precision"]].append(100 * (off_us / on_us - 1))
            for a, b, next_a, next_b, prev, stage in zip(
                on_trace, off_trace, on_trace[1:], off_trace[1:], on, on[1:]
            ):
                overlap_on = a["start_us"] + a["duration_us"] - next_a["start_us"]
                overlap_off = b["start_us"] + b["duration_us"] - next_b["start_us"]
                label = f"{prev.kind}/{stage.kind}"
                delta = overlap_on - overlap_off
                samples[label].append(delta)
                shorter = min(a["duration_us"], next_a["duration_us"])
                if shorter > 0:
                    normalized[label].append(delta / shorter)
    if any(len(measurements[p]) < 12 for p in COUNTS):
        raise ValueError("insufficient matched Graph controls by precision")
    return samples, normalized, {key: {"pairs": len(values), "median_pdl_off_delta_pct": median(values)}
                                 for key, values in measurements.items()}, excluded


def share_similar_handoffs(base, normalized):
    """Use one fraction for compatible independent dependency calibrations."""
    groups = {
        "dispatch_to_dependent_work": ("routing/w13", "routing/routing", "w13/w2"),
        "input_preparation": ("input_quantization/routing", "routing_workspace/routing"),
    }
    edges = deepcopy(base["graph_edges"])
    handoffs = {}
    for name, stages in groups.items():
        if any(edge not in edges or len(normalized[edge]) < 12 for edge in stages):
            continue
        original = [edges[edge].get("shorter_overlap_fraction", 0.) for edge in stages]
        observed = [median(normalized[edge]) for edge in stages]
        # These are the independent production calibrations. Compare the new
        # PDL controls directionally and keep the shared fraction within their
        # original calibration envelope.
        if any(edges[edge].get("gap_us", 0.) or "handoff" in edges[edge] for edge in stages) or min(observed) <= 0:
            continue
        if max(original) - min(original) > .04 or max(observed) - min(observed) > .05:
            continue
        handoffs[name] = {"shorter_overlap_fraction": median(original)}
        for edge in stages:
            edges[edge] = {"handoff": name}
    for edge in edges.values():
        for key in ("gap_us", "shorter_overlap_fraction"):
            if key in edge and not edge[key]:
                edge.pop(key)
    return edges, handoffs


def calibrate_compact(base, pdl_paths, *, method="pooled_combined"):
    if method != "pooled_combined":
        raise ValueError(f"unsupported compact calibration method {method!r}")
    if base.get("graph_handoffs"):
        raise ValueError("compact calibration requires the unpooled reference profile")
    profile, removed = with_shared_tensor(base)
    samples, normalized, effect, excluded = graph_controls(pdl_paths)
    profile["graph_edges"], profile["graph_handoffs"] = share_similar_handoffs(base, normalized)
    profile["compact_evidence"] = {
        "method": method, "tensor_slots_removed": removed,
        "pdl_sources_sha256": {p.name: file_digest(p) for p in pdl_paths},
        "pdl_controls": effect,
        "pdl_observed_edge_advance_us": {k: {"pairs": len(v), "median": median(v)} for k, v in samples.items()},
        "pooled_edges": {},
        "pdl_observed_edge_advance_fraction": {k: median(v) for k, v in normalized.items()},
        "excluded_pdl_controls": excluded,
    }
    return profile


def validate_compact(paths, profile, *, suite):
    manifest = {c["id"]: c for c in compact_cases(suite)}
    expected = Counter(c["precision"] for c in manifest.values())
    by_precision = defaultdict(list)
    seen = set()
    details = []
    for path in paths:
        for row in read_rows(path):
            case = row["case"]
            key = case["id"]
            if manifest.get(key) != case or key in seen:
                raise ValueError(f"unexpected or duplicate compact case {key}")
            seen.add(key)
            if row["status"] != "ok":
                details.append(dict(case=case, status=row["status"], reason=row["error"]))
                continue
            if row.get("protocol") != INDEPENDENT_ROUTE_GRAPHS or row.get("trace_protocol") != "matching_cuda_graph_payload":
                raise ValueError("compact validation requires matched single-seed CUDA Graphs")
            names = [[event["name"] for event in trace] for trace in row["cuda_traces"]]
            boundary = row["route"]["boundary"]
            estimate = replay(case, row["histograms"], names, boundary, profile)
            item = dict(case=case, actual_us=row["median_us"], model=estimate,
                        actual_stages=stage_measurements(row["cuda_traces"], boundary))
            by_precision[case["precision"]].append(item)
            details.append(item)
    if seen != set(manifest):
        raise ValueError("compact validation requires the full frozen manifest")
    groups = {}
    for precision in COUNTS:
        rows = by_precision[precision]
        estimated = [r for r in rows if r["model"]["status"] == "estimated"]
        small = sum(r["case"]["num_tokens"] <= 64 for r in estimated)
        total = metrics([(r["actual_us"], r["model"]["time_us"]) for r in estimated])
        stage = {k: metrics([(r["actual_stages"][k], r["model"]["stages_us"][k])
                             for r in estimated if k in r["actual_stages"]]) for k in ("w13", "w2")}
        passed = (total is not None and len(estimated) == len(rows) == expected[precision] and small >= 24
                  and len(estimated) - small >= 24 and total["p50_pct"] <= 10 and total["p90_pct"] <= 20)
        groups[precision] = dict(coverage=len(estimated), small_cases=small, large_cases=len(estimated) - small,
                                 operator=total, stages=stage, accepted=passed)
    return dict(suite=suite, accepted=all(g["accepted"] for g in groups.values()), groups=groups, rows=details)
