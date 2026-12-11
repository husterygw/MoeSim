"""Shape-by-shape validation against frozen B200 production measurements."""

from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median

import numpy as np

from moe_sim.analysis import scores
from moe_sim.analysis.library import projection_kind
from moe_sim.calibration import read_rows
from moe_sim.kernel.production import UnsupportedKernel, lower_kernels
from moe_sim.microarch import file_digest
from moe_sim.simulator.production import replay
from moe_sim.workload.archive import COUNTS, PRECISIONS, archive_cases, identity

INDEPENDENT_ROUTE_GRAPHS = "single_weight_independent_cuda_graph_per_routing_seed"


def methods(row):
    observed = {projection_kind(event["name"]) for trace in row["cuda_traces"] for event in trace}
    return "+".join(sorted(observed - {None})) or "unclassified"


def archive_durations(path):
    import pyarrow.parquet as pq

    fields = ["moe_dtype", "num_tokens", "hidden_size", "inter_size", "num_experts", "topk",
              "distribution", "latency"]
    filters = [("framework", "=", "VLLM"), ("version", "=", "0.24.0"), ("op_name", "=", "moe"),
               ("moe_tp_size", "=", 1), ("moe_ep_size", "=", 1), ("moe_dtype", "in", list(PRECISIONS))]
    rows = pq.read_table(path, columns=fields, filters=filters).to_pylist()
    return {identity(row | {"precision": PRECISIONS[row["moe_dtype"]]}): 1000 * float(row["latency"]) for row in rows}


def stage_measurements(traces, boundary):
    values = defaultdict(list)
    for trace in traces:
        try:
            stages = lower_kernels([event["name"] for event in trace], boundary)
        except UnsupportedKernel:
            return {}
        work = defaultdict(float)
        for stage, event in zip(stages, trace, strict=True):
            if stage.tile:
                work[stage.kind] += event["duration_us"]
        for kind, latency in work.items():
            values[kind].append(latency)
    return {key: mean(numbers) for key, numbers in values.items()}


def metrics(observations):
    if not observations:
        return None
    baseline, estimate = zip(*observations)
    errors = [abs(a - b) for a, b in observations]
    return scores(baseline, estimate) | {"median_absolute_us": median(errors),
                                          "p90_absolute_us": float(np.percentile(errors, 90))}


def graph_trace_span(row):
    return mean(max(event["start_us"] + event["duration_us"] for event in trace)
                for trace in row["cuda_traces"])


def needs_timing_recheck(row):
    if row["status"] != "ok":
        return True
    traced = graph_trace_span(row)
    return abs(row["median_us"] - traced) > max(5., .20 * traced)


def timing_rechecks(initial, paths):
    replacements = {}
    required = {key for key, row in initial.items() if needs_timing_recheck(row)}
    for path in paths:
        for row in read_rows(path):
            key = row["case"]["id"]
            before = initial.get(key)
            if key not in required or key in replacements or before["case"] != row["case"]:
                raise ValueError(f"unexpected or duplicate consistency recheck {key}")
            if row["status"] != "ok" or row.get("timing_evidence") != "fresh_cuda_graph_samples":
                raise ValueError(f"recheck {key} did not provide fresh successful Graph samples")
            if before["status"] == "ok" and any(
                before[field] != row[field] for field in ("histograms", "routing_seeds", "weight_seed", "route")
            ):
                raise ValueError(f"recheck {key} changed the workload or runtime options")
            replacements[key] = row
    if paths and set(replacements) != required:
        raise ValueError(f"missing {len(required - set(replacements))} required timing rechecks")
    return replacements, required


def validate_archive(paths, archive, profile, *, recheck_paths=(), allow_partial=False,
                     require_independent_nvfp4=False):
    cases = archive_cases(archive)
    archived = archive_durations(archive)
    lookup = {r["id"]: r for r in cases}
    local = {}
    files = []
    for path in paths:
        files.append({"file": Path(path).name, "sha256": file_digest(path)})
        for row in read_rows(path):
            key = row["case"]["id"]
            if lookup.get(key) != row["case"] or key in local:
                raise ValueError(f"duplicate or unexpected validation key {key}")
            local[key] = row
    if not allow_partial and len(local) != len(cases):
        raise ValueError(f"validation requires all {len(cases)} accounted cases; got {len(local)}")
    rechecks, suspect = timing_rechecks(local, recheck_paths)
    results, by_precision, by_routes = [], defaultdict(list), defaultdict(list)
    for case in cases:
        key = case["id"]
        row = rechecks.get(key, local.get(key))
        if row is None:
            continue
        if require_independent_nvfp4 and case["precision"] == "nvfp4" and (
            row.get("protocol") != INDEPENDENT_ROUTE_GRAPHS
        ):
            raise ValueError(f"NVFP4 case {key} requires a successful independent Graph for each routing seed")
        item = {"case": case, "archive_vllm_024_us": archived[case["id"]],
                "measurement": row["status"], "prediction": "unavailable"}
        if key in rechecks:
            item["initial_local_vllm_032_us"] = local[key].get("median_us")
        if row["status"] == "ok":
            if row.get("trace_protocol") != "matching_cuda_graph_payload":
                raise ValueError("archive scoring requires kernel trace from the matched CUDA Graph payload")
            traces = row["cuda_traces"]
            names = [[event["name"] for event in trace] for trace in traces]
            boundary = row["route"]["boundary"]
            predicted = replay(case, row["histograms"], names, boundary, profile)
            stages = stage_measurements(traces, boundary)
            item.update(local_vllm_032_us=row["median_us"], backend=methods(row), boundary=boundary,
                        timing_evidence=row["timing_evidence"], local_profiled_graph_span_us=graph_trace_span(row),
                        local_profiled_stage_us=stages, model=predicted, prediction=predicted["status"])
            if require_independent_nvfp4 and case["precision"] == "nvfp4":
                item["timing_protocol"] = row["protocol"]
            historic = case["archived_kernel_source"]
            if "monolithic" in historic and "trtllm" in historic and item["backend"] == "flashinfer_trtllm" and boundary == (
                "prepared_router_logits_to_combined_tokens"
            ):
                item["same_family_archive_to_local_ratio"] = archived[case["id"]] / row["median_us"]
            if predicted["status"] == "estimated":
                item["ape_pct"] = 100 * abs(predicted["time_us"] / row["median_us"] - 1)
            by_routes[(case["precision"], item["backend"], boundary)].append(item)
        else:
            item.update(failure_phase=row.get("phase"), error=row.get("error"))
        by_precision[case["precision"]].append(item)
        results.append(item)

    def summarize(items, expected):
        measured = [item for item in items if item["measurement"] == "ok"]
        modeled = [item for item in items if item["prediction"] == "estimated"]
        small = [item for item in modeled if item["case"]["num_tokens"] <= 64]
        large = [item for item in modeled if item["case"]["num_tokens"] > 64]
        groups = [modeled, small, large]
        group_stats = [metrics([(r["local_vllm_032_us"], r["model"]["time_us"]) for r in group]) for group in groups]
        overall = group_stats[0]
        passed = overall is not None and len(small) >= 24 and len(large) >= 24 and (
            overall["p50_pct"] <= 10 and overall["p90_pct"] <= 20
        )
        errors = {phase: metrics([(r["local_profiled_stage_us"][phase], r["model"]["stages_us"][phase])
                                  for r in modeled if phase in r["local_profiled_stage_us"] and phase in r["model"]["stages_us"]])
                  for phase in ("w13", "w2")}
        unmodeled = Counter(r.get("model", {}).get("reason", r.get("failure_phase", "not measured"))
                            for r in items if r["prediction"] != "estimated")
        return {"expected": expected, "measured": len(measured), "modeled": len(modeled),
                "measurement_coverage": len(measured) / expected, "prediction_coverage": len(modeled) / expected,
                "overall": overall, "small_tokens": group_stats[1], "large_tokens": group_stats[2],
                "profiled_graph_stage_metrics": errors, "accuracy_gate": passed, "gaps": dict(unmodeled)}

    recheck_files = [{"file": Path(path).name, "sha256": file_digest(path)} for path in recheck_paths]
    return {"dataset_sha256": file_digest(archive), "measurement_files": files,
            "timing_consistency": {"threshold": "abs(event_median_us - traced_span_us) > max(5us, 20% of traced span)",
                                   "flagged_initial_rows": len(suspect), "remeasured_rows": len(rechecks),
                                   "files": recheck_files,
                                   "still_disagree_after_recheck": sum(needs_timing_recheck(row) for row in rechecks.values())},
            "expected": len(cases), "accounted": len(local),
            "overall": summarize(results, len(cases)),
            "gates": {"p50_pct": 10, "p90_pct": 20, "min_small_tokens": 24, "min_large_tokens": 24},
            "precision": {name: summarize(by_precision[name], expected) for name, expected in COUNTS.items()},
            "backend": [{"precision": key[0], "backend": key[1], "boundary": key[2]} | summarize(items, len(items))
                        for key, items in sorted(by_routes.items())],
            "rows": results}
