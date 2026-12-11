"""Independent stage and counter observations for NVFP4 wide W13."""

from collections import Counter
from statistics import median

import numpy as np

from moe_sim.analysis.archive_replay import metrics
from moe_sim.calibration import read_rows
from moe_sim.calibration.counters import counter_features, extract_counters
from moe_sim.calibration.production import objective
from moe_sim.kernel.production import lower_kernels
from moe_sim.microarch import file_digest
from moe_sim.simulator.production import is_nvfp4_wide, projection_factors, trace_services
from moe_sim.workload.archive import SERVICE_HISTOGRAMS, service_cases


WIDE_KEY = "nvfp4/w13/persistent/wide_m_tile"


def service_observations(rows, profile, reuse):
    manifest = {case["id"]: case for case in service_cases()}
    seen = set()
    observations = []
    for row in rows:
        case = row["case"]
        key = case["id"]
        if case != manifest.get(key) or key in seen:
            raise ValueError(f"unexpected or duplicate service probe {key}")
        seen.add(key)
        if row["status"] != "ok" or row.get("trace_protocol") != "matching_cuda_graph_payload":
            raise ValueError(f"no matching CUDA Graph trace for service probe {key}")
        hist, = row["histograms"]
        trace, = row["cuda_traces"]
        pattern = SERVICE_HISTOGRAMS[case["distribution"]]
        if hist != list(pattern) * (case["num_experts"] // len(pattern)):
            raise ValueError(f"incorrect expert histogram for service probe {key}")
        boundary = row["route"]["boundary"]
        services, = trace_services(case, [hist], [[event["name"] for event in trace]], boundary,
                                   profile["resources"], wide_activation_reuse=reuse)
        projections = {}
        for event, (stage, demand, work) in zip(trace, services, strict=True):
            if stage.tile:
                projections[stage.kind] = stage.symbol
            if is_nvfp4_wide(case, stage):
                observations.append(dict(case=case, histogram=hist, boundary=boundary, demand=demand,
                                         work=work, graph_us=event["duration_us"], projections=projections))
    if seen != set(manifest) or len(observations) != len(seen):
        raise ValueError("the complete service suite must run the exact wide W13 signature")
    return observations


def service_counters(cases_path, launches_path, observations, resources):
    cases = extract_counters(read_rows(cases_path), launches_path)
    lookup = {row["case"]["id"]: row for row in observations}
    counters = []
    for row in cases:
        case = row["case"]
        matched = lookup[case["id"]]
        symbols = [p["symbol"] for p in row["projections"]] + ["moe::dev::finalize::finalizeKernel"]
        projections = [p for p in lower_kernels(symbols, row["route"]["boundary"]) if p.tile]
        if case != matched["case"] or row["histogram"] != matched["histogram"] or (
            row["route"]["boundary"] != matched["boundary"]
        ) or any(stage.symbol != matched["projections"][stage.kind] for stage in projections):
            raise ValueError(f"counters did not match Graph case {case['id']}")
        stats = counter_features(row, resources, reuse=0.)
        if not stats["wide"] or stats["measured_tensor_instructions"] != stats["estimated_tensor_instructions"]:
            raise ValueError(f"counter evidence does not match issued wide work for {case['id']}")
        counters.append({"case": case, "w13": stats, "graph_w13_us": matched["graph_us"],
                         "w2": row["projections"][1]["metrics"]})
    counts = Counter(row["case"]["id"] for row in counters)
    if len(counts) < 24 or max(counts.values()) != 1:
        raise ValueError("expected distinct counter controls across K/N axes and mask types")
    return counters


def activation_share(counters):
    weights = [(row["w13"]["original_l2_read_bytes"] - row["w13"]["measured_l2_read_bytes"]) /
               row["w13"]["activation_bytes_shareable"] for row in counters
               if row["w13"]["activation_bytes_shareable"] > 0]
    return max(0., min(1., median(weights)))


def full_service(observations, original):
    full = [r for r in observations if not r["work"]["wide_masked_rows_per_cluster_slot"]]
    measurements = np.asarray([r["graph_us"] for r in full])
    demand = np.asarray([r["demand"] for r in full])
    multipliers = np.asarray(projection_factors(original)).copy()
    multipliers[0] = 1.  # Issued Tensor work supplies the throughput floor.
    start = original["start_us"]
    other = np.max(demand[:, (0, 2, 3)] * multipliers[[0, 2, 3]], axis=1)
    factors = np.geomspace(.4, 2.5, 401)
    multipliers[1] = min(factors, key=lambda factor: objective(start + np.maximum(other, demand[:, 1] * factor),
                                                              measurements))
    return {"start_us": start, "multipliers": multipliers.tolist(), "full_tile_observations": len(full)}


def steady_us(row, service):
    return max(demand * multiplier for demand, multiplier in zip(row["demand"], projection_factors(service), strict=True))


def tail_service(observations, service):
    def group(row):
        case = row["case"]
        return (case["hidden_size"], case["inter_size"], case["num_experts"], row["work"]["issued_flops"],
                row["projections"]["w13"])

    references = {group(row): row for row in observations
                  if not row["work"]["wide_masked_rows_per_cluster_slot"]
                  and not row["case"]["distribution"].endswith("_shuffled")}
    pairs = []
    for row in observations:
        masked = row["work"]["wide_masked_rows_per_cluster_slot"]
        if not masked:
            continue
        ref = references[group(row)]
        steady = steady_us(row, service)
        extra = (row["graph_us"] - ref["graph_us"]) - (steady - steady_us(ref, service))
        pairs.append((masked, steady, extra, row["graph_us"]))
    masked, steady, extra, recorded = np.asarray(pairs).T
    # Measure the fixed masked-row service per N stripe. Some of that service
    # fits into the unmasked tile's producer/consumer service window.
    overlaps = np.linspace(0., 1.5, 151)
    rates = np.linspace(.1, 1.5, 281)
    floor = recorded - extra
    rate, overlap = min(
        ((rate, overlap) for rate in rates for overlap in overlaps),
        key=lambda params: objective(floor + np.maximum(0., masked * params[0] - steady * params[1]), recorded),
    )
    return dict(masked_row_cluster_us=float(rate), masked_overlap_fraction=float(overlap))


def calibrate_service(base, primitive_paths, counter_cases_path, counter_launches_path):
    rows = [row for path in primitive_paths for row in read_rows(path)]
    baseline = service_observations(rows, base, 0.)
    counters = service_counters(counter_cases_path, counter_launches_path, baseline, base["resources"])
    reuse = activation_share(counters)
    observations = service_observations(rows, base, reuse)
    service = full_service(observations, base["services"][WIDE_KEY])
    tail = tail_service(observations, service)
    groups = {"full_tiles": [], "masked_tiles": []}
    cases = []
    for row in observations:
        work = row["work"]
        steady = steady_us(row, service)
        masked = work["wide_masked_rows_per_cluster_slot"]
        tail_us = max(0., masked * tail["masked_row_cluster_us"] - steady * tail["masked_overlap_fraction"])
        estimate = service["start_us"] + steady + tail_us
        groups["masked_tiles" if masked else "full_tiles"].append((row["graph_us"], estimate))
        cases.append({"case": row["case"], "graph_w13_us": row["graph_us"], "estimated_w13_us": estimate,
                      "normal_service_us": steady, "tail_service_us": tail_us, **work})
    return base | {"nvfp4_wide_w13": {"activation_reuse": reuse, "service": service, **tail,
                                       "evidence": {
                                           "primitive_sha256": {path.name: file_digest(path) for path in primitive_paths},
                                           "counter_cases_sha256": file_digest(counter_cases_path),
                                           "counter_launches_sha256": file_digest(counter_launches_path),
                                           "calibration_stage_accuracy": {k: metrics(v) for k, v in groups.items()},
                                           "counters": counters,
                                           "cases": cases,
                                       }}}
