"""Stage-only calibration of the B200 FP4 W13 short-K and M64 mechanisms."""

from collections import defaultdict
from copy import deepcopy

import numpy as np

from moe_sim.analysis.archive_replay import INDEPENDENT_ROUTE_GRAPHS, metrics
from moe_sim.calibration import read_rows
from moe_sim.calibration.counters import extract_counters
from moe_sim.calibration.production import objective
from moe_sim.microarch import file_digest
from moe_sim.simulator.production import (
    is_nvfp4_m64, is_nvfp4_wide, masked_service_us, projection_factors, trace_services,
)
from moe_sim.workload.archive import SERVICE_HISTOGRAMS, short_service_cases


def tile_observations(paths, profile, suite):
    manifest = {case["id"]: case for case in short_service_cases(suite)}
    groups = defaultdict(list)
    seen = set()
    for path in paths:
        for row in read_rows(path):
            case = row["case"]
            key = case["id"]
            if case != manifest.get(key) or key in seen or row["status"] != "ok" or (
                row.get("protocol") != INDEPENDENT_ROUTE_GRAPHS
                or row.get("trace_protocol") != "matching_cuda_graph_payload"
            ):
                raise ValueError(f"invalid independent tile observation {key}")
            seen.add(key)
            hist, = row["histograms"]
            pattern = SERVICE_HISTOGRAMS[case["distribution"]]
            if hist != list(pattern) * (case["num_experts"] // len(pattern)):
                raise ValueError(f"tile observation {key} changed the exact histogram")
            trace, = row["cuda_traces"]
            traces = [[event["name"] for event in trace]]
            services, = trace_services(case, [hist], traces, row["route"]["boundary"], profile["resources"],
                                       wide_activation_reuse=profile["nvfp4_wide_w13"]["activation_reuse"],
                                       m64_padded_gather=True)
            for event, (stage, demand, work) in zip(trace, services, strict=True):
                family = "wide" if is_nvfp4_wide(case, stage) else "m64" if is_nvfp4_m64(case, stage) else None
                if family:
                    groups[family].append(dict(case=case, histogram=hist, stage=stage, demand=demand,
                                               work=work, graph_us=event["duration_us"]))
    if seen != set(manifest):
        raise ValueError(f"tile calibration requires all {len(manifest)} {suite} cases")
    if len(groups["wide"]) < 24 or len(groups["m64"]) < 24:
        raise ValueError("insufficient independent observations for both W13 tiles")
    return groups


def normal(row, service):
    physical = max(v * m for v, m in zip(row["demand"], projection_factors(service), strict=True))
    return max(physical, row["work"]["waves"] * service.get("cluster_turn_us", 0.))


def full_tiles(rows):
    return [row for row in rows if not row["work"]["masked_rows_per_cluster_slot"]]


def fit_normal(rows, base, *, fit_l2):
    full = full_tiles(rows)
    demand = np.asarray([row["demand"] for row in full])
    waves = np.asarray([row["work"]["waves"] for row in full])
    measured = np.asarray([row["graph_us"] for row in full])
    start = base["start_us"]
    coefficients = list(projection_factors(base))
    other = np.max(demand[:, (0, 2, 3)] * np.asarray(coefficients)[[0, 2, 3]], axis=1)
    turns = np.arange(0., 16.01, .125)
    rates = np.arange(.65, 1.201, .01) if fit_l2 else [coefficients[1]]
    _, rate, turn = min(
        (objective(start + np.maximum(np.maximum(other, demand[:, 1] * rate), waves * turn), measured), rate, turn)
        for rate in rates for turn in turns
    )
    coefficients[1] = float(rate)
    return dict(start_us=start, multipliers=coefficients, cluster_turn_us=float(turn))


def matched_mask_rows(rows, service):
    def key(row):
        case = row["case"]
        return (case["hidden_size"], case["inter_size"], case["num_experts"],
                row["stage"].symbol, row["work"]["issued_flops"])

    matched = {key(r): r for r in full_tiles(rows)}
    output = []
    for row in rows:
        empty = row["work"]["masked_rows_per_cluster_slot"]
        ref = matched.get(key(row))
        if not empty or ref is None:
            continue
        steady = normal(row, service)
        baseline = ref["graph_us"] + steady - normal(ref, service)
        output.append((empty, row["work"]["projection_k_steps"], steady, baseline, row["graph_us"]))
    if len(output) < 24:
        raise ValueError("insufficient physically matched K-step mask pairs")
    return np.asarray(output).T


def fit_wide(rows, previous):
    result = {k: deepcopy(v) for k, v in previous.items() if k != "evidence"}
    model = result["service"] = fit_normal(rows, result["service"], fit_l2=False)
    masked, steps, steady, baseline, measured = matched_mask_rows(rows, model)
    candidates = range(8, 25)
    limit = min(candidates, key=lambda k: objective(
        baseline + np.maximum(0., masked * result["masked_row_cluster_us"] * np.minimum(1., steps / k)
                               - steady * result["masked_overlap_fraction"]), measured))
    result["masked_k_saturation_steps"] = limit
    return result


def fit_m64(rows, legacy):
    service = fit_normal(rows, legacy, fit_l2=True)
    masked, steps, steady, baseline, measured = matched_mask_rows(rows, service)
    rates = np.arange(.01, .101, .001)
    overlaps = np.arange(0., 2.01, .025)
    _, rate, overlap = min(
        (objective(baseline + np.maximum(0., masked * steps * rate - steady * overlap), measured), rate, overlap)
        for rate in rates for overlap in overlaps
    )
    return dict(service=service, masked_row_cluster_k_step_us=float(rate), masked_overlap_fraction=float(overlap))


def tile_accuracy(groups, profile):
    summary = {}
    for name, rows in groups.items():
        model = profile[f"nvfp4_{name}_w13"]
        results = []
        for row in rows:
            service = model["service"]
            steady = normal(row, service)
            predicted = service["start_us"] + steady + masked_service_us(steady, row["work"], model)
            results.append((row["graph_us"], predicted))
        summary[name] = metrics(results)
    return summary


def verify_counter_pairings(groups, cases_path, launches_path):
    by_id = {r["case"]["id"]: r for rows in groups.values() for r in rows}
    matched = []
    seen = set()
    for row in extract_counters(read_rows(cases_path), launches_path):
        key = row["case"]["id"]
        if key not in by_id or key in seen:
            raise ValueError(f"unexpected or duplicate short K / M64 counter case {key}")
        seen.add(key)
        comparison = by_id[key]
        observed = row["projections"][0]
        mma_m, mma_n, mma_k = comparison["stage"].instruction
        estimated = comparison["work"]["issued_flops"] // (2 * mma_m * mma_n * mma_k)
        if row["case"] != comparison["case"] or row["histogram"] != comparison["histogram"] or (
            comparison["stage"].symbol != observed["symbol"]
        ) or estimated != observed["metrics"]["smsp__inst_executed_pipe_tensor.sum"]:
            raise ValueError("short K / M64 counters do not match the Graph work and W13 signature")
        measured = 32 * observed["metrics"]["lts__t_sectors_op_read.sum"]
        matched.append(dict(case=row["case"], l2_read_bytes=measured,
                            modeled_l2_read_bytes=comparison["work"]["requested_l2_read_bytes"],
                            tensor_instructions=estimated, dram_read_bytes=observed["metrics"]["dram__bytes_read.sum"]))
    if len(matched) < 16:
        raise ValueError("insufficient matched short K / M64 count observations")
    return matched


def calibrate_tiles(base, wide_profile, paths, counter_cases, counter_launches):
    groups = tile_observations(paths, wide_profile, "short_primitive")
    evidence = verify_counter_pairings(groups, counter_cases, counter_launches)
    profile = base | {"nvfp4_wide_w13": fit_wide(groups["wide"], wide_profile["nvfp4_wide_w13"]),
                      "nvfp4_m64_w13": fit_m64(groups["m64"], base["services"]["nvfp4/w13/persistent"])}
    return profile | {"nvfp4_tile_evidence": dict(
        calibration={p.name: file_digest(p) for p in paths},
        counters_sha256={p.name: file_digest(p) for p in (counter_cases, counter_launches)},
        counters=evidence, stage_accuracy=tile_accuracy(groups, profile))}
