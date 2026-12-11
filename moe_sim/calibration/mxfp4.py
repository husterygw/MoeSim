"""Fit shared MXFP4×MXFP8 resource service from independent stage traces."""

from collections import defaultdict
from statistics import median

import numpy as np

from moe_sim.calibration.production import objective
from moe_sim.kernel.production import LOCAL_EXPERT_BOUNDARY
from moe_sim.simulator.production import MXFP4, RESOURCE_ORDER, activation_bytes, trace_services


PRIMITIVE_GEOMETRIES = ((3584, 1536), (5120, 2560), (6144, 2816))
PRIMITIVE_TOKENS = (2, 9, 48, 192, 768, 3072)
PRIMITIVE_EXPERTS = (4, 6, 16, 32)


def local_workload(route, row):
    return {
        "precision": MXFP4, "hidden_size": route["hidden_size"], "inter_size": route["intermediate_size"],
        "num_tokens": row["tokens_at_experts"], "num_experts": route["local_experts"],
        "global_num_experts": route["global_experts"], "topk": route["global_topk"],
        "expert_offset": row["rank"] * route["local_experts"],
    }


def fit_affine(rows):
    demand, time = np.asarray(rows).T
    design = np.column_stack((np.ones(len(demand)), demand))
    weights = 1 / np.maximum(time, 1)
    start, slope = np.linalg.lstsq(design * weights[:, None], time * weights, rcond=None)[0]
    if slope < 0:
        start, slope = median(time), 0.
    elif start < 0:
        start = 0.
        slope = np.dot(demand * weights, time * weights) / np.dot(demand * weights, demand * weights)
    return {"start_us": float(start), "multipliers": [float(slope)]}


def fit_projections(groups):
    demands = np.asarray([features for group in groups for features, _ in group])
    durations = np.asarray([time for group in groups for _, time in group])
    projection = np.repeat(np.arange(len(groups)), [len(group) for group in groups])
    low = np.asarray([0., 0., 1., 0.25, 0.25, 0.25])
    high = np.asarray([40., 40., 8., 8., 8., 8.])

    def score(params):
        predicted = params[projection] + np.max(demands * params[2:], axis=1)
        return objective(predicted, durations)

    # One resource coefficient per mechanism, shared by W13 and W2.
    # Search the same small space from different initial dominant resources.
    best = None
    for factors in ([1., 1., 1., 1.], [2., 0.65, 2., 1.], [1., 0.65, 1., 3.], [1., 2., 0.5, 1.]):
        params = np.asarray([7., 7., *factors])
        for scale in (2., 1.6, 1.3, 1.15, 1.07, 1.035):
            for _ in range(3):
                for index in range(len(params)):
                    current = params[index]
                    step = (max(1., current) * (scale - 1)) if index < 2 else 0.
                    trials = (current - step, current, current + step) if index < 2 else (
                        current / scale, current, current * scale)
                    ranked = []
                    for value in trials:
                        params[index] = np.clip(value, low[index], high[index])
                        ranked.append((score(params), abs(params[index] - current), params[index]))
                    params[index] = min(ranked)[2]
        value = score(params)
        if best is None or value < best[0]:
            best = value, params
    return best[1]


def fit(groups, resources):
    resources = resources | {"mxfp4_tensor_rate_factor": 2.}
    projection_rows, auxiliary, edges = defaultdict(list), defaultdict(list), []
    seen = set()
    for group in groups:
        route = group["route"]
        if (route.get("split") != "mxfp4_primitive" or route["vllm"] != "0.32.0"
                or route["moe_backend"] != "FLASHINFER_TRTLLM_MXFP4_MXFP8" or "B200" not in route["device"]):
            raise ValueError("expected a B200 vLLM 0.32 MXFP4 primitive")
        for row in group["rows"]:
            case = local_workload(route, row)
            key = (case["hidden_size"], case["inter_size"], case["num_experts"],
                   case["num_tokens"], row["distribution"])
            if key in seen:
                raise ValueError(f"duplicate MXFP4 primitive {key}")
            seen.add(key)
            routed, quantize = row["routed_experts"], row["quantize"]
            if routed["protocol"] != "cuda_graph" or quantize["protocol"] != "cuda_graph":
                raise ValueError("calibration requires CUDA Graph measurements")
            trace = routed["trace"]
            schedule, = trace_services(case, [row["histogram"]], [[event["name"] for event in trace]],
                                       LOCAL_EXPERT_BOUNDARY, resources)
            for event, (stage, demands, _) in zip(trace, schedule, strict=True):
                time = event["duration_us"]
                if stage.tile:
                    projection_rows[stage.kind].append((demands, time))
                else:
                    auxiliary[stage.kind].append((demands[0], time))
            t, h = case["num_tokens"], case["hidden_size"]
            quantize_demand = (2 * t * h + activation_bytes(MXFP4, t, h)) / (
                resources["device"]["hbm_bytes_per_s"] / 1e6)
            auxiliary["input_quantization"].append((quantize_demand, quantize["median_us"]))
            for first, second in zip(trace, trace[1:]):
                shorter = min(first["duration_us"], second["duration_us"])
                if shorter > 0:
                    edges.append((second["start_us"] - first["start_us"] - first["duration_us"]) / shorter)
    expected = {(h, i, e, t, distribution) for h, i in PRIMITIVE_GEOMETRIES
                for e in PRIMITIVE_EXPERTS for t in PRIMITIVE_TOKENS for distribution in ("balanced", "skewed")}
    if seen != expected:
        raise ValueError(f"expected {len(expected)} disjoint MXFP4 primitives, found {len(seen)}")

    w13, w2, tensor, *other = fit_projections([projection_rows["w13"], projection_rows["w2"]])
    resources["mxfp4_tensor_rate_factor"] /= float(tensor)
    factors = dict(zip(RESOURCE_ORDER[1:], map(float, other), strict=True))
    services = {f"{MXFP4}/{name}": fit_affine(rows) for name, rows in auxiliary.items()}
    for projection, start in (("w13", w13), ("w2", w2)):
        services[f"{MXFP4}/{projection}"] = {"start_us": float(start), "resource_factors": factors}
    # Profile all adjacent stage edges on the same Graph payload.
    overlap = max(0., -median(edges))
    graph_edges = {
        key: {"handoff": "mxfp4_local"} for key in ("routing/w13", "w13/w2", "w2/weighted_combine")
    } if overlap else {}
    return {
        "schema": 1, "scope": "B200 vLLM 0.32 MXFP4×MXFP8 rank-local FlashInfer TRTLLM",
        "resources": resources, "services": services, "graph_edges": graph_edges,
        "graph_handoffs": {"mxfp4_local": {"shorter_overlap_fraction": overlap}} if overlap else {},
        "evidence": {"primitive_cases": len(seen), "projection_stage_samples": len(seen) * 2,
                     "quantization_stage_samples": len(seen), "full_operator_latency_used": False},
    }


def fit_tail(calibration):
    groups = defaultdict(list)
    for row in calibration:
        c = row["case"]
        if row["empty_row_k_steps_per_cluster_slot"] is not None:
            key = (c["hidden_size"], c["inter_size"], c["num_experts"], c["num_tokens"],
                   row["distribution"], row["w13_kernel"], row["w13_clusters"])
            groups[key].append(row)
    paired_rates = []
    for rows in groups.values():
        full = [row for row in rows if row["empty_row_k_steps_per_cluster_slot"] == 0]
        if len(full) != 1:
            continue
        anchor, = full
        for row in rows:
            exposure = row["empty_row_k_steps_per_cluster_slot"]
            if exposure:
                measured = row["measured_projection_us"]["w13"] - anchor["measured_projection_us"]["w13"]
                normal = row["predicted_stages_us"]["w13"] - anchor["predicted_stages_us"]["w13"]
                paired_rates.append((measured - normal) / exposure)
    if len(paired_rates) < 24:
        raise ValueError("insufficient independent fixed-signature tail/full-tile pairs")
    return {"empty_row_k_step_us": max(0., median(paired_rates)), "matched_primitive_pairs": len(paired_rates)}
