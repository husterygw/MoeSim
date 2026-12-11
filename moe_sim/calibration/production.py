"""Identify production stage service rates on independently profiled probes."""

from collections import defaultdict
from statistics import median

import numpy as np

from moe_sim.kernel.production import UnsupportedKernel
from moe_sim.simulator.production import model_key, shared_key, trace_services
from moe_sim.workload.archive import DIMENSIONS, primitive_cases


def objective(predicted, measured):
    residual = np.abs(np.log(np.maximum(.1, predicted) / measured))
    # Let the dominant resource and nonzero launch floor survive profiler outliers.
    return float(np.mean(np.where(residual < .20, residual ** 2, .4 * residual - .04)))


def solve_stage(values):
    x = np.asarray([row[0] for row in values], dtype=float)
    y = np.asarray([row[1] for row in values], dtype=float)
    geometry_count = len({row[2] for row in values})
    if x.shape[1] == 1:
        base = np.column_stack((np.ones(len(y)), x[:, 0]))
        nearest = np.argsort(x[:, 0])[:max(3, len(y) // 8)]
        short_us = float(np.median(y[nearest]))
        starts = (max(.15, short_us * .75), max(.15, short_us))
        rate = max(.05, float(np.median(y / np.maximum(x[:, 0], .001))))
        candidates = []
        for start in starts:
            params = np.asarray([start, rate])
            for scale in (4., 2., 1.4, 1.15, 1.05):
                for index, (low, high) in enumerate(((.15, max(1., 1.3 * short_us)), (.05, 50.))):
                    original = params[index]
                    errors = []
                    for value in (max(low, original / scale), np.clip(original, low, high), min(high, original * scale)):
                        params[index] = np.clip(value, low, high)
                        errors.append((objective(base @ params, y), params[index]))
                    params[index] = min(errors)[1]
            candidates.append((objective(base @ params, y), params))
        result = min(candidates, key=lambda p: p[0])[1]
        predicted = base @ result
    else:
        starts = [[1.6, 1.1, .9, 1., .7], [2.4, 2.0, 1.6, 1.2, 1.1]]
        bounds = ((.15, 24.), (1., 12.), (.20, 8.), (.75, 5.), (.1, 6.))

        def predict(params):
            return params[0] + np.max(x * np.asarray(params[1:]), axis=1)

        best = None
        for initial in starts:
            params = np.asarray(initial)
            for variation in (1.8, 1.35, 1.12, 1.04):
                for index, (low, high) in enumerate(bounds):
                    original = params[index]
                    candidates = []
                    for value in (max(low, original / variation), original, min(high, original * variation)):
                        params[index] = value
                        candidates.append((objective(predict(params), y), abs(value - original), value))
                    params[index] = min(candidates)[2]
            result = objective(predict(params), y), params
            if best is None or result[0] < best[0]:
                best = result
        result = best[1]
        predicted = predict(result)
    return {"start_us": float(result[0]), "multipliers": [float(x) for x in result[1:]],
            "primitive_observations": len(y), "primitive_geometries": geometry_count,
            "primitive_p50_pct": float(100 * np.median(np.abs(predicted / y - 1)))}


def fit_production(rows, fixed, *, excluded_geometry=None):
    expected = {case["id"]: case for case in primitive_cases()}
    resources = {key: fixed[key] for key in ("device", "memory")}
    fit_rows = defaultdict(list)
    transitions = defaultdict(list)
    signatures = defaultdict(set)
    excluded = defaultdict(int)
    used = set()
    for row in rows:
        case = row["case"]
        if case != expected.get(case["id"]):
            raise ValueError("calibration accepts only independent production primitive cases")
        if row["status"] != "ok":
            excluded[f'failed:{row["phase"]}'] += 1
            continue
        if row.get("trace_protocol") != "matching_cuda_graph_payload":
            raise ValueError("calibration needs Graph replay kernel timings")
        geometry = tuple(case[key] for key in DIMENSIONS)
        if geometry == excluded_geometry:
            continue
        traces = row["cuda_traces"]
        names = [[event["name"] for event in trace] for trace in traces]
        try:
            demands = list(trace_services(case, row["histograms"], names, row["route"]["boundary"], resources))
        except UnsupportedKernel as exc:
            excluded[str(exc)] += 1
            continue
        used.add(case["id"])
        for trace, services in zip(traces, demands, strict=True):
            for first, second, (producer, _, _), (consumer, _, _) in zip(trace, trace[1:], services, services[1:]):
                shorter = min(first["duration_us"], second["duration_us"])
                if shorter > 0:
                    offset = first["start_us"] + first["duration_us"] - second["start_us"]
                    transitions[f"{producer.kind}/{consumer.kind}"].append((offset, shorter))
            for event, (stage, features, _) in zip(trace, services, strict=True):
                observation = float(event["duration_us"])
                if not np.isfinite(observation) or observation <= 0:
                    continue
                key = model_key(case, stage)
                entry = features, observation, geometry
                fit_rows[key].append(entry)
                signatures[key].add(event["name"])
                if stage.tile and not key.endswith("/wide_m_tile"):
                    fit_rows[shared_key(case, stage)].append(entry)
    services = {key: solve_stage(values) for key, values in fit_rows.items()
                if len(values) >= 6 and len({row[2] for row in values}) >= 2}
    edges = {}
    for key, observations in transitions.items():
        if len(observations) < 6:
            continue
        offset = median(value for value, _ in observations)
        edges[key] = {"shorter_overlap_fraction": min(1., max(0., median(value / length for value, length in observations))),
                      "gap_us": max(0., -offset), "primitive_observations": len(observations)}
    return {"schema": 1, "scope": "B200 vLLM 0.32 observed SM100 production kernel replay",
            "resources": resources, "services": services, "graph_edges": edges,
            "catalog": {key: sorted(symbols) for key, symbols in signatures.items()},
            "evidence": {"primitive_cases": len(used), "excluded": dict(excluded),
                         "timing_input": "per-kernel CUDA Graph times from independent fixture traces",
                         "production_full_operator_latency_used": False}}
