"""Shape-by-shape validation against frozen B200 production measurements."""

from collections import defaultdict
from statistics import mean, median

import numpy as np

from moe_sim.analysis import scores
from moe_sim.calibration import read_rows
from moe_sim.kernel.production import UnsupportedKernel, lower_kernels

INDEPENDENT_ROUTE_GRAPHS = "single_weight_independent_cuda_graph_per_routing_seed"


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
    return scores(baseline, estimate) | {
        "median_absolute_us": median(errors),
        "p90_absolute_us": float(np.percentile(errors, 90)),
    }


def graph_trace_span(row):
    return mean(
        max(event["start_us"] + event["duration_us"] for event in trace) for trace in row["cuda_traces"]
    )


def needs_timing_recheck(row):
    if row["status"] != "ok":
        return True
    traced = graph_trace_span(row)
    return abs(row["median_us"] - traced) > max(5.0, 0.20 * traced)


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
                before[field] != row[field]
                for field in ("histograms", "routing_seeds", "weight_seed", "route")
            ):
                raise ValueError(f"recheck {key} changed the workload or runtime options")
            replacements[key] = row
    if paths and set(replacements) != required:
        raise ValueError(f"missing {len(required - set(replacements))} required timing rechecks")
    return replacements, required
