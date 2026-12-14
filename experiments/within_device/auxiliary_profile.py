"""Fit shared auxiliary services using only standalone probes and training trace events."""

from collections import defaultdict
from pathlib import Path
from statistics import median

import numpy as np

from moe_sim.calibration import read_rows
from moe_sim.engine.auxiliary import bounds, demand
from moe_sim.lowering.precision import stages_for
from moe_sim.profiles import hardware

from .precision_design import DTYPES, MX
from .precision_profile import training

RAW = Path("datasets/raw/b200/auxiliary")


def primitives():
    trials = read_rows(RAW / "services.jsonl")
    if len(trials) != 91 or any(len(t["samples_us"]) != 17 or min(t["samples_us"]) <= 0 for t in trials):
        raise ValueError("incomplete auxiliary controls")
    times = {(t["op"], t["blocks"], t["stride"], t["steps"]): median(t["samples_us"]) for t in trials}

    def slope(op, stride=1):
        a, b = (4, 64) if op in ("gather", "atomic") else (32, 512)
        # Saturated differential service excludes input/output and Graph launch.
        blocks = 4736
        delta = times[op, blocks, stride, b] - times[op, blocks, stride, a]
        if not delta > 0:
            raise ValueError("unresolved " + op)
        return blocks * 256 * (b - a) * (2 if op == "convert" else 1) / delta

    rates = {k: slope(k) for k in ("fma", "exp2", "convert", "reduce")}
    rates["atomic"] = slope("atomic", 256)
    return dict(
        source_sms=148,
        launch_us=times["launch", 1, 1, 1],
        rates_per_sm={k: v / 148 for k, v in rates.items()},
        controls={
            "gather_stride_8_penalty": slope("gather") / slope("gather", 8),
            "atomic_single_address_penalty": rates["atomic"] / slope("atomic", 1),
        },
    )


def observations(profile):
    dev = hardware()["device"]
    records, overlaps = defaultdict(list), defaultdict(list)
    for p in DTYPES:
        for row in training(p):
            if row["status"] != "ok":
                continue
            c = row["case"]
            for tr, hist in zip(row["cuda_traces"], row["histograms"], strict=True):
                stages = stages_for(c, [e["name"] for e in tr], row["route"]["boundary"])
                for j, (s, e) in enumerate(zip(stages, tr, strict=True)):
                    if j and p != MX:
                        prev = tr[j - 1]
                        overlap = prev["start_us"] + prev["duration_us"] - e["start_us"]
                        key = stages[j - 1].kind + "/" + s.kind
                        overlaps[key].append(overlap / min(e["duration_us"], prev["duration_us"]))
                    if s.tile:
                        continue
                    work = demand(c, hist, s.kind, s.symbol)
                    times = bounds(work, dev, profile)
                    records[work["family"]].append((times, e["duration_us"], work["items"]))
    return records, overlaps


def calibrate():
    profile = primitives()
    records, overlaps = observations(profile)
    fits = {}
    for family, rows in records.items():
        stream = family in ("pack", "vector_sum")
        x = np.array([t["memory"] if stream else items for t, _, items in rows])
        y = np.array([us for _, us, _ in rows])
        lo, hi = np.quantile(x, [0.2, 0.8])
        # Secant between robust centers. Unresolved work retains just the floor.
        left, right = x <= lo, x >= hi
        delta = median(x[right]) - median(x[left])
        slope = max(0.0, (median(y[right]) - median(y[left])) / delta) if delta else 0.0
        if stream:
            slope = max(1.0, slope)
        times = np.array([max(t.values()) for t, _, _ in rows])
        intercept = max(profile["launch_us"], median(y - np.maximum(times, x * slope)))
        fits[family] = dict(start_us=float(intercept))
        if slope:
            fits[family]["sectors" if stream else "per_item_us"] = float(slope)

    groups = {
        "elementwise": ("pack", "group_quant", "routing_workspace"),
        "collective": ("select", "prefix", "scores", "sum", "index", "swiglu_quant", "vector_sum"),
    }
    setup = {k: median(fits[n]["start_us"] for n in names) for k, names in groups.items()}
    overlap = median(v for k in ("routing/w13", "w13/w2", "routing/routing") for v in overlaps[k])
    per_sm = {k: float(fits[k]["per_item_us"] * profile["source_sms"]) for k in ("group_quant", "scores")}
    # One SFU operation per fused element. Fold the measured dependency
    # throughput into the SFU cap, never charge it twice.
    rates = profile["rates_per_sm"].copy()
    rates["exp2"] = min(rates["exp2"], 1 / (fits["swiglu_quant"]["per_item_us"] * profile["source_sms"]))
    return dict(
        scope="sm100_auxiliary",
        setup_us=setup,
        rates_per_sm=rates,
        per_sm_us=per_sm,
        overlap=overlap,
        stream_factor=median(fits[k]["sectors"] for k in ("pack", "vector_sum")),
    )


if __name__ == "__main__":
    import json

    print(json.dumps(calibrate(), indent=2, allow_nan=False))
