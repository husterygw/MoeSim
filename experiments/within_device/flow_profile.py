"""Calibrate on standalone W13/W2 trace events, excluding Graph totals."""

from itertools import chain
from math import prod

import numpy as np

from moe_sim.calibration import read_rows
from moe_sim.calibration.production import objective
from moe_sim.engine.flow import SCOPE, features
from moe_sim.engine.precision import lower

from . import precision_profile
from .flow_design import DTYPES, MX, PROBES, RAW
from .precision_profile import spec, training


def records(p, base):
    new = (
        r
        for r in read_rows(RAW / "probes.jsonl")
        if r["case"]["precision"] == p and r["case"]["hidden_size"] != PROBES[-1][0]
    )
    for row in chain(training(p), new):
        if row["status"] != "ok":
            continue
        result = lower(spec(row), base)
        if result["status"] == "unsupported":
            raise ValueError(result["reason"])
        for route, hist, trace in zip(result["routes"], row["histograms"], row["cuda_traces"], strict=True):
            for s, event in zip(route["stages"], trace, strict=True):
                if "tile" not in s:
                    continue
                parts, _ = features(s, hist, p, base["resources"])
                yield (
                    [*parts] + [(0,) * 7] * (2 - len(parts)),
                    s["steps"],
                    s["depth"],
                    s["scheduling"] == "static",
                    prod(s["tile"][:2]) * 4,
                    event["duration_us"],
                )


def arrays(items):
    parts, steps, depth, static, volume, target = zip(*items, strict=True)
    return (
        np.array(parts).T,
        np.array(steps),
        np.array(depth),
        np.array(static),
        np.array(volume),
        np.array(target),
    )


def estimate(data, x, fp4, drain=0.0):
    parts, k, d, static, volume, _ = data
    repeat, _, t, l, h, r, g = parts
    startup, l2, hbm, ready, extra = x
    link = np.maximum(l * l2, h * hbm)
    if fp4:
        link = np.maximum(l * l2 + g * extra, h * hbm)
    else:
        ready = np.where(static, extra, ready)
    interval = np.maximum(link, t) / k
    chain_time = np.maximum(link / k, r * ready / np.ceil(k / d)) + t / k
    wave = (
        chain_time + np.floor((k - 1) / d) * np.maximum(d * interval, chain_time) + ((k - 1) % d) * interval
    )
    return startup + volume * drain + np.sum(wave * repeat, axis=0)


def fit(p, data, initial, drain=0.0):
    fp4 = p in ("nvfp4", MX)
    fields = ("startup_us", "l2", "hbm", "ready", "mask_us" if fp4 else "static_ready")
    axes = [
        np.linspace(0.1, 18, 60),
        np.geomspace(0.3, 4, 48),
        np.geomspace(0.7, 3, 40),
        np.geomspace(0.2, 5, 44),
        np.geomspace(0.0001, 0.1, 52) if fp4 else np.geomspace(0.2, 5, 44),
    ]

    def score(x):
        return objective(estimate(data, x, fp4, drain), data[-1])

    best = None
    for start in ([initial[k] for k in fields], [5.0, 1.0, 1.0, 1.0, 0.01 if fp4 else 1.0]):
        x = list(start)
        for _ in range(6):
            prev = x.copy()
            for i, axis in enumerate(axes):
                options = []
                for val in [x[i], *axis]:
                    x[i] = float(val)
                    options.append((score(x), abs(x[i] - initial[fields[i]]), x[i]))
                x[i] = min(options)[2]
            if x == prev:
                break
        best = min(best or (float("inf"), []), (score(x), x))
    return dict(zip(fields, best[1], strict=True))


def create(base):
    initial = {
        p: precision_profile.fit(p, precision_profile.observations(p, base["resources"])[0]) for p in DTYPES
    }
    datasets = {p: arrays(records(p, base)) for p in DTYPES}
    candidates = []
    for drain in np.arange(0, 17, 4) / (192 * 128 * 4):
        rates = {}
        losses = {}
        for p, data in datasets.items():
            rates[p] = fit(p, data, initial[p], float(drain))
            estimate_us = estimate(data, list(rates[p].values()), p in ("nvfp4", MX), drain)
            losses[p] = objective(estimate_us, data[-1])
        candidates.append({"drain_us_per_byte": float(drain), "losses": losses, "rates": rates})
    best = min(candidates, key=lambda c: sum(c["losses"].values()))
    model = {
        "scope": SCOPE,
        "rates": best["rates"],
        "drain_us_per_byte": best["drain_us_per_byte"],
    }
    seed = model["rates"]["nvfp4"].pop("mask_us")
    return model, seed
