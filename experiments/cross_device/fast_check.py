"""Compare every compact field, including sweeps, to the sealed Python run."""

import argparse
import json
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from moe_sim.engine import tiles
from moe_sim.fast import backend
from moe_sim.kernel.production import UnsupportedKernel
from moe_sim.migration.ported import kind, sources

from .ported import DEVICES_TO_RUN, actuals, device, requests
from .report import checked


def verify(task):
    key, q, name, expected = task
    try:
        if name == "b200":
            if kind(q) == "low":
                src = sources()
                profiles = (src["base"], src["flow"], src["tiles"])
                if backend.low.predict(q, *profiles) != tiles.predict(q, *profiles):
                    raise ValueError(f"low precision route mismatch {key}")
            value = backend.reference(q)
            if backend.analyze(q, device(name), sweep=False) != value:
                raise ValueError(f"source mapping mismatch {key}")
        else:
            value = backend.analyze(q, device(name))
    except UnsupportedKernel as exc:
        value = {"reason": str(exc)}
    if value != expected:
        raise ValueError(
            (
                key,
                name,
                {
                    k: (value.get(k), expected.get(k))
                    for k in value.keys() | expected.keys()
                    if value.get(k) != expected.get(k)
                },
            )
        )
    return name, "reason" not in value


def run(jobs):
    rows = list(requests())
    work = []
    errors = defaultdict(list)
    cutoff = 0
    for (split, key, q), baseline, actual in zip(rows, checked(rows), actuals(), strict=True):
        for name in DEVICES_TO_RUN:
            work.append((key, q, name, baseline[name]))
        if split in ("fixed", "worker"):
            cutoff = len(work)
        p = q.get("case", {}).get("precision", split)
        errors["worker" if p == "bf16" else p].append(100 * abs(baseline["b200"]["time_us"] / actual - 1))
    counts = Counter()
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        # Keep long Graph solves independent, amortize IPC for short waves.
        chunks = [(work[:cutoff], 1), (work[cutoff:], 40)]
        batches = [pool.map(verify, part, chunksize=n) for part, n in chunks]
        for results in batches:
            counts.update(results)
    return {
        "equal_fields": "all",
        "full_low_routes_checked": len(rows) - cutoff // len(DEVICES_TO_RUN),
        "supported": {k: counts[k, True] for k in DEVICES_TO_RUN},
        "unsupported": {k: counts[k, False] for k in DEVICES_TO_RUN},
        "b200_ape_percent": {
            p: {"n": len(e), "p50": float(np.percentile(e, 50)), "p90": float(np.percentile(e, 90))}
            for p, e in errors.items()
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    report = json.dumps(run(args.jobs), indent=2) + "\n"
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(report)
    print(report)
