"""Validate published B200 profiles against the same timing-blind requests."""

from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

from experiments.cross_device.ported import actuals, requests
from experiments.cross_device.report import checked
from moe_sim.analysis import scores
from moe_sim.migration.ported import reference

from . import (
    precision_validation,
    residency_validation,
    resource_validation,
    tiles_freeze,
    transaction_validation,
)
from .precision_alignment import verify_alignment


def validate(jobs):
    worker = resource_validation.check()
    transaction_validation.check(transaction_validation.MANIFEST)
    residency_validation.check(residency_validation.MANIFEST)
    precision_validation.check()
    verify_alignment()
    tiles_freeze.check()
    rows = list(requests())
    groups = defaultdict(list)
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        predictions = pool.map(reference, (q for _, _, q in rows))
        for (split, key, q), pred, expected, actual in zip(
            rows, predictions, checked(rows), actuals(), strict=True
        ):
            if pred != expected["b200"]:
                raise ValueError(f"changed B200 prediction {key}")
            p = q.get("case", {}).get("precision", "bf16")
            groups[split, p].append((actual, pred["time_us"]))
    return {
        "device": "b200",
        "rows": len(rows),
        "worker_counter_checks": len(worker),
        "by_split": {f"{split}/{p}": scores(*zip(*pairs)) for (split, p), pairs in groups.items()},
    }
