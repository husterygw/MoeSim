"""Compare disjoint B200 panels. Timings enter only after the predictions."""

import json
from pathlib import Path
from statistics import median

import numpy as np

from moe_sim.calibration import evidence_digest, panels, read_rows
from moe_sim.microarch import default_profile
from moe_sim.resources import profile_for

FIXED = Path("datasets/raw/b200/fixed_grouped")
from .resource_probes import RAW

SPLITS = (
    "fixed_heldout",
    "mechanism_holdout",
    "intervention",
    "confirmation",
    "fixed_reserve",
    "worker_reserve",
)


def stats(rows, key="predicted_us"):
    errors = [100 * abs(r[key] / r["actual_us"] - 1) for r in rows]
    p50, p90 = np.percentile(errors, [50, 90])
    return dict(
        count=len(rows),
        median_absolute_us=median(abs(r[key] - r["actual_us"]) for r in rows),
        p50_pct=float(p50),
        p90_pct=float(p90),
        signed_median_pct=median(100 * (r[key] / r["actual_us"] - 1) for r in rows),
    )


def manifest():
    paths = [
        FIXED / "fixed_heldout.jsonl",
        Path("datasets/profiles/b200/bf16_primitives.json"),
        Path("datasets/raw/b200/production/calibration/compact/compact_primitive_bf16.jsonl"),
        Path("datasets/raw/b200/production/validation/blind/compact_reserve_bf16.jsonl"),
        default_profile().with_name("resource_bf16.json").relative_to(Path.cwd()),
        *panels(RAW, "*.jsonl"),
    ]
    return dict(
        splits=list(SPLITS),
        files={str(p): evidence_digest(p) for p in paths},
        gates={"fixed_reserve": [5, 10], "worker_reserve": [10, 20]},
    )


def check():
    from .resource_counters import verify_workers
    from .resource_profile import calibrate
    from .resource_worker import ids

    if manifest() != json.loads(Path("datasets/splits/resource.json").read_text()):
        raise ValueError("resource evidence changed")
    if calibrate() != profile_for("resource_ref"):
        raise ValueError("BF16 calibration changed")
    shapes = []
    for split, source in (("worker_train", "primitive"), ("worker_reserve", "reserve")):
        rows = read_rows(RAW / (split + ".jsonl"))
        if len(rows) != 24 or {r["case"]["id"] for r in rows} != set(ids(source)):
            raise ValueError("BF16 selection changed")
        shapes.append({(r["case"]["hidden_size"], r["case"]["inter_size"]) for r in rows})
    if shapes[0] & shapes[1]:
        raise ValueError("worker calibration and validation overlap")
    return verify_workers()
