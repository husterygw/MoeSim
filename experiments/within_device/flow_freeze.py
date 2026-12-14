"""Freeze the fitted graph model before the first new validation capture."""

import json
from math import isfinite
from pathlib import Path
from statistics import median

from moe_sim.calibration import read_rows
from moe_sim.diagnostics.precision import ALIGNMENT, production_profile
from moe_sim.engine.flow import SCOPE, VARIANTS, verify
from moe_sim.ir import digest

from .flow_design import DTYPES, MANIFEST, MX, PROFILE, RAW, REPORT, cases
from .precision_extension import check_extension
from .precision_profile import training
from .precision_report import observations
from .precision_validation import hashes

SPLITS = ("blind", "local", "direction")
SOURCES = (
    "moe_sim/engine/flow.py",
    "experiments/within_device/flow_design.py",
    "experiments/within_device/flow_profile.py",
    "experiments/within_device/flow_freeze.py",
    "microbench/library_moe/flow.py",
    "microbench/library_moe/precision_collect.py",
    "experiments/within_device/precision_report.py",
    "moe_sim/diagnostics/precision.py",
)


def protocol():
    check_extension()
    verify(json.loads(PROFILE.read_text()), production_profile())
    paths = [
        *SOURCES,
        PROFILE,
        ALIGNMENT,
        REPORT / "calibration.json",
        RAW / "probes.jsonl",
        RAW / "counters.jsonl",
        RAW / "counters.csv",
    ]
    return {
        "scope": SCOPE,
        "inputs": hashes(paths),
        "design": {k: digest(list(cases(k))) for k in SPLITS},
        "variants": list(VARIANTS),
        "limits": {p: ([15, 30] if p == MX else [10, 20]) for p in DTYPES},
        "minimum_blind": 72,
        "direction": {
            "fraction": 0.05,
            "absolute_us": 3,
            "mad_factor": 3,
            "minimum_pct": 85,
            "pairs": [
                [64, 192],
                [96, 192],
                [160, 192],
                [208, 384],
                [256, 384],
                [320, 384],
                [80, 128],
                [96, 128],
                [112, 128],
                [144, 192],
            ],
        },
    }


def freeze():
    if any((RAW / (k + ".jsonl")).exists() for k in SPLITS):
        raise ValueError("holdout already collected")

    def shape(row):
        return row["case"]["hidden_size"], row["case"]["inter_size"]

    used = {shape(r) for p in DTYPES for r in training(p)}
    used.update(shape(r) for _, r in observations())
    used.update(shape(r) for r in read_rows(RAW / "probes.jsonl"))
    seen = set()
    for split in SPLITS:
        for c in cases(split):
            if (c["hidden_size"], c["inter_size"]) in used or c["id"] in seen:
                raise ValueError(f"overlapping case {c}")
            seen.add(c["id"])
    frozen = protocol()
    with MANIFEST.open("x") as f:
        json.dump(frozen, f, indent=2)
        f.write("\n")


def measurements():
    files = []
    expected = {r["case"]["precision"]: r["route"]["expert_class"] for r in read_rows(RAW / "probes.jsonl")}
    for split in SPLITS:
        path = RAW / (split + ".jsonl")
        files.append(path)
        for r, c in zip(read_rows(path), cases(split), strict=True):
            q = r["samples_us"]
            if (
                r["case"] != c
                or r["status"] != "ok"
                or r["device"] != "NVIDIA B200"
                or r["vllm"] != "0.32.0"
                or r["protocol"] != "cuda_graph"
                or len(q) != 18
                or r["median_us"] != median(q)
                or any(not isfinite(t) or t <= 0 for t in q)
                or r["route"]["expert_class"] != expected[c["precision"]]
            ):
                raise ValueError("Graph mismatch")
    return hashes(files)


def check(path=MANIFEST, sealed=True):
    record = json.loads(Path(path).read_text())
    raw = record.pop("measurements", None)
    if record != protocol():
        raise ValueError("frozen flow inputs changed")
    if raw != (measurements() if sealed else None):
        raise ValueError("measurement seal mismatch")
    return record


def seal():
    record = check(sealed=False)
    record["measurements"] = measurements()
    MANIFEST.write_text(json.dumps(record, indent=2) + "\n")


if __name__ == "__main__":
    import sys

    {"freeze": freeze, "seal": seal}[sys.argv[1]]()
