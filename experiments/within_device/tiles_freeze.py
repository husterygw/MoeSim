"""Lock probes, scheduler and intervention protocol before collecting holdouts."""

import json
from math import isfinite
from pathlib import Path
from statistics import median

from moe_sim.calibration import read_rows
from moe_sim.engine.tiles import MODES, SCOPE, verify
from moe_sim.ir import digest

from . import flow_design, flow_freeze
from .flow_report import profiles, sources
from .precision_profile import training
from .precision_validation import hashes
from .tiles_design import MANIFEST, PROFILE, RAW, REPORT, SPLITS, cases


def protocol():
    prior = flow_freeze.check()
    profiles.cache_clear()
    verify(json.loads(PROFILE.read_text()), *profiles()[:2])
    paths = [
        PROFILE,
        flow_design.MANIFEST,
        REPORT / "calibration.json",
        "moe_sim/engine/tiles.py",
        "microbench/library_moe/tiles.py",
        "microbench/library_moe/collect.py",
        *(
            f"experiments/within_device/{name}.py"
            for name in ("tiles_design", "tiles_freeze", "tiles_profile", "flow_report")
        ),
        *(RAW / k for k in ("probes.jsonl", "events.json", "counters.jsonl", "counters.csv")),
    ]
    return {
        "scope": SCOPE,
        "inputs": hashes(paths),
        "design": {k: digest(list(cases(k))) for k in SPLITS},
        "variants": list(MODES),
        "limits": prior["limits"],
        "minimum_blind": prior["minimum_blind"],
        "direction": prior["direction"]
        | {
            "pairs": [
                [80, 128],
                [96, 128],
                [112, 128],
                [144, 192],
                [160, 192],
                [193, 384],
                [224, 384],
                [256, 384],
                [320, 384],
            ]
        },
        "redistribution": "skewed minus balanced; require identical kernel signatures",
    }


def freeze():
    if any((RAW / (k + ".jsonl")).exists() for k in SPLITS):
        raise ValueError("holdout already collected")

    def shape(c):
        return c["hidden_size"], c["inter_size"]

    used = {shape(r["case"]) for _, r in sources()} | set(flow_design.PROBES)
    used.update(shape(r["case"]) for p in flow_design.DTYPES for r in training(p))
    used.update(shape(r["case"]) for r in read_rows(RAW / "probes.jsonl"))
    seen = set()
    for k in SPLITS:
        group = list(cases(k))
        for c in group:
            if shape(c) in used or c["id"] in seen:
                raise ValueError(f"overlapping shape {c}")
            seen.add(c["id"])
        used.update(map(shape, group))
    record = protocol()
    with MANIFEST.open("x") as f:
        f.write(json.dumps(record, indent=2) + "\n")


def measurements():
    files = []
    expected = {r["case"]["precision"]: r["route"]["expert_class"] for r in read_rows(RAW / "probes.jsonl")}
    for k in SPLITS:
        path = RAW / (k + ".jsonl")
        files.append(path)
        for r, c in zip(read_rows(path), cases(k), strict=True):
            q = r["samples_us"]
            (hist,) = r["histograms"]
            route = r["route"]
            if (
                r["case"] != c
                or r["status"] != "ok"
                or r["device"] != "NVIDIA B200"
                or r["vllm"] != "0.32.0"
                or r["protocol"] != "cuda_graph"
                or len(q) != 18
                or median(q) != r["median_us"]
                or any(not isfinite(t) or t <= 0 for t in q)
                or len(hist) != c["num_experts"]
                or min(hist) < 0
                or sum(hist) != c["topk"] * c["num_tokens"]
                or (k == "tail" and len(set(hist)) != 1)
                or route["selected_backend"] != "FLASHINFER_TRTLLM"
                or route["expert_class"] != expected[c["precision"]]
                or route["boundary"] != "prepared_router_logits_to_combined_tokens"
            ):
                raise ValueError(f"Graph mismatch {c}")
    return hashes(files)


def check(path=MANIFEST, sealed=True):
    record = json.loads(Path(path).read_text())
    raw = record.pop("measurements", None)
    if record != protocol():
        raise ValueError("frozen tile inputs changed")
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
