"""Pre-register all B200 holdouts and verify integrity before evaluation."""

import json
from math import isfinite
from pathlib import Path
from statistics import median

from moe_sim.calibration import read_rows
from moe_sim.engine.precision import SCOPE, load_profile
from moe_sim.ir import digest
from moe_sim.microarch import file_digest

from .b200 import ROOT, VALIDATION, archive_measurement_paths
from .precision_design import DTYPES, MANIFEST, MX, PROFILE, RAW, SHAPES, cases
from .precision_profile import audit, auxiliary_source, training, training_files

HOLDOUTS = ("blind", "local")
MX_REGRESSION = VALIDATION / "mxfp4/deepseek_v4/local_all.json.gz"
SOURCE = (
    "moe_sim/engine/precision.py",
    "moe_sim/lowering/precision.py",
    "moe_sim/kernel/production.py",
    "moe_sim/lowering/demand.py",
    "moe_sim/microarch/__init__.py",
    "moe_sim/calibration/production.py",
    "experiments/within_device/precision_design.py",
    "experiments/within_device/precision_profile.py",
    "experiments/within_device/precision_validation.py",
    "microbench/library_moe/precision_collect.py",
    "microbench/library_moe/production.py",
    "microbench/library_moe/archive_run.py",
    "microbench/library_moe/deepseek_v4.py",
)


def hashes(paths):
    return {str(Path(f).resolve().relative_to(ROOT)): file_digest(f) for f in paths}


def protocol():
    archive, rechecks = archive_measurement_paths()
    paths = [
        PROFILE,
        *SOURCE,
        RAW / "control.jsonl",
        RAW / "counters.jsonl",
        RAW / "counters.csv",
        MX_REGRESSION,
        *archive,
        *rechecks,
    ]
    for p in DTYPES:
        paths.extend([auxiliary_source(p), *training_files(p)])
    return dict(
        scope=SCOPE,
        inputs=hashes(paths),
        splits={s: digest(list(cases(s))) for s in HOLDOUTS},
        minimum_blind=60,
        limits={p: [15, 30] if p == MX else [10, 20] for p in DTYPES},
    )


def freeze():
    if any((RAW / (s + ".jsonl")).exists() for s in HOLDOUTS):
        raise ValueError("holdouts already collected")
    seen = set()
    for s in HOLDOUTS:
        for case in cases(s):
            if case["id"] in seen:
                raise ValueError("duplicate holdout")
            seen.add(case["id"])
    for p in DTYPES:
        if any((r["case"]["hidden_size"], r["case"]["inter_size"]) in SHAPES for r in training(p)):
            raise ValueError("training geometry in holdouts")
    if len(audit(load_profile())) != 16:
        raise ValueError("missing instruction evidence")
    with MANIFEST.open("x") as f:
        json.dump(protocol(), f, indent=2)
        f.write("\n")


def measurements():
    paths = []
    controls = {
        r["case"]["precision"]: r["route"]["expert_class"] for r in read_rows(RAW / "control.jsonl")
    }
    for split in HOLDOUTS:
        f = RAW / (split + ".jsonl")
        paths.append(f)
        for c, r in zip(cases(split), read_rows(f), strict=True):
            if r["case"] != c:
                raise ValueError("case drift")
            if r["status"] == "failed" and r.get("reason"):
                continue
            samples = r["samples_us"]
            if (
                r["status"] != "ok"
                or r["protocol"] != "cuda_graph"
                or r["device"] != "NVIDIA B200"
                or r["vllm"] != "0.32.0"
                or r["route"]["expert_class"] != controls[c["precision"]]
                or len(samples) != 18
                or any(not isfinite(x) or x <= 0 for x in samples)
                or median(samples) != r["median_us"]
            ):
                raise ValueError("unmatched Graph measurement")
    return hashes(paths)


def check(path=MANIFEST, sealed=True):
    manifest = json.loads(Path(path).read_text())
    raw = manifest.pop("measurements", None)
    current = protocol()
    if manifest != current:
        raise ValueError("frozen profile, protocol or source changed")
    if sealed and raw != measurements():
        raise ValueError("holdouts missing or changed")
    if not sealed and raw is not None:
        raise ValueError("measurements already sealed")
    return manifest


def seal():
    manifest = check(sealed=False)
    manifest["measurements"] = measurements()
    MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    import sys

    {"freeze": freeze, "seal": seal}[sys.argv[1]]()
