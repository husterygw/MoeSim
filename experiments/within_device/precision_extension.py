"""Independent counter-based MXFP4 catalog extension. Calibration stays frozen."""

import json
from math import isfinite
from pathlib import Path
from statistics import median

from experiments.within_device.precision_design import MX, RAW, cases
from moe_sim.calibration import read_rows
from moe_sim.calibration.counters import METRICS, extract_counters
from moe_sim.engine.precision import load_profile
from moe_sim.engine.precision_catalog import CATALOG, extended_profile, split_k_counts
from moe_sim.ir import digest
from moe_sim.kernel.production import LOCAL_EXPERT_BOUNDARY, lower_kernels
from moe_sim.lowering.precision import locality_for, projection
from moe_sim.workload.archive import identity

from .precision_validation import MANIFEST, check, hashes


def designs(counters):
    if counters:
        for e, t in [(4, 16), (4, 64), (4, 256), (6, 16), (6, 64)]:
            c = {
                "precision": MX,
                "hidden_size": 3840,
                "inter_size": 2048,
                "num_tokens": t,
                "num_experts": e,
                "global_num_experts": 64 * e,
                "ep": 64,
                "expert_offset": 0,
                "topk": 6,
                "distribution": "balanced",
                "split": "mx_counters",
            }
            yield c | {"id": identity(c)}
    else:
        for c in cases("blind"):
            if c["precision"] == MX:
                h, i = (2816, 1280) if c["hidden_size"] == 3328 else (4352, 2560)
                c.update(hidden_size=h, inter_size=i, split="mx_fresh")
                yield c | {"id": identity(c)}


EXTENSION = MANIFEST.with_name("precision_mx.json")
FRESH = RAW / "mx_fresh.jsonl"


def extension():
    model = load_profile()
    resources = model["resources"]
    result = {"base_hash": digest(model), "w13": [], "w2": []}
    evidence = []
    counters = extract_counters(read_rows(RAW / "mx_counters.jsonl"), RAW / "mx_counters.csv")
    for c, r in zip(designs(True), counters, strict=True):
        if c != r["case"] or r["route"]["boundary"] != LOCAL_EXPERT_BOUNDARY:
            raise ValueError("unexpected MXFP4 counter case")
        names = [event["symbol"] for event in r["projections"]]
        stages = lower_kernels([*names, "moe::dev::finalize::finalizeKernel"], LOCAL_EXPERT_BOUNDARY)
        locality = locality_for(c, r["histograms"], resources)
        for stage, event in zip(stages[:2], r["projections"], strict=True):
            _, work = projection(c, r["histograms"][0], stage, resources, locality)
            split_k_counts(work, stage.cluster, stage.tile)
            count = event["metrics"][METRICS[2]]
            if count != work["tensor_instructions"]:
                raise ValueError(f"unverified {stage.symbol}: {count} vs {work['tensor_instructions']}")
            symbols = result[stage.kind]
            if (
                stage.symbol not in model["precision"][MX]["catalog"][stage.kind]
                and stage.symbol not in symbols
            ):
                symbols.append(stage.symbol)
            evidence.append(
                {
                    "id": c["id"],
                    "kind": stage.kind,
                    "symbol": stage.symbol,
                    "expected": work["tensor_instructions"],
                    "observed": count,
                }
            )
    return result, evidence


def protocol():
    check()
    catalog, evidence = extension()
    if json.loads(CATALOG.read_text()) != catalog:
        raise ValueError("unverified signature catalog")
    paths = [
        MANIFEST,
        CATALOG,
        RAW / "mx_counters.jsonl",
        RAW / "mx_counters.csv",
        Path(__file__),
        "moe_sim/engine/precision_catalog.py",
        "microbench/library_moe/precision_mx.py",
    ]
    return {
        "inputs": hashes(paths),
        "profile_hash": digest(extended_profile()),
        "evidence": evidence,
        "design": digest(list(designs(False))),
    }


def check_extension(sealed=True):
    manifest = json.loads(EXTENSION.read_text())
    raw = manifest.pop("measurements", None)
    if manifest != protocol():
        raise ValueError("changed MX verification evidence")
    if sealed and raw != hashes([FRESH]):
        raise ValueError("unsealed MX measurements")
    if not sealed and raw is not None:
        raise ValueError("MX measurements already sealed")
    return manifest


def freeze():
    if FRESH.exists() or EXTENSION.exists():
        raise ValueError("existing fresh split")
    catalog, _ = extension()
    CATALOG.write_text(json.dumps(catalog, indent=2) + "\n")
    EXTENSION.write_text(json.dumps(protocol(), indent=2) + "\n")


def seal():
    m = check_extension(False)
    for c, r in zip(designs(False), read_rows(FRESH), strict=True):
        q = r["route"]
        if (
            r["case"] != c
            or q["expert_class"] != "TrtLlmMxfp4ExpertsModular"
            or q["device"] != "NVIDIA B200"
            or q["vllm"] != "0.32.0"
            or r["protocol"] != "cuda_graph"
            or len(r["samples_us"]) != 18
            or any(not isfinite(x) or x <= 0 for x in r["samples_us"])
            or median(r["samples_us"]) != r["median_us"]
        ):
            raise ValueError("unexpected MX holdout")
    m["measurements"] = hashes([FRESH])
    EXTENSION.write_text(json.dumps(m, indent=2) + "\n")


if __name__ == "__main__":
    import sys

    {"freeze": freeze, "seal": seal}[sys.argv[1]]()
