"""Verify post-freeze coverage extensions without adjusting any service rate."""

import json

from moe_sim.calibration import read_rows
from moe_sim.calibration.counters import METRICS, extract_counters
from moe_sim.diagnostics.precision import ALIGNMENT, production_profile
from moe_sim.engine.precision_catalog import extended_profile, replay
from moe_sim.ir import digest
from moe_sim.kernel.production import lower_kernels
from moe_sim.lowering.precision import locality_for, projection
from moe_sim.microarch import file_digest

from .precision_design import MANIFEST, MX, RAW
from .precision_extension import FRESH
from .precision_profile import spec
from .precision_validation import hashes


def controls():
    model = extended_profile()
    resources = model["resources"]
    symbols = {"w13": [], "w2": []}
    counters = []
    files = [
        "microbench/library_moe/precision_alignment.py",
        "moe_sim/lowering/precision.py",
        "experiments/within_device/precision_validation.py",
        "moe_sim/diagnostics/precision.py",
    ]
    for name in ("alignment", "mx_static"):
        rows, csv = RAW / (name + ".jsonl"), RAW / (name + ".csv")
        files.extend([rows, csv])
        for r in extract_counters(read_rows(rows), csv):
            c = r["case"]
            p = c["precision"]
            h = r["histograms"]
            ctx = locality_for(c, h, resources)
            names = [x["symbol"] for x in r["projections"]] + ["moe::dev::finalize::finalizeKernel"]
            stages = lower_kernels(names, r["route"]["boundary"])
            for stage, event in zip(stages[:2], r["projections"], strict=True):
                _, work = projection(c, h[0], stage, resources, ctx)
                observed = event["metrics"][METRICS[2]]
                if (
                    observed != work["tensor_instructions"]
                    or r["storage"][stage.kind]["bytes"]
                    != work["packed_weight_bytes_per_expert"] * c["num_experts"]
                ):
                    raise ValueError("counter or storage mismatch")
                counters.append(
                    {
                        "id": c["id"],
                        "kind": stage.kind,
                        "expected": work["tensor_instructions"],
                        "observed": observed,
                    }
                )
                if stage.symbol not in model["precision"][p]["catalog"][stage.kind]:
                    if p != MX or c["num_tokens"] != 1 or stage.scheduling != "static":
                        raise ValueError("unexpected kernel")
                    symbols[stage.kind].append(stage.symbol)
    if len(counters) != 10:
        raise ValueError("incomplete alignment controls")
    return {
        "frozen_manifest": file_digest(MANIFEST),
        "sources": hashes(files),
        "profile_hash": digest(model),
        "mx_static": symbols,
        "controls": counters,
    }


def verify_alignment():
    release = json.loads(ALIGNMENT.read_text())
    reference = release.pop("pre_alignment_predictions")
    if controls() != release:
        raise ValueError("unverified alignment inputs")
    profile = production_profile()
    previous = extended_profile()
    predictions = []
    for path in (RAW / "blind.jsonl", RAW / "local.jsonl", FRESH):
        for row in read_rows(path):
            before = replay(spec(row), previous)
            after = replay(spec(row), profile)
            if after != before | {"profile_hash": digest(profile)}:
                raise ValueError("static signature extension changed an existing prediction")
            predictions.append(before)
    if len(predictions) != 432 or digest(predictions) != reference:
        raise ValueError("changed holdout predictions after alignment extension")
    return {"matches": len(predictions), "digest": reference, "counters": len(release["controls"])}
