"""Frozen, scoped resource profiles and compatible GEMM evidence."""

from hashlib import sha256
from pathlib import Path
import json

import numpy as np


def file_digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def default_profile():
    return Path(__file__).resolve().parents[1] / "profiles" / "b200" / "fixed_bf16.json"


def import_gemm(root):
    root = Path(root)
    folder = root / "data/profiles/b200/v1"
    paths = {
        "device": folder / "device.json",
        "memory": folder / "primitives/memory.json",
        "fixed": folder / "operators/gemm/bf16_fixed.json",
    }
    sources = {name: json.loads(path.read_text()) for name, path in paths.items()}
    device, memory, fixed = (sources[name] for name in paths)
    limits = device["compute"]["limits"]
    architecture = f"sm{limits['compute_major']}{limits['compute_minor']}a"
    if device["sku"] != "b200" or architecture != "sm100a":
        raise ValueError("expected B200 SM100a BF16 source evidence")
    profile = {
        "schema": 1,
        "scope": {"template": "fixed_bf16_sm100", "precision": "bf16", "layout": "pointer_array",
                  "status": "imported_evidence"},
        "device": {
            "name": device["name"], "sku": device["sku"], "architecture": architecture,
            "sm_count": device["compute"]["sm_count"], "l2_bytes": device["on_chip"]["l2_bytes"],
            "bf16_flops_per_s": device["compute"]["dense_flops_per_s"]["bf16"],
            "hbm_bytes_per_s": device["hbm"]["nominal_bytes_per_s"],
        },
        "memory": {name: memory[name] for name in ("bandwidth", "tma_ready_us", "cache_miss")},
        "template_resources": fixed["kernel_resources_by_stage"]["2"],
        "gemm_ring_prior": [point for point in fixed["pipeline_ring"] if point["stage"] == 2],
        "evidence": {name: dict(path=str(path.relative_to(root)), sha256=file_digest(path))
                     for name, path in paths.items()},
    }
    return profile


def load(path=None):
    path = Path(path) if path is not None else default_profile()
    profile = json.loads(path.read_text())
    if profile.get("schema") != 1 or "fixed" not in profile:
        raise ValueError("expected a calibrated or diagnostic fixed-template profile")
    return profile


def interpolated(axis, values, x):
    return float(np.interp(x, axis, values))


def bandwidth(profile, homes):
    curves = profile["memory"]["bandwidth"]
    return {tier: interpolated(values["blocks"], values["bytes_per_us"], homes)
            for tier, values in curves.items()}


def transfer_resources(resources, device):
    source = resources["device"]
    if device["architecture"] != source["architecture"]:
        raise ValueError("mechanism is only supported on compatible SM100a targets")
    if any(device.get(key, 0) <= 0 for key in ("sm_count", "l2_bytes", "bf16_flops_per_s", "hbm_bytes_per_s")):
        raise ValueError("target SM count, L2 size and nominal rates must be positive")
    memory = dict(resources["memory"])
    memory["bandwidth"] = {
        tier: {"blocks": list(curve["blocks"]), "bytes_per_us": [
            value * (device["hbm_bytes_per_s"] / source["hbm_bytes_per_s"] if tier == "hbm" else 1)
            for value in curve["bytes_per_us"]
        ]} for tier, curve in memory["bandwidth"].items()
    }
    return resources | {"device": device, "memory": memory}


def transfer(profile, device):
    resources = transfer_resources(profile, device)
    source = profile["device"]
    fixed = dict(profile["fixed"])
    # Scale the tensor service component only. Synchronization and TMA latency stay conditional.
    fixed["mma_issue_us"] *= (source["bf16_flops_per_s"] / source["sm_count"]) / (
        device["bf16_flops_per_s"] / device["sm_count"])
    return resources | {"fixed": fixed, "scope": profile["scope"] | {
        "status": "conditional_transfer", "source_sku": source["sku"],
        "assumptions": ["same tile, instruction and residency", "unchanged TMA ready latency and L2 service",
                        "same cache behavior at equal working-set to L2 ratio"],
    }}
