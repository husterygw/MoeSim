"""Packaged B200 resources and observed low-precision kernel signatures."""

import json
from math import isfinite
from pathlib import Path

ROOT = Path(__file__).parent / "b200"
PROFILE = ROOT / "auxiliary.json"


def load(name):
    return json.loads((ROOT / (name + ".json")).read_text())


def hardware(shared=None):
    """Project BF16 resources onto the two links used for low precision."""
    if shared is None:
        shared = load("resource_bf16")
    memory = shared["memory"]
    links = {name: memory["bandwidth"][name] for name in ("l2", "hbm")}
    return {
        "device": shared["device"],
        "memory": memory | {"bandwidth": links},
        "mxfp4_tensor_rate_factor": load("low_precision")["mxfp4_tensor_rate_factor"],
    }


def assemble(resources, signatures, profile):
    config = load("low_precision")
    base = {
        "resources": resources,
        "precision": {p: {"catalog": v} for p, v in signatures.items()},
        "mx_input": config["mx_input"],
        "mx_overlap": config["mx_overlap"],
    }
    if profile["scope"] != "sm100_auxiliary" or not 0 <= config["mx_overlap"] < 1:
        raise ValueError("invalid auxiliary profile")
    if any(
        not isfinite(x) or x <= 0
        for x in (resources["mxfp4_tensor_rate_factor"], *config["mx_input"].values())
    ):
        raise ValueError("invalid MX input parameters")
    groups = {
        "rates_per_sm": {"fma", "exp2", "convert", "reduce", "atomic"},
        "per_sm_us": {"scores", "group_quant"},
        "setup_us": {"collective", "elementwise"},
    }
    for group, keys in groups.items():
        if set(profile[group]) != keys:
            raise ValueError("unexpected auxiliary service names")
        if any(type(v) not in (int, float) or not isfinite(v) or v <= 0 for v in profile[group].values()):
            raise ValueError("invalid auxiliary service")
    if not (0 <= profile["overlap"] < 1 and 1 <= profile["stream_factor"] < float("inf")):
        raise ValueError("invalid auxiliary overlap or streaming efficiency")
    return base | {"auxiliary_model": profile}


def production_profile():
    return assemble(hardware(), load("signatures"), load("auxiliary"))


def low_profiles(path=None):
    from moe_sim.engine import tiles

    base = production_profile()
    flow = load("flow")
    model = json.loads(Path(path).read_text()) if path else load("tiles")
    tiles.verify(model, base, flow)
    return base, flow, model
