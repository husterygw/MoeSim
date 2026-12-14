"""Rebuild and compare the B200 profiles offline from measurement evidence."""

import argparse
import json
from pathlib import Path

from moe_sim.microarch import file_digest
from moe_sim.profiles import assemble, hardware, load

from . import (
    auxiliary_profile,
    flow_profile,
    precision_profile,
    residency_profile,
    resource_profile,
    tiles_profile,
    transaction_profile,
)

MANIFEST = Path("datasets/splits/evidence.json")


def verify_inputs():
    for path, expected in json.loads(MANIFEST.read_text()).items():
        if file_digest(path) != expected:
            raise ValueError("changed measurement or parameter file " + path)


def rebuild():
    bf16 = resource_profile.calibrate()
    resources = hardware(bf16)
    signatures = precision_profile.signatures(resources)
    auxiliary = auxiliary_profile.calibrate()
    base = assemble(resources, signatures, auxiliary)
    flow, seed = flow_profile.create(base)
    tiles = tiles_profile.create(base, flow, seed)
    return dict(
        resource_bf16=bf16,
        transactions=transaction_profile.calibrate(),
        residency=residency_profile.calibrate(),
        signatures=signatures,
        auxiliary=auxiliary,
        flow=flow,
        tiles=tiles,
    )


def check(out=None):
    verify_inputs()
    profiles = rebuild()
    for name, params in profiles.items():
        if params != load(name):
            raise ValueError("B200 calibration changed for " + name)
        if out:
            out.mkdir(exist_ok=True, parents=True)
            (out / (name + ".json")).write_text(json.dumps(params, indent=2, allow_nan=False) + "\n")
    return list(profiles)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--out", type=Path)
    print(check(cli.parse_args().out))
