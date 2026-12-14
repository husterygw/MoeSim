"""Frozen fixed-memory candidate. Validate separately from the default resource panel."""

import json
from pathlib import Path

from moe_sim.calibration import evidence_digest
from moe_sim.ir import digest
from moe_sim.resources.transactions import coordinate

from .transaction_probes import cases
from .transaction_profile import TARGET, calibrate

MANIFEST = Path("datasets/splits/transactions.json")


def check(path):
    frozen = json.loads(path.read_text())
    for section in ("frozen", "measurements"):
        for name, value in frozen[section].items():
            if evidence_digest(name) != value:
                raise ValueError("changed " + name)
    if calibrate() != json.loads(TARGET.read_text()):
        raise ValueError("primitive parameters changed")
    for name, expected in frozen["design"].items():
        if digest(cases(name)) != expected:
            raise ValueError("design changed")
    if (
        digest([[64 * r + c for r, c in (coordinate(lane, i) for i in range(64))] for lane in range(128)])
        != frozen["layout"]
    ):
        raise ValueError("layout changed")
    return frozen["thresholds"]
