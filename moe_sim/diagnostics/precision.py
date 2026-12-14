"""Route observed low-precision plans through the opt-in resource API."""

import json

from moe_sim.engine.precision_catalog import CATALOG, extended_profile
from moe_sim.ir import digest

ALIGNMENT = CATALOG.with_name("precision_alignment.json")


def production_profile():
    profile = extended_profile()
    extension = json.loads(ALIGNMENT.read_text())
    if extension["profile_hash"] != digest(profile):
        raise ValueError("invalid alignment profile")
    catalog = profile["precision"]["mxfp4_mxfp8"]["catalog"]
    for kind, symbols in extension["mx_static"].items():
        catalog[kind].extend(symbols)
    return profile
