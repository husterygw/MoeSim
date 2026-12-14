"""Extend the frozen signature list with counter-verified projections only."""

import json

from moe_sim.engine.precision import load_profile
from moe_sim.ir import digest
from moe_sim.microarch import default_profile

CATALOG = default_profile().with_name("mx_signatures.json")


def extended_profile():
    p = load_profile()
    extension = json.loads(CATALOG.read_text())
    if digest(p) != extension["base_hash"]:
        raise ValueError("MX signatures require the matching frozen base profile")
    catalog = p["precision"]["mxfp4_mxfp8"]["catalog"]
    for kind in ("w13", "w2"):
        catalog[kind].extend(extension[kind])
    return p


def split_k_counts(work, cluster, tile):
    """The last K round can leave an idle partner. Its time stays on the critical path."""
    if cluster[2] == 1:
        return
    from math import ceil

    total = ceil(work["k"] / tile[2])
    issued = work["steps"] * cluster[2]
    work["k_steps_by_partner"] = [len(range(i, total, cluster[2])) for i in range(cluster[2])]
    for field in ("issued_flops", "tensor_instructions"):
        work[field] = work[field] * total // issued


def replay(spec, profile=None, **options):
    from moe_sim.engine.precision import replay as solve

    result = solve(spec, profile if profile is not None else extended_profile(), **options)
    for route in result.get("routes", []):
        for stage in route["stages"]:
            if "cluster" in stage:
                split_k_counts(stage, stage["cluster"], stage["tile"])
    return result
