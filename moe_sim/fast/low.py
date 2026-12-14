"""Static symbol decoding and native wave credits; route demand stays dynamic."""

from functools import lru_cache
from math import ceil
from types import SimpleNamespace

from moe_sim.engine import flow, precision, tiles
from moe_sim.lowering import precision as lowering

from . import _native
from .bindings import bind
from .demand import bandwidth, locality, projection_work


@lru_cache(maxsize=512)
def symbols(names, boundary):
    return lowering.lower_kernels(names, boundary)


# Only immutable descriptors are shared. Catalog and dtype checks still run
# on each request, even for a previously decoded symbol sequence.
stages_for = bind(
    lowering.stages_for, lower_kernels=lambda names, boundary: symbols(tuple(names), boundary)
)

lower = bind(
    precision.lower,
    stages_for=stages_for,
    projection=projection_work,
    locality_for=locality,
)


def transactions(s, hist, p):
    # Reuse exact M-block count from lowered cluster geometry, including
    # partial experts. Split K partners are inside each cluster.
    m, n, _ = s["tile"]
    cm, cn, _ = s["cluster"]
    ntiles = ceil(s["n"] / (n * cn))
    mtiles = s["clusters"] // ntiles
    weights = (
        s["packed_weight_bytes_per_expert"]
        + s["weight_scale_bytes_per_expert"]
        + s["weight_global_scale_bytes_per_expert"]
    )
    padded = (s["logical_rows"] + s["padded_rows"]) * s["k"] * s["input_bits"] // 8
    panel = 32 * (ceil(padded / 32) + ceil(s["activation_scale_bytes"] / 32))
    weight_read = mtiles * cm * 32 * ceil(weights / 32)
    shared = cn > 1 and m > n and p == flow.MXFP4
    active = len(hist) - hist.count(0)
    return {
        "logical_input_bytes": s["activation_payload_bytes"]
        + s["activation_scale_bytes"]
        + weights * active,
        "sector_read_bytes": weight_read + ntiles * (1 if shared else cn) * panel,
        "weight_read_bytes": weight_read,
        "unicast_read_bytes": weight_read + ntiles * cn * panel,
        "hbm_weight_bytes": s["estimated_hbm_weight_bytes"],
    }


def expert_link(l2, hbm, blocks):
    if not hbm or blocks.count(blocks[0]) == len(blocks):
        return max(l2, hbm)
    # Python sum preserves the interpreter's float compensation semantics.
    return sum(_native.costs(l2 / sum(blocks), hbm / len(blocks), blocks))


def work(s, hist):
    return _native.blocks(hist, s["tile"][0] * s["cluster"][0])


features = bind(flow.features, transactions=transactions, bandwidth=bandwidth)
solve = bind(flow.solve, reserve=_native.reserve)
waves = SimpleNamespace(features=features, solve=solve, verify=flow.verify, SCOPE=flow.SCOPE)
projection = bind(tiles.projection, flow=waves, work=work, expert_link=expert_link)
predict = bind(tiles.predict, flow=waves, projection=projection, lower=lower)
