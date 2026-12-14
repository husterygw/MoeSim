"""Observed TRTLLM low-precision plans. No durations or CUDA launch timestamps."""

from dataclasses import dataclass
from math import ceil, prod

from moe_sim.kernel.production import (
    LOCAL_EXPERT_BOUNDARY,
    UnsupportedKernel,
    lower_kernels,
)
from moe_sim.lowering.production import BOUNDARY
from moe_sim.lowering.demand import (
    MXFP4,
    activation_bytes,
    check_local_workload,
    is_mxfp4_w13_wide,
    is_nvfp4_m64,
    is_nvfp4_wide,
    projection_demand,
    route_context,
    weight_bytes,
)


@dataclass(frozen=True)
class Layout:
    weight_bits: int
    input_bits: int
    weight_scale_block: tuple[int, int]
    input_scale_block: int
    scale_bytes: int


LAYOUTS = {
    "fp8": Layout(8, 8, (0, 0), 0, 4),
    "fp8_block": Layout(8, 8, (128, 128), 128, 4),
    "nvfp4": Layout(4, 4, (1, 16), 16, 1),
    MXFP4: Layout(4, 8, (1, 32), 32, 1),
}


def normalize(spec):
    c = spec["case"].copy()
    precision = c["precision"]
    if precision not in LAYOUTS:
        raise UnsupportedKernel("unknown precision")
    expected = LOCAL_EXPERT_BOUNDARY if precision == MXFP4 else BOUNDARY
    if spec["boundary"] != expected:
        raise UnsupportedKernel("wrong input or output boundary")
    if any(
        type(c[k]) is not int or c[k] <= 0
        for k in ("hidden_size", "inter_size", "topk", "num_tokens", "num_experts")
    ):
        raise ValueError("invalid MoE geometry")
    c.setdefault("global_num_experts", c["num_experts"])
    c.setdefault("expert_offset", 0)
    # W13 stores 2I rows. W2 permits a partial 128-wide tile on these
    # two observed paths. The physical K loop already charges that tile.
    alignment = 64 if precision in ("fp8", "nvfp4") else 128
    if c.get("tp", 1) != 1 or c["hidden_size"] % 128 or c["inter_size"] % alignment:
        raise UnsupportedKernel("expected aligned TP1 TRTLLM projection")
    if (
        c["global_num_experts"]
        != c["num_experts"] * c.get("ep", c["global_num_experts"] // c["num_experts"])
        or c["expert_offset"] % c["num_experts"]
    ):
        raise ValueError("inconsistent expert partition")
    if precision == "fp8_block" and (
        c["global_num_experts"] % 4 or c["global_num_experts"] > 512 or c["global_num_experts"] <= c["topk"]
    ):
        raise UnsupportedKernel("invalid global Block FP8 routing")
    histograms = spec["histograms"]
    if not histograms or len(histograms) != len(spec["kernel_names"]):
        raise ValueError("one kernel sequence per route required")
    check_local_workload(c, histograms)
    if any(not sum(h) for h in histograms):
        raise UnsupportedKernel("empty local rank")
    return c


def packing(c, hist, stage):
    p = c["precision"]
    dtype = LAYOUTS[p]
    rows = sum(hist)
    n, k = (
        (2 * c["inter_size"], c["hidden_size"])
        if stage.kind == "w13"
        else (c["hidden_size"], c["inter_size"])
    )
    a = rows * k * dtype.input_bits // 8
    w = n * k * dtype.weight_bits // 8
    blocks = weight_bytes(p, n, k) - w
    return {
        "n": n,
        "k": k,
        "logical_rows": rows,
        "weight_bits": dtype.weight_bits,
        "input_bits": dtype.input_bits,
        "packed_weight_bytes_per_expert": w,
        "weight_scale_bytes_per_expert": int(blocks) - (4 if p == "nvfp4" else 0),
        "weight_global_scale_bytes_per_expert": 4 if p == "nvfp4" else 0,
        "activation_payload_bytes": a,
        "activation_scale_bytes": int(activation_bytes(p, rows, k) - a),
        "input_scale_block": dtype.input_scale_block,
        "weight_scale_block": dtype.weight_scale_block,
        "scale_element_bytes": dtype.scale_bytes,
    }


def projection(c, hist, stage, resources, locality):
    p = c["precision"]
    (tensor, l2, hbm, ready), work = projection_demand(c, hist, stage, resources, locality)
    m, n, k = stage.tile
    cm, cn, ck = stage.cluster
    pack = packing(c, hist, stage)
    slots = resources["device"]["sm_count"] // prod(stage.cluster)
    if not slots:
        raise UnsupportedKernel("cluster cannot be placed")
    steps = ceil(pack["k"] / (k * ck))
    blocks = sum(ceil(x / (m * cm)) for x in hist)
    empty = blocks * m * cm - sum(hist)
    mask = 0.0
    if (
        is_nvfp4_wide(c, stage)
        or is_nvfp4_m64(c, stage)
        or (is_mxfp4_w13_wide(c, stage) and blocks == sum(x > 0 for x in hist))
    ):
        mask = empty * ceil(pack["n"] / (n * cn)) * steps / slots
    out = 2 * sum(hist) * pack["n"]
    if stage.fused_activation:
        out = activation_bytes(p, sum(hist), c["inter_size"])
    read = work["requested_l2_read_bytes"]
    l2 *= (read + out) / work["requested_l2_bytes"]
    work.update(
        pack,
        requested_l2_bytes=read + out,
        output_bytes=out,
        padded_rows=empty,
        steps=steps,
        depth=stage.stages,
        mask_steps_per_slot=mask,
        cluster_slots=slots,
        tensor_instructions=work["issued_flops"] // (2 * prod(stage.instruction)),
        active_clusters=min(slots, work["clusters"]),
        last_wave_clusters=(work["clusters"] - 1) % slots + 1,
        pipeline_turns=work["waves"] * ceil(steps / stage.stages),
    )
    return (tensor, l2, hbm, ready, mask), work


def stages_for(c, names, boundary, catalog=None):
    stages = lower_kernels(names, boundary)
    p = c["precision"]
    kinds = [s.kind for s in stages]
    prefix = [] if p == MXFP4 else ["input_quantization"]
    if p == "fp8_block" and kinds[1:2] == ["routing_workspace"]:
        prefix.append("routing_workspace")
    suffix = (
        ["w13"] + (["activation_and_quantization"] if p == "fp8_block" else []) + ["w2", "weighted_combine"]
    )
    if not any(kinds == prefix + ["routing"] * n + suffix for n in (1, 2)):
        raise UnsupportedKernel("unverified routing, fusion or combine order")
    for s in stages:
        if catalog is not None and s.symbol not in catalog.get(s.kind, ()):
            raise UnsupportedKernel("unverified " + s.kind + " signature: " + s.symbol)
        if not s.tile:
            continue
        marker = {MXFP4: "MxE2m1MxE4m3", "nvfp4": "E2m1E2m1", "fp8": "E4m3E4m3", "fp8_block": "E4m3E4m3"}[p]
        if marker not in s.symbol or ("_dsFp8_" in s.symbol) != (p == "fp8_block"):
            raise UnsupportedKernel("kernel dtype mismatch")
    return stages


def locality_for(c, histograms, resources):
    return route_context(c, histograms, resources)
