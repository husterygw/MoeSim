"""Fused physical accounting for observed TRTLLM low-precision projections."""

from functools import lru_cache
from math import ceil, log2, prod

from moe_sim.kernel.production import UnsupportedKernel
from moe_sim.lowering import precision as lowering
from moe_sim.lowering.demand import (
    DENSE_RATE_FACTOR,
    MXFP4,
    WEIGHT_BYTES,
    activation_bytes,
    weight_bytes,
)
from moe_sim.microarch import interpolated

from . import _native

# Cache service rates by the actual curve and its concurrency coordinate.
lookup = lru_cache(maxsize=2048)(interpolated)


def bandwidth(profile, homes):
    return {
        k: lookup(tuple(v["blocks"]), tuple(v["bytes_per_us"]), homes)
        for k, v in profile["memory"]["bandwidth"].items()
    }


def projection_work(case, hist, stage, resources, locality):
    """Share one M-block reduction across packing, traffic and masks."""
    p = case["precision"]
    m, n, k = stage.tile
    cm, cn, ck = stage.cluster
    if ck > 1 and f"_splitK{ck}_" not in stage.symbol:
        raise UnsupportedKernel("cluster K dimension has no matching split-K signature")
    device = resources["device"]
    slots = device["sm_count"] // prod(stage.cluster)
    if not slots:
        raise UnsupportedKernel("cluster cannot be placed")
    wide = lowering.is_nvfp4_wide(case, stage)
    m64 = lowering.is_nvfp4_m64(case, stage)
    # Python retains arbitrary-precision arithmetic for unusually large counts.
    if sum(hist) > 2**53:
        return lowering.projection(case, hist, stage, resources, locality)
    active, rows, blocks, masked = _native.geometry(hist, m * cm, wide)
    work = lowering.packing(case, hist, stage)
    cols, inner = work["n"], work["k"]
    nblocks, steps = ceil(cols / (n * cn)), ceil(inner / (k * ck))
    clusters = blocks * nblocks
    concurrent = min(clusters, slots)
    sms = concurrent * prod(stage.cluster)
    waves = ceil(clusters / slots)
    issued = clusters * 2 * m * cm * n * cn * steps * k * ck
    factor = resources["mxfp4_tensor_rate_factor"] if p == MXFP4 else DENSE_RATE_FACTOR[p]
    per_sm = device["bf16_flops_per_s"] * factor / device["sm_count"] / 1e6
    tensor = issued / (per_sm * sms)
    empty = blocks * m * cm - rows
    mask = 0.0
    if wide or m64 or (blocks == active and lowering.is_mxfp4_w13_wide(case, stage)):
        mask = empty * nblocks * steps / slots
    if wide or m64:
        work.update(masked_rows_per_cluster_slot=empty * nblocks / slots, projection_k_steps=steps)
    if wide:
        work["wide_masked_rows_per_cluster_slot"] = empty * nblocks / slots
    if blocks == active and lowering.is_mxfp4_w13_wide(case, stage):
        work["empty_row_k_steps_per_cluster_slot"] = mask

    # A padded gather charges the last M tile. Weight locality still uses
    # distinct active experts, not the number of issued CTAs.
    weight = weight_bytes(p, cols, inner)
    unique = active * weight
    requested = blocks * cm * weight
    a = activation_bytes(p, rows + empty if wide or m64 else rows, inner) * nblocks * cn
    share = a * (1 - 1 / cn) * ((blocks - active) / blocks) if wide else 0.0
    a = float(a)
    read = requested + a
    working_set, miss = locality
    curve = resources["memory"]["cache_miss"]
    reuse = lookup(tuple(curve["ratios"]), tuple(curve["fractions"]), weight / device["l2_bytes"])
    dram = unique * miss + max(0.0, requested - unique) * (1 - active / blocks) * reuse
    link = bandwidth(resources, sms * max(1.0, min(stage.stages, steps) / 2))
    # Preserve both operations of the reference's fused output correction.
    out = payload_output = 2 * rows * cols
    if stage.fused_activation:
        out = activation_bytes(p, rows, case["inter_size"])
        payload_output = out if p == MXFP4 else rows * case["inter_size"] * WEIGHT_BYTES[p]
    l2 = (read + payload_output) / max(link["l2"], 1)
    l2 *= (read + out) / (read + payload_output)
    ready = resources["memory"]["tma_ready_us"]
    latency = ready["l2"] + (ready["hbm"] - ready["l2"]) * miss
    turns = ceil(steps / stage.stages)
    pipeline = waves * (turns * latency + log2(ck) * ready["l2"])
    work.update(
        logical_flops=2 * rows * cols * inner,
        issued_flops=issued,
        clusters=clusters,
        waves=waves,
        requested_l2_bytes=read + out,
        requested_l2_read_bytes=read,
        requested_activation_bytes=a,
        cluster_shareable_activation_bytes=share,
        wide_masked_gather_slots=masked / active * steps * nblocks / slots if wide else 0.0,
        estimated_hbm_weight_bytes=dram,
        resident_weight_working_set_bytes=working_set,
        output_bytes=out,
        padded_rows=empty,
        steps=steps,
        depth=stage.stages,
        mask_steps_per_slot=mask,
        cluster_slots=slots,
        tensor_instructions=issued // (2 * prod(stage.instruction)),
        active_clusters=concurrent,
        last_wave_clusters=(clusters - 1) % slots + 1,
        pipeline_turns=waves * turns,
    )
    return (tensor, l2, dram / max(link["hbm"], 1), pipeline, mask), work


def locality(case, histograms, resources):
    # Union by expert ID over all observed routes. MX also includes the
    # maximum local token count, so preserve its separate boundary rule.
    p = case["precision"]
    if p == MXFP4:
        return lowering.locality_for(case, histograms, resources)
    active = sum(map(any, zip(*histograms, strict=True)))
    h, i = case["hidden_size"], case["inter_size"]
    total = active * (weight_bytes(p, 2 * i, h) + weight_bytes(p, h, i))
    total += case["num_tokens"] * (2 * h + 2 * i * case["topk"])
    curve = resources["memory"]["cache_miss"]
    return total, interpolated(curve["ratios"], curve["fractions"], total / resources["device"]["l2_bytes"])
