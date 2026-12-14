"""Physical service model for replay of a workload with observed kernels."""

from collections import Counter
from math import ceil, log2, prod

from moe_sim.kernel.production import UnsupportedKernel
from moe_sim.microarch import bandwidth, interpolated

WEIGHT_BYTES = {"bf16": 2, "fp8": 1, "fp8_block": 1, "nvfp4": 0.5}
DENSE_RATE_FACTOR = {"bf16": 1, "fp8": 2, "fp8_block": 2, "nvfp4": 4}
MXFP4 = "mxfp4_mxfp8"
RESOURCE_ORDER = ("tensor", "l2", "hbm", "pipeline")


def graph_adjustment(profile, edge, shorter):
    if "handoff" in edge:
        handoff = profile["graph_handoffs"][edge["handoff"]]
        if "lookahead_us" in handoff:
            return -min(handoff["lookahead_us"], shorter)
        return -handoff["shorter_overlap_fraction"] * shorter
    return edge.get("gap_us", 0.0) - edge.get("shorter_overlap_fraction", 0.0) * shorter


def weight_bytes(precision, n, k):
    if precision == MXFP4:
        return n * (ceil(k / 2) + ceil(k / 32))
    scale = {
        "bf16": 0,
        "fp8": 4,
        "fp8_block": 4 * ceil(n / 128) * ceil(k / 128),
        "nvfp4": n * ceil(k / 16) + 4,
    }[precision]
    return n * k * WEIGHT_BYTES[precision] + scale


def activation_bytes(precision, rows, k):
    if precision == MXFP4:
        return rows * (k + ceil(k / 32))
    scale = {
        "bf16": 0,
        "fp8": 4,
        "fp8_block": 4 * rows * ceil(k / 128),
        "nvfp4": rows * ceil(k / 16) + 4,
    }[precision]
    return rows * k * WEIGHT_BYTES[precision] + scale


def route_context(case, histograms, resources):
    precision, h, i = (case[key] for key in ("precision", "hidden_size", "inter_size"))
    active = sum(any(hist[index] for hist in histograms) for index in range(case["num_experts"]))
    working_set = active * (weight_bytes(precision, 2 * i, h) + weight_bytes(precision, h, i))
    if precision == MXFP4:
        tokens = case["num_tokens"]
        working_set += activation_bytes(precision, tokens, h) + 2 * tokens * h
        working_set += activation_bytes(precision, max(map(sum, histograms)), i)
    else:
        working_set += case["num_tokens"] * (2 * h + 2 * i * case["topk"])
    curve = resources["memory"]["cache_miss"]
    miss = interpolated(curve["ratios"], curve["fractions"], working_set / resources["device"]["l2_bytes"])
    return working_set, miss


def is_nvfp4_wide(case, stage):
    return (
        case["precision"] == "nvfp4"
        and stage.kind == "w13"
        and stage.tile == (192, 128, 256)
        and stage.cluster == (1, 2, 1)
        and stage.stages == 3
        and stage.scheduling == "persistent"
        and stage.fused_activation
    )


def is_nvfp4_m64(case, stage):
    return (
        case["precision"] == "nvfp4"
        and stage.kind == "w13"
        and stage.tile == (64, 128, 512)
        and stage.cluster == (1, 2, 1)
        and stage.stages == 4
        and stage.scheduling == "persistent"
        and stage.fused_activation
        and "_t128x64x512u2_" in stage.symbol
    )


def is_mxfp4_w13_wide(case, stage):
    return (
        case["precision"] == MXFP4
        and stage.kind == "w13"
        and stage.tile == (192, 128, 256)
        and stage.cluster == (1, 2, 1)
        and stage.stages == 3
        and stage.scheduling == "persistent"
        and stage.fused_activation
        and "_et128x32_m256x192x32_" in stage.symbol
    )


def projection_demand(case, hist, stage, resources, locality):
    precision = case["precision"]
    h, i = case["hidden_size"], case["inter_size"]
    n, k = (2 * i, h) if stage.kind == "w13" else (h, i)
    m_tile, n_tile, k_tile = stage.tile
    m_cluster, n_cluster, k_cluster = stage.cluster
    if k_cluster > 1 and f"_splitK{k_cluster}_" not in stage.symbol:
        raise UnsupportedKernel("cluster K dimension has no matching split-K signature")
    active = sum(value > 0 for value in hist)
    rows = sum(hist)
    m_block = m_tile * m_cluster
    n_block = n_tile * n_cluster
    m_blocks = sum(ceil(value / m_block) for value in hist)
    n_blocks, steps = ceil(n / n_block), ceil(k / (k_tile * k_cluster))
    clusters = m_blocks * n_blocks
    slots = max(1, resources["device"]["sm_count"] // prod(stage.cluster))
    concurrent = min(clusters, slots)
    served_sms = concurrent * prod(stage.cluster)
    waves = ceil(clusters / slots)
    issued = clusters * 2 * m_block * n_block * steps * k_tile * k_cluster
    rate = resources["mxfp4_tensor_rate_factor"] if precision == MXFP4 else DENSE_RATE_FACTOR[precision]
    dense_per_sm = resources["device"]["bf16_flops_per_s"] * rate / resources["device"]["sm_count"] / 1e6
    tensor_us = (issued / (dense_per_sm * served_sms)) if served_sms else 0.0
    own_weights = weight_bytes(precision, n, k)
    unique_weight = active * own_weights
    requested_weight = m_blocks * m_cluster * own_weights
    wide = is_nvfp4_wide(case, stage)
    m64 = is_nvfp4_m64(case, stage)
    # Both observed NVFP4 W13 kernels gather full packets for partially valid CTAs.
    gather_rows = m_blocks * m_block if wide or m64 else rows
    requested_a = float(activation_bytes(precision, gather_rows, k) * n_blocks * n_cluster)
    shareable_a = mask_exposure = 0.0
    if wide and m_blocks:
        # Multicast only removes the N-cluster duplication that can be shared.
        repeated_m_fraction = (m_blocks - active) / m_blocks
        shareable_a = requested_a * (1 - 1 / n_cluster) * repeated_m_fraction
        tail_rows = Counter(value % m_block for value in hist if value % m_block)
        # Same-mask tail CTAs can encounter the exposed gather path together.
        # Mix distinct mask sizes and complete experts across the resident slots.
        coincident_masked_rows = (
            sum((m_block - valid) * count**2 for valid, count in tail_rows.items()) / active
        )
        mask_exposure = coincident_masked_rows * steps * n_blocks / slots
    if precision == MXFP4 and stage.fused_activation:
        output = activation_bytes(precision, rows, i)
    else:
        output = 2 * rows * n if not stage.fused_activation else rows * i * WEIGHT_BYTES[precision]
    # The imported two-stage bandwidth probe indexes traffic pressure by CTA.
    # A deeper ring issues more simultaneous packets before its next wait.
    packet_equivalent_ctas = served_sms * max(1.0, min(stage.stages, steps) / 2)
    shared_rates = bandwidth(resources, packet_equivalent_ctas)
    working_set, miss = locality
    hbm_bytes = unique_weight * miss
    curve = resources["memory"]["cache_miss"]
    reuse_miss = interpolated(
        curve["ratios"], curve["fractions"], own_weights / resources["device"]["l2_bytes"]
    )
    repeated = max(0.0, requested_weight - unique_weight)
    hbm_bytes += repeated * (1 - active / max(m_blocks, 1)) * reuse_miss
    l2_us = (requested_weight + requested_a + output) / max(shared_rates["l2"], 1)
    hbm_us = hbm_bytes / max(shared_rates["hbm"], 1)
    ready = resources["memory"]["tma_ready_us"]
    latency = ready["l2"] + (ready["hbm"] - ready["l2"]) * miss
    pipeline_us = waves * (ceil(steps / stage.stages) * latency + log2(k_cluster) * ready["l2"])
    return (tensor_us, l2_us, hbm_us, pipeline_us), {
        "logical_flops": 2 * rows * n * k,
        "issued_flops": issued,
        "clusters": clusters,
        "waves": waves,
        "requested_l2_bytes": requested_weight + requested_a + output,
        "requested_l2_read_bytes": requested_weight + requested_a,
        "requested_activation_bytes": requested_a,
        "cluster_shareable_activation_bytes": shareable_a,
        "wide_masked_gather_slots": mask_exposure,
        **(
            {"wide_masked_rows_per_cluster_slot": (m_blocks * m_block - rows) * n_blocks / slots}
            if wide
            else {}
        ),
        **(
            {
                "masked_rows_per_cluster_slot": (m_blocks * m_block - rows) * n_blocks / slots,
                "projection_k_steps": steps,
            }
            if wide or m64
            else {}
        ),
        **(
            {"empty_row_k_steps_per_cluster_slot": (m_blocks * m_block - rows) * n_blocks * steps / slots}
            if m_blocks == active and is_mxfp4_w13_wide(case, stage)
            else {}
        ),
        "estimated_hbm_weight_bytes": hbm_bytes,
        "resident_weight_working_set_bytes": working_set,
    }


def aux_demand(case, hist, stage, resources):
    t, h, i, e = (case[key] for key in ("num_tokens", "hidden_size", "inter_size", "num_experts"))
    assigned = sum(hist)
    precision = case["precision"]
    traffic = {
        "routing": 4 * t * e + 8 * assigned,
        "routing_workspace": 4 * (e + assigned),
        "input_quantization": 2 * t * h + activation_bytes(precision, t, h),
        "intermediate_quantization": 2 * assigned * i + activation_bytes(precision, assigned, i),
        "activation": 6 * assigned * i,
        "activation_and_quantization": 4 * assigned * i + activation_bytes(precision, assigned, i),
        "weighted_combine": 2 * (assigned + t) * h + 8 * assigned,
    }[stage.kind]
    if precision == MXFP4 and stage.kind == "routing":
        traffic = 8 * t * case["topk"] + 8 * assigned + 4 * case["global_num_experts"]
    return (traffic / (resources["device"]["hbm_bytes_per_s"] / 1e6),)


def model_key(case, stage):
    if case["precision"] == MXFP4:
        return shared_key(case, stage)
    if stage.tile:
        precision = case["precision"]
        if precision == "nvfp4" and stage.kind == "w13" and stage.tile[0] > 128:
            return f"{precision}/w13/{stage.scheduling}/wide_m_tile"
        return f"{precision}/{stage.kind}/{stage.scheduling}"
    precision = (
        "shared"
        if stage.kind in ("routing", "routing_workspace", "weighted_combine")
        else case["precision"]
    )
    return f"{precision}/{stage.kind}/{stage.symbol}"


def shared_key(case, stage):
    return f"{case['precision']}/{stage.kind}"


def check_local_workload(case, histograms):
    fields = ("num_tokens", "num_experts", "global_num_experts", "expert_offset", "topk")
    if any(type(case.get(key)) is not int or case[key] < 0 for key in fields):
        raise ValueError("MXFP4 local replay needs integer token counts, expert counts, offset and top-k")
    tokens, local, total, offset, topk = (case[key] for key in fields)
    if not local or not 0 < topk <= total or offset + local > total:
        raise ValueError("incompatible global and local expert layout")
    min_hits = max(0, topk - (total - local))
    for hist in histograms:
        if (
            len(hist) != local
            or any(type(count) is not int or not 0 <= count <= tokens for count in hist)
            or not tokens * min_hits <= sum(hist) <= tokens * min(topk, local)
        ):
            raise ValueError("histogram is incompatible with the local expert workload")
