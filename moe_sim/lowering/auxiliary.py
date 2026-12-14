"""Logical work for the CUDA Graph auxiliary stages."""

from moe_sim.kernel.production import UnsupportedKernel
from moe_sim.lowering.demand import MXFP4, activation_bytes


def demand(c, hist, kind, symbol):
    """Logical per-kernel work, not hardware counter transactions."""
    p, t, h, i = (c[k] for k in ("precision", "num_tokens", "hidden_size", "inter_size"))
    total, k = c.get("global_num_experts", c["num_experts"]), c["topk"]
    a = sum(hist)
    family = kind
    ops = {}
    if kind == "routing":
        local = p == MXFP4
        if local:
            # Top-k has already been computed outside the local MX boundary.
            family = "index"
            load, store = 8 * t * k, 8 * a + 4 * total
            ops["atomic"] = a
        else:
            coop = "CoopKernel" in symbol
            scores = "ScoresKernel" in symbol
            family = "prefix" if coop else "scores" if scores else "select"
            load = 8 * t * k if coop else 4 * t * total
            store = 8 * a
            if not coop:
                ops["reduce"] = t * total * k
            ops["atomic"] = t * k
    elif kind == "routing_workspace":
        load, store = 0, 4 * (total + a)
    elif kind in ("input_quantization", "activation_and_quantization"):
        fused = kind == "activation_and_quantization"
        rows, n = (a, i) if fused else (t, h)
        elems = rows * n
        load = (4 if fused else 2) * elems
        store = activation_bytes(p, rows, n)
        if fused:
            family = "swiglu_quant"
            ops.update(exp2=elems, fma=2 * elems)
        else:
            family = "group_quant" if p == "fp8_block" else "pack"
        ops["convert"] = elems
        if p in ("fp8_block", "nvfp4"):
            ops["reduce"] = elems
    elif kind == "weighted_combine":
        family = "vector_sum" if "VecLoad" in symbol else "sum"
        load, store = 2 * a * h + 8 * a, 2 * t * h
        ops["fma"] = a * h
    else:
        raise UnsupportedKernel("no service for " + kind)

    items = {"scores": t, "group_quant": t * h, "swiglu_quant": a * i}.get(family, 0)
    return dict(items=items, family=family, read_bytes=load, write_bytes=store, operations=ops)
