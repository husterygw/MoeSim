"""Conditional SM100 mapping. Target latency never enters profile construction."""

import json
from functools import cache
from math import ceil, isfinite, prod

from moe_sim.diagnostics.precision import production_profile
from moe_sim.engine import tiles
from moe_sim.kernel.production import UnsupportedKernel
from moe_sim.microarch import default_profile
from moe_sim.resources import profile_for
from moe_sim.lowering.demand import MXFP4, weight_bytes

LIMITS = (
    "smem_per_sm_bytes",
    "smem_per_block_bytes",
    "registers_per_sm",
    "registers_per_block",
    "register_allocation_granularity",
    "max_registers_per_thread",
    "max_blocks_per_sm",
    "max_warps_per_sm",
    "max_threads_per_sm",
    "max_threads_per_block",
    "tmem_columns_per_sm",
)
ARCHITECTURES = {"sm100a", "sm103", "dv100p", "dv105"}


@cache
def sources():
    root = default_profile().parent
    base = production_profile()
    flow, model = (json.loads((root / f"{name}.json").read_text()) for name in ("flow", "tiles"))
    tiles.verify(model, base, flow)
    fixed = profile_for("resource_ref", root / "residency.json")
    worker = profile_for("resource_ref")
    if fixed["device"] != worker["device"] or fixed["device"] != base["resources"]["device"]:
        raise ValueError("inconsistent B200 inputs")
    return {"fixed": fixed, "worker": worker, "base": base, "flow": flow, "tiles": model}


def validate(d):
    if d.get("architecture") not in ARCHITECTURES or d.get("mechanism") != "sm100a":
        raise UnsupportedKernel("unsupported target mechanism")
    for k in ("sm_count", "l2_bytes", "memory_capacity_bytes"):
        if type(d.get(k)) is not int or d[k] < 1:
            raise ValueError(f"invalid {k}")
    if not isinstance(d.get("limits"), dict) or any(
        type(d["limits"].get(k)) is not int or d["limits"][k] < 1 for k in LIMITS
    ):
        raise ValueError("missing or invalid SM limits")
    if not isinstance(d.get("cluster_shapes"), list) or type(d.get("mxfp4_tensor_core")) is not bool:
        raise ValueError("need explicit target capabilities")
    if not isinstance(d.get("tensor_flops_per_s"), dict):
        raise ValueError("missing precision rates")
    for x in (d.get("hbm_bytes_per_s"), d.get("bf16_flops_per_s"), *d["tensor_flops_per_s"].values()):
        if type(x) not in (int, float) or not isfinite(x) or x <= 0:
            raise ValueError("invalid nominal service rate")
    for key in ("scenario", "sku", "limits_source"):
        if not isinstance(d.get(key), str) or not d[key]:
            raise ValueError(f"missing {key}")


def tensor_rate(d, p):
    if p == "bf16":
        return d["bf16_flops_per_s"]
    if p == MXFP4 and not d["mxfp4_tensor_core"]:
        raise UnsupportedKernel("MXFP4 tensor core disabled")
    rate = d["tensor_flops_per_s"].get("fp8" if p == "fp8_block" else p)
    if not rate:
        raise UnsupportedKernel("no target rate for " + p)
    return rate


def check_cluster(d, cluster):
    if list(cluster) not in d["cluster_shapes"] or prod(cluster) > d["sm_count"]:
        raise UnsupportedKernel("cluster cannot be placed")


def check_capacity(d, smem, tmem, threads=None, regs=None):
    lim = d["limits"]
    if smem > min(lim["smem_per_sm_bytes"], lim["smem_per_block_bytes"]):
        raise UnsupportedKernel("insufficient SMEM")
    if tmem > lim["tmem_columns_per_sm"]:
        raise UnsupportedKernel("insufficient TMEM")
    if threads is not None:
        warps = ceil(threads / 32)
        if (
            threads > min(lim["max_threads_per_sm"], lim["max_threads_per_block"])
            or warps > lim["max_warps_per_sm"]
        ):
            raise UnsupportedKernel("thread or warp limit exceeded")
        grain = lim["register_allocation_granularity"]
        reserved = warps * ceil(regs * 32 / grain) * grain
        if regs > lim["max_registers_per_thread"] or reserved > min(
            lim["registers_per_sm"], lim["registers_per_block"]
        ):
            raise UnsupportedKernel("insufficient register file")


def check_storage(d, size):
    if size > d["memory_capacity_bytes"]:
        raise UnsupportedKernel("known local tensor storage exceeds device capacity")


def check_bf16(d, plan):
    t = plan.template
    check_cluster(d, t.cluster)
    if t.workers and t.workers > d["sm_count"]:
        raise UnsupportedKernel("explicit workers exceed target resident slots")
    if plan.symbols:
        check_capacity(d, 2 * (t.bm + t.bn) * t.bk * t.stages, ceil(t.bm * t.bn / 128))
    else:
        r = sources()["fixed"]["template_resources"]
        check_capacity(d, r["smem_bytes"], r["tmem_columns"], r["threads"], r["registers_per_thread"])
    # Only count distinct weight banks plus the largest live input/output pair.
    w = plan.workload
    weights = len({e.weight for e in w.experts}) * w.banks
    check_storage(
        d,
        sum(2 * g.n * g.k * weights for g in plan.projections)
        + max(g.activation_footprint + g.output_bytes for g in plan.projections),
    )


def check_low(d, plan):
    # Catalog membership was verified by the source lowering. Symbols do
    # not expose RF use or allocation padding. Check payload bounds only.
    plan["precision"]
    for route in plan["routes"]:
        for s in route["stages"]:
            if "tile" not in s:
                continue
            check_cluster(d, s["cluster"])
            cm, cn, _ = s["cluster"]
            m, n, k = s["tile"]
            payload = (m * s["input_bits"] / cn + n * s["weight_bits"] / cm) * k * s["depth"] / 8
            check_capacity(d, ceil(payload), ceil(m * n / 128))


def check_weights(d, c):
    p = c["precision"]
    h, i = c["hidden_size"], c["inter_size"]
    check_storage(d, c["num_experts"] * (weight_bytes(p, 2 * i, h) + weight_bytes(p, h, i)))


def map_resources(source, d, *, stress=1.0):
    """Keep the measured concurrency axis. Only HBM uses nominal HBM ratios."""
    origin = source["device"]
    ratio = d["hbm_bytes_per_s"] / origin["hbm_bytes_per_s"]
    mem = source["memory"]
    bandwidth = {
        k: v | {"bytes_per_us": [x * (ratio if k == "hbm" else stress) for x in v["bytes_per_us"]]}
        for k, v in mem["bandwidth"].items()
    }
    ready = {k: v / stress for k, v in mem["tma_ready_us"].items()}
    device = {k: d.get(k, v) for k, v in origin.items()}
    mapped = source | {"device": device, "memory": mem | {"bandwidth": bandwidth, "tma_ready_us": ready}}
    if "fixed" in source:
        factor = (origin["bf16_flops_per_s"] / origin["sm_count"]) / (
            device["bf16_flops_per_s"] / device["sm_count"]
        )
        f = source["fixed"]
        fields = {k: v / stress if k.endswith("_us") else v for k, v in f.items()}
        fields["mma_issue_us"] = f["mma_issue_us"] * factor
        worker = source["worker"]
        mapped.update(
            fixed=fields,
            worker=worker
            | {
                "hbm_bytes_per_us": worker["hbm_bytes_per_us"] * ratio,
                "routing_us": worker["routing_us"] / stress,
                "combine_us": worker["combine_us"] / stress,
                "overlap_us": worker["overlap_us"] / stress,
            },
        )
        a = source["activation"]
        mapped["activation"] = {
            "launch_us": a["launch_us"] / stress,
            "elements_per_us": a["elements_per_us"] * stress,
        }
        if "residency" in source:
            res = source["residency"]
            mapped["residency"] = res | {"graph_us": res["graph_us"] / stress}
    return mapped


def low_profiles(d, p, stress):
    source = sources()
    base, flow, model = (source[k] for k in ("base", "flow", "tiles"))
    mapped = map_resources(base["resources"], d, stress=stress)
    policy = base["precision"][p]
    if stress != 1:
        aux = {
            k: v | {"start_us": v["start_us"] / stress, "per_unit": v["per_unit"] / stress}
            for k, v in policy["auxiliary"].items()
        }
        policy = policy | {"auxiliary": aux}
        rates = flow["rates"][p].copy()
        for key in ("startup_us", "mask_us"):
            if key in rates:
                rates[key] /= stress
        flow = flow | {
            "rates": flow["rates"] | {p: rates},
            "drain_us_per_byte": flow["drain_us_per_byte"] / stress,
        }
        model = model | {"mask_us": model["mask_us"] / stress}
    return base | {"resources": mapped, "precision": base["precision"] | {p: policy}}, flow, model
