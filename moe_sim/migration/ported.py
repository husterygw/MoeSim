"""Rebuild and solve a source template under explicitly conditional target resources."""

from statistics import mean

from moe_sim.engine import solve, tiles
from moe_sim.engine.precision import lower
from moe_sim.ir import digest
from moe_sim.kernel.production import UnsupportedKernel
from moe_sim.lowering import LOCAL, fixed
from moe_sim.lowering.demand import DENSE_RATE_FACTOR, MXFP4
from moe_sim.lowering.production import production

from .resources import (
    check_bf16,
    check_low,
    check_weights,
    low_profiles,
    map_resources,
    sources,
    tensor_rate,
    validate,
)


def kind(q):
    if "case" not in q:
        return "fixed"
    return "worker" if q["case"]["precision"] == "bf16" else "low"


def bf_plans(q, profile):
    if "case" not in q:
        return [fixed(q, q.get("boundary", LOCAL))]
    if not q["histograms"]:
        raise ValueError("empty route set")
    return [
        production(q["case"], h, names, q["boundary"], profile)
        for h, names in zip(q["histograms"], q["kernel_names"], strict=True)
    ]


def compact_bf(plans, profile, speed=None):
    out = [solve(plan, profile=profile, speedup=speed) for plan in plans]

    def stages(r):
        for c in r.get("calls", [r]):
            for s in c["stages"].values():
                if "workers" in s:
                    yield s

    def totals(r, key):
        return sum(s["resources"].get(key, 0) for s in stages(r)) / len(r.get("calls", [r]))

    return {
        "time_us": mean(r["time_us"] for r in out),
        "stages_us": {k: mean(r["stages"][k]["time_us"] for r in out) for k in out[0]["stages"]},
        "max_workers": max(s["workers"] for r in out for s in stages(r)),
        "instructions": [sum(g.tensor_instructions for g in plan.projections) for plan in plans],
        "traffic_bytes": {
            k: mean(totals(r, k) for r in out)
            for k in ("l2_read_bytes", "hbm_read_bytes", "hbm_write_bytes")
        },
        "plan_hashes": [r["plan_hash"] for r in out],
    }


def compact_low(out):
    def projections(route):
        return [s for s in route["stages"] if "tile" in s]

    routes = out["routes"]
    return {
        "time_us": out["time_us"],
        "stages_us": out["stages_us"],
        "instructions": [sum(s["tensor_instructions"] for s in projections(r)) for r in routes],
        "max_active_clusters": max(s["active_clusters"] for r in routes for s in projections(r)),
        "waves": [[s["waves"] for s in projections(r)] for r in routes],
        "traffic_bytes": {
            k: mean(sum(s[k] for s in projections(r)) for r in routes)
            for k in ("sector_read_bytes", "hbm_weight_bytes")
        },
        "tensor_service_us": mean(sum(s["resource_us"]["tensor"] for s in projections(r)) for r in routes),
        "parameter_counts": out["parameter_counts"],
    }


def low_plan(q, profiles, rate):
    base, _, _ = profiles
    plan = lower(q, base)
    if plan["status"] == "unsupported":
        raise UnsupportedKernel(plan["reason"])
    # The frozen lowering expresses tensor demand in B200 BF16 multiples.
    # Convert only that term before the wave solver; never scale elapsed time.
    r = base["resources"]
    p = plan["precision"]
    factor = r["mxfp4_tensor_rate_factor"] if p == MXFP4 else DENSE_RATE_FACTOR[p]
    correction = r["device"]["bf16_flops_per_s"] * factor / rate
    for route in plan["routes"]:
        for s in route["stages"]:
            if "tile" in s:
                s["resource_us"]["tensor"] *= correction
    return plan


def reference(q):
    src = sources()
    if kind(q) == "low":
        out = tiles.predict(q, src["base"], src["flow"], src["tiles"])
        if out["time_us"] is None:
            raise UnsupportedKernel(out["reason"])
        return compact_low(out)
    profile = src[kind(q)]
    return compact_bf(bf_plans(q, profile), profile)


def analyze(q, d, sensitivity=True, *, sweep=True):
    validate(d)
    path = kind(q)
    p = q.get("case", {}).get("precision", "bf16")
    rate = tensor_rate(d, p)
    if path == "low":
        check_weights(d, q["case"])
        profiles = low_profiles(d, p, 1.0)
        plan = low_plan(q, profiles, rate)
        check_low(d, plan)

        def run(device, stress=1.0, knob=None):
            if device is d and stress == 1:
                current, raw = profiles, plan
            else:
                current = low_profiles(device, p, stress)
                raw = low_plan(q, current, rate)
            return compact_low(tiles.predict(q, *current, plan=raw, accelerate=knob))

        knobs = {"tensor": "tensor", "l2": "l2", "tma_ready_proxy": "ready", "epilogue": "drain"}
        if p in ("nvfp4", MXFP4):
            knobs["tail"] = "gather"
        if p in tiles.SUPPORTED:
            knobs["wave_turn"] = "turn"
        unknown = ["scheduler", "sync", "isolated_tma"]
    else:
        source = sources()[path]
        mapped = map_resources(source, d)
        plans = bf_plans(q, mapped)
        for plan in plans:
            check_bf16(d, plan)

        def run(device, stress=1.0, knob=None):
            current = (
                mapped if device is d and stress == 1 else map_resources(source, device, stress=stress)
            )
            return compact_bf(plans, current, {knob: 1.2} if knob else None)

        knobs = {"tensor": "tensor", "l2": "l2", "tma": "tma"}
        unknown = ["tail"]
        if path == "fixed":
            knobs.update(scheduler="scheduler", sync="sync", epilogue="epilogue")
        else:
            unknown += ["scheduler", "sync", "epilogue"]
    result = run(d)
    if not sweep:
        return result
    stress = {str(v): run(d, v)["time_us"] for v in (0.8, 1.2)}
    t = result["time_us"]
    stress["1.0"] = t
    result.update(stress_time_us=stress, scenario_range_us=[min(stress.values()), max(stress.values())])
    if sensitivity:
        saved = {k: t - run(d, knob=v)["time_us"] for k, v in knobs.items()}
        if path == "low":
            ratios = d.get("auxiliary_rate_per_sm", {})
            rates = sources()["base"]["auxiliary_model"]["rates_per_sm"]
            faster = {name: ratios.get(name, 1.0) * 1.2 for name in rates}
            saved["auxiliary_lanes"] = t - run(d | {"auxiliary_rate_per_sm": faster})["time_us"]
        # HBM also feeds quantization and combine; remap the entire path.
        saved["hbm"] = t - run(d | {"hbm_bytes_per_s": d["hbm_bytes_per_s"] * 1.2})["time_us"]
        saved["l2_capacity"] = t - run(d | {"l2_bytes": round(d["l2_bytes"] * 1.2)})["time_us"]
        order = sorted(saved, key=saved.get, reverse=True)
        best = saved[order[0]]
        label = "unresolved" if best <= 1e-9 else "mixed" if saved[order[1]] >= 0.9 * best else order[0]
        result.update(saved_us_20pct={k: saved[k] for k in order}, unidentified=unknown, bottleneck=label)
    return result


def migrate(q, d, *, sensitivity=False):
    path = kind(q)
    src = sources()
    result = {
        "mode": "ported",
        "path": path,
        "target_spec": d,
        "workload_hash": digest(q),
        "source_profile_hash": digest(
            [src[k] for k in ("base", "flow", "tiles")] if path == "low" else src[path]
        ),
        "target_spec_hash": digest(d),
        "accuracy_verified": False,
    }
    try:
        validate(d)
        result["source"] = reference(q)
        target = analyze(q, d, sensitivity)
    except UnsupportedKernel as exc:
        return result | {
            "status": "unsupported",
            "reason": str(exc),
            "target": None,
            "paired_speedup": None,
        }
    if target["instructions"] != result["source"]["instructions"]:
        raise RuntimeError("ported task set changed")
    assumptions = [
        "same source template and instruction semantics; no target compilation",
        "one worker per SM for BF16, cluster slot upper bound for low precision",
        "L2 service and ready latency inherited; nominal HBM ratio; no clock evidence",
        "stress rates 0.8/1.0/1.2 are conditional scenarios, not confidence bounds",
    ]
    if path != "fixed":
        assumptions.append("production RF, allocation padding and placement unverified")
    if path == "low":
        assumptions.append("Graph, gather and mask span conditional; same B200 kernel sequence")
        assumptions.append(
            "B200 per-SM auxiliary rates unless overridden, fused activation rate is composite"
        )
    if d["limits_source"] == "b200_proxy":
        assumptions.append("on-chip limits borrowed from B200")
    return result | {
        "status": "conditional_transfer",
        "target": target,
        "assumptions": assumptions,
        "paired_speedup": result["source"]["time_us"] / target["time_us"] if target["time_us"] else None,
    }
