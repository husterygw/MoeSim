"""Resource solver for explicit fixed plans and observed production routes."""

from math import isfinite
from statistics import mean

from moe_sim.ir import digest
from moe_sim.kernel.production import UnsupportedKernel
from moe_sim.lowering.production import production
from moe_sim.resources import profile_for
from moe_sim.microarch import default_profile

from .ring import execute
from .residency import sequence


def solve(plan, solver="resource_ref", *, profile=None, trace=False, speedup=None, sensitivity=False):
    p = profile if profile is not None else profile_for(solver, None if plan.symbols else default_profile())
    if solver != "resource_ref" or p["schema"] != 2:
        raise ValueError("incompatible solver/profile")
    if speedup and any(not isfinite(v) or v <= 0 for v in speedup.values()):
        raise ValueError("invalid resource multiplier")
    parts = {}
    cursor = 0.0
    worker = bool(plan.symbols)

    def append(name, result):
        nonlocal cursor
        if worker and parts:
            prev = parts[next(reversed(parts))]
            cursor -= min(prev["time_us"], result["time_us"], p["worker"]["overlap_us"])
        parts[name] = dict(start_us=cursor, **result)
        cursor += result["time_us"]

    stateful = "residency" in p and not worker
    if plan.execution is not None and not stateful:
        raise ValueError("explicit execution needs the fixed residency profile")
    if worker:
        if solver != "resource_ref" or digest(plan.symbols) not in p["worker"]["signature_hashes"]:
            raise UnsupportedKernel("unvalidated signature")
        append("routing", dict(time_us=p["worker"]["routing_us"]))
    extra = {}
    if stateful:
        extra = sequence(plan, p, trace=trace, speedup=speedup)
        cursor, parts = extra.pop("time_us"), extra.pop("stages")
    else:
        for i, g in enumerate(plan.projections):
            if i and not worker:
                a = p["activation"]
                elements = sum(e.rows for e in plan.workload.experts) * plan.workload.intermediate_size
                append(
                    "swiglu",
                    dict(
                        time_us=a["launch_us"] + elements / a["elements_per_us"] if elements else 0.0,
                        temporary_bytes=6 * elements,
                    ),
                )
            result = execute(plan, g, p, trace=trace, speedup=speedup, produced=i > 0)
            append(g.stage, result | dict(geometry=g.report()))
        if worker:
            append("weighted_combine", dict(time_us=p["worker"]["combine_us"]))
    output = dict(
        **extra,
        solver=solver,
        status="diagnostic",
        boundary=plan.boundary,
        time_us=cursor,
        stages=parts,
        profile_hash=digest(p),
        plan_hash=plan.export()["plan_hash"],
        placement="persistent_one_worker_per_sm_proxy" if worker else "measured_single_resident_cta",
    )
    if sensitivity and cursor:
        output["speedup_20pct_saved_us"] = {
            k: cursor - solve(plan, profile=p, speedup={k: 1.2})["time_us"]
            for k in ("l2", "hbm", "scheduler", "tensor", "sync", "epilogue", "tma")
        }
    return output


def replay(spec, profile=None, trace=False):
    p = profile if profile is not None else profile_for("resource_ref")
    if not spec["histograms"] or len(spec["histograms"]) != len(spec["kernel_names"]):
        raise ValueError("require one trace per seed")
    try:
        plans = [
            production(spec["case"], h, k, spec["boundary"], p)
            for h, k in zip(spec["histograms"], spec["kernel_names"])
        ]
    except UnsupportedKernel as e:
        return dict(status="unsupported", reason=str(e), time_us=None)
    outputs = [solve(plan, profile=p, trace=trace) for plan in plans]
    return dict(status="diagnostic", time_us=mean(r["time_us"] for r in outputs), routes=outputs)
