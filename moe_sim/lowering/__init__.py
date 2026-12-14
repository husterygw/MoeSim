"""Translate the fixed and observed BF16 schedules into immutable execution plans."""

from dataclasses import replace

from moe_sim.geometry import lower
from moe_sim.ir import Execution, Plan, digest
from moe_sim.kernel import fixed_template
from moe_sim.kernel.production import UnsupportedKernel
from moe_sim.workload import Workload

LOCAL = "prepared_local_experts_to_uncombined_rows"
SINGLE = {"prepared_w13": "w13", "prepared_w2": "w2"}


def project(work, template, stage, order):
    geo = lower(work, template, stage)
    if order == "interleaved":
        geo = replace(geo, tiles=tuple(sorted(geo.tiles, key=lambda t: (t.m, t.n))))
    return geo


def fixed(spec, boundary=LOCAL):
    work = Workload.parse(spec)
    if spec.get("selected_backend", spec.get("backend", "fixed")) != "fixed":
        raise UnsupportedKernel("fixed lowering requires fixed BF16 backend")
    if work.precision.name != "bf16" or work.layout != "pointer_array":
        raise UnsupportedKernel("requires BF16 pointer array")
    if boundary not in (*SINGLE, LOCAL):
        raise ValueError("invalid fixed timing boundary")
    if boundary == LOCAL and (
        work.w13 != (2 * work.intermediate_size, work.hidden_size)
        or work.w2 != (work.hidden_size, work.intermediate_size)
    ):
        raise ValueError("inconsistent local SwiGLU dimensions")
    order, mapping = spec.get("order", "expert"), spec.get("mapping", "lookup")
    if order not in ("expert", "interleaved") or mapping not in ("lookup", "indexed"):
        raise ValueError("invalid visitor")
    if order == "interleaved" and mapping != "indexed":
        raise ValueError("interleaving requires indexed tasks")
    template = fixed_template(spec, None)
    stages = ("w13", "w2") if boundary == LOCAL else (SINGLE[boundary],)
    if any(x % 8 for s in stages for x in getattr(work, s)):
        raise UnsupportedKernel("unaligned TMA shape")
    return Plan(
        work,
        template,
        tuple(project(work, template, s, order) for s in stages),
        boundary,
        order,
        mapping,
        execution=Execution.parse(spec["execution"], work) if "execution" in spec else None,
    )


def fixture(case):
    stage = case["stage"]
    experts = [
        dict(id=i, rows=m, weight="shared" if case.get("shared_weight") else str(i))
        for i, m in enumerate(case["histogram"])
    ]
    spec = dict(
        hidden_size=case["k"],
        intermediate_size=case["n"],
        experts=experts,
        stage_shapes={stage: (case["n"], case["k"])},
        cache=case.get("cache", "hot"),
        banks=case.get("banks", 1),
        mapping=case.get("mapping", "lookup"),
        order=case.get("order", "expert"),
    )
    if "execution" in case:
        spec["execution"] = case["execution"]
    if case.get("workers"):
        spec.update(workers=case["workers"], schedule="static_strided")
    return fixed(spec, "prepared_" + stage)


def restore(record, profile=None):
    spec = record["workload"]
    if record["symbols"]:
        from moe_sim.resources import profile_for

        from .production import production

        h = [e["rows"] for e in spec["experts"]]
        c = dict(
            precision=spec["precision"],
            tp=1,
            ep=1,
            topk=8,
            num_experts=len(h),
            num_tokens=sum(h) // 8,
            hidden_size=spec["hidden_size"],
            inter_size=spec["intermediate_size"],
        )
        plan = production(c, h, record["symbols"], record["boundary"], profile or profile_for("resource_ref"))
    else:
        plan = fixed(spec, record["boundary"])
    if digest(record) != digest(plan.export()):
        raise ValueError("plan hash, dependencies, units or geometry changed")
    return plan
