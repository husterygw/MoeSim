"""Lower native calibration cases through the same geometry implementation."""

from moe_sim.geometry import lower
from moe_sim.kernel import fixed_template
from moe_sim.workload import Workload


def fixture(case, profile):
    spec = dict(hidden_size=case["k"], intermediate_size=case["n"], cache=case.get("cache", "hot"),
                banks=case.get("banks", 1), stage_shapes={"w13": (case["n"], case["k"])},
                experts=[dict(id=i, rows=m, weight="shared" if case.get("shared_weight") else str(i))
                         for i, m in enumerate(case["histogram"])])
    if case.get("workers"):
        spec.update(schedule="static_strided", workers=case["workers"])
    workload = Workload.parse(spec)
    template = fixed_template(spec, profile)
    return workload, template, lower(workload, template, "w13")
