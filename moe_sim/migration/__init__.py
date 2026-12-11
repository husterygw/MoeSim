"""Scope-safe transfer entry point."""

from moe_sim.microarch import transfer, transfer_resources
from moe_sim.operators import predict_local
from moe_sim.simulator.production import replay


def predict_target(workload, profile, target, *, solver="m3"):
    source = predict_local(workload, profile, solver=solver)
    target_profile = transfer(profile, target)
    result = predict_local(workload, target_profile, solver=solver)
    original, estimate = source.get("time_us"), result.get("time_us")
    return {
        "source": source, "target": result,
        "paired_speedup": original / estimate if original is not None and estimate else None,
        "target_nominal_inputs": target,
        "assumptions": target_profile["scope"]["assumptions"],
    }


def replay_target(workload, profile, target, *, include_plan=False):
    args = (workload["case"], workload["histograms"], workload["kernel_names"], workload["boundary"])
    source = replay(*args, profile, include_plan=include_plan)
    target_profile = profile | {"resources": transfer_resources(profile["resources"], target)}
    estimate = replay(*args, target_profile, include_plan=include_plan)
    a, b = source["time_us"], estimate["time_us"]
    return {
        "status": "conditional_transfer" if a is not None and b is not None else "unsupported",
        "source": source, "target": estimate, "target_nominal_inputs": target,
        "paired_speedup": a / b if a is not None and b else None,
        "assumptions": ["same observed kernel, tile and instruction",
                        "source TMA, graph handoff and per-kernel service on a compatible architecture",
                        "source L2 service and cache curve evaluated at target capacity",
                        "HBM bandwidth curve scaled by target nominal HBM bandwidth"],
    }
