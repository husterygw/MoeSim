"""W13, SwiGLU, and W2 in one local execution boundary."""

from math import ceil

from moe_sim.geometry import lower
from moe_sim.kernel import fixed_template
from moe_sim.simulator import simulate
from moe_sim.workload import Workload


def precision_storage(workload):
    """Storage sizes for one unique weight object and the logical assigned activations."""
    precision = workload.precision
    encoded_bits = {"bf16": 16, "e4m3": 8, "e2m1": 4}
    a_bits, b_bits = encoded_bits[precision.activation], encoded_bits[precision.weight]
    rows = sum(expert.rows for expert in workload.experts)
    result = {}
    for stage in ("w13", "w2"):
        n, k = getattr(workload, stage)
        result[stage] = {
            "input_payload": rows * ceil(a_bits * k / 8),
            "weight_payload_per_object": n * ceil(b_bits * k / 8),
            "output_payload": 2 * rows * n,
        }
        if precision.name == "fp8":
            result[stage].update(input_scale_bytes=4, weight_scale_bytes_per_object=4)
        elif precision.name == "fp8_block":
            result[stage].update(input_scale_bytes=4 * rows * ceil(k / precision.activation_scale_k),
                                 weight_scale_bytes_per_object=4 * ceil(n / precision.weight_scale_n) *
                                 ceil(k / precision.weight_scale_k))
        elif precision.name == "nvfp4":
            result[stage].update(input_scale_bytes=rows * ceil(k / precision.activation_scale_k) + 4,
                                 weight_scale_bytes_per_object=n * ceil(k / precision.weight_scale_k) + 4)
    return result


def predict(spec, profile, *, solver="m3"):
    workload = Workload.parse(spec)
    preflight = {"precision": workload.precision.name, "assignment_count": sum(e.rows for e in workload.experts),
                 "active_experts": sum(e.rows > 0 for e in workload.experts), "local_experts": len(workload.experts),
                 "input_source": workload.source, "storage": precision_storage(workload)}
    requested_backend = spec.get("selected_backend") or spec.get("backend", "fixed")
    if requested_backend != "fixed":
        return preflight | {"status": "unsupported", "time_us": None, "backend": requested_backend,
                            "reason": "the requested production backend has no validated timing template"}
    if workload.precision.name != "bf16" or workload.layout != "pointer_array":
        return preflight | {"status": "unsupported", "time_us": None,
                            "reason": "no frozen timing template for this precision and layout"}
    if workload.w13 != (2 * workload.intermediate_size, workload.hidden_size) or workload.w2 != (
        workload.hidden_size, workload.intermediate_size
    ):
        raise ValueError("local SwiGLU requires W13=(2I,H) and W2=(H,I)")
    if any(n % 8 or k % 8 for n, k in (workload.w13, workload.w2)):
        return preflight | {"status": "unsupported", "time_us": None, "reason": "BF16 TMA alignment requires N,K divisible by 8"}
    template = fixed_template(spec, profile)
    rows = preflight["assignment_count"]
    activation = profile.get("activation")
    use_activation = activation is not None and solver not in ("m0", "legacy")
    temporary_bytes = rows * workload.intermediate_size * 6
    activation_us = (
        activation["launch_us"] + (rows * workload.intermediate_size) / activation["elements_per_us"]
        if rows and use_activation else 0.
    )
    results = {}
    for name in ("w13", "w2"):
        geometry = lower(workload, template, name)
        activation_produced = name == "w2" and use_activation
        result = simulate(workload, geometry, template, profile, solver=solver, trace=spec.get("trace", False),
                          activation_produced=activation_produced)
        if spec.get("sensitivity") and solver == "m3" and geometry.tiles:
            keys = ("tensor", "hbm", "l2", "tma", "sync", "scheduler", "epilogue")
            gains = {}
            for key in keys:
                faster = simulate(workload, geometry, template, profile, solver=solver, speedup={key: 1.2},
                                  activation_produced=activation_produced)
                gains[key] = 100 * (1 - faster["time_us"] / result["time_us"])
            result["sensitivity_20pct_speedup"] = gains
            result["most_sensitive_to"] = max(gains, key=gains.get)
            result["diagnosis_status"] = "conditional_sensitivity"
        results[name] = result | {"geometry": geometry.report(), "activation_produced_in_dag": activation_produced}
    grouped_us = sum(r["time_us"] for r in results.values())
    return preflight | {
        "status": profile["scope"]["status"], "profile_sku": profile["device"]["sku"],
        "kernel": template.id, "scheduler": template.scheduler, "solver": solver,
        "boundary": "prepared_local_experts_to_uncombined_rows",
        "activation_included": not rows or use_activation, "grouped_gemm_us": grouped_us,
        "time_us": grouped_us + activation_us if not rows or use_activation else None,
        "stages": results | {"swiglu": {"time_us": activation_us if use_activation or not rows else None,
                                       "temporary_read_write_bytes": temporary_bytes,
                                       "elements": rows * workload.intermediate_size}},
    }
