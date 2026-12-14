"""Lower observed production stages to unscaled projection work and auxiliary service."""

from moe_sim.engine.auxiliary import service
from moe_sim.kernel.production import UnsupportedKernel
from moe_sim.lowering.demand import MXFP4, activation_bytes
from moe_sim.lowering.precision import locality_for, normalize, projection, stages_for


def split_k_counts(work, cluster, tile):
    """The last K round can leave an idle partner. Its time stays on the critical path."""
    if cluster[2] == 1:
        return
    from math import ceil

    total = ceil(work["k"] / tile[2])
    issued = work["steps"] * cluster[2]
    work["k_steps_by_partner"] = [len(range(i, total, cluster[2])) for i in range(cluster[2])]
    for field in ("issued_flops", "tensor_instructions"):
        work[field] = work[field] * total // issued


def lower(spec, base):
    try:
        c = normalize(spec)
        precision = c["precision"]
        resources = base["resources"]
        locality = locality_for(c, spec["histograms"], resources)
        routes = []
        reads = set()
        for hist, names in zip(spec["histograms"], spec["kernel_names"], strict=True):
            plan = []
            stages = stages_for(c, names, spec["boundary"], base["precision"][precision]["catalog"])
            for stage in stages:
                detail = dict(stage=stage.kind, kernel=stage.symbol)
                if stage.tile:
                    demand, work = projection(c, hist, stage, resources, locality)
                    split_k_counts(work, stage.cluster, stage.tile)
                    detail.update(
                        work,
                        tile=stage.tile,
                        instruction=stage.instruction,
                        cluster=stage.cluster,
                        scheduling=stage.scheduling,
                        stages=stage.stages,
                        fused_activation=stage.fused_activation,
                        resource_us=dict(
                            zip(("tensor", "l2", "hbm", "ready", "gather"), demand, strict=True)
                        ),
                    )
                else:
                    duration, work, used = service(
                        c,
                        hist,
                        stage.kind,
                        stage.symbol,
                        resources["device"],
                        base["auxiliary_model"],
                        resources.get("auxiliary_stress", 1.0),
                    )
                    reads.update("aux." + key for key in used)
                    detail.update(
                        time_us=duration,
                        auxiliary=work,
                        payload_bytes=work["read_bytes"] + work["write_bytes"],
                    )
                plan.append(detail)
            routes.append({"stages": plan})
        result = dict(
            status="diagnostic",
            precision=precision,
            boundary=spec["boundary"],
            routes=routes,
            calibration_keys=sorted(reads),
        )
        if precision == MXFP4:
            q = base["mx_input"]
            rows, h = c["num_tokens"], c["hidden_size"]
            result["outside_boundary_input_quantization_us"] = q["start_us"] + q["per_unit"] * (
                2 * rows * h + activation_bytes(precision, rows, h)
            ) / (resources["device"]["hbm_bytes_per_s"] / 1e6)
        return result
    except UnsupportedKernel as e:
        return {"status": "unsupported", "time_us": None, "reason": str(e)}
