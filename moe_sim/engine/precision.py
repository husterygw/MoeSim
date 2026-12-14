"""Compressed cluster waves. Device links and CTA service reservations overlap."""

import json
from collections import defaultdict
from math import ceil, isfinite
from pathlib import Path
from statistics import mean

from moe_sim.ir import digest
from moe_sim.kernel.production import UnsupportedKernel
from moe_sim.lowering.precision import locality_for, normalize, projection, stages_for
from moe_sim.microarch import default_profile
from moe_sim.lowering.demand import (
    MXFP4,
    activation_bytes,
    aux_demand,
    graph_adjustment,
    model_key,
)

SCOPE = "sm100_low_precision"


def load_profile(path=None):
    file = Path(path) if path else default_profile().with_name("low_precision.json")
    p = json.loads(file.read_text())
    if p["scope"] != SCOPE:
        raise ValueError("expected low-precision profile")
    for precision, q in p["precision"].items():
        keys = {
            "startup_us",
            "l2",
            "hbm",
            "ready",
            "mask_us" if precision in ("nvfp4", MXFP4) else "static_ready",
        }
        if set(q["rates"]) != keys or any(
            type(x) not in (int, float) or not isfinite(x) or x <= 0 for x in q["rates"].values()
        ):
            raise ValueError("invalid service profile")
    return p


def service(demand, stage, rates):
    tensor, l2, hbm, ready, mask = demand
    bound = rates.get("static_ready", rates["ready"]) if stage.scheduling == "static" else rates["ready"]
    return {
        "tensor": tensor,
        "l2": l2 * rates["l2"],
        "hbm": hbm * rates["hbm"],
        "ready": ready * bound,
        "gather": mask * rates.get("mask_us", 0.0),
    }


def reserve(terms, work, start, trace):
    """One homogeneous wave repeated at mean payload, with per-step credits.

    Resource totals include all waves. Time here runs in summed wave time
    so the per-wave ring restarts without serializing independent CTAs.
    """
    steps, depth = work["steps"], work["depth"]
    slot = [start] * depth
    service_end = mma_end = start
    issue_cost = max(terms["l2"], terms["hbm"], terms["gather"]) / steps
    latency = terms["ready"] / ceil(steps / depth)
    compute = terms["tensor"] / steps
    events = []
    wait = 0.0
    for index in range(steps):
        pos = index % depth
        issue = max(service_end, slot[pos])
        service_end = issue + issue_cost
        ready = max(service_end, issue + latency)
        consume = max(ready, mma_end)
        wait += consume - mma_end
        mma_end = consume + compute
        slot[pos] = mma_end
        if trace:
            events.append(
                {
                    "step": index,
                    "slot": pos,
                    "issue_us": issue,
                    "ready_us": ready,
                    "mma_us": consume,
                    "release_us": mma_end,
                }
            )
    return mma_end, events, wait


def replay(spec, profile=None, *, trace=False, accelerate=None):
    try:
        c = normalize(spec)
        p = profile if profile is not None else load_profile()
        precision = c["precision"]
        policy = p["precision"][precision]
        rates = policy["rates"]
        resources = p["resources"]
        locality = locality_for(c, spec["histograms"], resources)
        routes = []
        totals = defaultdict(float)
        reads = set()
        for hist, names in zip(spec["histograms"], spec["kernel_names"], strict=True):
            stages = stages_for(c, names, spec["boundary"], policy["catalog"])
            cursor = 0.0
            previous = None
            plan = []
            for stage in stages:
                detail = {}
                if stage.tile:
                    demand, work = projection(c, hist, stage, resources, locality)
                    terms = service(demand, stage, rates)
                    if accelerate in terms:
                        terms[accelerate] /= 1.2
                    elapsed, events, wait = reserve(terms, work, rates["startup_us"], trace)
                    duration = elapsed
                    detail["data_wait_us"] = wait
                    reads.update(
                        (
                            "startup_us",
                            "hbm",
                            "l2",
                            "static_ready"
                            if stage.scheduling == "static" and "static_ready" in rates
                            else "ready",
                        )
                    )
                    if demand[-1]:
                        reads.add("mask_us")
                    detail.update(
                        work,
                        tile=stage.tile,
                        instruction=stage.instruction,
                        cluster=stage.cluster,
                        scheduling=stage.scheduling,
                        stages=stage.stages,
                        fused_activation=stage.fused_activation,
                        resource_us=terms,
                        bottleneck=max(terms, key=terms.get),
                    )
                else:
                    key = model_key(c, stage)
                    aux = policy["auxiliary"].get(key)
                    if aux is None:
                        raise UnsupportedKernel("unknown auxiliary " + key)
                    global_case = c if precision == MXFP4 else c | {"num_experts": c["global_num_experts"]}
                    (load,) = aux_demand(global_case, hist, stage, resources)
                    duration = aux["start_us"] + aux["per_unit"] * load
                    reads.update((key + ".start", key + ".slope"))
                    detail["payload_bytes"] = round(load * resources["device"]["hbm_bytes_per_s"] / 1e6)
                edge_name = f"{previous}/{stage.kind}"
                edge = policy["edges"].get(edge_name)
                adjust = 0.0
                if edge:
                    adjust = graph_adjustment(p, edge, min(plan[-1]["time_us"], duration))
                    reads.add(edge.get("handoff", edge_name))
                start = cursor + adjust
                finish = start + duration
                if stage.tile and trace:
                    detail["timeline"] = [
                        {k: v + start if k.endswith("_us") else v for k, v in e.items()} for e in events
                    ]
                cursor = max(cursor, finish)
                plan.append(
                    dict(
                        stage=stage.kind,
                        kernel=stage.symbol,
                        start_us=start,
                        end_us=finish,
                        time_us=duration,
                        graph_adjustment_us=adjust,
                        **detail,
                    )
                )
                totals[stage.kind] += duration
                previous = stage.kind
            routes.append({"time_us": cursor, "stages": plan})
        memory = resources["memory"]
        shared = sum(len(curve["bytes_per_us"]) - 1 for curve in memory["bandwidth"].values())
        shared += len(memory["tma_ready_us"]) + len(memory["cache_miss"]["fractions"]) - 1
        params = {
            "projection": len(reads.intersection(rates)),
            "auxiliary_and_edges": len(reads.difference(rates)),
            "shared_memory_profile": shared,
            "total_with_shared_profile": len(reads) + shared,
            "outside_boundary": 2 if precision == MXFP4 else 0,
        }
        result = {
            "parameter_counts": params,
            "status": "diagnostic",
            "scope": SCOPE,
            "boundary": spec["boundary"],
            "precision": precision,
            "time_us": mean(x["time_us"] for x in routes),
            "routes": routes,
            "profile_hash": digest(p),
            "stages_us": {k: v / len(routes) for k, v in totals.items()},
            "calibration_keys": sorted(reads),
        }
        if precision == MXFP4:
            q = policy["auxiliary"][MXFP4 + "/input_quantization"]
            rows, h = c["num_tokens"], c["hidden_size"]
            result["outside_boundary_input_quantization_us"] = q["start_us"] + q["per_unit"] * (
                2 * rows * h + activation_bytes(precision, rows, h)
            ) / (resources["device"]["hbm_bytes_per_s"] / 1e6)
        return result
    except UnsupportedKernel as e:
        return {"status": "unsupported", "time_us": None, "reason": str(e)}
