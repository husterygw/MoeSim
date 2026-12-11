"""Shared-resource event simulation for the fixed SM100 kernel."""

from collections import defaultdict
from dataclasses import dataclass
from heapq import heappop, heappush
from itertools import count
from math import ceil, log2

from moe_sim.microarch import bandwidth
from moe_sim.microarch.cache import Panels
from moe_sim.scheduler import queues
from .baselines import legacy


@dataclass
class Cursor:
    index: int
    next_mma: int = 0
    done_mma: bool = True
    ready: int = 0


def bounds(geometry, profile, hbm_bytes=0, l2_bytes=0):
    device = profile["device"]
    full_l2 = bandwidth(profile, device["sm_count"] *
                        profile["template_resources"]["resident_ctas"])["l2"]
    return {
        "logical_tensor": geometry.logical_flops * 1e6 / device["bf16_flops_per_s"],
        "issued_tensor": geometry.issued_flops * 1e6 / device["bf16_flops_per_s"],
        "hbm_read": hbm_bytes * 1e6 / device["hbm_bytes_per_s"],
        "l2_read_at_calibrated_rate": l2_bytes / full_l2,
    }


def simulate(workload, geometry, template, profile, *, solver="m3", speedup=None,
             trace=False, activation_produced=False):
    if solver not in ("m0", "legacy", "m2", "m3"):
        raise ValueError("unknown solver")
    f = profile["fixed"]
    device = profile["device"]
    capacity, paths = queues(geometry, template, device, profile["template_resources"]["resident_ctas"])
    size = len(geometry.tiles)
    ideal = bounds(geometry, profile)
    if not size:
        return dict(time_us=0., workers=0, resources={}, bounds_us=ideal)
    if solver == "legacy":
        return dict(time_us=legacy(geometry, device), workers=capacity, resources={}, bounds_us=ideal,
                    baseline="llminfersim_bf16_legacy_formula_with_fixed_geometry")
    if solver == "m0":
        weight_us = geometry.logical_weight_bytes * 1e6 / device["hbm_bytes_per_s"]
        return dict(time_us=max(ideal["logical_tensor"], weight_us), workers=capacity,
                    resources={}, bounds_us=ideal, baseline="idealized_logical_roofline")
    speeds = defaultdict(lambda: 1., speedup or {})
    panels = Panels(workload, geometry, profile, activation_produced=activation_produced)
    rate = bandwidth(profile, capacity)
    rate = {tier: value * speeds[tier] for tier, value in rate.items()}
    math_us = (f["mma_issue_us"] / speeds["tensor"] + f["mma_sync_us"] / speeds["sync"])
    baseline_us = f["launch_us"] + (f["cold_protocol_us"] if workload.cache == "cold" else 0.)
    lookup_us = (f["task_us"] + f["lookup_level_us"] * ceil(log2(len(workload.experts)))) / speeds["scheduler"]

    if solver == "m2":
        for tile in geometry.tiles:
            for step in range(geometry.steps):
                panels.step(tile, geometry.k, template.bk, step)
        cycles = ceil(size / capacity)
        step_latency = (f["tma_latency_us"] + f["tma_dram_extra_us"] *
                        panels.hbm_bytes / panels.l2_bytes) / speeds["tma"]
        traffic = panels.l2_bytes / rate["l2"] + panels.hbm_bytes / rate["hbm"]
        issue = cycles * geometry.steps * math_us
        pipeline = cycles * ceil(geometry.steps / template.stages) * (step_latency + math_us)
        epilogue = cycles * f["epilogue_us"] / speeds["epilogue"]
        runtime = baseline_us + cycles * (lookup_us + f["cta_setup_us"]) + epilogue + max(issue, traffic, pipeline)
        return dict(time_us=runtime, workers=capacity, resources={"l2_read_bytes": panels.l2_bytes,
                    "hbm_read_bytes": panels.hbm_bytes},
                    bounds_us=bounds(geometry, profile, panels.hbm_bytes, panels.l2_bytes))

    events = []
    order = count()
    direct = iter(range(capacity, size))
    available = {"l2": 0., "hbm": 0.}
    demand = defaultdict(float)
    per_tile = [] if trace else None
    active = 0
    last = 0.

    def enqueue(t, kind, worker, payload=None):
        heappush(events, (t, next(order), kind, worker, payload))

    def launch_task(at, worker, index):
        nonlocal active
        if index is None:
            return
        active += 1
        demand["scheduler"] += lookup_us
        task = Cursor(index)
        setup_us = f["cta_setup_us"] if paths is None or index == worker else 0.
        enqueue(at + lookup_us + setup_us, "setup", worker, task)

    def transfer_step(at, worker, task, step):
        enqueue(at, "copy", worker, (task, step))

    def issue(at, worker, task):
        if not task.done_mma or not (task.ready & (1 << task.next_mma)):
            return
        task.done_mma = False
        demand["tensor"] += f["mma_issue_us"] / speeds["tensor"]
        demand["sync"] += f["mma_sync_us"] / speeds["sync"]
        enqueue(at + math_us, "mma_done", worker, task)

    for worker in range(capacity):
        launch_task(0., worker, worker if paths is None else next(paths[worker]))
    while events:
        at, _, kind, worker, payload = heappop(events)
        last = at
        if kind == "setup":
            for step in range(min(template.stages, geometry.steps)):
                transfer_step(at, worker, payload, step)
        elif kind == "copy":
            task, step = payload
            tile = geometry.tiles[task.index]
            requested, dram, any_miss = panels.step(tile, geometry.k, template.bk, step)
            l2_us, hbm_us = requested / rate["l2"], dram / rate["hbm"]
            demand["l2"] += l2_us
            demand["hbm"] += hbm_us
            l2_end = max(at, available["l2"]) + l2_us
            available["l2"] = l2_end
            if dram:
                available["hbm"] = max(at, available["hbm"]) + hbm_us
            ready_latency = (f["tma_latency_us"] + f["tma_dram_extra_us"] * any_miss) / speeds["tma"]
            demand["tma_latency"] += ready_latency
            ready = max(l2_end, available["hbm"] if dram else at) + ready_latency
            enqueue(ready, "ready", worker, (task, step))
        elif kind == "ready":
            task, step = payload
            task.ready |= 1 << step
            issue(at, worker, task)
        elif kind == "mma_done":
            task = payload
            finished = task.next_mma
            task.next_mma += 1
            task.done_mma = True
            if finished + template.stages < geometry.steps:
                transfer_step(at, worker, task, finished + template.stages)
            if task.next_mma < geometry.steps:
                issue(at, worker, task)
            else:
                tile = geometry.tiles[task.index]
                epilogue = (f["epilogue_us"] + 2 * tile.valid_m * tile.valid_n /
                            f["output_bytes_per_us_per_cta"]) / speeds["epilogue"]
                demand["epilogue"] += epilogue
                enqueue(at + epilogue, "retire", worker, task.index)
        else:
            active -= 1
            if per_tile is not None:
                per_tile.append({"tile": payload, "worker": worker, "retire_us": at, "busy_after": active})
            launch_task(at, worker, next(direct if paths is None else paths[worker], None))
    return dict(time_us=baseline_us + last, workers=capacity,
                bounds_us=bounds(geometry, profile, panels.hbm_bytes, panels.l2_bytes),
                resources={"l2_read_bytes": panels.l2_bytes, "hbm_read_bytes": panels.hbm_bytes,
                           "output_write_bytes": geometry.output_bytes, "service_us": dict(demand)},
                **({"trace": per_tile} if trace else {}))
