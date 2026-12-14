"""Deterministic BF16 event ring with dynamic HBM/L2 service."""

from collections import defaultdict
from dataclasses import dataclass, field
from heapq import heappop, heappush
from itertools import count
from math import ceil, inf, isclose, log2

from moe_sim.resources import Link, Placement, rates
from moe_sim.resources.cache import Cache
from moe_sim.resources.transactions import Transactions
from moe_sim.scheduler import queues


@dataclass(slots=True)
class Task:
    index: int
    worker: int
    free: float
    step: int = 0
    running: bool = False
    ready: int = 0
    credits: int = 0


@dataclass(slots=True)
class Packet:
    task: Task
    step: int
    earliest: float
    wait: int = 1
    fills: list = field(default_factory=list)


def execute(
    plan,
    g,
    p,
    *,
    trace=False,
    speedup=None,
    produced=False,
    credits=None,
    static=False,
    ablate=None,
    cache_state=None,
):
    w, t = plan.workload, plan.template
    production = bool(plan.symbols)
    placement = Placement(plan, p)
    capacity, paths = queues(g, t, p["device"], 1)
    if not capacity:
        return dict(time_us=0.0, workers=0, resources={}, trace=[])
    depth = t.stages if credits is None else credits
    if not 1 <= depth <= t.stages:
        raise ValueError("invalid ring credits")
    if ablate not in (None, "local", "store", "merge"):
        raise ValueError("invalid transaction ablation")
    tx = Transactions(p["transactions"], ablate) if "transactions" in p and not production else None
    f = p["fixed"]
    speed = defaultdict(lambda: 1.0, speedup or {})
    if cache_state is not None and production:
        raise ValueError("persistent cache requires a fixed resource plan")
    cache = cache_state if cache_state is not None else Cache(w, g, p, activation_produced=produced)
    dirty_start = cache_state.dirty if cache_state is not None else 0
    launch = f["launch_us"] + (f["cold_protocol_us"] if w.cache == "cold" else 0.0)
    setup = f["cta_setup_us"]
    levels = ceil(log2(len(w.experts))) if plan.mapping == "lookup" else 0
    visit = (f["task_us"] + levels * f["lookup_level_us"]) / speed["scheduler"]
    tensor = f["mma_issue_us"] / speed["tensor"]
    sync = f["mma_sync_us"] / speed["sync"]
    readout = f["epilogue_us"] / speed["epilogue"]
    refill = 0.0 if production else f["refill_us"] / speed["tma"]
    if production:
        # Persistent visitor, fused conversion and pipelined MMA. Full fixed CTA
        # setup/lookup controls do not apply to each transposed 8-row tile.
        visit = 0.0
        tensor = (
            t.bm
            * t.bn
            * t.bk
            * 2
            * p["device"]["sm_count"]
            * 1e6
            / p["device"]["bf16_flops_per_s"]
            / speed["tensor"]
        )
        sync = 0.0
        readout = 0.0
    direct = iter(range(capacity, len(g.tiles)))
    order = count()
    events = []
    service = defaultdict(float)
    wait = [0.0] * capacity
    previous = [None] * capacity
    endings = [0.0] * capacity
    first_wait = 0.0
    store_wait = 0.0
    timeline = []
    retires = []
    active = done = switches = peak = 0
    at = 0.0
    curves = rates(p, capacity * depth, production, speed)
    if static:
        curves = {k: [v[capacity]] * len(v) for k, v in curves.items()}
    l2 = Link(curves["l2"], curves["store"])
    hbm = Link(curves["hbm"])

    def send(when, kind, task, step=-1):
        heappush(events, (when, next(order), kind, task, step))

    def record(kind, task, step=-1, **details):
        timeline.append(
            dict(time_us=at, kind=kind, worker=task.worker, tile=task.index, step=step, **details)
        )

    def start(worker, index):
        nonlocal active, switches
        if index is None:
            return
        active += 1
        admit = paths is None or index == worker
        if admit:
            placement.acquire(worker)
        expert = g.tiles[index].expert
        switches += previous[worker] is not None and previous[worker] != expert
        previous[worker] = expert

        service["scheduler"] += visit
        admission = setup if admit else 0.0
        if paths is None and index != worker:
            delay = f["direct_readmit_us"] / speed["scheduler"]
            admission += delay
        ready = at + visit + admission
        task = Task(index, worker, ready)
        if trace is True:
            record("admit" if admit else "visit", task, expert=expert, setup_us=ready - at)
        send(ready, "setup", task)

    def issue(task):
        nonlocal first_wait
        if task.running or not (task.ready & (1 << task.step)):
            return
        task.running = True
        wait[task.worker] += at - task.free
        if not task.step:
            first_wait += at - task.free
        service["tensor"] += tensor
        service["sync"] += sync
        if trace is True:
            record("mma", task, task.step, end_us=at + (tensor + sync))
        send(at + (tensor + sync), "mma_done", task, task.step)

    def release(packet):
        packet.wait -= 1
        if not packet.wait:
            send(max(at, packet.earliest), "ready", packet.task, packet.step)

    def transfer(task, step):
        nonlocal peak
        tile = g.tiles[task.index]
        task.credits += 1
        if task.credits > depth:
            raise RuntimeError("ring overwrite")
        peak = max(peak, task.credits)
        packet = Packet(task, step, at)
        size, dram, miss = cache.submit(tile, step, g, t, packet)
        # Issue-to-ready is a latency floor, overlapping transport.
        latency = (f["tma_latency_us"] + miss * f["tma_dram_extra_us"]) / speed["tma"]
        # Serial slope already includes the producer instructions.
        packet.earliest += max(0.0, latency - (refill if step >= depth else 0.0))
        if tx:
            size = tx.request(tile, step, size, dram, at, latency, active, task.index)
        l2.push(at, size, packet)
        if dram:
            packet.wait += 1
            hbm.push(at, dram, packet)
        if trace is True:
            record("copy", task, step, l2_bytes=size, hbm_bytes=dram, occupied=task.credits)

    for worker in range(capacity):
        start(worker, worker if paths is None else next(paths[worker]))
    while events or l2.queue or hbm.queue:
        # At a tie finish HBM, then L2, then process stable heap order.
        link = hbm if hbm.due <= l2.due else l2
        if link.due < inf and (not events or link.due <= events[0][0]):
            at = link.due
            packet = link.pop()
            if packet is None:
                continue
            if packet.step < 0:
                cache.store(packet.task.index, -packet.step)
                if tx:
                    store_wait += max(0.0, at - packet.earliest)
                    if trace is True:
                        record("store_complete", packet.task)
                send(max(packet.earliest, at), "retire", packet.task)
            else:
                if link is hbm:
                    for follower in cache.filled(packet):
                        # Wait for the shared fill, not unrelated dependencies
                        # on the producer's second input panel.
                        release(follower)
                if trace is True:
                    record("hbm_done" if link is hbm else "l2_done", packet.task, packet.step)
                release(packet)
            if cache.writeback:
                hbm.push(at, cache.writeback, None, True)
                cache.writeback = 0
            continue
        at, _, kind, task, step = heappop(events)
        worker = task.worker
        if trace is True and kind != "copy":
            if kind in ("store", "convert", "scalar_store"):
                record(kind, task, payload_bytes=step[0] if kind == "scalar_store" else step)
            else:
                record(kind, task, step)
        if kind == "setup":
            for s in range(min(depth, g.steps)):
                send(at, "copy", task, s)
        elif kind == "copy":
            transfer(task, step)
        elif kind == "ready":
            task.ready |= 1 << step
            issue(task)
        elif kind == "mma_done":
            task.step += 1
            task.credits -= 1
            if step + depth < g.steps and refill:
                service["refill"] += refill
                send(at + refill, "refilled", task, step + depth)
                continue
            task.running = False
            task.free = at
            if step + depth < g.steps:
                send(at, "copy", task, step + depth)
            if task.step < g.steps:
                issue(task)
            else:
                tile = g.tiles[task.index]
                size = 2 * tile.valid_m * tile.valid_n
                if tx:
                    service["epilogue"] += readout
                    if trace is True:
                        record("readout", task, end_us=at + readout)
                    send(at + readout, "convert", task, size)
                else:
                    duration = readout if production else readout + f["store_setup_us"] / speed["epilogue"]
                    service["epilogue"] += duration
                    send(
                        at + duration, "store", task, size // 2 if production and g.stage == "w13" else size
                    )
        elif kind == "refilled":
            task.running = False
            task.free = at
            send(at, "copy", task, step)
            issue(task)
        elif kind == "convert":
            # Scalar conversion and address preparation overlap local
            # traffic. Only valid output becomes dirty cache storage.
            load, store, global_l2, issue_us = tx.output(g.tiles[task.index])
            prepare = f["store_setup_us"] / speed["epilogue"]
            service["convert_and_prepare"] += prepare
            service["scalar_issue"] += issue_us / speed["epilogue"]
            if load:
                l2.push(at, load, None)
                l2.push(at, store, None, True)
            send(at + prepare, "scalar_store", task, (step, global_l2, issue_us))
        elif kind == "scalar_store":
            payload, service_bytes, issue_us = step
            end = at + issue_us / speed["epilogue"]
            l2.push(at, service_bytes, Packet(task, -payload, end), True)
        elif kind == "store":
            l2.push(at, step, Packet(task, -step, at), True)
        else:
            if kind != "retire" or task.credits or task.step != g.steps:
                raise RuntimeError("premature release")
            active -= 1
            done += 1
            endings[worker] = at
            if trace:
                retires.append(dict(tile=task.index, worker=worker, retire_us=at, busy_after=active))
            index = next(direct if paths is None else paths[worker], None)
            if paths is None or index is None:
                placement.release(worker)
            start(worker, index)
    if done != len(g.tiles) or active or placement.slots or cache.pending:
        raise RuntimeError("deadlock or leaked resource")
    resources = dict(
        l2_read_bytes=cache.l2_bytes,
        hbm_read_bytes=cache.hbm_bytes,
        output_write_bytes=g.output_bytes,
        service_us=dict(service),
    )
    l2_expected = (
        tx.copy + tx.local_read + tx.local_write + tx.store_l2 if tx else cache.l2_bytes + g.output_bytes
    )
    rewritten = cache_state.rewritten if cache_state is not None else 0
    hbm_expected = cache.hbm_bytes
    if not isclose(l2.served, l2_expected) or not isclose(
        hbm.served + cache.dirty + rewritten,
        hbm_expected + g.output_bytes + dirty_start,
        rel_tol=1e-9,
        abs_tol=1e-6,
    ):
        raise RuntimeError("lost sector service or dirty writeback")
    resources.update(
        hbm_write_bytes=max(0.0, hbm.served - hbm_expected),
        l2_write_bytes=l2.served - cache.l2_bytes,
        weight_hbm_bytes=cache.weight_hbm,
        merged_reads=cache.merges,
        cache_hits=cache.hits,
        refills=cache.refills,
        dirty_resident_bytes=cache.dirty,
        peak_packets={"l2": l2.peak, "hbm": hbm.peak},
        device_busy_us={"l2": l2.busy, "hbm": hbm.busy},
    )
    if tx:
        resources.update(
            tx.report(),
            l2_input_payload_bytes=cache.l2_bytes,
            l2_service_bytes=l2.served,
            first_ready_wait_us=first_wait,
            refill_wait_us=sum(wait) - first_wait,
            store_wait_us=store_wait,
            worker_finish_us=endings,
        )
    return dict(
        time_us=at + launch,
        launch_us=launch,
        workers=capacity,
        resources=resources,
        diagnostics=dict(
            admissions=placement.admissions,
            expert_switches=switches,
            peak_credits=peak,
            worker_ready_wait_us=sum(wait),
            straggler_us=max(endings) - min(endings),
            retired=done,
        ),
        **({"trace": retires} if trace else {}),
        **({"timeline": timeline} if trace is True else {}),
    )
