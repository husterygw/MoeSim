"""Run the actual sequence and reuse a cycle only after exact state recurrence."""

from dataclasses import asdict
from statistics import mean

from moe_sim.ir import Execution
from moe_sim.resources.residency import Residency

from .ring import execute


def sequence(plan, p, *, speedup=None, trace=False, ablate=None, accelerate=True):
    if ablate not in (None, "capacity", "state", "hot_tma", "graph"):
        raise ValueError("unknown residency ablation")
    w = plan.workload
    cfg = plan.execution or Execution.parse({}, w)
    params = p["residency"]
    capacity = int(p["device"]["l2_bytes"] * (1 if ablate == "capacity" else params["l2_fraction"]))
    shared = 0 if ablate == "graph" or w.cache == "cold" else params["graph_us"]
    # Launch was measured per node in an eight-node graph. Cold protocol
    # already includes the external event boundary on a single launch.
    correction = shared * (1 / cfg.repeats - 1 / 8)
    period = len(cfg.weight_sequence) if cfg.reuse_activation else cfg.repeats

    def new_state():
        return Residency(capacity, cold_latency=ablate == "hot_tma")

    state = new_state()

    def invoke(index):
        nonlocal state
        if ablate == "state":
            state = new_state()
        bank = cfg.weight_sequence[index % len(cfg.weight_sequence)]
        activation = 0 if cfg.reuse_activation else index
        stages = {}
        cursor = 0.0
        for i, g in enumerate(plan.projections):
            if i:
                a = p["activation"]
                count = sum(e.rows for e in w.experts) * w.intermediate_size
                duration = a["launch_us"] + count / a["elements_per_us"] if count else 0.0
                stages["swiglu"] = dict(
                    start_us=cursor,
                    time_us=duration,
                    temporary_bytes=6 * count,
                    resources=state.swiglu(g, plan.template.bk),
                )
                cursor += duration
            state.begin(g, bank, 0 if i else activation)
            r = execute(plan, g, p, cache_state=state, speedup=speedup, trace=trace)
            if r["workers"]:
                if not i:
                    r["launch_us"] += correction
                    r["time_us"] += correction
                r["resources"].update(state.report())
            stages[g.stage] = dict(start_us=cursor, **r)
            cursor += r["time_us"]
        return dict(time_us=cursor, weight_bank=bank, activation_bank=activation, stages=stages)

    stable = None
    calls = []
    initial = None
    for cycle in range((cfg.warmup_cycles + 1) * (cfg.repeats // period)):
        if stable is None or not accelerate or trace:
            before = state.signature()
            batch = [invoke(j) for j in range(period)]
            if before == state.signature():
                stable = batch
            if cycle == 0:
                initial = batch[0].copy()
        else:
            batch = stable
        if cycle >= cfg.warmup_cycles * (cfg.repeats // period):
            calls.extend(batch)
    parts = {
        name: dict(time_us=mean(c["stages"][name]["time_us"] for c in calls)) for name in calls[0]["stages"]
    }
    for g in plan.projections:
        parts[g.stage]["geometry"] = g.report()
    return dict(
        time_us=mean(c["time_us"] for c in calls),
        stages=parts,
        calls=calls,
        first_call=initial,
        execution=asdict(cfg),
        effective_l2_bytes=capacity,
        stable_cycle_us=mean(r["time_us"] for r in stable) if stable else None,
    )
