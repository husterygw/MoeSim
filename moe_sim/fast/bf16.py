"""Lower validated geometry and resource curves to a native ring invocation."""

from math import ceil, isclose, log2

from moe_sim import engine
from moe_sim.microarch.cache import Panels
from moe_sim.resources import Placement, rates
from moe_sim.resources.transactions import Transactions
from moe_sim.scheduler import queues

from . import _native
from .bindings import bind


def pack(g):
    weights = {}
    experts = {}
    return _native.Tiles(
        [
            (
                experts.setdefault(t.expert, len(experts)),
                weights.setdefault(t.weight, len(weights)),
                t.m,
                t.n,
                t.valid_m,
                t.valid_n,
            )
            for t in g.tiles
        ]
    )


class State:
    def __init__(self, capacity, *, cold_latency=False):
        if cold_latency:
            raise ValueError("native solver requires nominal residency")
        self.cache = _native.Cache(capacity, 1.0, 1.0)
        self.signature = self.cache.signature
        self.report = self.cache.report
        self.geometry = {}

    def tiles(self, g):
        if g.stage not in self.geometry:
            self.geometry[g.stage] = pack(g)
        return self.geometry[g.stage]

    def begin(self, g, bank, activation):
        self.current = self.tiles(g)
        self.cache.begin(int(g.stage == "w2"), bank, activation)

    def swiglu(self, g, bk):
        return self.cache.swiglu(self.current, self.tiles(g), int(g.stage == "w2"), g.k, bk, g.steps)


def execute(plan, g, p, *, trace=False, speedup=None, produced=False, cache_state=None):
    w, t = plan.workload, plan.template
    production = bool(plan.symbols)
    Placement(plan, p)
    capacity, paths = queues(g, t, p["device"], 1)
    if not capacity:
        return {"time_us": 0.0, "workers": 0, "resources": {}, "trace": []}
    if capacity > p["device"]["sm_count"]:
        raise ValueError("unsupported native policy")
    speeds = speedup or {}
    f = p["fixed"]
    curves = rates(p, capacity * t.stages, production, speeds)
    levels = ceil(log2(len(w.experts))) if plan.mapping == "lookup" else 0
    launch = f["launch_us"] + (f["cold_protocol_us"] if w.cache == "cold" else 0.0)
    tensor = f["mma_issue_us"]
    if production:
        tensor = t.bm * t.bn * t.bk * 2 * p["device"]["sm_count"] * 1e6 / p["device"]["bf16_flops_per_s"]
    config = {
        "capacity": capacity,
        "depth": t.stages,
        "k": g.k,
        "bk": t.bk,
        "steps": g.steps,
        "direct": paths is None,
        "production": production,
        "w13": g.stage == "w13",
        "setup": f["cta_setup_us"],
        "visit": 0.0
        if production
        else (f["task_us"] + levels * f["lookup_level_us"]) / speeds.get("scheduler", 1.0),
        "readmit": f["direct_readmit_us"] / speeds.get("scheduler", 1.0),
        "tensor": tensor / speeds.get("tensor", 1.0),
        "sync": 0.0 if production else f["mma_sync_us"] / speeds.get("sync", 1.0),
        "readout": 0.0 if production else f["epilogue_us"] / speeds.get("epilogue", 1.0),
        "prepare": f["store_setup_us"] / speeds.get("epilogue", 1.0),
        "refill": 0.0 if production else f["refill_us"] / speeds.get("tma", 1.0),
        "latency": f["tma_latency_us"],
        "extra": f["tma_dram_extra_us"],
        "tma_speed": speeds.get("tma", 1.0),
        "ep_speed": speeds.get("epilogue", 1.0),
    }
    if cache_state is None:
        base = Panels(w, g, p, activation_produced=produced)
        cache = _native.Cache(base.capacity, base.activation_first_miss, base.first_miss)
        tiles = pack(g)
    else:
        cache = cache_state.cache
        tiles = cache_state.current
    dirty = cache.dirty
    params = {} if production else p.get("transactions", {})
    raw = _native.execute(tiles, cache, curves, config, params, bool(trace))
    l2, hbm = raw["served"]
    wait = sum(raw["wait"])
    end = raw["endings"]
    r = raw["resources"]
    reads = r["l2_read_bytes"]
    dram = r["hbm_read_bytes"]
    r.update(
        output_write_bytes=g.output_bytes, hbm_write_bytes=max(0.0, hbm - dram), l2_write_bytes=l2 - reads
    )
    expected = reads + g.output_bytes
    if params:
        tx = Transactions(params)
        vars(tx).update(raw["counters"])
        expected = tx.copy + tx.local_read + tx.local_write + tx.store_l2
        r.update(
            tx.report(),
            l2_input_payload_bytes=reads,
            l2_service_bytes=l2,
            first_ready_wait_us=raw["first_wait"],
            refill_wait_us=wait - raw["first_wait"],
            store_wait_us=raw["store_wait"],
            worker_finish_us=end,
        )
    rewritten = cache.report()["rewritten_bytes"] if cache_state else 0
    if not isclose(l2, expected) or not isclose(
        hbm + cache.dirty + rewritten, dram + g.output_bytes + dirty, abs_tol=1e-6
    ):
        raise RuntimeError("lost sector service or dirty writeback")
    result = {
        "time_us": raw["at"] + launch,
        "launch_us": launch,
        "workers": capacity,
        "resources": r,
        "diagnostics": {
            "admissions": len(g.tiles) if paths is None else capacity,
            "expert_switches": raw["switches"],
            "peak_credits": raw["peak"],
            "worker_ready_wait_us": wait,
            "straggler_us": max(end) - min(end),
            "retired": len(g.tiles),
        },
    }
    if trace:
        result["trace"] = raw["trace"]
        if trace is True:
            result["timeline"] = raw["timeline"]
            for event in result["timeline"]:
                if "expert" in event:
                    event["expert"] = g.tiles[event["tile"]].expert
    return result


sequence = bind(engine.sequence, Residency=State, execute=execute)
solve = bind(engine.solve, execute=execute, sequence=sequence)
replay = bind(engine.replay, solve=solve)
