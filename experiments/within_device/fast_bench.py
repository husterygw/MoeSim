"""Paired CPU timings for the same nominal compact prediction API."""

import argparse
import cProfile
import json
import platform
import resource
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median
from time import perf_counter

from experiments.cross_device.ported import requests
from moe_sim.migration import ported


def profile(fn, q):
    pr = cProfile.Profile()
    pr.runcall(fn, q)
    modules = defaultdict(float)
    for e in pr.getstats():
        if isinstance(e.code, str):
            key = "native" if "_native" in e.code else "builtins"
        else:
            key = e.code.co_filename.split("moe_sim/")[-1] if "moe_sim/" in e.code.co_filename else "stdlib"
        modules[key] += 1000 * e.inlinetime
    return dict(sorted(modules.items(), key=lambda pair: -pair[1])[:10])


def compare(batch, backend, repeat):
    solvers = {"ref": ported.reference, "fast": backend.reference}
    elapsed = defaultdict(list)
    for fn in solvers.values():
        fn(batch[0])
    for i in range(repeat):
        for name in list(solvers)[:: 1 if i % 2 == 0 else -1]:
            fn = solvers[name]
            start = perf_counter()
            for q in batch:
                fn(q)
            elapsed[name].append((perf_counter() - start) * 1000)
    return {
        "n": len(batch),
        "batch_ms": elapsed,
        "speedup": median(elapsed["ref"]) / median(elapsed["fast"]),
    }


def trace_counts(q, backend):
    p = ported.sources()[ported.kind(q)]
    plan = ported.bf_plans(q, p)[0]
    g = plan.projections[0]
    from moe_sim.engine import execute
    from moe_sim.resources.residency import Residency

    out = []
    for solver, state in ((execute, Residency), (backend.bf16.execute, backend.bf16.State)):
        cache = None
        if "residency" in p:
            cache = state(int(p["device"]["l2_bytes"] * p["residency"]["l2_fraction"]))
            cache.begin(g, 0, 0)
        out.append(solver(plan, g, p, cache_state=cache, trace=True))
    if out[0] != out[1]:
        raise ValueError("timeline mismatch")
    return {
        "stage": g.stage,
        "tiles": len(g.tiles),
        "k_steps": g.steps,
        "events": Counter(e["kind"] for e in out[0]["timeline"]),
    }


def run(repeat):
    start = perf_counter()
    from moe_sim.fast import backend

    load_ms = 1000 * (perf_counter() - start)
    groups = defaultdict(list)
    fixed = {f"fixed_reserve-{n:03d}" for n in (0, 2, 4, 6, 8, 9, 11, 13)}
    for split, key, q in requests():
        path = ported.kind(q)
        if path == "fixed" and key not in fixed:
            continue
        if path == "worker" and len(groups[path]) >= 3:
            continue
        groups[q["case"]["precision"] if path == "low" else path].append(q)
    report = {
        "python": platform.python_version(),
        "cpu": next(
            line.split(":")[-1].strip()
            for line in Path("/proc/cpuinfo").read_text().splitlines()
            if line.startswith("model name")
        ),
        "repeat": repeat,
        "backend_import_ms": load_ms,
        "fixed_ids": sorted(fixed),
        "worker_ids": [q["case"]["id"] for q in groups["worker"]],
    }
    report["batches"] = {k: compare(batch, backend, repeat) for k, batch in groups.items()}
    report["process_peak_kib_before_trace"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    report["sample_profile_self_ms"] = {
        name: {
            key: profile(fn, groups[name][0])
            for key, fn in [("ref", ported.reference), ("fast", backend.reference)]
        }
        for name in groups
    }
    report["ordered_first_projection"] = {
        k: trace_counts(groups[k][0], backend) for k in ("fixed", "worker")
    }
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    data = run(args.repeat)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(data, indent=2) + "\n")
    print(json.dumps(data["batches"], indent=2))
