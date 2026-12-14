"""Post-freeze validation for graph sequence replay on fixed BF16 projections."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import median

import numpy as np

from moe_sim.calibration import read_rows
from moe_sim.diagnostics.intervention import summarize
from moe_sim.engine import solve
from moe_sim.engine.residency import sequence
from moe_sim.ir import digest
from moe_sim.lowering import fixture
from moe_sim.microarch import file_digest
from moe_sim.resources import profile_for

from .residency_probes import RAW, cases
from .residency_profile import TARGET, calibrate
from .resource_validation import stats

MANIFEST = Path("datasets/splits/residency.json")
REPORT = Path("reports/residency")
PANELS = ("reserve", "schedule")
ABLATIONS = ("capacity", "state", "hot_tma", "graph")


def check(path):
    m = json.loads(path.read_text())
    for section in ("frozen", "measurements"):
        for name, value in m[section].items():
            if file_digest(name) != value:
                raise ValueError("changed " + name)
    if calibrate() != json.loads(TARGET.read_text()):
        raise ValueError("calibration differs")
    if {k: digest(cases(k)) for k in ("schedule", "reserve")} != m["design"]:
        raise ValueError("changed design")
    return m["thresholds"]


def controls():
    """Matched controls. R17 full kernels are diagnostic, never calibration."""
    p = profile_for("resource_ref", TARGET)
    ratios = {}
    for split in ("r14", "r15", "r16"):
        for row in read_rows(RAW / (split + "_counters.jsonl")):
            c = row["case"]
            payload = 2 * c["k"] * (sum(c["histogram"]) + len(c["histogram"]) * c["n"])
            ratios[c["id"]] = row["metrics"]["dram__bytes_read.sum"] / payload
    panels = {}
    for split in ("r14", "r15", "r16", "r17"):
        rows = read_rows(RAW / (split + ".jsonl"))
        if [row["case"] for row in rows] != cases(split):
            raise ValueError("incomplete controls")
        panel = []
        for row in rows:
            c = row["case"]
            cfg = c["execution"]
            a = 2 * c["k"] * sum(c["histogram"])
            b = 2 * c["k"] * c["n"] * len(c["histogram"])
            item = dict(
                id=c["id"],
                mode=c["mode"],
                actual_us=median(row["result"]["samples_us"]),
                repeats=cfg["repeats"],
                warmup_cycles=cfg["warmup_cycles"],
                reuse_activation=cfg["reuse_activation"],
                banks=c["banks"],
                working_set_fraction=(
                    a * (1 if cfg["reuse_activation"] else cfg["repeats"]) + b * c["banks"]
                )
                / p["device"]["l2_bytes"],
            )
            if c["id"] in ratios:
                item["hbm_read_per_payload"] = ratios[c["id"]]
            if c["mode"] == "full":
                plan = fixture(c | dict(stage="w2"))
                item["predicted_us"] = sequence(plan, p)["time_us"]
                item["without_graph_us"] = sequence(plan, p, ablate="graph")["time_us"]
            panel.append(item)
        panels[split] = panel
    full = [r for r in panels["r17"] if r["mode"] == "full"]
    summary = {key: stats(full, key) for key in ("predicted_us", "without_graph_us")}
    summary["by_repeats"] = {
        str(n): stats([r for r in full if r["repeats"] == n]) for n in (1, 2, 4, 8, 16)
    }
    return dict(profile_sha256=file_digest(TARGET), r17_full=summary, panels=panels)


def compare(job):
    split, row, counter = job
    c = row["case"]
    p = profile_for("resource_ref", TARGET)
    plan = fixture(c)
    (g,) = plan.projections
    result = solve(plan, profile=p)
    actual = median(row["result"]["samples_us"])
    if not row["result"]["correct"]:
        raise ValueError("invalid reference")
    first = result["calls"][0]["stages"][g.stage]
    q = first["resources"]
    out = dict(
        id=c["id"],
        plan_hash=result["plan_hash"],
        actual_us=actual,
        predicted_us=result["time_us"],
        first_us=result["first_call"]["time_us"],
        stable_us=result["stable_cycle_us"],
        cache=plan.workload.cache,
        stage=g.stage,
        experts=len(c["histogram"]),
        workers=first["workers"],
        schedule=plan.template.scheduler,
        steps=g.steps,
        tiles=len(g.tiles),
        tensor_instructions=g.tensor_instructions,
        **first["diagnostics"],
    )
    for key in (
        "l2_read_bytes",
        "l2_write_bytes",
        "hbm_read_bytes",
        "hbm_write_bytes",
        "first_ready_wait_us",
        "evictions",
        "panels",
        "resident_bytes",
    ):
        out[key] = q[key]
    if split == "reserve":
        for flag in ABLATIONS:
            out["without_" + flag + "_us"] = sequence(plan, p, ablate=flag)["time_us"]
    if counter:
        out["measured"] = counter["metrics"]
        out["hbm_error_payload_pct"] = (
            100
            * abs(q["hbm_read_bytes"] - counter["metrics"]["dram__bytes_read.sum"])
            / (g.logical_weight_bytes + g.activation_footprint)
        )
    if split == "schedule":
        witness = row["result"]["witness"]
        ends = {}
        for i, (t, r) in enumerate(zip(g.tiles, witness, strict=True)):
            if (t.expert, t.m, t.n, i % c["workers"]) != tuple(r[:4]) or r[6] < r[5]:
                raise ValueError("changed schedule")
            ends[r[3]] = max(ends.get(r[3], 0), r[6])
        out.update(
            observed_tail_us=(max(ends.values()) - min(ends.values())) / 1000,
            observed_sms=len({r[4] for r in witness}),
            order=c["order"],
            shared=c["shared_weight"],
        )
    return out


def panel(split, pool, gates):
    name = split
    root = RAW
    path = root / (name + ".jsonl")
    rows = read_rows(path)
    hashes = {str(path): file_digest(path)}
    f = root / (name + "_counters.jsonl")
    hashes[str(f)] = file_digest(f)
    counters = read_rows(f)
    if any([r["case"] for r in panel] != cases(split) for panel in (rows, counters)):
        raise ValueError("incomplete design")
    if any(
        r["metadata"]["ncu_cache_control"] != ("all" if split == "schedule" else "none") for r in counters
    ):
        raise ValueError("wrong NCU protocol")
    jobs = [(split, *x) for x in zip(rows, counters, strict=True)]
    data = list(pool.map(compare, jobs))
    s = {
        k: stats(data, k)
        for k in ("predicted_us", *("without_" + a + "_us" for a in ABLATIONS))
        if k in data[0]
    }
    for key in ("cache", "stage", "experts", "schedule", "variant"):
        if key in data[0]:
            s[key] = {
                str(k): stats([r for r in data if r[key] == k]) for k in sorted({r[key] for r in data})
            }
    if split == "reserve":
        a, b = gates["latency"]
        s["latency_pass"] = s["predicted_us"]["p50_pct"] <= a and s["predicted_us"]["p90_pct"] <= b
    if split == "reserve":
        s["cache_pass"] = {k: s["cache"][k]["p90_pct"] <= v for k, v in gates["cache_p90"].items()}
        s["hbm_error_payload_p90_pct"] = {
            k: float(np.percentile([r["hbm_error_payload_pct"] for r in data if r["cache"] == k], 90))
            for k in s["cache"]
        }
    for kind in ("read", "write"):
        s["l2_" + kind] = stats(
            [
                dict(
                    predicted_us=r["l2_" + kind + "_bytes"],
                    actual_us=32 * r["measured"]["lts__t_sectors_op_" + kind + ".sum"],
                )
                for r in data
            ]
        )
    if split == "schedule":
        s["interventions"] = summarize(data)
        q = s["interventions"]["counters"]
        s["traffic_pass"] = (
            max(s["l2_read"]["p90_pct"], s["l2_write"]["p90_pct"]) <= gates["l2_p90"]
            and q["hbm_read"]["p90_pct"] <= gates["hbm_p90"]
        )
        d = s["interventions"]["direction"]["order"]["latency"]
        s["order_pass"] = bool(d["resolved"] and 100 * d["correct"] >= gates["direction"] * d["resolved"])
    return dict(split=split, hashes=hashes, profile_sha256=file_digest(TARGET), summary=s, rows=data)


def validate(path=MANIFEST, jobs=24, output=None, splits=PANELS):
    gates = check(path)
    probe = controls()
    summaries = {"r17_full": probe["r17_full"]}
    if output:
        output.mkdir(exist_ok=True, parents=True)
        (output / "controls.json").write_text(json.dumps(probe, indent=2, allow_nan=False) + "\n")
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for split in splits:
            result = panel(split, pool, gates)
            summaries[split] = result["summary"]
            if output:
                print(split, result["summary"]["predicted_us"], flush=True)
                (output / (split + ".json")).write_text(
                    json.dumps(result, indent=2, allow_nan=False) + "\n"
                )
    return summaries


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--jobs", type=int, default=24)
    cli.add_argument("--out", type=Path, default=REPORT)
    cli.add_argument("splits", nargs="*")
    args = cli.parse_args()
    validate(jobs=args.jobs, output=args.out, splits=args.splits or PANELS)
