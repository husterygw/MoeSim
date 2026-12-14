"""Validate final low-precision stages and Graph timings on B200."""

import argparse
import json
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import mean, median

import numpy as np

from moe_sim.analysis import scores
from moe_sim.calibration import evidence_digest, read_rows
from moe_sim.engine.tiles import predict
from moe_sim.ir import digest
from moe_sim.kernel.production import lower_kernels
from moe_sim.migration.resources import sources
from moe_sim.profiles import PROFILE

from .auxiliary_profile import RAW, calibrate, primitives
from .datasets import tasks
from .precision_design import DTYPES
from .precision_profile import spec, training

MANIFEST = Path("datasets/splits/auxiliary.json")
REPORT = Path("reports/auxiliary/validation.json")


def check():
    m = json.loads(MANIFEST.read_text())
    for path, value in m["files"].items():
        if evidence_digest(path) != value:
            raise ValueError("changed auxiliary evidence " + path)
    if evidence_digest(PROFILE) != m["calibration_sha256"] or calibrate() != json.loads(
        PROFILE.read_text()
    ):
        raise ValueError("auxiliary calibration drift")
    fresh = read_rows(RAW / "holdout.jsonl")
    if digest([r["case"] for r in fresh]) != m["holdout_design"]:
        raise ValueError("unexpected holdout geometry")
    if not all(
        r["vllm"] == "0.32.0"
        and r["device"] == "NVIDIA B200"
        and r["protocol"] == "cuda_graph"
        and len(r["samples_us"]) == 18
        and median(r["samples_us"]) == r["median_us"]
        for r in fresh
    ):
        raise ValueError("invalid B200 Graph holdout")
    return m


def evaluate(task):
    name, r = task
    q = spec(r)
    src = sources()
    new = predict(q, src["base"], src["flow"], src["tiles"])
    events = []
    for route, trace in zip(new["routes"], r["cuda_traces"], strict=True):
        for stage, event in zip(route["stages"], trace, strict=True):
            if "tile" not in stage:
                events.append((stage["stage"], event["duration_us"], stage["time_us"]))
    result = dict(
        split=name,
        case=q["case"],
        key=digest(q),
        time=r["median_us"],
        pred=new["time_us"],
        events=events,
        signature=digest([[s["kernel"] for s in route["stages"]] for route in new["routes"]])[:16],
        counts=new["parameter_counts"]["total_with_shared_profile"],
    )
    if name == "holdout":
        result["mad"] = median(abs(x - r["median_us"]) for x in r["samples_us"])
        if "pdl" in r:
            on, off = r["pdl"]
            sig = [lower_kernels([s["name"] for s in x["trace"]], q["boundary"]) for x in r["pdl"]]
            if (
                on["enable_pdl"]
                and not off["enable_pdl"]
                and sig[0] == sig[1]
                and all(x["comparable_output"] for x in r["pdl"])
            ):
                result["pdl"] = [
                    median(off["samples_us"]) - median(on["samples_us"]),
                    sum(s["time_us"] for s in new["routes"][0]["stages"]) - new["time_us"],
                ]
    return result


def summary(rows):
    values = scores([r["time"] for r in rows], [r["pred"] for r in rows])
    return {k: round(values[k], 6) for k in ("count", "p50_pct", "p90_pct")}


def groups(rows, key):
    d = defaultdict(list)
    for r in rows:
        d[key(r)].append(r)
    return d


def quantization_pairs(rows):
    # Same activation and token geometry, different quantizers. Input events
    # precede EP routing. These are implementation contrasts, not isolated FLOPs.
    def key(r):
        c = r["case"]
        return tuple(
            c[k] for k in ("hidden_size", "inter_size", "num_experts", "num_tokens", "distribution")
        )

    def inputs(p):
        return {key(r): r["events"][0] for r in rows if r["case"]["precision"] == p}

    scalar, group = inputs("fp8"), inputs("fp8_block")
    if scalar.keys() != group.keys():
        raise ValueError("unmatched quantization controls")
    pairs = []
    for k, u in scalar.items():
        v = group[k]
        assert u[0] == v[0] == "input_quantization"
        pairs.append((v[1] - u[1], v[2] - u[2], 0.05 * mean([u[1], v[1]])))
    return directions({"fp8_block_vs_fp8": pairs})


def directions(pairs):
    return {
        k: dict(
            pairs=len(v),
            resolved=sum(abs(x) > t for x, y, t in v),
            correct=sum(abs(x) > t and x * y > 0 for x, y, t in v),
        )
        for k, v in pairs.items()
    }


def direction(rows):
    pairs = defaultdict(list)
    for r in rows:
        c = r["case"]
        if "pdl" in r:
            pairs["graph_vs_pdl_proxy"].append((*r["pdl"], 0.0))
        k = (c["precision"], c["hidden_size"], c["inter_size"], c["num_experts"])
        for label, condition in [
            ("skew", c["distribution"] == "skewed"),
            ("tokens", c["num_tokens"] == 1024),
        ]:
            if not condition:
                continue
            for u in rows:
                d = u["case"]
                if k != (d["precision"], d["hidden_size"], d["inter_size"], d["num_experts"]):
                    continue
                if label == "skew" and not (
                    d["distribution"] == "balanced" and c["num_tokens"] == d["num_tokens"]
                ):
                    continue
                if label == "tokens" and not (
                    d["num_tokens"] == 64 and c["distribution"] == d["distribution"]
                ):
                    continue
                if label == "skew" and r["signature"] != u["signature"]:
                    continue
                threshold = max(3.0, 0.05 * mean([r["time"], u["time"]]), 3 * r["mad"], 3 * u["mad"])
                pairs[label].append((r["time"] - u["time"], r["pred"] - u["pred"], threshold))
    return directions(pairs)


def metrics(rows):
    events = defaultdict(list)
    for r in rows:
        for kind, m, y in r["events"]:
            events[kind].append(abs(m - y))
    return {
        k: dict(n=len(v), absolute_us_p50_p90=np.percentile(v, [50, 90], axis=0).T.round(4).tolist())
        for k, v in events.items()
    }


def gate(data, limits):
    return data["p50_pct"] <= limits[0] and data["p90_pct"] <= limits[1]


def holdout_summary():
    """Small independent check for the main verification command."""
    check()
    result = {}
    for p, rows in groups(read_rows(RAW / "holdout.jsonl"), lambda r: r["case"]["precision"]).items():
        result[p] = summary([evaluate(("holdout", r)) for r in rows])
    report = json.loads(REPORT.read_text())["precision"]
    if result != {p: d["by_split"]["holdout"] for p, d in report.items()}:
        raise ValueError("independent holdout drift")
    return result


def build(jobs):
    m = check()
    historical = list(tasks())
    fresh = read_rows(RAW / "holdout.jsonl")

    def shape(c):
        return (c["hidden_size"], c["inter_size"])

    used = {shape(r["case"]) for _, r in historical}
    used.update(shape(r["case"]) for p in DTYPES for r in training(p))
    for group in ("flow", "tiles"):
        used.update(shape(r["case"]) for r in read_rows(RAW.parent / group / "probes.jsonl"))
    if used & {shape(r["case"]) for r in fresh}:
        raise ValueError("holdout leakage")
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        out = list(pool.map(evaluate, historical + [("holdout", r) for r in fresh], chunksize=24))
    results = {}
    for p, data in groups(out, lambda r: r["case"]["precision"]).items():
        splits = groups(data, lambda r: r["split"])
        hist = [r for r in data if r["split"] != "holdout"]
        full = summary(data)
        by_split = {k: summary(v) for k, v in splits.items()}
        limits = m["ceilings"][p]
        checks = {k: gate(v, limits) for k, v in by_split.items()}
        checks["all"] = gate(full, limits)
        counts = [r["counts"] for r in data]
        checks["parameters"] = max(counts) <= m["profile_parameter_target"]
        results[p] = dict(
            all=full,
            by_split=by_split,
            by_experts={k: summary(v) for k, v in groups(data, lambda r: r["case"]["num_experts"]).items()},
            by_signature={k: summary(v) for k, v in groups(data, lambda r: r["signature"]).items()},
            parameters=[min(counts), max(counts)],
            panel_events=metrics(hist),
            holdout_events=metrics(splits["holdout"]),
            direction=direction(splits["holdout"]),
            checks=checks,
            passed=all(checks.values()),
        )
    return dict(
        primitives=primitives(),
        cases=len(out),
        quantization=quantization_pairs(out[len(historical) :]),
        precision=results,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--jobs", type=int, default=8)
    cli.add_argument("--out", type=Path, default=REPORT)
    args = cli.parse_args()
    result = build(args.jobs)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print({p: d["passed"] for p, d in result["precision"].items()})
