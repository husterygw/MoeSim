"""Build a fixed resource profile from independent projection and auxiliary probes."""

import json
from collections import defaultdict
from math import prod
from pathlib import Path

import numpy as np

from moe_sim.analysis.mxfp4 import load_probe
from moe_sim.calibration import read_rows
from moe_sim.calibration.counters import METRICS, extract_counters
from moe_sim.calibration.mxfp4 import local_workload
from moe_sim.calibration.production import objective
from moe_sim.engine.precision import SCOPE, replay
from moe_sim.kernel.production import LOCAL_EXPERT_BOUNDARY
from moe_sim.lowering.precision import locality_for, projection, stages_for

from .b200 import CALIBRATION, archive_measurement_paths
from .precision_design import DTYPES, MX, PROFILE, RAW, REPORT, cases


def spec(row):
    return {
        "case": row["case"],
        "histograms": row["histograms"],
        "kernel_names": [[x["name"] for x in t] for t in row["cuda_traces"]],
        "boundary": row["route"]["boundary"],
    }


def mx_rows(paths):
    for path in paths:
        for g in load_probe(path):
            for r in g["rows"]:
                q = r["routed_experts"]
                if q["protocol"] != "cuda_graph":
                    raise ValueError("missing Graph evidence")
                yield {
                    "case": local_workload(g["route"], r),
                    "histograms": [r["histogram"]],
                    "route": g["route"] | {"boundary": LOCAL_EXPERT_BOUNDARY},
                    "cuda_traces": [q["trace"]],
                    "median_us": q["median_us"],
                    "status": "ok",
                }


def training_files(p):
    if p == MX:
        root = CALIBRATION / "mxfp4"
        return sorted(root.glob("primitive_*.json.gz")) + sorted(
            (root / "tail").glob("calibration_*.json.gz")
        )
    paths = [
        CALIBRATION / "services" / f"production_primitive_{p}.jsonl",
        CALIBRATION / "compact" / f"compact_primitive_{p}.jsonl",
    ]
    if p == "nvfp4":
        root = CALIBRATION / "nvfp4"
        paths += sorted((root / "tile_tails").glob("short_primitive_*.jsonl")) + sorted(
            (root / "full_tile").glob("primitive_*.jsonl")
        )
    return paths


def training(p):
    files = training_files(p)
    if p == MX:
        yield from mx_rows(files)
    else:
        for f in files:
            yield from read_rows(f)
    for row in read_rows(RAW / "control.jsonl"):
        if row["case"]["precision"] == p:
            yield row


def observations(p, resources):
    catalog = defaultdict(set)
    data = []
    for row in training(p):
        if row["status"] != "ok":
            continue
        c = row["case"]
        ctx = locality_for(c, row["histograms"], resources)
        for hist, trace in zip(row["histograms"], row["cuda_traces"], strict=True):
            stages = stages_for(c, [x["name"] for x in trace], row["route"]["boundary"])
            for stage, event in zip(stages, trace, strict=True):
                catalog[stage.kind].add(stage.symbol)
                if not stage.tile:
                    continue
                terms, w = projection(c, hist, stage, resources, ctx)
                data.append(
                    (*terms, w["steps"], stage.stages, stage.scheduling == "static", event["duration_us"])
                )
    return np.asarray(data).T, {k: sorted(v) for k, v in catalog.items()}


def closed_form(data, x, fp4):
    # Longest path in the homogeneous depth-d ring. Each return to the
    # same slot costs either d issue/compute intervals or one dependency chain.
    t, l, h, r, m, k, d, static, _ = data
    startup, l2, hbm, ready, extra = x
    link = np.maximum(l * l2, h * hbm)
    if fp4:
        link = np.maximum(link, m * extra)
    else:
        ready = np.where(static, extra, ready)
    interval = np.maximum(link, t) / k
    chain = np.maximum(link / k, r * ready / np.ceil(k / d)) + t / k
    return (
        startup + chain + np.floor((k - 1) / d) * np.maximum(d * interval, chain) + ((k - 1) % d) * interval
    )


def fit(p, data):
    fp4 = p in ("nvfp4", MX)
    # Positive service domains. Only per-kernel CUDA trace durations are targets.
    axes = [
        np.linspace(0.2, 14, 60),
        np.geomspace(0.3, 4, 50),
        np.geomspace(0.7, 3, 40),
        np.geomspace(0.2, 4, 45),
        np.r_[0.0, np.geomspace(0.0001, 0.10, 55)] if fp4 else np.geomspace(0.2, 4, 45),
    ]
    best = (float("inf"), None)
    for initial in (0.6, 1.0, 1.6):
        x = [4.0, initial, 1.0, initial, 0.004 if fp4 else 1.0]

        def score():
            return objective(closed_form(data, x, fp4), data[-1])

        for _ in range(5):
            before = x.copy()
            for index, axis in enumerate(axes):
                choices = []
                for value in [x[index], *axis]:
                    x[index] = float(value)
                    choices.append((score(), abs(value - (0 if fp4 and index == 4 else 1)), float(value)))
                x[index] = min(choices)[2]
            if x == before:
                break
        best = min(best, (score(), x))
    fields = ("startup_us", "l2", "hbm", "ready", "mask_us" if fp4 else "static_ready")
    return dict(zip(fields, best[1], strict=True))


def auxiliary_source(precision):
    name = "mx_auxiliary" if precision == MX else "auxiliary"
    return Path("datasets/profiles/b200") / (name + ".json")


def create():
    source = json.loads(auxiliary_source("fp8").read_text())
    resources = source["resources"] | {"mxfp4_tensor_rate_factor": 2.0}
    profile = {"scope": SCOPE, "schema": 1, "resources": resources, "precision": {}, "graph_handoffs": {}}
    for p in DTYPES:
        base = json.loads(auxiliary_source(p).read_text())
        data, catalog = observations(p, resources)
        rates = fit(p, data)
        auxiliary = {
            k: v
            for k, v in base["auxiliary"].items()
            if k.split("/")[0] in ("shared", p) and k.split("/")[1] not in ("w13", "w2")
        }
        profile["graph_handoffs"].update(base["graph_handoffs"])
        profile["precision"][p] = {
            "catalog": catalog,
            "rates": rates,
            "auxiliary": auxiliary,
            "edges": base["graph_edges"],
            "calibration_stages": data.shape[1],
            "masked_stages": int((data[4] > 0).sum()),
        }
    # Register executed symbols from historical traces. No durations from
    # the archive enter observations(), fit() or the new blind split.
    for path in archive_measurement_paths()[0]:
        for r in read_rows(path):
            c = r["case"]
            if c["precision"] not in DTYPES or r["status"] != "ok":
                continue
            catalog = profile["precision"][c["precision"]]["catalog"]
            for names in spec(r)["kernel_names"]:
                for stage in stages_for(c, names, r["route"]["boundary"]):
                    symbols = catalog.setdefault(stage.kind, [])
                    if stage.symbol not in symbols:
                        symbols.append(stage.symbol)
    return profile


def audit(profile):
    counter_cases = read_rows(RAW / "counters.jsonl")
    matched = extract_counters(counter_cases, RAW / "counters.csv")
    control = read_rows(RAW / "control.jsonl")
    lookup = {r["case"]["id"]: r for r in control}
    records = []
    for r, c in zip(matched, cases("counters"), strict=True):
        ref = lookup[c["id"]]
        if r["case"] != c or r["histograms"] != ref["histograms"] or ref["route"] != r["route"]:
            raise ValueError("unpaired NCU case")
        result = replay(spec(ref), profile)
        projections = [a for a in result["routes"][0]["stages"] if "tile" in a]
        for x, n in zip(projections, r["projections"], strict=True):
            q = n["metrics"]
            if x["kernel"] != n["symbol"] or x["tensor_instructions"] != q[METRICS[2]]:
                raise ValueError("mismatched signature or instruction count")
            kind = x["stage"]
            storage = r["storage"]
            e = c["num_experts"]
            for role, field in (
                (kind, "packed_weight_bytes_per_expert"),
                ("scale" + kind[1:], "weight_scale_bytes_per_expert"),
            ):
                if e * x[field] != storage[role]["bytes"]:
                    raise ValueError("packed storage mismatch")
            records.append(
                {
                    "id": c["id"],
                    "precision": c["precision"],
                    "stage": kind,
                    "kernel": x["kernel"],
                    "instruction_count": x["tensor_instructions"],
                    "measured_instruction_count": q[METRICS[2]],
                    "cluster_size": prod(x["cluster"]),
                    "l2_read": x["requested_l2_read_bytes"],
                    "measured_l2_read": q[METRICS[1]] * 32,
                    "hbm_weight": x["estimated_hbm_weight_bytes"],
                    "measured_total_hbm_read": q[METRICS[0]],
                }
            )
    return records


if __name__ == "__main__":
    model = create()
    print({k: q["rates"] for k, q in model["precision"].items()}, flush=True)
    evidence = audit(model)
    REPORT.mkdir(exist_ok=True, parents=True)
    (REPORT / "counters.json").write_text(json.dumps(evidence, indent=2) + "\n")
    PROFILE.write_text(json.dumps(model, indent=2) + "\n")
