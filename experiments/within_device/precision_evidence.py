"""Matched projection, storage, instruction and graph diagnostics."""

import json
from collections import defaultdict
from statistics import median

from moe_sim.analysis import scores
from moe_sim.analysis.archive_replay import stage_measurements
from moe_sim.calibration import evidence_digest, read_rows
from moe_sim.calibration.counters import METRICS, extract_counters
from moe_sim.engine.tiles import predict
from moe_sim.kernel.production import lower_kernels
from moe_sim.profiles import low_profiles

from . import flow_design, tiles_design
from .b200 import CALIBRATION
from .mx_counters import counter_pairs, wait_evidence
from .precision_design import MX, RAW, REPORT
from .precision_profile import audit, load_probe, mx_rows, spec, training_files


def graph_controls(model):
    results = []
    for r in read_rows(RAW / "control.jsonl"):
        if "pdl" not in r:
            continue
        on, off = r["pdl"]
        request = spec(r)
        a, b = [lower_kernels([s["name"] for s in q["trace"]], request["boundary"]) for q in (on, off)]
        if (
            a != b
            or not on["enable_pdl"]
            or off["enable_pdl"]
            or not all(q["comparable_output"] for q in (on, off))
            or a != lower_kernels(request["kernel_names"][0], request["boundary"])
        ):
            raise ValueError("mismatched PDL control")
        saved = median(off["samples_us"]) - median(on["samples_us"])
        result = predict(request, *model)
        modeled = sum(result["stages_us"].values()) - result["time_us"]
        results.append(
            {
                "id": r["case"]["id"],
                "precision": r["case"]["precision"],
                "tokens": r["case"]["num_tokens"],
                "pdl_on_us": median(on["samples_us"]),
                "pdl_off_us": median(off["samples_us"]),
                "pdl_saved_us": saved,
                "serial_minus_graph_us": modeled,
                "changed_aux_templates": [
                    s.kind
                    for s, x, y in zip(a, on["trace"], off["trace"], strict=True)
                    if x["name"] != y["name"]
                ],
            }
        )
    return results


def mma():
    path = CALIBRATION / "compact/fp8_mma.jsonl"
    groups = defaultdict(list)
    for r in read_rows(path):
        if not r["correct"] or r["group"] != 2:
            raise ValueError("invalid cluster MMA evidence")
        groups[r["m"], r["n"], r["k"], r["blocks"]].append(r)
    rows = []
    for (m, n, k, blocks), entries in groups.items():
        short, long = sorted(entries, key=lambda r: r["steps"])
        elapsed = median(long["samples_us"]) - median(short["samples_us"])
        flops = 2 * m * n * k * (blocks // 2) * (long["steps"] - short["steps"])
        rows.append({"m": m, "n": n, "k": k, "group": 2, "incremental_pflops": flops / elapsed / 1e9})
    return {"source": evidence_digest(path), "results": rows}


def tail_rows(p):
    for f in training_files(p):
        if p == MX and f.name.startswith("calibration_"):
            samples = (r for g in load_probe(f) for r in g["rows"])
            for r, raw in zip(mx_rows([f]), samples, strict=True):
                yield r, (r["case"]["num_tokens"], raw["distribution"])
        elif p == "nvfp4" and f.name.startswith("short_primitive_"):
            for r in read_rows(f):
                yield r, ("variable_tokens",)


def tail(p, model):
    groups = defaultdict(list)
    for r, layout in tail_rows(p):
        c = r["case"]
        result = predict(spec(r), *model)
        if result["time_us"] is None:
            continue
        w = next(a for a in result["routes"][0]["stages"] if a["stage"] == "w13")
        if not all(len(set(h)) == 1 for h in r["histograms"]):
            continue
        key = (
            layout,
            c["hidden_size"],
            c["inter_size"],
            c["num_experts"],
            c["topk"],
            w["kernel"],
            w["clusters"],
            w["tensor_instructions"],
        )
        measured = stage_measurements(r["cuda_traces"], r["route"]["boundary"])["w13"]
        groups[key].append((w["padded_rows"], measured, result["stages_us"]["w13"]))
    paired = []
    for values in groups.values():
        full = [x for x in values if not x[0]]
        if len(full) != 1:
            continue
        _, a, b = full[0]
        paired.extend((x - a, y - b) for pad, x, y in values if pad)
    if not paired:
        return {"pairs": 0}
    return {
        "pairs": len(paired),
        "measured_median_delta_us": median(x for x, _ in paired),
        "predicted_median_delta_us": median(y for _, y in paired),
        "positive_measured": sum(x > 0 for x, _ in paired),
        "same_direction": sum(x * y > 0 for x, y in paired),
        "median_absolute_delta_error_us": median(abs(x - y) for x, y in paired),
    }


def graph_length(mx=False):
    path = RAW / ("mx_graph.jsonl" if mx else "graph.jsonl")
    controls = {r["case"]["id"]: r for r in read_rows(RAW / ("mx_fresh.jsonl" if mx else "control.jsonl"))}
    rows = []
    for r in read_rows(path):
        c = r["case"]
        control = controls[c["id"]]
        names = spec(control)["kernel_names"][0]
        if c != control["case"] or r["pressure_bytes"] <= 132644864:
            raise ValueError("incompatible cache experiment")
        item = {
            "precision": c["precision"],
            "experts": c["num_experts"],
            "pressure_bytes": r["pressure_bytes"],
            "id": c["id"],
            "tokens": c["num_tokens"],
            "original_us": control["median_us"],
            "predicted_us": predict(spec(control), *low_profiles())["time_us"],
        }
        for repeats in ("1", "4"):
            q = r["samples"][repeats]
            if q["kernels"] != [names] * int(repeats):
                raise ValueError("changed kernel sequence")
            for state, samples in q["samples_us"].items():
                if len(samples) != 12 or min(samples) <= 0:
                    raise ValueError("invalid timing")
                item[f"{state}_{repeats}_us"] = median(samples)
        rows.append(item)
    if len(rows) != (24 if mx else 8):
        raise ValueError("missing graph length controls")
    return {"source": evidence_digest(path), "rows": rows}


def projection_counters(design, model):
    RAW = design.RAW
    probes = read_rows(RAW / "probes.jsonl")
    lookup = {x["case"]["id"]: x for x in probes}
    observations = extract_counters(read_rows(RAW / "counters.jsonl"), RAW / "counters.csv")
    checks = []
    for case, record in zip(design.cases("counters"), observations, strict=True):
        row = lookup[case["id"]]
        if record["case"] != case or any(row[k] != record[k] for k in ("histograms", "route")):
            raise ValueError("counter pair mismatch")
        result = predict(spec(row), *model)
        projections = [s for s in result["routes"][0]["stages"] if "tile" in s]
        for s, obs in zip(projections, record["projections"], strict=True):
            values = obs["metrics"]
            if obs["symbol"] != s["kernel"] or values[METRICS[2]] != s["tensor_instructions"]:
                raise ValueError("counter signature or instruction mismatch")
            checks.append((32 * values[METRICS[1]], s["sector_read_bytes"]))
    return {"matches": len(checks), "sector_error": scores(*zip(*checks))}


def timing_controls():
    """Check paired Graph timer protocols independently of calibration."""
    rows = read_rows(flow_design.RAW / "timing.jsonl")
    local = read_rows(flow_design.RAW / "local.jsonl")
    timings = defaultdict(list)
    for row, control in zip(rows, local, strict=True):
        if row["id"] != control["case"]["id"]:
            raise ValueError("unpaired timing control")
        for key, samples in row["samples_us"].items():
            timings[key].append(median(samples) - row["span_us"])
    events = json.loads((tiles_design.RAW / "events.json").read_text())
    return {
        "graph_minus_span_median_us": {k: median(v) for k, v in timings.items()},
        "event_median_us": {
            name: {n: {k: median(values) for k, values in sample.items()} for n, sample in series.items()}
            for name, series in events.items()
        },
    }


def evidence():
    model = low_profiles()
    files = sorted((CALIBRATION / "mxfp4/tail/counters").glob("counters_calibration_*.json"))
    counters = audit(model[0])
    if counters != json.loads((REPORT / "counters.json").read_text()):
        raise ValueError("counter report drift")
    return {
        "timing": timing_controls(),
        "tail_calibration": {p: tail(p, model) for p in ("nvfp4", MX)},
        "wait": wait_evidence([counter_pairs(path, model[0]) for path in files]),
        "storage_and_instruction_matches": len(counters),
        "flow": projection_counters(flow_design, model),
        "tiles": projection_counters(tiles_design, model),
        "l2_sector_bytes_vs_requested": scores(
            [x["measured_l2_read"] for x in counters], [x["l2_read"] for x in counters]
        ),
        "mma": mma(),
        "graph_controls": graph_controls(model),
        "graph_length": graph_length(),
        "mx_graph": graph_length(True),
    }


if __name__ == "__main__":
    result = evidence()
    (REPORT / "evidence.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result["tail_calibration"])
    print(
        [
            (r["precision"], r["tokens"], round(r["pdl_saved_us"], 2), round(r["serial_minus_graph_us"], 2))
            for r in result["graph_controls"]
        ]
    )
