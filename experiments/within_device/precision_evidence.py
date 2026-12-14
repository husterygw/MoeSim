"""Matched projection, storage, instruction and graph diagnostics."""

import json
from collections import defaultdict
from copy import deepcopy
from statistics import median

from moe_sim.analysis import scores
from moe_sim.analysis.archive_replay import stage_measurements
from moe_sim.calibration import read_rows
from moe_sim.engine.precision_catalog import extended_profile, replay
from moe_sim.kernel.production import lower_kernels
from moe_sim.microarch import file_digest

from .b200 import CALIBRATION
from .mx_counters import counter_pairs, wait_evidence
from .precision_design import MX, RAW, REPORT
from .precision_extension import check_extension
from .precision_profile import audit, load_probe, mx_rows, spec, training_files


def graph_controls(model):
    results = []
    serial = deepcopy(model)
    for policy in serial["precision"].values():
        policy["edges"] = {}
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
        modeled = replay(request, serial)["time_us"] - replay(request, model)["time_us"]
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
    return {"source": file_digest(path), "results": rows}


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
        result = replay(spec(r), model)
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
            "predicted_us": replay(spec(control), extended_profile())["time_us"],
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
    return {"source": file_digest(path), "rows": rows}


def evidence():
    model = extended_profile()
    extension = check_extension()
    files = sorted((CALIBRATION / "mxfp4/tail/counters").glob("counters_calibration_*.json"))
    counters = audit(model)
    if counters != json.loads((REPORT / "counters.json").read_text()):
        raise ValueError("counter report drift")
    return {
        "tail_calibration": {p: tail(p, model) for p in ("nvfp4", MX)},
        "wait": wait_evidence([counter_pairs(path, model) for path in files]),
        "storage_and_instruction_matches": len(counters),
        "mx_additional_instruction_matches": len(extension["evidence"]),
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
