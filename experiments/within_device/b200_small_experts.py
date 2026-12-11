"""Score frozen B200 MoE predictions on small local expert groups."""

import argparse
from collections import Counter, defaultdict
from math import isfinite
from pathlib import Path

from experiments.within_device.b200 import PROFILE, REPORTS, VALIDATION
from moe_sim.analysis.archive_replay import (
    INDEPENDENT_ROUTE_GRAPHS, methods, metrics, needs_timing_recheck, stage_measurements,
)
from moe_sim.calibration import read_rows
from moe_sim.cli import emit, read
from moe_sim.microarch import file_digest
from moe_sim.simulator.production import replay
from moe_sim.workload.archive import small_expert_cases


def measurements(paths, manifest):
    rows = {}
    for path in paths:
        for row in read_rows(path):
            case = row["case"]
            key = case["id"]
            if key in rows or manifest.get(key) != case:
                raise ValueError(f"duplicate or unexpected measurement {key}")
            rows[key] = row
    return rows


def check_measurement(row):
    case = row["case"]
    key = case["id"]
    if (row["protocol"] != INDEPENDENT_ROUTE_GRAPHS or row["trace_protocol"] != "matching_cuda_graph_payload"
            or row["timing_evidence"] != "fresh_cuda_graph_samples"
            or row["route"]["vllm"] != "0.32.0" or "B200" not in row["device"]):
        raise ValueError(f"{key} requires fresh B200 vLLM 0.32 timings and a matching CUDA Graph trace")
    if not isfinite(row["median_us"]) or row["median_us"] <= 0:
        raise ValueError(f"{key} has an invalid measurement")
    if not row["histograms"] or len(row["histograms"]) != len(row["cuda_traces"]):
        raise ValueError(f"{key} requires one CUDA Graph trace per routing histogram")
    for hist in row["histograms"]:
        if (len(hist) != case["num_experts"] or sum(hist) != case["num_tokens"] * case["topk"]
                or any(count < 0 or count > case["num_tokens"] for count in hist)):
            raise ValueError(f"{key} did not conserve unique token/expert assignments")


def prediction_row(initial, recheck, profile):
    case = initial["case"]
    result = {"case": case, "measurement": initial["status"], "prediction": "unavailable"}
    if initial["status"] != "ok":
        return result | {"failure_phase": initial["phase"], "reason": initial["error"],
                         "route": initial.get("route")}
    check_measurement(initial)
    row = initial
    if recheck is not None:
        result["recheck_status"] = recheck["status"]
        result["initial_measured_us"] = initial["median_us"]
        if recheck["status"] == "ok":
            check_measurement(recheck)
            for field in ("histograms", "routing_seeds", "weight_seed", "routing_helper_sha256", "route"):
                if recheck[field] != initial[field]:
                    raise ValueError(f"recheck changed {field} for {case['id']}")
            row = recheck
        else:
            result["recheck_reason"] = recheck["error"]
    traces = row["cuda_traces"]
    names = [[event["name"] for event in trace] for trace in traces]
    boundary = row["route"]["boundary"]
    model = replay(case, row["histograms"], names, boundary, profile)
    result.update(prediction=model["status"], measured_us=row["median_us"], predicted_us=model["time_us"],
                  backend=methods(row), selected_backend=row["route"]["selected_backend"],
                  expert_class=row["route"]["expert_class"], boundary=boundary,
                  active_experts=[sum(count > 0 for count in hist) for hist in row["histograms"]],
                  trace_timing_disagreement=needs_timing_recheck(row),
                  measured_projection_us=stage_measurements(traces, boundary),
                  predicted_stage_us=model.get("stages_us", {}))
    if model["status"] == "estimated":
        result["signed_error_pct"] = 100 * (model["time_us"] / row["median_us"] - 1)
    else:
        result["reason"] = model["reason"]
    return result


def summarize(rows):
    measured = [row for row in rows if row["measurement"] == "ok"]
    modeled = [row for row in measured if row["prediction"] == "estimated"]
    small = [row for row in modeled if row["case"]["num_tokens"] <= 64]
    large = [row for row in modeled if row["case"]["num_tokens"] > 64]
    overall, small_error, large_error = (
        metrics([(row["measured_us"], row["predicted_us"]) for row in group])
        for group in (modeled, small, large)
    )
    stage_error = {
        stage: metrics([(row["measured_projection_us"][stage], row["predicted_stage_us"][stage])
                        for row in modeled if stage in row["measured_projection_us"]])
        for stage in ("w13", "w2")
    }
    return {
        "expected": len(rows), "measured": len(measured), "modeled": len(modeled),
        "measurement_coverage": len(measured) / len(rows), "prediction_coverage": len(modeled) / len(rows),
        "overall": overall, "small_tokens": small_error, "large_tokens": large_error,
        "profiled_projection_error": stage_error,
        "error_gate": bool(overall and overall["p50_pct"] <= 10 and overall["p90_pct"] <= 20),
        "backends": dict(Counter(row["expert_class"] for row in measured)),
        "measurement_failures": dict(Counter(row["failure_phase"] for row in rows if row["measurement"] != "ok")),
        "measurement_failure_reasons": dict(Counter(row["reason"] for row in rows if row["measurement"] != "ok")),
        "unsupported": dict(Counter(row["reason"] for row in measured if row["prediction"] != "estimated")),
    }


def evaluate(raw_paths, recheck_paths, profile_path):
    manifest = {case["id"]: case for case in small_expert_cases()}
    initial = measurements(raw_paths, manifest)
    if initial.keys() != manifest.keys():
        raise ValueError(f"need all {len(manifest)} planned cases, found {len(initial)}")
    flagged = {key for key, row in initial.items() if row["status"] == "ok" and needs_timing_recheck(row)}
    rechecks = measurements(recheck_paths, manifest)
    if flagged != rechecks.keys():
        raise ValueError(f"need exactly the {len(flagged)} timing rechecks, found {len(rechecks)}")

    profile = read(profile_path)
    rows = [prediction_row(initial[key], rechecks.get(key), profile) for key in manifest]
    groups = defaultdict(list)
    for row in rows:
        case = row["case"]
        groups[(case["num_experts"], case["precision"])].append(row)
    target = [row for row in rows if row["case"]["split"] == "small_expert_heldout"]
    by_experts = {experts: summarize([row for row in rows if row["case"]["num_experts"] == experts])
                  for experts in sorted({experts for experts, _ in groups})}
    worst = sorted((row for row in target if row["prediction"] == "estimated"),
                   key=lambda row: abs(row["signed_error_pct"]), reverse=True)[:12]
    summary = {
        "scope": "B200 vLLM 0.32 single-rank FlashInfer TRTLLM extrapolation at small expert counts",
        "frozen_profile_sha256": file_digest(profile_path),
        "raw_sha256": {path.name: file_digest(path) for path in [*raw_paths, *recheck_paths]},
        "timing_rechecks": {"requested": len(flagged), "successful": sum(row["status"] == "ok" for row in rechecks.values()),
                            "remaining_trace_disagreements": sum(row.get("trace_timing_disagreement", False)
                                                                 for row in rows)},
        "target": summarize(target), "by_num_experts": by_experts,
        "groups": [dict(num_experts=experts, precision=precision, **summarize(group))
                   for (experts, precision), group in sorted(groups.items())],
        "worst_cases": worst,
    }
    return summary, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, nargs="+")
    parser.add_argument("--rechecks", type=Path, nargs="+")
    parser.add_argument("--profile", type=Path, default=PROFILE)
    parser.add_argument("--summary", type=Path, default=REPORTS / "b200_small_experts.json")
    parser.add_argument("--details", type=Path, required=True)
    args = parser.parse_args()
    data = VALIDATION / "small_experts"
    raw = args.raw or sorted(data.glob("measurements_*.jsonl.gz"))
    rechecks = args.rechecks or sorted(data.glob("rechecks_*.jsonl.gz"))
    summary, rows = evaluate(raw, rechecks, args.profile)
    emit({"frozen_profile_sha256": summary["frozen_profile_sha256"], "rows": rows}, args.details)
    emit(summary, args.summary)


if __name__ == "__main__":
    main()
