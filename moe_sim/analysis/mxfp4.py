"""Read and score retained MXFP4×MXFP8 measurements."""

from collections import defaultdict
import gzip
import json
from math import isfinite
from statistics import median

from moe_sim.analysis.archive_replay import metrics, stage_measurements
from moe_sim.calibration.mxfp4 import local_workload
from moe_sim.kernel.production import LOCAL_EXPERT_BOUNDARY
from moe_sim.microarch import file_digest
from moe_sim.simulator.production import replay


def load_probe(path):
    if path.suffix == ".gz":
        with gzip.open(path, "rt", encoding="utf-8") as stream:
            return json.load(stream)
    return json.loads(path.read_text())


def timing(probe):
    value = probe["median_us"]
    samples = probe["samples_us"]
    if not samples or any(not isfinite(sample) or sample <= 0 for sample in samples) or value != median(samples):
        raise ValueError(f"invalid measured latency {value}")
    return value


def score_row(route, row, observed, profile, quantize=None):
    case = local_workload(route, row)
    trace = observed["trace"]
    estimate = replay(case, [row["histogram"]], [[stage["name"] for stage in trace]],
                      LOCAL_EXPERT_BOUNDARY, profile)
    if estimate["status"] != "estimated":
        raise ValueError(f"unsupported V4 validation workload {case}: {estimate['reason']}")
    if observed["protocol"] != "cuda_graph" or quantize is not None and quantize["protocol"] != "cuda_graph":
        raise ValueError("validation requires CUDA Graph measurements")
    measured = timing(observed)
    stages = stage_measurements([trace], LOCAL_EXPERT_BOUNDARY)
    return {"model": route["model"], "rank": row["rank"], "case": case, "histogram": row["histogram"],
            "distribution": row.get("distribution"), "measured_us": measured, "predicted_us": estimate["time_us"],
            "signed_error_pct": 100 * (estimate["time_us"] / measured - 1),
            "measured_projection_us": stages, "predicted_stages_us": estimate["stages_us"],
            "measured_quantize_us": timing(quantize) if quantize is not None else None,
            "predicted_quantize_us": estimate.get("input_quantization_us")}


def summarize(rows):
    operator = metrics([(row["measured_us"], row["predicted_us"]) for row in rows])
    return {
        "operator": operator,
        "projections": {stage: metrics([(row["measured_projection_us"][stage], row["predicted_stages_us"][stage])
                                        for row in rows]) for stage in ("w13", "w2")},
        "quantization": metrics([(row["measured_quantize_us"], row["predicted_quantize_us"])
                                 for row in rows if row["measured_quantize_us"] is not None]),
    }


def validate(profile_path, evidence):
    profile = load_probe(profile_path)
    local_paths = sorted(evidence.glob("local_*.json.gz"))
    ep8_paths = sorted(evidence.glob("ep8_rank_*.json.gz"))
    local, ep8 = [], []
    for path in local_paths:
        for group in load_probe(path):
            for row in group["rows"]:
                local.append(score_row(group["route"], row, row["routed_experts"], profile, row["quantize"]))
    for path in ep8_paths:
        group = load_probe(path)
        for row in group["rows"]:
            case = {"tokens_at_experts": row["gathered_tokens"], "histogram": row["histogram"], "rank": group["rank"]}
            ep8.append(score_row(group["route"], case, row["matched_local"], profile))
    if len(local) != 36 or len(ep8) != 16:
        raise ValueError(f"expected all 36 held-out and 16 EP8 matched-rank records, got {len(local)} and {len(ep8)}")
    groups = defaultdict(list)
    for row in local:
        groups[row["case"]["num_experts"]].append(row)
    baseline = summarize(local)
    p50, p90 = baseline["operator"]["p50_pct"], baseline["operator"]["p90_pct"]
    return {
        "scope": profile["scope"], "frozen_profile_sha256": file_digest(profile_path),
        "evidence_sha256": {path.name: file_digest(path) for path in [*local_paths, *ep8_paths]},
        "local": baseline, "by_experts": {str(e): summarize(group) for e, group in sorted(groups.items())},
        "matched_ep8_rank_local": summarize(ep8), "gate": {"p50_pct_lt": 15, "p90_pct_lt": 30,
                                                            "passed": p50 < 15 and p90 < 30},
        "rows": local, "ep8_rows": ep8,
    }
