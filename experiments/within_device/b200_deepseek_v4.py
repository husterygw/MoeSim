"""Summarize the retained single-rank and distributed DeepSeek V4 probes."""

import argparse
from pathlib import Path
from statistics import median

from experiments.within_device.b200 import REPORTS, V4_EVIDENCE, V4_ROUTE_AUDIT
from moe_sim.analysis.mxfp4 import load_probe, timing
from moe_sim.cli import emit, read
from moe_sim.microarch import file_digest


EXPECTED = {("DeepSeek-V4-Flash", 64): 4, ("DeepSeek-V4-Pro", 64): 6, ("DeepSeek-V4-Flash", 8): 32}
TOKENS = (1, 16, 64, 256, 1024, 4096)


def projections(probe):
    stages = [event for event in probe["trace"] if event["name"].startswith("bmm_")]
    if len(stages) != 2 or any("MxE2m1" not in event["name"] for event in stages):
        raise ValueError("expected one MXFP4 W13 and one MXFP4 W2 in the CUDA trace")
    return {name: {"kernel": event["name"], "trace_us": event["duration_us"]}
            for name, event in zip(("w13", "w2"), stages, strict=True)}


def local_auxiliary_trace(probe):
    return {
        "expert_preparation_trace_us": sum(event["duration_us"] for event in probe["trace"]
                                           if "routing" in event["name"].lower()),
        "weighted_finalize_trace_us": sum(event["duration_us"] for event in probe["trace"]
                                          if "finalize" in event["name"].lower()),
    }


def local_report(result):
    route, rows = result["route"], result["rows"]
    key = (route["model"], route["parallel"]["ep_size"])
    experts = EXPECTED[key]
    expected_cases = {(tokens, distribution) for tokens in TOKENS for distribution in ("balanced", "skewed")}
    if len(rows) != len(expected_cases) or {(row["tokens_at_experts"], row["distribution"])
                                           for row in rows} != expected_cases or route["local_experts"] != experts:
        raise ValueError(f"incomplete local measurements for {key}")
    if route["rank_offset_check"]["partial_sum_relative_l2"] >= 0.01:
        raise ValueError(f"partial output check failed for {key}")
    values = []
    for row in rows:
        hist = row["histogram"]
        tokens = row["tokens_at_experts"]
        if len(hist) != experts or sum(hist) != row["local_assignments"] or sum(hist) != 2 * tokens:
            raise ValueError(f"invalid local routing histogram for {key}, T={tokens}")
        quantize = row["quantize"]
        routed = row["routed_experts"]
        values.append({
            "tokens_at_experts": tokens, "distribution": row["distribution"], "histogram": hist,
            "quantize_us": timing(quantize), "quantize_protocol": quantize["protocol"],
            "routed_experts_us": timing(routed), "routed_experts_protocol": routed["protocol"],
            **local_auxiliary_trace(routed),
            **projections(routed),
        })
    return {"route": route, "rows": values}


def ep8_report(paths):
    ranks = [load_probe(path) for path in paths]
    if [row["rank"] for row in ranks] != list(range(8)):
        raise ValueError("EP8 validation requires eight distinct ranks")
    result = []
    for tokens in (8, 128):
        group = []
        for rank in ranks:
            row, = (row for row in rank["rows"] if row["input_tokens_per_rank"] == tokens)
            if row["gathered_tokens"] != 8 * tokens or len(row["histogram"]) != 32:
                raise ValueError("unexpected EP8 dispatch geometry")
            if row["local_assignments"] != sum(row["histogram"]):
                raise ValueError("invalid EP8 local routing histogram")
            distributed, local = row["distributed"], row["matched_local"]
            dist_kernels, local_kernels = projections(distributed), projections(local)
            if any(dist_kernels[key]["kernel"] != local_kernels[key]["kernel"] for key in ("w13", "w2")):
                raise ValueError("EP8 and matched local projection kernels differ")
            names = [event["name"] for event in distributed["trace"]]
            if not any("AllGather" in name for name in names) or not any("ReduceScatter" in name for name in names):
                raise ValueError("EP8 trace lacks the expected NCCL dispatch and combine")
            group.append({
                "rank": rank["rank"], "local_assignments": row["local_assignments"],
                "distributed_us": timing(distributed), "distributed_protocol": distributed["protocol"],
                "matched_local_us": timing(local), "matched_local_protocol": local["protocol"],
                "dispatch_us": timing(row["collectives"]["dispatch"]) if row["collectives"] else None,
                "combine_us": timing(row["collectives"]["combine_into_output"]) if row["collectives"] else None,
                "local_w13_w2_cuda_trace": local_kernels,
            })
        if sum(row["local_assignments"] for row in group) != 8 * tokens * 6:
            raise ValueError("EP8 does not conserve routed expert assignments")
        dispatch = [row["dispatch_us"] for row in group if row["dispatch_us"] is not None]
        combine = [row["combine_us"] for row in group if row["combine_us"] is not None]
        result.append({"input_tokens_per_rank": tokens,
                       "max_rank_median_distributed_us": max(row["distributed_us"] for row in group),
                       "max_rank_median_local_us": max(row["matched_local_us"] for row in group),
                       "median_rank_dispatch_us": median(dispatch) if dispatch else None,
                       "median_rank_combine_us": median(combine) if combine else None,
                       "ranks": group})
    return {"prepare_finalize": ranks[0]["route"]["prepare_finalize"], "cases": result}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, help="directory with local and EP8 measurements")
    parser.add_argument("--audit", type=Path, help="vLLM route audit JSON")
    parser.add_argument("--out", type=Path, default=REPORTS / "b200_deepseek_v4.json")
    args = parser.parse_args()
    data = args.raw_dir or V4_EVIDENCE
    audit_path = args.audit
    if audit_path is None:
        audit_path = data / "audit.json" if args.raw_dir is not None else V4_ROUTE_AUDIT
    local_paths = sorted(data.glob("local_*.json.gz"))
    ep8_paths = sorted(data.glob("ep8_rank_*.json.gz"))
    route_audit = read(audit_path)
    local = [local_report(result) for path in local_paths for result in load_probe(path)]
    observed = {(group["route"]["model"], group["route"]["parallel"]["ep_size"]): group["route"]["local_experts"]
                for group in local}
    if len(local) != len(EXPECTED) or observed != EXPECTED:
        raise ValueError("missing a DeepSeek V4 local expert configuration")
    emit({"route_audit": route_audit, "local": local, "ep8": ep8_report(ep8_paths),
          "raw_sha256": {path.name: file_digest(path) for path in [audit_path, *local_paths, *ep8_paths]}}, args.out)


if __name__ == "__main__":
    main()
