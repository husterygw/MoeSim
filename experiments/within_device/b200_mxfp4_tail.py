"""Identify and validate exposed W13 tail wait on the observed MXFP4 template."""

import argparse
from pathlib import Path

from experiments.within_device.b200 import MXFP4_CALIBRATION, PRODUCTION, REPORTS, VALIDATION, V4_EVIDENCE
from moe_sim.analysis.mxfp4 import load_probe, score_row, summarize, validate
from moe_sim.calibration.counters import METRICS, extract_counters
from moe_sim.calibration.mxfp4 import PRIMITIVE_GEOMETRIES, fit_tail, local_workload
from moe_sim.cli import emit, read
from moe_sim.kernel.production import LOCAL_EXPERT_BOUNDARY
from moe_sim.microarch import file_digest
from moe_sim.simulator.production import replay, trace_services


TAIL_DIRS = {
    "calibration": MXFP4_CALIBRATION / "tail",
    "diagnostic": PRODUCTION / "diagnostics/mxfp4_tail",
    "holdout": VALIDATION / "mxfp4/tail",
}
COUNTERS = (
    *METRICS,
    "sm__ctas_launched.sum", "gpu__time_duration.sum",
    "smsp__warp_issue_stalled_barrier_per_warp_active.pct",
    "smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct",
)


def observed_rows(paths, split):
    seen = set()
    for path in paths:
        for group in load_probe(path):
            route = group["route"]
            if route["split"] != f"mxfp4_tail_{split}":
                raise ValueError(f"{path} has the wrong tail split")
            for row in group["rows"]:
                case = local_workload(route, row)
                key = (*case.values(), tuple(row["histogram"]), row["distribution"])
                if key in seen or len(set(row["histogram"])) != 1:
                    raise ValueError(f"{path} contains duplicate or unequal expert counts")
                seen.add(key)
                yield route, row


def measures(paths, split, profile):
    results = []
    for route, row in observed_rows(paths, split):
        probe = row["routed_experts"]
        scored = score_row(route, row, probe, profile)
        names = [event["name"] for event in probe["trace"]]
        model = replay(scored["case"], [row["histogram"]], [names], LOCAL_EXPERT_BOUNDARY, profile, include_plan=True)
        w13 = next(stage for stage in model["kernel_plan"][0] if stage["stage"] == "w13")
        results.append(scored | {"w13_kernel": w13["kernel"], "w13_tile": w13["tile"],
                                 "w13_clusters": w13["clusters"],
                                 "empty_row_k_steps_per_cluster_slot": w13.get("empty_row_k_steps_per_cluster_slot")})
    return results


def counter_pairs(path, profile):
    group, = read(path)
    results = []
    for row in extract_counters(group["rows"], path.with_suffix(".csv")):
        case = local_workload(group["route"], row)
        symbols = [stage["symbol"] for stage in row["projections"]] + ["moe::dev::finalize::finalizeKernel"]
        schedule, = trace_services(case, [row["histogram"]], [symbols], LOCAL_EXPERT_BOUNDARY, profile["resources"])
        results.append({
            "case": case, "rows_per_expert": row["histogram"][0],
            "projections": [
                {"stage": stage.kind, "kernel": stage.symbol, "clusters": work["clusters"],
                 **{name: observed["metrics"][name] for name in COUNTERS}}
                for (stage, _, work), observed in zip(schedule[:2], row["projections"], strict=True)
            ],
        })
    return {"source": path.name, "cases_sha256": file_digest(path),
            "counters_sha256": file_digest(path.with_suffix(".csv")), "rows": results}


def wait_evidence(counters):
    checks = []
    for result in counters:
        by_rows = {row["rows_per_expert"]: row["projections"][0] for row in result["rows"]}
        short, full = by_rows[24], by_rows[192]
        counts_match = all(short[key] == full[key] for key in ("kernel", "clusters", METRICS[2]))
        more_wait = short[COUNTERS[-1]] > full[COUNTERS[-1]]
        no_extra_reads = all(short[key] <= 1.05 * full[key] for key in METRICS[:2])
        checks.append({"source": result["source"], "matched_signature_clusters_and_tensor": counts_match,
                       "short_tail_scoreboard_pct": short[COUNTERS[-1]], "full_tile_scoreboard_pct": full[COUNTERS[-1]],
                       "supports_extra_wait": counts_match and more_wait and no_extra_reads})
    return checks


def paired_scores(base, candidate):
    affected = [i for i, row in enumerate(base) if row["empty_row_k_steps_per_cluster_slot"] is not None]
    return {
        "baseline": summarize(base), "candidate": summarize(candidate),
        "matched_wide_w13_rows": len(affected),
        "wide_w13_only": {
            "baseline": summarize([base[i] for i in affected]),
            "candidate": summarize([candidate[i] for i in affected]),
        } if affected else None,
    }


def passes(operator):
    return operator["p50_pct"] < 15 and operator["p90_pct"] < 30


def compare(base_path, candidate_path, dataset=None):
    profile = read(base_path)
    if "mxfp4_w13_tail" in profile:
        raise ValueError("expected the MXFP4 profile before tail calibration")
    folders = TAIL_DIRS if dataset is None else dict.fromkeys(TAIL_DIRS, dataset)
    paths = {split: sorted(folder.glob(f"{split}_*.json.gz")) for split, folder in folders.items()}
    counter_paths = [path for split in ("calibration", "diagnostic")
                     for path in sorted((folders[split] / "counters").glob(f"counters_{split}_*.json"))]
    counters = [counter_pairs(path, profile) for path in counter_paths]
    checks = wait_evidence(counters)
    supported = [check for check in checks
                 if check["source"].startswith("counters_calibration_") and check["supports_extra_wait"]]
    calibration = measures(paths["calibration"], "calibration", profile)
    if {(row["case"]["hidden_size"], row["case"]["inter_size"]) for row in calibration} != set(PRIMITIVE_GEOMETRIES):
        raise ValueError("expected the three independent calibration geometries")
    diagnostic = measures(paths["diagnostic"], "diagnostic", profile)
    holdout = measures(paths["holdout"], "holdout", profile)
    if (len(diagnostic), len(holdout)) != (16, 48):
        raise ValueError("incomplete tail diagnosis or blind validation")
    report = {"baseline_profile_sha256": file_digest(base_path), "counter_checks": checks, "counters": counters,
              "diagnostic_rows": diagnostic}
    if len(supported) < 3:
        return report | {"promote": False, "reason": "insufficient matched evidence for additional tail wait"}, None

    tail = fit_tail(calibration)
    tail.update(base_profile_sha256=file_digest(base_path),
                calibration_sha256={path.name: file_digest(path) for path in paths["calibration"]},
                counter_sha256={row["source"]: row["counters_sha256"] for row in counters
                                if row["source"].startswith("counters_calibration_")})
    candidate = profile | {"mxfp4_w13_tail": tail}
    emit(candidate, candidate_path)
    old = validate(base_path, V4_EVIDENCE)
    new = validate(candidate_path, V4_EVIDENCE)
    candidate_diagnostic = measures(paths["diagnostic"], "diagnostic", candidate)
    candidate_holdout = measures(paths["holdout"], "holdout", candidate)
    ep8_before, ep8_after = (result["matched_ep8_rank_local"] for result in (old, new))
    improved = ep8_after["projections"]["w13"]["p90_pct"] < ep8_before["projections"]["w13"]["p90_pct"]
    holdout_scores = paired_scores(holdout, candidate_holdout)
    groups_preserved = all(not passes(group["operator"]) or passes(new["by_experts"][experts]["operator"])
                           for experts, group in old["by_experts"].items())
    gate = {"existing_local": new["gate"]["passed"], "existing_expert_groups_preserved": groups_preserved,
            "ep8_local": passes(ep8_after["operator"]),
            "ep8_w13_p90_improved": improved, "new_holdout": passes(holdout_scores["candidate"]["operator"])}
    return report | {
        "candidate_profile_sha256": file_digest(candidate_path), "tail": tail,
        "diagnostic": paired_scores(diagnostic, candidate_diagnostic), "holdout": holdout_scores,
        "existing_local": {"baseline": old["local"], "candidate": new["local"]},
        "ep8": {"baseline": ep8_before, "candidate": ep8_after}, "ep8_candidate_rows": new["ep8_rows"],
        "candidate_holdout_rows": candidate_holdout, "gate": gate, "promote": all(gate.values()),
    }, new


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, help="optional directory containing all three tail splits")
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=REPORTS / "b200_mxfp4_tail.json")
    args = parser.parse_args()
    report, _ = compare(args.base, args.candidate, args.dataset)
    emit(report, args.out)


if __name__ == "__main__":
    main()
