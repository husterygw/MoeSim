"""Identify and validate exposed W13 tail wait on the observed MXFP4 template."""

from moe_sim.calibration.counters import METRICS, extract_counters
from moe_sim.calibration.mxfp4 import local_workload
from moe_sim.cli import read
from moe_sim.kernel.production import LOCAL_EXPERT_BOUNDARY, lower_kernels
from moe_sim.lowering.precision import locality_for, projection
from moe_sim.microarch import file_digest

COUNTERS = (
    *METRICS,
    "sm__ctas_launched.sum",
    "gpu__time_duration.sum",
    "smsp__warp_issue_stalled_barrier_per_warp_active.pct",
    "smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct",
)


def counter_pairs(path, profile):
    (group,) = read(path)
    results = []
    for row in extract_counters(group["rows"], path.with_suffix(".csv")):
        case = local_workload(group["route"], row)
        symbols = [stage["symbol"] for stage in row["projections"]] + ["moe::dev::finalize::finalizeKernel"]
        stages = lower_kernels(symbols, LOCAL_EXPERT_BOUNDARY)
        resources = profile["resources"]
        locality = locality_for(case, [row["histogram"]], resources)
        schedule = [
            (stage, *projection(case, row["histogram"], stage, resources, locality)) for stage in stages[:2]
        ]
        results.append(
            {
                "case": case,
                "rows_per_expert": row["histogram"][0],
                "projections": [
                    {
                        "stage": stage.kind,
                        "kernel": stage.symbol,
                        "clusters": work["clusters"],
                        **{name: observed["metrics"][name] for name in COUNTERS},
                    }
                    for (stage, _, work), observed in zip(schedule[:2], row["projections"], strict=True)
                ],
            }
        )
    return {
        "source": path.name,
        "cases_sha256": file_digest(path),
        "counters_sha256": file_digest(path.with_suffix(".csv")),
        "rows": results,
    }


def wait_evidence(counters):
    checks = []
    for result in counters:
        by_rows = {row["rows_per_expert"]: row["projections"][0] for row in result["rows"]}
        short, full = by_rows[24], by_rows[192]
        counts_match = all(short[key] == full[key] for key in ("kernel", "clusters", METRICS[2]))
        more_wait = short[COUNTERS[-1]] > full[COUNTERS[-1]]
        no_extra_reads = all(short[key] <= 1.05 * full[key] for key in METRICS[:2])
        checks.append(
            {
                "source": result["source"],
                "matched_signature_clusters_and_tensor": counts_match,
                "short_tail_scoreboard_pct": short[COUNTERS[-1]],
                "full_tile_scoreboard_pct": full[COUNTERS[-1]],
                "supports_extra_wait": counts_match and more_wait and no_extra_reads,
            }
        )
    return checks
