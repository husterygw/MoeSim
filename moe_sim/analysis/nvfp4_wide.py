"""Blind validation of the narrow-scope NVFP4 W13 correction."""

from collections import defaultdict

from moe_sim.analysis.archive_replay import INDEPENDENT_ROUTE_GRAPHS, metrics, stage_measurements
from moe_sim.kernel.production import UnsupportedKernel, lower_kernels
from moe_sim.simulator.production import is_nvfp4_wide, replay
from moe_sim.workload.archive import wide_cases


def validate_wide(rows, original, candidate, *, suite="wide_heldout"):
    manifest = {case["id"]: case for case in wide_cases(suite)}
    seen = set()
    stats = defaultdict(list)
    details = []
    for row in rows:
        case = row["case"]
        key = case["id"]
        if case != manifest.get(key) or key in seen:
            raise ValueError(f"unexpected or repeated blind case {key}")
        seen.add(key)
        if row["status"] != "ok" or row.get("trace_protocol") != "matching_cuda_graph_payload":
            details.append({"case": case, "status": row["status"], "reason": row.get("error")})
            continue
        if suite in {"routing_heldout", "routing_reserve"} and row.get("protocol") != INDEPENDENT_ROUTE_GRAPHS:
            raise ValueError(f"blind case {key} requires independent CUDA Graphs per routing seed")
        traces = row["cuda_traces"]
        boundary = row["route"]["boundary"]
        names = [[e["name"] for e in trace] for trace in traces]
        # Use the controlled subgroup only when every timed route uses the same wide mechanism.
        try:
            targets = [any(is_nvfp4_wide(case, stage) for stage in lower_kernels(trace, boundary)) for trace in names]
        except UnsupportedKernel as exc:
            details.append({"case": case, "status": "unsupported", "reason": str(exc)})
            continue
        group = ("experts_le64" if case["num_experts"] <= 64 else "experts_gt64") if all(targets) else "other"
        a = replay(case, row["histograms"], names, boundary, original)
        b = replay(case, row["histograms"], names, boundary, candidate)
        phases = stage_measurements(traces, boundary)
        item = {"case": case, "group": group, "wide_routes": sum(targets), "actual_us": row["median_us"],
                "actual_graph_stages_us": phases, "original": a, "candidate": b}
        stats[group].append(item)
        details.append(item)
    if seen != set(manifest):
        raise ValueError(f"blind run must account for {len(manifest)} cases, got {len(seen)}")

    def compare(group):
        result = {}
        for profile in ("original", "candidate"):
            supported = [row for row in group if row[profile]["status"] == "estimated"]
            result[profile] = {
                "coverage": len(supported),
                "operator": metrics([(row["actual_us"], row[profile]["time_us"]) for row in supported]),
                "w13": metrics([(row["actual_graph_stages_us"]["w13"], row[profile]["stages_us"]["w13"])
                                for row in supported if "w13" in row["actual_graph_stages_us"]]),
            }
        return result

    wide = stats["experts_le64"] + stats["experts_gt64"]
    totals = compare(wide)
    accuracy = totals["candidate"]["operator"]
    accepted = (len(stats["experts_le64"]) >= 24 and len(stats["experts_gt64"]) >= 24
                and totals["candidate"]["coverage"] == len(wide)
                and accuracy is not None and accuracy["p50_pct"] <= 10 and accuracy["p90_pct"] <= 20)
    return {"accounted": len(seen), "wide_cases": len(wide), "accuracy_gate": accepted,
            "wide": totals, "groups": {key: compare(value) for key, value in stats.items()}, "rows": details}
