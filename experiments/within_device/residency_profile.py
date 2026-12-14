"""Use only a copy capacity sweep and empty graph nodes for calibration."""

import json
from statistics import median

from moe_sim.calibration import read_rows
from moe_sim.calibration import evidence_digest
from .residency_probes import RAW, cases
from .transaction_profile import TARGET as BASE

TARGET = BASE.with_name("residency.json")


def calibrate():
    sweep = RAW / "r14_counters.jsonl"
    idle = RAW / "r17.jsonl"
    controls = read_rows(sweep)
    nodes = read_rows(idle)
    if [r["case"] for r in controls] != cases("r14") or [r["case"] for r in nodes] != cases("r17"):
        raise ValueError("incomplete calibration design")
    l2 = nodes[0]["result"]["l2_bytes"]
    points = []
    for r in controls:
        if r["metadata"]["ncu_cache_control"] != "none":
            raise ValueError("warm cache required")
        c = r["case"]
        payload = 2 * c["k"] * (sum(c["histogram"]) + len(c["histogram"]) * c["n"])
        points.append((payload / l2, r["metrics"]["dram__bytes_read.sum"] / payload))
    crossings = [
        x + (u - x) * (0.5 - y) / (v - y) for (x, y), (u, v) in zip(points, points[1:]) if y <= 0.5 < v
    ]
    (capacity,) = crossings
    groups = {}
    for row in nodes:
        c = row["case"]
        if c["mode"] == "idle":
            groups.setdefault((sum(c["histogram"]), c["n"]), {})[c["execution"]["repeats"]] = row["result"][
                "median_us"
            ]
    launch = median((times[1] - times[16]) / (1 - 1 / 16) for times in groups.values())
    return dict(
        schema=2,
        scope="fixed_bf16_sm100_residency",
        base_sha256=evidence_digest(BASE),
        evidence={str(f): evidence_digest(f) for f in (sweep, idle)},
        residency=dict(l2_fraction=capacity, graph_us=launch),
    )


if __name__ == "__main__":
    TARGET.write_text(json.dumps(calibrate(), indent=2) + "\n")
