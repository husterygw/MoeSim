"""Replay the B200 production workloads with B300's nominal device resources."""

import argparse
from collections import defaultdict
from pathlib import Path
from statistics import median

import numpy as np

from experiments.within_device.b200 import PROFILE, ROOT, archive_measurement_paths
from moe_sim.analysis.archive_replay import timing_rechecks
from moe_sim.calibration import read_rows
from moe_sim.cli import emit, read
from moe_sim.microarch import file_digest
from moe_sim.migration import replay_target
from moe_sim.workload.archive import COUNTS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    profile = read(PROFILE)
    target = read(ROOT / "configs/devices/b300.json")
    paths, recheck_paths = archive_measurement_paths()
    cases = {}
    for path in paths:
        for row in read_rows(path):
            case_id = row["case"]["id"]
            if case_id in cases:
                raise ValueError(f"duplicate measurement {case_id}")
            cases[case_id] = row
    replacements, _ = timing_rechecks(cases, recheck_paths)
    cases.update(replacements)

    deltas = defaultdict(list)
    assumptions = None
    for case_id, row in cases.items():
        if row["status"] != "ok":
            raise ValueError(f"missing the B200 trace for {case_id}")
        spec = {"case": row["case"], "histograms": row["histograms"], "boundary": row["route"]["boundary"],
                "kernel_names": [[event["name"] for event in trace] for trace in row["cuda_traces"]]}
        prediction = replay_target(spec, profile, target)
        if prediction["status"] != "conditional_transfer":
            raise ValueError(f"unsupported B200/B300 replay for {case_id}")
        assumptions = prediction["assumptions"]
        delta = 100 * (prediction["target"]["time_us"] / prediction["source"]["time_us"] - 1)
        deltas[row["case"]["precision"]].append(delta)

    if {precision: len(values) for precision, values in deltas.items()} != COUNTS:
        raise ValueError("expected a complete B200 TP1/EP1 production workload")
    emit({
        "status": "conditional_same_template",
        "source": profile["resources"]["device"],
        "target": target,
        "assumptions": assumptions,
        "frozen_profile_sha256": file_digest(PROFILE),
        "precision": {
            precision: {"cases": len(values), "p50_delta_pct": median(values),
                        "p90_abs_delta_pct": float(np.percentile(np.abs(values), 90)),
                        "min_delta_pct": min(values), "max_delta_pct": max(values)}
            for precision, values in deltas.items()
        },
    }, args.out)


if __name__ == "__main__":
    main()
