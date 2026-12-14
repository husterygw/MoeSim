"""Re-run the 8x128x128 BF16 oracle panel. Selection reads shapes and kernel names only."""

import argparse
import subprocess
import sys
from pathlib import Path

from moe_sim.calibration import read_rows

ROOT = Path("datasets/raw/b200/production")


def ids(split):
    path = (
        "calibration/compact/compact_primitive_bf16.jsonl"
        if split == "primitive"
        else "validation/blind/compact_reserve_bf16.jsonl"
    )
    return [
        r["case"]["id"]
        for r in read_rows(ROOT / path)
        if all(
            sum("_t128x8x128" in k["name"] and "_s6_" in k["name"] for k in trace) == 2
            for trace in r["cuda_traces"]
        )
    ]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=("primitive", "reserve"))
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    cases = ids(args.split)
    if len(cases) != 24 or args.out.exists():
        raise ValueError("expected 24 preselected shapes and a new output file")
    subprocess.run(
        [
            sys.executable,
            "microbench/library_moe/archive_run.py",
            "--compact-suite",
            "compact_" + args.split,
            "--precision",
            "bf16",
            "--routing-helper",
            "../aiconfigurator/collector/helper.py",
            "--output",
            str(args.out),
            "--samples",
            "24",
            "--per-route-graph",
            "--case-id",
            *cases,
        ],
        check=True,
    )
    rows = read_rows(args.out)
    if len(rows) != len(cases) or any(r["status"] != "ok" for r in rows):
        raise ValueError("incomplete worker collection")
