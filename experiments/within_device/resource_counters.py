"""Separate counter launches for the two worker extremes, all locality controls."""

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

from moe_sim.calibration import native_args
from moe_sim.calibration.counters import METRICS

from .resource_probes import RAW, cases, inventory


def capture(build, output):
    binary = build / "moe_fixed_grouped"
    metrics = (*METRICS, "dram__bytes_write.sum", "lts__t_sectors_op_write.sum")
    selected = [c for c in cases("intervention") if c["workers"] != 48]
    capture_batch(binary, selected, metrics, output / "counters.jsonl")


def capture_batch(binary, selected, metrics, target, *, cache_control="none", all_nodes=False):
    info = inventory(binary)
    info["cuda_graph"] = False
    info["ncu_cache_control"] = cache_control
    counts = [c["execution"]["repeats"] if all_nodes else 1 for c in selected]
    extra = ["--all-nodes", "1"] if all_nodes else []
    batch = "".join(
        " ".join(native_args(binary, c, counter=True)[1:] + extra + ["--order", c.get("order", "expert")]) + "\n"
        for c in selected
    )
    cmd = [
        "ncu",
        "--profile-from-start",
        "off",
        "--cache-control",
        cache_control,
        "--metrics",
        ",".join(metrics),
        "--csv",
        str(binary),
        "--batch",
    ]
    result = subprocess.run(cmd, input=batch, capture_output=True, text=True, timeout=900)
    lines = result.stdout.splitlines()
    observations = [json.loads(line) for line in lines if line.startswith('{"correct"')]
    groups = {}
    for r in csv.DictReader(line for line in lines if line.startswith('"')):
        if r["ID"] != "ID":
            groups.setdefault(r["ID"], {})[r["Metric Name"]] = int(r["Metric Value"].replace(",", ""))
    if (
        result.returncode
        or len(groups) != sum(counts)
        or len(observations) != len(selected)
        or not all(r["correct"] for r in observations)
        or any(set(v) != set(metrics) for v in groups.values())
    ):
        raise RuntimeError((len(groups), len(observations), result.stderr[-700:], result.stdout[-700:]))
    with target.open("x") as f:
        metrics_iter = iter(groups.values())
        for c, count in zip(selected, counts, strict=True):
            nodes = [next(metrics_iter) for _ in range(count)]
            row = dict(case=c, metrics=nodes[0], metadata=info)
            if all_nodes:
                row["nodes"] = nodes
            f.write(json.dumps(row) + "\n")


def worker_counters(directory):
    """Compact the independent production_counter.py NCU logs, retaining exact symbols."""
    for hidden in (2816, 4096):
        prefix = directory / f"w{hidden}"
        native = next(
            json.loads(line)
            for line in prefix.with_suffix(".log").read_text().splitlines()
            if line.startswith('{"args"')
        )
        if not native["finite"] or native["route"]["expert_class"] != "TrtLlmBf16ExpertsMonolithic":
            raise ValueError(native)
        kernels = {}
        for row in csv.DictReader(
            line for line in prefix.with_suffix(".csv").read_text().splitlines() if line.startswith('"')
        ):
            if not row["Kernel Name"].startswith("bmm_"):
                continue
            k = kernels.setdefault(
                row["ID"], dict(symbol=row["Kernel Name"], block=row["Block Size"], metrics={})
            )
            k["metrics"][row["Metric Name"]] = int(row["Metric Value"].replace(",", ""))
        if len(kernels) != 2:
            raise ValueError("missing projection counters")
        yield native | dict(kernels=list(kernels.values()))


def verify_workers():
    from moe_sim.calibration import read_rows
    from moe_sim.engine import solve
    from moe_sim.lowering.production import production
    from moe_sim.resources import profile_for

    from .resource_production import inputs

    panel = read_rows(RAW / "worker_reserve.jsonl")
    out = []
    for row in read_rows(RAW / "worker_counters.jsonl"):
        a = row["args"]
        spec = next(
            inputs(r)
            for r in panel
            if r["case"]["hidden_size"] == a["hidden"]
            and r["case"]["inter_size"] == a["intermediate"]
            and r["histograms"] == [row["histogram"]]
        )
        names = spec["kernel_names"][0]
        if names[1:3] != [k["symbol"] for k in row["kernels"]]:
            raise ValueError("signature mismatch")
        plan = production(
            spec["case"], row["histogram"], names, spec["boundary"], profile_for("resource_ref")
        )
        stages = solve(plan)["stages"]
        for g, k in zip(plan.projections, row["kernels"], strict=True):
            m = k["metrics"]
            out.append(
                dict(
                    id=spec["case"]["id"],
                    stage=g.stage,
                    smem=m["launch__shared_mem_per_block"],
                    registers=m["launch__registers_per_thread"],
                    grid=m["launch__grid_size"],
                    tiles=len(g.tiles),
                    tensor_observed=m[METRICS[2]],
                    tensor_predicted=g.tensor_instructions,
                    hbm_observed=m[METRICS[0]],
                    hbm_predicted=stages[g.stage]["resources"]["hbm_read_bytes"],
                )
            )
    if len(out) != 4:
        raise ValueError("missing worker evidence")
    return out


def capture_worker(directory):
    metrics = (*METRICS, "launch__registers_per_thread", "launch__shared_mem_per_block", "launch__grid_size")
    for h, i in ((2816, 1280), (4096, 2688)):
        prefix = directory / f"w{h}"
        command = [
            "ncu",
            "--profile-from-start",
            "off",
            "--cache-control",
            "none",
            "--graph-profiling",
            "node",
            "--metrics",
            ",".join(metrics),
            "--csv",
            "--log-file",
            str(prefix.with_suffix(".csv")),
            sys.executable,
            "microbench/library_moe/production_counter.py",
            "--precision",
            "bf16",
            "--tokens",
            "16",
            "--hidden",
            str(h),
            "--intermediate",
            str(i),
            "--experts",
            "64",
        ]
        with prefix.with_suffix(".log").open("x") as log:
            subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=600)
    rows = list(worker_counters(directory))
    with (directory / "worker_counters.jsonl").open("x") as out:
        for row in rows:
            out.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", help="fixed build directory or worker")
    parser.add_argument("--out", type=Path, default=RAW)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    if args.target == "worker":
        capture_worker(args.out)
    else:
        capture(Path(args.target), args.out)
