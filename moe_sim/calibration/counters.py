"""Nsight Compute observations for fixed templates and NVFP4 projections."""

import csv
import json
from math import prod
import os
from pathlib import Path
import subprocess

from . import native_args
from moe_sim.kernel.production import lower_kernels
from moe_sim.simulator.production import is_nvfp4_wide, projection_demand, route_context


METRICS = ("dram__bytes_read.sum", "lts__t_sectors_op_read.sum", "smsp__inst_executed_pipe_tensor.sum")


def counter_cases():
    for rows, label in (([0, 1, 127, 129], "tails"), ([128, 128, 128], "full_rows")):
        yield dict(id=label, histogram=rows, n=128, k=128, cache="hot")
    for cache in ("hot", "cold"):
        for shared in (False, True):
            yield dict(id=f"locality-{cache}-{shared}", histogram=[129] * 24, n=512, k=768,
                       cache=cache, shared_weight=shared, workers=148)
    yield dict(id="cold-dispatch", histogram=[1] * 16, n=192, k=384, cache="cold")


def capture(binary, ncu, gpu, output):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu))
    with Path(output).open("w") as out:
        for case in counter_cases():
            args = [ncu, "--profile-from-start", "off", "--cache-control", "none",
                    "--metrics", ",".join(METRICS), "--csv", *native_args(binary, case, counter=True)]
            run = subprocess.run(args, env=env, text=True, capture_output=True, timeout=120)
            if run.returncode:
                raise RuntimeError(f"{case['id']}: {run.stderr[-1500:]} {run.stdout[-1000:]}")
            lines = run.stdout.splitlines()
            rows = csv.DictReader(line for line in lines if line.startswith('"'))
            metrics = {row["Metric Name"]: int(row["Metric Value"].replace(",", "")) for row in rows}
            if set(metrics) != set(METRICS):
                raise RuntimeError(f"{case['id']}: missing required Nsight metrics")
            observation = next(json.loads(line) for line in lines if line.startswith('{"correct"'))
            out.write(json.dumps(dict(case=case, metrics=metrics, native=observation)) + "\n")
            out.flush()


def check(rows, profile):
    from moe_sim.geometry.fixture import fixture
    from moe_sim.simulator import simulate

    results = []
    for row in rows:
        case = row["case"]
        workload, template, geometry = fixture(case, profile)
        value = simulate(workload, geometry, template, profile)
        expected = geometry.tensor_instructions
        actual = row["metrics"][METRICS[2]]
        results.append({
            "id": case["id"], "tiles": len(geometry.tiles),
            "tensor_instruction_predicted": expected, "tensor_instruction_measured": actual,
            "tensor_instruction_match": expected == actual,
            "dram_read_predicted_bytes": value["resources"]["hbm_read_bytes"],
            "dram_read_measured_bytes": row["metrics"][METRICS[0]],
            "l2_read_predicted_bytes": value["resources"]["l2_read_bytes"],
            "l2_read_measured_bytes_all_sectors": 32 * row["metrics"][METRICS[1]],
        })
    return results


def extract_counters(cases, path):
    launches = {}
    with open(path, encoding="utf-8") as stream:
        for row in csv.DictReader(line for line in stream if line.startswith('"')):
            launch = launches.setdefault(row["ID"], {"symbol": row["Kernel Name"], "metrics": {}})
            value = row["Metric Value"].replace(",", "")
            launch["metrics"][row["Metric Name"]] = float(value) if row["Metric Unit"] == "%" else int(value)
    kernels = list(launches.values())
    if len(kernels) != 2 * len(cases):
        raise ValueError("expected two profiled MoE projections per counter case")
    return [row | {"projections": kernels[2 * index:2 * index + 2]} for index, row in enumerate(cases)]


def counter_features(row, resources, *, reuse=None):
    case = row["case"]
    hist = row["histogram"]
    symbols = [stage["symbol"] for stage in row["projections"]] + ["moe::dev::finalize::finalizeKernel"]
    stage = lower_kernels(symbols, row["route"]["boundary"])[0]
    _, work = projection_demand(case, hist, stage, resources, route_context(case, [hist], resources),
                                wide_activation_reuse=reuse)
    metrics = row["projections"][0]["metrics"]
    return {
        "id": case["id"], "wide": is_nvfp4_wide(case, stage),
        "measured_l2_read_bytes": 32 * metrics[METRICS[1]],
        "original_l2_read_bytes": work["requested_l2_read_bytes"],
        "activation_bytes_shareable": work["cluster_shareable_activation_bytes"],
        "measured_dram_read_bytes": metrics[METRICS[0]],
        "estimated_dram_weight_bytes": work["estimated_hbm_weight_bytes"],
        "measured_tensor_instructions": metrics[METRICS[2]],
        "estimated_tensor_instructions": work["issued_flops"] // (2 * prod(stage.instruction)),
    }
