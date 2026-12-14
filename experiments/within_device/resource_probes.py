"""B200 fixed ring controls, disjoint validation and paired order interventions."""

import argparse
import json
import os
import subprocess
from itertools import product
from pathlib import Path
from statistics import median

from moe_sim.calibration import native_args
from moe_sim.microarch import file_digest

RAW = Path("datasets/raw/b200/resource")
SPLITS = (
    "primitive_train",
    "joint_calibration",
    "mechanism_holdout",
    "intervention",
    "confirmation",
    "ready_control",
    "fixed_reserve",
)


def design(split):
    if split == "primitive_train":
        for w, steps, mode in product(
            (1, 16, 74, 148),
            (1, 2, 4, 8, 12, 16, 24, 32, 64, 96),
            ("idle", "lookup", "alloc", "copy", "output", "mma", "burst"),
        ):
            yield dict(mode=mode, histogram=[8] * w, n=64, k=steps * 64)
        for mode, w, cache, rows in product(
            ("copy", "idle", "output"), (1, 16, 74, 148), ("hot", "cold"), (1, 128)
        ):
            yield dict(mode=mode, histogram=[rows] * w, n=64, k=64, cache=cache)
        for e, ntiles, mode, mapping in product(
            (4, 32, 128, 256), (1, 8), ("lookup", "idle"), ("indexed", "lookup")
        ):
            yield dict(mode=mode, histogram=[8] * e, n=64 * ntiles, k=128, workers=4, mapping=mapping)
    elif split == "joint_calibration":
        for w, steps, mode in product(
            (1, 16, 74, 148), (1, 2, 4, 8, 12, 16, 24, 32, 64, 96), ("ring", "serial")
        ):
            yield dict(mode=mode, histogram=[8] * w, n=64, k=steps * 64)
        for mode, waves, steps, cache in product(
            ("ring", "copy", "mma", "output", "alloc"), (1, 8), (4, 16, 32), ("hot", "cold")
        ):
            yield dict(mode=mode, histogram=[8] * 64, n=64 * waves, k=steps * 64, workers=64, cache=cache)
    elif split == "ready_control":
        # Single-credit dependency chain isolates issue-to-ready. No output stores.
        for mode, cache, w, steps in product(
            ("serial", "ring", "copy"), ("hot", "cold"), (16, 64, 148), (8, 16, 32, 48)
        ):
            yield dict(mode=mode, cache=cache, histogram=[8] * w, n=64, k=steps * 64)
        # Measure admission and metadata lookup separately from TMA execution.
        for mode, cache, waves in product(("idle", "lookup", "alloc", "output"), ("hot", "cold"), (1, 8, 32)):
            yield dict(mode=mode, histogram=[8] * 148, n=waves * 64, k=64, cache=cache)
    elif split in ("mechanism_holdout", "confirmation", "fixed_reserve"):
        shapes = ((1792, 640), (3200, 1152)) if split == "mechanism_holdout" else ((2304, 896), (3840, 1408))
        if split == "fixed_reserve":
            shapes = ((2560, 1024), (4608, 1664))
        for e, (h, i), stage, j in product((4, 6, 32), shapes, ("w13", "w2"), range(4)):
            n, k = (2 * i, h) if stage == "w13" else (h, i)
            yield dict(
                stage=stage,
                n=n,
                k=k,
                histogram=[(1, 7, 63, 129)[j] + (a * 5 + 3) % 7 for a in range(e)],
                workers=(0, 16, 0, 74)[j],
                cache=("hot", "cold", "rotating", "hot")[j],
                banks=2 if j == 2 else 1,
            )
    elif split == "intervention":
        for e, shared, workers, order in product(
            (4, 6, 32), (False, True), (8, 48, 148), ("expert", "interleaved")
        ):
            yield dict(
                stage="w2",
                n=1536,
                k=1536,
                histogram=[129] * e,
                workers=workers,
                mapping="indexed",
                cache="cold",
                shared_weight=shared,
                order=order,
            )
    else:
        raise ValueError(split)


def cases(split):
    return [dict(id=f"{split}-{i:03}", **c) for i, c in enumerate(design(split))]


def inventory(binary):
    info = subprocess.check_output(
        [
            "nvidia-smi",
            "-i",
            os.environ["CUDA_VISIBLE_DEVICES"],
            "--query-gpu=name,uuid,driver_version,clocks.sm,clocks.mem,power.limit",
            "--format=csv",
        ],
        text=True,
    )
    return dict(
        device=info,
        source_sha256=file_digest("microbench/fixed_grouped/grouped.cu"),
        binary_sha256=file_digest(binary),
        cuda_graph=True,
        clock_unit="MHz",
    )


def collect(split, build, output):
    binary = build / (
        "moe_resource_ring"
        if split in ("primitive_train", "joint_calibration", "ready_control")
        else "moe_fixed_grouped"
    )
    collect_batch(split, binary, cases(split), output, witness=split == "intervention")


def collect_batch(split, binary, selected, output, witness=False, *, audit=False):
    metadata = inventory(binary)
    if audit:
        import pynvml as nv
        nv.nvmlInit()
        gpu = nv.nvmlDeviceGetHandleByUUID(os.environ["CUDA_VISIBLE_DEVICES"])
    out = output / (split + ".jsonl")
    output.mkdir(exist_ok=True, parents=True)
    with (
        out.open("x") as stream,
        subprocess.Popen(
            [str(binary), "--batch"], text=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE
        ) as process,
    ):
        for case in selected:

            def run(trace=False):
                args = native_args(binary, case, 3 if trace and not audit else 18, trace=trace)
                process.stdin.write(" ".join(args[1:] + ["--order", case.get("order", "expert")]) + "\n")
                process.stdin.flush()
                value = json.loads(process.stdout.readline())
                if not value["correct"] or value["sm_count"] != 148:
                    raise ValueError(case)
                return value

            result = run()
            result["median_us"] = median(result["samples_us"])
            if witness:
                observed = run(True)
                result["witness"] = observed["witness"]
                if audit:
                    result["instrumented_samples_us"] = observed["samples_us"]
            if audit:
                result["sm_mhz"] = nv.nvmlDeviceGetClockInfo(gpu, nv.NVML_CLOCK_SM)
                result["memory_mhz"] = nv.nvmlDeviceGetClockInfo(gpu, nv.NVML_CLOCK_MEM)
            stream.write(json.dumps(dict(split=split, case=case, result=result, metadata=metadata)) + "\n")
            stream.flush()
        process.stdin.close()
        if process.wait(timeout=60):
            raise RuntimeError("batch failed")
    if audit:
        nv.nvmlShutdown()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=SPLITS)
    parser.add_argument("build", type=Path)
    parser.add_argument("--out", type=Path, default=RAW)
    args = parser.parse_args()
    collect(args.split, args.build, args.out)
