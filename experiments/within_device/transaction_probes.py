"""SM100 fixed memory controls, independent latency samples and counter launches."""

import argparse
from itertools import product
from pathlib import Path

from moe_sim.calibration.counters import METRICS

from .resource_counters import capture_batch
from .resource_probes import collect_batch

RAW = Path("datasets/raw/b200/transactions")
EXTRA = (
    *METRICS,
    "dram__bytes_write.sum",
    "lts__t_sectors_op_write.sum",
    *(
        f"l1tex__t_sectors_pipe_lsu_mem_{mem}_op_{op}.sum"
        for mem in ("global", "local")
        for op in ("ld", "st")
    ),
    *(
        f"lts__t_sectors_srcunit_{unit}_op_{op}.sum"
        for unit in ("l1", "tex", "ltcfabric")
        for op in ("read", "write")
    ),
    "lts__t_sectors_srcunit_gcc_op_read.sum",
)
STORES = ("mma", "convert", "scatter", "linear", "packed")
TARGETS = {
    "reuse": "moe_fixed_grouped",
    "r10": "moe_store_probe",
    "r11": "moe_store_probe",
    "r12": "moe_fixed_grouped",
    "ring": "moe_resource_ring",
    "r13": "moe_fixed_grouped",
    "reserve": "moe_fixed_grouped",
    "schedule": "moe_fixed_grouped",
}


def design(split):
    if split in ("r10", "r11"):
        for mode, m, w, waves in product(
            STORES, (1, 8, 64, 128), (8, 74, 148), (1, 8) if split == "r10" else (1,)
        ):
            yield dict(mode=mode, histogram=[m] * w, workers=w, n=64 * waves, k=64, mapping="indexed")
    elif split in ("r12", "ring"):
        modes = ("copy", "mma", "output", "full") if split == "r12" else ("ring", "copy")
        for mode, m, w, k in product(modes, (1, 8, 64, 128), (8, 148), (256, 1536)):
            yield dict(mode=mode, histogram=[m] * w, workers=w, n=128, k=k, mapping="indexed")
    elif split == "reuse":
        # Same tile count. Cross per-panel reuse and concurrency without an epilogue.
        for m, w, shared in product((1, 64, 128, 129), (8, 48, 148), (False, True)):
            yield dict(
                mode="copy",
                histogram=[m] * 8,
                n=1280,
                k=1024,
                mapping="indexed",
                cache="cold",
                workers=w,
                shared_weight=shared,
            )
    elif split == "reserve":
        for e, (h, i), stage, rows, cache, workers in product(
            (4, 6, 32),
            ((2048, 832), (3584, 1344)),
            ("w13", "w2"),
            (5, 125),
            ("hot", "cold", "rotating"),
            (0, 64),
        ):
            n, k = (2 * i, h) if stage == "w13" else (h, i)
            yield dict(
                stage=stage,
                histogram=[rows + (a * 7 + 1) % 11 for a in range(e)],
                n=n,
                k=k,
                cache=cache,
                banks=2 if cache == "rotating" else 1,
                workers=workers,
            )
    elif split in ("r13", "schedule"):
        experts = (8, 24) if split == "r13" else (4, 6, 32)
        n, k, rows = (1280, 1024, 160) if split == "r13" else (1792, 1280, 149)
        for e, shared, w, order in product(experts, (False, True), (8, 48, 148), ("expert", "interleaved")):
            yield dict(
                stage="w2",
                histogram=[rows] * e,
                n=n,
                k=k,
                mapping="indexed",
                cache="cold",
                shared_weight=shared,
                workers=w,
                order=order,
            )
    else:
        raise ValueError(split)


def cases(split):
    return [dict(id=f"{split}-{i:03}", **c) for i, c in enumerate(design(split))]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("build", type=Path)
    parser.add_argument("splits", nargs="+", choices=TARGETS)
    parser.add_argument("--out", type=Path, default=RAW)
    parser.add_argument("--ncu", action="store_true")
    parser.add_argument(
        "--protocol",
        choices=("all", "compact", "original"),
        default="original",
        help="schedule counter replay: flush every pass or use the five-metric prior control",
    )
    args = parser.parse_args()
    if args.protocol != "original" and (not args.ncu or args.splits != ["schedule"]):
        parser.error("replay controls require --ncu schedule")
    args.out.mkdir(exist_ok=True, parents=True)
    for split in args.splits:
        binary = args.build / TARGETS[split]
        if args.ncu:
            suffix = {"all": "_cold", "compact": "_compact", "original": ""}[args.protocol]
            metrics = (
                (*METRICS, "dram__bytes_write.sum", "lts__t_sectors_op_write.sum")
                if args.protocol == "compact"
                else EXTRA
            )
            capture_batch(
                binary,
                cases(split),
                metrics,
                args.out / (split + suffix + "_counters.jsonl"),
                cache_control="all" if args.protocol == "all" else "none",
            )
        else:
            collect_batch(split, binary, cases(split), args.out, witness=split in ("r13", "schedule"))
