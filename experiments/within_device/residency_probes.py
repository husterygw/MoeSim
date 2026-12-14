"""Matched graph controls and BF16 cache-residency holdouts."""

import argparse
from itertools import product
from pathlib import Path

from .resource_probes import collect_batch
from .resource_counters import capture_batch, METRICS

RAW = Path("datasets/raw/b200/residency")
SPLITS = ("r14", "r15", "r16", "r17", "reserve", "schedule")


def protocol(banks=1, repeats=8, reuse=True, warmup=3):
    return dict(
        banks=banks,
        cache="cold" if not warmup and repeats == 1 else "hot" if banks == 1 else "rotating",
        execution=dict(
            warmup_cycles=warmup, repeats=repeats, reuse_activation=reuse, weight_sequence=list(range(banks))
        ),
    )


def design(split):
    if split == "r14":
        for ratio in (10, 20, 30, *range(40, 101, 5), 115, 130, 150, 175, 200):
            n = 64 * round(132644864 * ratio / 100 / (8 * 1024 * 2 * 64))
            yield dict(mode="copy", histogram=[8] * 8, n=n, k=1024, **protocol(repeats=4))
    elif split == "r15":
        for m, repeats, warmup in product((8, 96), (1, 2, 4, 8, 16), (0, 3)):
            yield dict(
                mode="copy", histogram=[m] * 8, n=2048, k=1024, **protocol(repeats=repeats, warmup=warmup)
            )
    elif split == "r16":
        for banks, reuse, n in product((1, 2, 4), (True, False), (768, 2048, 4096)):
            yield dict(mode="copy", histogram=[96] * 8, n=n, k=1024, **protocol(banks, 8, reuse))
    elif split == "r17":
        for mode, m, n, repeats in product(
            ("idle", "copy", "mma", "ring", "full"), (8, 128), (64, 512), (1, 2, 4, 8, 16)
        ):
            yield dict(mode=mode, histogram=[m] * 16, n=n, k=832, **protocol(repeats=repeats))
    elif split == "reserve":
        for e, (h, i), stage, m, bank, workers in product(
            (4, 6, 32), ((1920, 704), (3328, 1216)), ("w13", "w2"), (4, 124), (0, 1, 2), (0, 64)
        ):
            n, k = (2 * i, h) if stage == "w13" else (h, i)
            yield dict(
                stage=stage,
                n=n,
                k=k,
                histogram=[m + (j * 5 + 2) % 13 for j in range(e)],
                workers=workers,
                **(protocol(bank, 8) if bank else protocol(repeats=1, warmup=0)),
            )
    elif split == "schedule":
        for e, shared, w, order in product(
            (4, 6, 32), (False, True), (8, 48, 148), ("expert", "interleaved")
        ):
            yield dict(
                stage="w2",
                n=1664,
                k=1408,
                histogram=[141] * e,
                workers=w,
                shared_weight=shared,
                mapping="indexed",
                order=order,
                **protocol(repeats=1, warmup=0),
            )
    else:
        raise ValueError(split)


def cases(split):
    return [dict(id=f"{split}-{i:03}", **c) for i, c in enumerate(design(split))]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("build", type=Path)
    parser.add_argument("splits", choices=SPLITS, nargs="+")
    parser.add_argument("--ncu", action="store_true")
    parser.add_argument("--out", type=Path, default=RAW)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    for split in args.splits:
        binary = args.build / ("moe_resource_ring" if split == "r17" else "moe_fixed_grouped")
        if args.ncu:
            data = cases(split)
            if split == "r15":
                data = [r for r in data if r["execution"]["repeats"] == 1]
            capture_batch(
                binary,
                data,
                (*METRICS, "dram__bytes_write.sum", "lts__t_sectors_op_write.sum"),
                args.out / (split + "_counters.jsonl"),
                cache_control="all" if split == "schedule" else "none",
            )
        else:
            collect_batch(split, binary, cases(split), args.out, witness=split == "schedule")
