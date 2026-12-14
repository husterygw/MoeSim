"""Independent operator-level B200 controls and holdouts."""

from itertools import product
from pathlib import Path

from moe_sim.workload.archive import identity

RAW = Path("datasets/raw/b200/precision")
REPORT = Path("reports/precision")
PROFILE = Path("moe_sim/profiles/b200/low_precision.json")
MANIFEST = Path("datasets/splits/precision.json")
MX = "mxfp4_mxfp8"
DTYPES = ("fp8", "fp8_block", "nvfp4", MX)
SHAPES = ((3328, 1536), (4864, 2304), (5376, 3072))


def cases(split):
    for dtype in DTYPES:
        mx = dtype == MX
        if split in ("control", "counters"):
            shapes = ((4096, 2048),)
            experts = (32,) if split == "counters" else (4, 6, 32)
            tokens = (16, 1024)
        elif split == "blind":
            shapes = SHAPES[:2] if mx else SHAPES
            experts = (4, 6, 32) if mx else (64, 128)
            tokens = (16, 64, 256, 512, 4096, 8192)
        elif split == "local":
            if mx:
                continue
            shapes = SHAPES[:1]
            experts = (4, 6, 32)
            tokens = (16, 64, 512, 4096)
        else:
            raise ValueError(split)
        for (h, i), e, t, dist in product(
            shapes,
            experts,
            tokens,
            ("balanced",) if split in ("control", "counters") else ("balanced", "skewed"),
        ):
            ep = (8 if e == 32 else 64) if mx or (dtype == "fp8_block" and e <= 32) else 1
            topk = 6 if mx else 2 if e < 64 else 8
            case = {
                "precision": dtype,
                "hidden_size": h,
                "inter_size": i,
                "num_experts": e,
                "global_num_experts": e * ep,
                "expert_offset": 0,
                "num_tokens": t,
                "topk": topk,
                "distribution": dist,
                "tp": 1,
                "ep": ep,
                "split": split,
            }
            yield case | {"id": identity(case)}
