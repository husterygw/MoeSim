"""Independent Graph controls and predeclared generalization sets."""

from itertools import product
from pathlib import Path

from moe_sim.workload.archive import identity

from .precision_design import DTYPES, MX

RAW = Path("datasets/raw/b200/flow")
REPORT = Path("reports/flow")
PROFILE = Path("moe_sim/profiles/b200/flow.json")
MANIFEST = Path("datasets/splits/flow.json")
PROBES = ((3072, 1792), (3840, 1536), (4608, 2304), (5376, 2560))
BLIND = ((3584, 1792), (4352, 2048), (5120, 2304))
LOCAL = ((3840, 2304),)
TOKENS = (128, 192, 256, 384, 512, 1024)
DIRECTIONS = ((4864, 1792), (4096, 2560))


def case(p, shape, e, t, d, split):
    ep = (8 if e == 32 else 64) if (p == MX or (p == "fp8_block" and e <= 32)) else 1
    c = {
        "precision": p,
        "hidden_size": shape[0],
        "inter_size": shape[1],
        "num_experts": e,
        "global_num_experts": e * ep,
        "expert_offset": 0,
        "num_tokens": t,
        "topk": 6 if p == MX else 2 if e < 64 else 8,
        "distribution": d,
        "tp": 1,
        "ep": ep,
        "split": split,
    }
    return c | {"id": identity(c)}


def cases(split):
    if split in ("probes", "counters"):
        ncu = split == "counters"
        for shape, e in product(PROBES[:1] if ncu else PROBES, (4, 6)):
            for rows in (
                (80, 192, 224, 384) if ncu else (48, 80, 128, 160, 192, 193, 224, 288, 352, 384, 416)
            ):
                for order in ("packed", "shuffled"):
                    yield case(MX, shape, e, 768, f"{order}_{rows}", split)
        for p, shape, e in product(DTYPES, PROBES[:1] if ncu else PROBES, (4, 6, 32)):
            for t in (256, 512) if ncu else (32, 96, 128, 192, 256, 384, 512, 768, 1024, 2048):
                for d in ("balanced",) if ncu else ("balanced", "skewed"):
                    yield case(p, shape, e, t, d, split)
        for e in (64, 128):
            for shape in PROBES[:1] if ncu else PROBES:
                for rows in (96, 192) if ncu else (48, 80, 96, 112, 128, 160, 192, 193, 224, 256, 320, 384):
                    yield case("nvfp4", shape, e, e * rows // 8, "balanced", split)
    elif split == "direction":
        for shape, e in product(DIRECTIONS, (4, 6)):
            for rows in (64, 96, 160, 192, 208, 256, 320, 384):
                for order in ("packed", "shuffled"):
                    yield case(MX, shape, e, 768, f"{order}_{rows}", split)
        for shape, e in product(DIRECTIONS, (64, 128)):
            for rows in (80, 96, 112, 128, 144, 160, 192, 208, 256, 320, 384):
                yield case("nvfp4", shape, e, e * rows // 8, "balanced", split)
    elif split in ("blind", "local"):
        for p in DTYPES:
            if split == "local" and p == MX:
                continue
            shapes = LOCAL if split == "local" else BLIND
            experts = (4, 6, 32) if p == MX or split == "local" else (64, 128)
            for shape, e, t, d in product(shapes, experts, TOKENS, ("balanced", "skewed")):
                yield case(p, shape, e, t, d, split)
    else:
        raise ValueError(split)
