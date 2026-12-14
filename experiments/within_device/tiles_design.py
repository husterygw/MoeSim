"""Disjoint TP1 geometries for the FP8 and NVFP4 tile experiment."""

from itertools import product
from pathlib import Path

from .flow_design import case

RAW = Path("datasets/raw/b200/tiles")
REPORT = Path("reports/tiles")
MANIFEST = Path("datasets/splits/tiles.json")
PROFILE = Path("moe_sim/profiles/b200/tiles.json")
PRECISIONS = ("fp8", "nvfp4")
PROBES = ((2816, 1536), (4096, 1536), (4096, 2304), (5632, 1536), (5632, 2816))
LOCAL = ((3072, 2304), (4096, 2816), (4864, 2560))
GENERAL = ((3584, 2048), (4608, 1792), (5632, 2304))
TAIL = ((3328, 1792), (4352, 2304), (5120, 3072), (6144, 1536))
SPLITS = ("local", "general", "tail")
ROWS = (80, 96, 112, 128, 144, 160, 192, 193, 224, 256, 320, 384)


def cases(split):
    if split in ("probes", "counters"):
        ncu = split == "counters"
        for p, shape, e in product(PRECISIONS, PROBES[:1] if ncu else PROBES, (4, 6, 32)):
            for t, d in product(
                (192, 512) if ncu else (64, 128, 192, 256, 384, 512, 768, 1024, 2048),
                ("balanced", "skewed"),
            ):
                yield case(p, shape, e, t, d, split)
        for shape, e in product(PROBES[1:3] if ncu else PROBES, (64,) if ncu else (32, 64, 128)):
            # Top-8 for single-rank E>=64, top-2 for smaller expert sets.
            for rows in (
                (80, 112, 128, 160, 192, 193, 256, 384, 576) if ncu else (*ROWS, 448, 512, 576, 768)
            ):
                t = e * rows // (2 if e < 64 else 8)
                if e == 32 and t in (64, 128, 192, 256, 384, 512, 768, 1024, 2048):
                    continue
                yield case("nvfp4", shape, e, t, "balanced", split)
    elif split in ("local", "general"):
        shapes, experts = (LOCAL, (4, 6, 32)) if split == "local" else (GENERAL, (64, 128))
        for p, shape, e, t, d in product(
            PRECISIONS, shapes, experts, (128, 192, 256, 384, 512, 1024), ("balanced", "skewed")
        ):
            yield case(p, shape, e, t, d, split)
    elif split == "tail":
        for shape, e, rows in product(TAIL, (64, 128), ROWS):
            yield case("nvfp4", shape, e, e * rows // 8, "balanced", split)
    else:
        raise ValueError(split)
