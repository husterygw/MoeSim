"""Exact shape manifests for the B200 single-rank archive and independent probes."""

from collections import Counter
from hashlib import sha256
from itertools import product
import json

PRECISIONS = {"bfloat16": "bf16", "fp8": "fp8", "fp8_block": "fp8_block", "nvfp4": "nvfp4"}
COUNTS = {"bf16": 1215, "fp8": 1134, "fp8_block": 1377, "nvfp4": 1296}
DIMENSIONS = ("hidden_size", "inter_size", "num_experts", "topk")
KEYS = ("precision", "num_tokens", *DIMENSIONS, "distribution")
SERVICE_HISTOGRAMS = {
    "full128": (128,), "tail80": (80,), "tail96": (96,), "tail112": (112,),
    "full192": (192, 192), "full384": (384, 384), "uniform256": (256, 256),
    "paired224_288": (224, 288), "paired193_319": (193, 319),
    "uniform193": (193, 193), "uniform224": (224, 224),
    "uniform288": (288, 288), "uniform319": (319, 319),
    "uniform320": (320,), "uniform352": (352,), "paired256_384": (256, 384),
    "paired320_384": (320, 384), "one_tail256": (256, 384, 384, 384),
    "full768": (768,), "uniform640": (640,), "uniform704": (704,), "paired640_768": (640, 768),
    "skew_2": (64, 448), "skew_4": (64, 64, 64, 832), "skew_8": (64,) * 7 + (1600,),
    "spread_32": tuple(256 + sign * gap for gap in range(3, 64, 4) for sign in (-1, 1)),
    "spread_skew_8": (1, 20, 42, 64, 86, 108, 127, 1600),
    "double_hot": (3136, 3136) + (64,) * 30,
    "single_hot": (6208,) + (64,) * 31,
    "range_hot": (6301,) + tuple(range(1, 122, 4)),
}
SERVICE_HISTOGRAMS.update({f"{name}_shuffled": SERVICE_HISTOGRAMS[name]
                           for name in ("full384", "uniform256", "paired224_288", "skew_8")})


def identity(case):
    return sha256(json.dumps([case[key] for key in KEYS], separators=(",", ":")).encode()).hexdigest()[:20]


def archive_cases(path):
    import pyarrow.parquet as pq

    columns = ["framework", "version", "op_name", "kernel_source", "moe_dtype", "num_tokens",
               *DIMENSIONS, "moe_tp_size", "moe_ep_size", "distribution"]
    filters = [("framework", "=", "VLLM"), ("version", "=", "0.24.0"), ("op_name", "=", "moe"),
               ("moe_tp_size", "=", 1), ("moe_ep_size", "=", 1), ("moe_dtype", "in", list(PRECISIONS))]
    rows = pq.read_table(path, columns=columns, filters=filters).to_pylist()
    cases = []
    for row in rows:
        values = {name: int(row[name]) for name in ("num_tokens", *DIMENSIONS)}
        case = dict(values, precision=PRECISIONS[row["moe_dtype"]], distribution=row["distribution"],
                    split="archive_heldout", archived_kernel_source=row["kernel_source"], tp=1, ep=1)
        cases.append(case | {"id": identity(case)})
    if Counter(case["precision"] for case in cases) != COUNTS or len({c["id"] for c in cases}) != sum(COUNTS.values()):
        raise ValueError("the archive does not have the expected unique B200 TP1/EP1 case population")
    return ordered(cases)


def ordered(cases):
    return sorted(cases, key=lambda c: (c["precision"], *(c[x] for x in DIMENSIONS),
                                       c["num_tokens"], c["distribution"]))


def primitive_cases():
    rows = []
    # Sweep K/N, active-expert count, and a broad occupancy range on geometry
    # outside the archive. Each tuple is shared across the four encodings.
    for precision in COUNTS:
        for (hidden, inter, experts, topk), tokens, distribution in product(
            ((1536, 640, 48, 4), (3072, 1280, 96, 8), (5120, 896, 192, 6), (6400, 1664, 64, 8),
             (3584, 768, 256, 8), (1024, 512, 128, 4), (7680, 1792, 256, 8)),
            (1, 7, 24, 68, 176, 352, 720, 1456, 3344, 6928, 13568),
            ("balanced", "power_law_1.2"),
        ):
            # Low-count and high-count pairs identify the stage intercept and rate
            # separately. Uneven routing sweeps probe issued vs useful work.
            case = dict(precision=precision, hidden_size=hidden, inter_size=inter, num_experts=experts,
                        topk=topk, num_tokens=tokens, distribution=distribution,
                        split="primitive", tp=1, ep=1)
            rows.append(case | {"id": identity(case)})
    return ordered(rows)


def wide_cases(split):
    """Independent NVFP4 geometries for the W13 192-row kernel investigation."""
    geometries = {
        "wide_primitive": ((3584, 1024), (4608, 3584)),
        "wide_heldout": ((4864, 4608), (5632, 6144)),
        "service_heldout": ((5376, 5632), (6912, 6144)),
        "routing_primitive": ((5120, 4608), (6400, 5632)),
        "routing_heldout": ((4352, 4608), (5888, 5376)),
        "routing_reserve": ((6144, 6656), (6656, 5120)),
    }[split]
    rows = []
    expert_counts = (16, 64, 256) if split == "wide_primitive" else (16, 64, 128, 192, 256)
    for (h, i), experts, topk, tokens, distribution in product(
        geometries, expert_counts, (1, 8), (6144, 12288, 16384), ("balanced", "power_law_1.2"),
    ):
        case = dict(precision="nvfp4", hidden_size=h, inter_size=i, num_experts=experts, topk=topk,
                    num_tokens=tokens, distribution=distribution, split=split, tp=1, ep=1)
        rows.append(case | {"id": identity(case)})
    return ordered(rows)


def compact_cases(split):
    """Disjoint production geometries for calibration, blind scoring and follow-up."""
    shapes = {
        "compact_primitive": ((2304, 1152), (3584, 2560), (5632, 4608)),
        "compact_heldout": ((2560, 1152), (3840, 2560), (5888, 4608)),
        "compact_reserve": ((2816, 1280), (4096, 2688), (6144, 4608)),
        "compact_pdl_small": ((2432, 768), (3328, 1408), (4352, 1792)),
    }[split]
    rows = []
    experts_set = (128, 256) if split == "compact_pdl_small" else (64, 128)
    tokens_set = (1, 4, 16, 64, 8192) if split == "compact_pdl_small" else (16, 64, 512, 4096, 16384)
    distributions = ("balanced",) if split == "compact_pdl_small" else ("balanced", "power_law_1.2")
    for precision, (hidden, inter), experts, tokens, distribution in product(
        COUNTS, shapes, experts_set, tokens_set, distributions,
    ):
        case = dict(precision=precision, hidden_size=hidden, inter_size=inter, num_experts=experts,
                    topk=8, num_tokens=tokens, distribution=distribution, split=split, tp=1, ep=1)
        rows.append(case | {"id": identity(case)})
    return ordered(rows)


def small_expert_cases():
    """Single-rank validation at the local expert counts of Wide EP workloads."""
    rows = []
    for precision, (hidden, inter), experts in product(
        COUNTS, ((4096, 2048), (7168, 3072)), (4, 6, 8, 16, 32),
    ):
        control = experts in (8, 16)
        tokens = (1, 16, 64, 256, 4096) if control else (1, 4, 16, 64, 256, 1024, 4096)
        topks = (2,) if control else (1, 2, min(6, experts))
        for count, topk in product(tokens, topks):
            distributions = ("balanced",) if topk == experts else ("balanced", "power_law_1.2")
            for distribution in distributions:
                case = dict(precision=precision, hidden_size=hidden, inter_size=inter, num_experts=experts,
                            topk=topk, num_tokens=count, distribution=distribution, tp=1, ep=1,
                            split="small_expert_control" if control else "small_expert_heldout")
                rows.append(case | {"id": identity(case)})
    return ordered(rows)


def service_cases():
    """Independent K/N axes and fixed-work tail controls with exact routing."""
    n_axis = ((5120, 1280), (5120, 4096), (5120, 5120), (5120, 6656))
    k_axis = ((3840, 5120), (6400, 5120))
    controls = ((5120, 4096), (6400, 5120))
    overlap_controls = ((5120, 1280), (5120, 4096))
    rows = []
    for geometries, expert_counts, distributions in (
        (n_axis + k_axis, (64, 128), ("full192", "full384")),
        (controls, (64, 128), ("uniform256", "paired224_288", "paired193_319")),
        (n_axis + k_axis, (64,), ("uniform193", "uniform224", "uniform288", "uniform319")),
        (tuple(shape for shape in n_axis + k_axis if shape not in controls), (64,), ("uniform256",)),
        (overlap_controls, (64,), ("uniform320", "uniform352", "paired256_384", "paired320_384",
                                   "one_tail256", "full768", "uniform640", "uniform704", "paired640_768")),
        (overlap_controls, (64,), ("skew_2", "skew_4", "skew_8", "spread_32", "spread_skew_8",
                                   "double_hot", "single_hot", "range_hot")),
        (overlap_controls, (64,), ("full384_shuffled", "uniform256_shuffled", "skew_8_shuffled")),
        (((5120, 1280),), (64,), ("paired224_288", "paired224_288_shuffled")),
        (((5120, 4096),), (64,), ("paired224_288_shuffled",)),
    ):
        for (h, i), experts, distribution in product(geometries, expert_counts, distributions):
            case = dict(precision="nvfp4", hidden_size=h, inter_size=i, num_experts=experts,
                        topk=2, num_tokens=experts * sum(SERVICE_HISTOGRAMS[distribution]) // (
                            2 * len(SERVICE_HISTOGRAMS[distribution])),
                        distribution=distribution, split="service_primitive", tp=1, ep=1)
            rows.append(case | {"id": identity(case)})
    return ordered(rows)


def short_service_cases(split):
    """Sweep the K loop and masked rows separately at equal issued tile counts."""
    geometries = {
        "short_primitive": ((1792, 640), (2048, 640), (2560, 640), (3072, 640), (3840, 640), (5120, 640),
                            (2048, 1280), (2048, 4096), (3840, 1280), (4352, 1536), (6144, 3328),
                            (5120, 13824)),
        "short_heldout": ((2304, 896), (3328, 1024), (5632, 1792), (6400, 13824),
                          (2048, 1536), (4096, 1792), (5120, 2048), (6144, 3072)),
    }[split]
    patterns = ("full192", "full384", "uniform193", "uniform256", "uniform319",
                "full128", "tail80", "tail96", "tail112")
    rows = []
    for (h, i), experts, distribution in product(geometries, (64, 128), patterns):
        case = dict(precision="nvfp4", hidden_size=h, inter_size=i, num_experts=experts, topk=2,
                    num_tokens=experts * SERVICE_HISTOGRAMS[distribution][0] // 2,
                    distribution=distribution, split=split, tp=1, ep=1)
        rows.append(case | {"id": identity(case)})
    return ordered(rows)
