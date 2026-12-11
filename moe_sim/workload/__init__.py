"""Per-rank workload and explicit storage semantics."""

from dataclasses import dataclass
from random import Random


def integer(value, name, minimum=0):
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


@dataclass(frozen=True)
class Precision:
    name: str
    activation: str
    weight: str
    accumulator: str
    output: str
    activation_scale_k: int = 0
    weight_scale_n: int = 0
    weight_scale_k: int = 0


PRECISIONS = {
    "bf16": Precision("bf16", "bf16", "bf16", "fp32", "bf16"),
    "fp8": Precision("fp8", "e4m3", "e4m3", "fp32", "bf16"),
    "fp8_block": Precision("fp8_block", "e4m3", "e4m3", "fp32", "bf16", 128, 128, 128),
    "nvfp4": Precision("nvfp4", "e2m1", "e2m1", "fp32", "bf16", 16, 1, 16),
}


@dataclass(frozen=True)
class Expert:
    id: int
    rows: int
    capacity: int
    weight: str


@dataclass(frozen=True)
class Workload:
    experts: tuple[Expert, ...]
    hidden_size: int
    intermediate_size: int
    precision: Precision
    layout: str
    cache: str
    banks: int
    source: str
    w13: tuple[int, int]
    w2: tuple[int, int]

    @classmethod
    def parse(cls, spec):
        hidden = integer(spec["hidden_size"], "hidden_size", 1)
        intermediate = integer(spec["intermediate_size"], "intermediate_size", 1)
        precision = PRECISIONS.get(spec.get("precision", "bf16"))
        if precision is None:
            raise ValueError("unknown precision")
        cache = spec.get("cache", "hot")
        layout = spec.get("layout", "pointer_array")
        if layout not in ("pointer_array", "contiguous", "masked"):
            raise ValueError("unknown layout")
        if cache not in ("hot", "cold", "rotating"):
            raise ValueError("unknown cache protocol")
        banks = integer(spec.get("banks", 2 if cache == "rotating" else 1), "banks", 1)
        if cache == "rotating" and banks < 2:
            raise ValueError("rotating requires at least two weight banks")
        if cache != "rotating" and banks != 1:
            raise ValueError("multiple weight banks require a rotating cache protocol")
        supplied = spec.get("experts")
        if supplied is not None and "histogram" in spec:
            raise ValueError("provide experts or histogram")
        histogram = spec.get("histogram")
        source = spec.get("source", "explicit" if supplied is not None or histogram is not None else "synthetic")
        if supplied is None:
            if histogram is None:
                histogram = synthesize(spec)
            supplied = [{"id": i, "rows": m} for i, m in enumerate(histogram)]
        if not supplied:
            raise ValueError("include at least one local expert entry")
        groups = []
        for item in supplied:
            index = integer(item["id"], "expert id")
            m = integer(item["rows"], "expert rows")
            capacity = integer(item.get("capacity", m), "storage capacity", m)
            weight = item.get("weight", str(index))
            if not isinstance(weight, str) or not weight:
                raise ValueError("weight must be a nonempty physical object identifier")
            groups.append(Expert(index, m, capacity, weight))
        if len({x.id for x in groups}) != len(groups):
            raise ValueError("duplicate local expert id")
        if "local_assignments" in spec and sum(e.rows for e in groups) != integer(spec["local_assignments"], "local_assignments"):
            raise ValueError("local assignments do not match expert counts")
        if spec.get("assignment_policy") == "all_local_no_drop":
            tokens = integer(spec["tokens"], "tokens")
            top_k = integer(spec["top_k"], "top_k", 1)
            if any(e.rows > tokens for e in groups) or sum(e.rows for e in groups) != tokens * top_k:
                raise ValueError("all-local top-k assignments are inconsistent")
        shapes = []
        for stage, default in (("w13", (2 * intermediate, hidden)), ("w2", (hidden, intermediate))):
            n, k = spec.get("stage_shapes", {}).get(stage, default)
            shapes.append((integer(n, f"{stage}.n", 1), integer(k, f"{stage}.k", 1)))
        return cls(tuple(groups), hidden, intermediate, precision, layout, cache, banks, source, *shapes)


def synthesize(spec):
    tokens = integer(spec["tokens"], "tokens")
    count = integer(spec["num_experts"], "num_experts", 1)
    top_k = integer(spec["top_k"], "top_k", 1)
    if top_k > count:
        raise ValueError("top_k exceeds expert count")
    distribution = spec.get("distribution", "balanced")
    seed = integer(spec.get("seed", 0), "seed")
    if distribution == "balanced":
        slots = tokens * top_k
        return tuple(slots // count + int((i - seed) % count < slots % count) for i in range(count))
    random = Random(seed)
    if distribution == "uniform":
        weights = [1.] * count
    elif distribution == "hotspot":
        weights = [8. if i < max(1, count // 8) else 1. for i in range(count)]
    elif distribution.startswith("power_law_"):
        alpha = float(distribution.removeprefix("power_law_"))
        if not 0 < alpha <= 8:
            raise ValueError("power-law alpha is outside the supported range")
        weights = [1 / (i + 1) ** alpha for i in range(count)]
    else:
        raise ValueError("unknown routing distribution")
    histogram = [0] * count
    for _ in range(tokens):
        picked = random.sample(range(count), top_k) if distribution == "uniform" else sorted(
            range(count), key=lambda i: random.expovariate(weights[i])
        )[:top_k]
        for index in picked:
            histogram[index] += 1
    return tuple(histogram)
