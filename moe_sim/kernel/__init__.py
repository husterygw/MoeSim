"""Physical templates and their supported scope."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Template:
    id: str
    bm: int
    bn: int
    bk: int
    stages: int
    scheduler: str
    workers: int | None
    layout: str = "pointer_array"
    cluster: tuple[int, int, int] = (1, 1, 1)
    instruction_k: int = 16


def fixed_template(spec, profile):
    key = spec.get("template", "fixed_bf16_sm100")
    if key != "fixed_bf16_sm100":
        raise ValueError(f"unsupported template {key!r}")
    schedule = spec.get("schedule", "direct")
    if schedule not in ("direct", "static_strided"):
        raise ValueError("unsupported scheduler")
    requested = spec.get("workers")
    if requested is not None and (schedule != "static_strided" or type(requested) is not int or requested < 1):
        raise ValueError("workers requires the static_strided scheduler")
    return Template(key, 128, 64, 64, 2, schedule, requested)
