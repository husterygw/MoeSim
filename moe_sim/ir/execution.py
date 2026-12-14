"""Graph calls are distinct from one logical MoE invocation."""

from dataclasses import dataclass
from moe_sim.workload import integer


@dataclass(frozen=True)
class Execution:
    warmup_cycles: int
    repeats: int
    weight_sequence: tuple[int, ...]
    reuse_activation: bool

    @classmethod
    def parse(cls, spec, w):
        if not isinstance(spec, dict) or set(spec) - {
            "warmup_cycles",
            "repeats",
            "weight_sequence",
            "reuse_activation",
        }:
            raise ValueError("invalid execution options")
        sequence = spec.get("weight_sequence", tuple(range(w.banks)))
        if not isinstance(sequence, (tuple, list)) or not sequence:
            raise ValueError("empty weight sequence")
        if any(integer(i, "bank") >= w.banks for i in sequence):
            raise ValueError("bank outside loaded weights")
        warmup = integer(spec.get("warmup_cycles", 0 if w.cache == "cold" else 3), "warmup_cycles")
        repeats = integer(spec.get("repeats", len(sequence) if w.cache != "hot" else 8), "repeats", 1)
        reuse = spec.get("reuse_activation", True)
        if type(reuse) is not bool or repeats % len(sequence):
            raise ValueError("expected boolean reuse_activation and complete weight cycles")
        if w.cache == "cold" and (repeats != 1 or warmup):
            raise ValueError("cold means one post-eviction launch")
        return cls(warmup, repeats, tuple(sequence), reuse)
