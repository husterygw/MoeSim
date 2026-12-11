"""Lower observed vLLM SM100 kernel signatures to stage descriptors."""

from dataclasses import dataclass
import re

from moe_sim.analysis.library import TRTLLM_TILE, projection_kind


class UnsupportedKernel(ValueError):
    """A trace needs a mechanism or boundary the current replay cannot lower."""


@dataclass(frozen=True)
class Stage:
    kind: str
    symbol: str
    tile: tuple[int, int, int] | None = None
    cluster: tuple[int, int, int] | None = None
    stages: int = 0
    scheduling: str = ""
    fused_activation: bool = False
    instruction: tuple[int, int, int] | None = None


INSTRUCTION = re.compile(r"_m(\d+)x(\d+)x(\d+)_c")
LOCAL_EXPERT_BOUNDARY = "prepared_mxfp8_to_local_combined_tokens"
BOUNDARIES = {
    "prepared_router_logits_to_combined_tokens",
    "prepared_routing_to_combined_tokens",
    LOCAL_EXPERT_BOUNDARY,
}


def lower_kernels(names, boundary):
    if boundary not in BOUNDARIES:
        raise UnsupportedKernel(f"unhandled execution boundary {boundary}")
    projections = [i for i, name in enumerate(names) if projection_kind(name)]
    if len(projections) != 2:
        raise UnsupportedKernel(f"expected two projections, observed {len(projections)}")
    projection_stages = dict(zip(projections, ("w13", "w2")))
    result = []
    for pos, name in enumerate(names):
        symbol = name.split("<", 1)[0].removeprefix("void ")
        lower = symbol.lower()
        if pos in projection_stages:
            match = TRTLLM_TILE.search(name)
            instruction = INSTRUCTION.search(name)
            if boundary == LOCAL_EXPERT_BOUNDARY and "MxE2m1MxE4m3" not in name:
                raise UnsupportedKernel(f"expected an MXFP4×MXFP8 projection: {symbol[:120]}")
            if projection_kind(name) != "flashinfer_trtllm" or not match or not instruction:
                raise UnsupportedKernel(f"projection lacks SM100 TRTLLM tile evidence: {symbol[:120]}")
            transposed = "_transOut_" in name
            a, b, k = (int(match[key]) for key in ("a", "b", "k"))
            c0, c1, c2 = (int(match[key]) for key in ("c0", "c1", "c2"))
            if "_schPd" in name:
                scheduling = "persistent"
            elif "_schedS_" in name:
                scheduling = "static"
            else:
                raise UnsupportedKernel(f"unknown TRTLLM scheduler: {symbol[:160]}")
            result.append(Stage(projection_stages[pos], symbol,
                                (b, a, k) if transposed else (a, b, k),
                                (c1, c0, c2) if transposed else (c0, c1, c2),
                                int(match["stages"]), scheduling, "swiglu" in lower,
                                tuple(map(int, instruction.groups()))))
            continue
        if "finalize" in lower or "moe_sum" in lower:
            kind = "weighted_combine"
        elif "routing" in lower or "expertmap" in lower:
            kind = "routing"
        elif "activationdeepseek" in lower:
            kind = "activation_and_quantization"
        elif "act_and_mul" in lower:
            kind = "activation"
        elif any(key in lower for key in ("quant", "absmax_reduction", "cvt_fp16_to_fp4")):
            kind = "input_quantization" if pos < projections[0] else "intermediate_quantization"
            if boundary == LOCAL_EXPERT_BOUNDARY and kind == "input_quantization":
                raise UnsupportedKernel("the local expert trace starts after MXFP8 input quantization")
        elif pos < projections[0] and ("elementwise_kernel" in lower or "memset" in lower):
            kind = "routing_workspace"
        else:
            raise UnsupportedKernel(f"unclassified executed kernel: {symbol[:140]}")
        result.append(Stage(kind, symbol))
    if not any(stage.kind == "weighted_combine" for stage in result):
        raise UnsupportedKernel("missing observed weighted output combination")
    return tuple(result)
