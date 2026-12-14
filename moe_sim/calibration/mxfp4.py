"""Fit shared MXFP4×MXFP8 resource service from independent stage traces."""

from moe_sim.lowering.demand import MXFP4


PRIMITIVE_GEOMETRIES = ((3584, 1536), (5120, 2560), (6144, 2816))
PRIMITIVE_TOKENS = (2, 9, 48, 192, 768, 3072)
PRIMITIVE_EXPERTS = (4, 6, 16, 32)


def local_workload(route, row):
    return {
        "precision": MXFP4,
        "hidden_size": route["hidden_size"],
        "inter_size": route["intermediate_size"],
        "num_tokens": row["tokens_at_experts"],
        "num_experts": route["local_experts"],
        "global_num_experts": route["global_experts"],
        "topk": route["global_topk"],
        "expert_offset": row["rank"] * route["local_experts"],
    }
