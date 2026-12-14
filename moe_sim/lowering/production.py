"""Lower one observed routing seed. No duration or device timing is consumed."""

from dataclasses import replace

from moe_sim.geometry import lower
from moe_sim.ir import Plan, digest
from moe_sim.kernel import Template
from moe_sim.kernel.production import UnsupportedKernel, lower_kernels
from moe_sim.workload import Workload

BOUNDARY = "prepared_router_logits_to_combined_tokens"


def production(c, histogram, names, boundary, profile):
    if (
        boundary != BOUNDARY
        or c["precision"] != "bf16"
        or c["tp"] != 1
        or c["ep"] != 1
        or c["topk"] != 8
        or c["num_experts"] not in (64, 128)
        or c["num_tokens"] not in (16, 64)
        or c["hidden_size"] % 128
        or c["inter_size"] % 128
    ):
        raise UnsupportedKernel("unsupported BF16 path, dimensions or graph boundary")
    if (
        len(histogram) != c["num_experts"]
        or sum(histogram) != c["num_tokens"] * 8
        or any(m > c["num_tokens"] for m in histogram)
    ):
        raise ValueError("invalid routing histogram")
    stages = lower_kernels(names, boundary)
    if (
        digest(names) not in profile["worker"]["signature_hashes"]
        or [s.kind for s in stages] != ["routing", "w13", "w2", "weighted_combine"]
        or not stages[1].fused_activation
        or stages[2].fused_activation
        or any(
            (s.tile, s.cluster, s.stages, s.instruction, s.scheduling)
            != ((8, 128, 128), (1, 1, 1), 6, (128, 8, 16), "persistent")
            for s in stages[1:3]
        )
    ):
        raise UnsupportedKernel("unvalidated BF16 worker signature")
    w = Workload.parse(
        dict(
            histogram=histogram,
            hidden_size=c["hidden_size"],
            intermediate_size=c["inter_size"],
            layout="contiguous",
            source="observed_route",
        )
    )
    t = Template("trtllm_bf16_transposed", 8, 128, 128, 6, "static_strided", None, layout=w.layout)
    gate = lower(w, t, "w13")
    # The fused gate materializes only I columns.
    gate = replace(
        gate, output_bytes=gate.output_bytes // 2, storage_bytes=gate.storage_bytes - gate.output_bytes // 2
    )
    return Plan(w, t, (gate, lower(w, t, "w2")), boundary, mapping="persistent", symbols=tuple(names))
