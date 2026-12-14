"""Measure local B200 expert entry points with prepared routing."""

import argparse
from collections import Counter
from hashlib import sha256
from itertools import product
from pathlib import Path
import json
import random
from statistics import median

import torch
import torch.nn.functional as F

from vllm import __version__ as vllm_version
from vllm.model_executor.layers.fused_moe.config import fp8_w8a8_moe_quant_config
from vllm.model_executor.layers.fused_moe.fused_moe import fused_experts


GEOMETRIES = ((2048, 768, 128, 8), (4096, 1536, 128, 8), (6144, 2048, 256, 8))


def route(tokens, experts, topk, distribution, seed):
    rng = random.Random(seed)
    if distribution == "balanced":
        return [[(i * topk + j + seed) % experts for j in range(topk)] for i in range(tokens)]
    rates = [1 / (index + 1) ** 1.2 for index in range(experts)]
    return [sorted(range(experts), key=lambda i: rng.expovariate(rates[i]))[:topk] for _ in range(tokens)]


def timed(function, samples=12, repeats=8):
    for _ in range(3):
        result = function()
    torch.cuda.synchronize()
    begin = torch.cuda.Event(enable_timing=True, external=True)
    end = torch.cuda.Event(enable_timing=True, external=True)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        begin.record()
        for _ in range(repeats):
            result = function()
        end.record()
    graph.replay()
    torch.cuda.synchronize()
    values = []
    for _ in range(samples):
        graph.replay()
        end.synchronize()
        values.append(begin.elapsed_time(end) * 1e3 / repeats)
    return result, values


def fp8_weight(weight, block):
    experts, n, k = weight.shape
    packed = torch.empty_like(weight, dtype=torch.float8_e4m3fn)
    scale_shape = (experts, n // 128, k // 128) if block else (experts,)
    scales = torch.empty(scale_shape, device=weight.device, dtype=torch.float32)
    chunk = max(1, (32 << 20) // (n * k))
    for start in range(0, experts, chunk):
        stop = min(start + chunk, experts)
        part = weight[start:stop]
        if block:
            tiles = part.view(stop - start, n // 128, 128, k // 128, 128)
            scale = tiles.abs().amax(dim=(2, 4)).float().clamp_min(1e-10) / 448
            values = (tiles.float() / scale[:, :, None, :, None]).clamp_(-448, 448).view_as(part)
        else:
            scale = part.abs().amax(dim=(1, 2)).float().clamp_min(1e-10) / 448
            values = (part.float() / scale[:, None, None]).clamp_(-448, 448)
        packed[start:stop].copy_(values)
        scales[start:stop].copy_(scale)
    return packed, scales


def operation(dtype, backend, x, w13, w2, ids, router):
    if backend == "flashinfer_trtllm_bf16":
        from flashinfer.fused_moe import WeightLayout, trtllm_bf16_routed_moe
        from vllm.model_executor.layers.fused_moe.experts.trtllm_bf16_moe import view_as_block_major_k
        from vllm.model_executor.layers.quantization.utils.flashinfer_utils import (
            convert_moe_weights_to_flashinfer_trtllm_block_layout,
        )

        packed13, packed2 = w13.clone(), w2.clone()
        convert_moe_weights_to_flashinfer_trtllm_block_layout({}, packed13, packed2, is_gated_act_gemm=True)
        packed13, packed2 = view_as_block_major_k(packed13), view_as_block_major_k(packed2)
        experts, _, intermediate = w2.shape

        def run():
            y = trtllm_bf16_routed_moe(
                topk_ids=(ids, router), hidden_states=x, gemm1_weights=packed13, gemm2_weights=packed2,
                num_experts=experts, top_k=ids.size(1), n_group=None, topk_group=None,
                intermediate_size=intermediate, local_expert_offset=0, local_num_experts=experts,
                routed_scaling_factor=None, routing_method_type=1, use_shuffled_weight=True,
                weight_layout=WeightLayout.BlockMajorK, do_finalize=True,
            )
            return y[0] if isinstance(y, list) else y
        return run
    if backend == "flashinfer_cutlass_nvfp4":
        from flashinfer.fused_moe import ActivationType, cutlass_fused_moe
        from flashinfer.quantization import nvfp4_quantize

        global_w = torch.tensor([448.0 * 6], device=x.device, dtype=torch.float32)
        global_a = global_w.clone()
        # FlashInfer CUTLASS expects the checkpoint up-before-gate order.
        up, gate = w13.chunk(2, dim=1)
        w13 = torch.cat((gate, up), dim=1).contiguous()

        def pack_weights(w):
            q, scales = nvfp4_quantize(w.flatten(0, 1), global_w)
            return q.view(w.size(0), w.size(1), -1).view(torch.long), scales.view(w.size(0), w.size(1), -1).view(torch.int32)

        wa, s1 = pack_weights(w13)
        wb, s2 = pack_weights(w2)
        alpha = (1 / global_a / global_w).expand(w13.size(0)).contiguous()
        output = torch.empty_like(x)

        def run():
            qx, sx = nvfp4_quantize(x, global_a)
            cutlass_fused_moe(
                qx, ids, router, wa, wb, torch.bfloat16, output=output,
                quant_scales=[global_a.squeeze(), s1, alpha, global_a.squeeze(), s2, alpha], input_sf=sx,
                activation_type=ActivationType.Swiglu,
            )
            return output
        return run
    quantization = None
    if dtype != "bf16":
        block = dtype == "fp8_block"
        w13, s1 = fp8_weight(w13, block)
        w2, s2 = fp8_weight(w2, block)
        quantization = fp8_w8a8_moe_quant_config(s1, s2, block_shape=[128, 128] if block else None)

    def run():
        return fused_experts(x, w13, w2, router, ids, quant_config=quantization)
    return run


def reference(x, w13, w2, ids, router):
    result = torch.zeros_like(x, dtype=torch.float32)
    for expert in ids.unique().tolist():
        token, slot = torch.where(ids == expert)
        projection = F.linear(x[token].float(), w13[expert].float())
        gate, up = projection.chunk(2, dim=-1)
        result[token] += F.linear(F.silu(gate) * up, w2[expert].float()) * router[token, slot, None]
    return result


def activation_cases():
    from vllm import _custom_ops  # noqa: F401  # Registers torch.ops._C kernels.

    for rows, intermediate in product((1, 8, 64, 256, 1024, 4096, 12288), (768, 1536, 2048)):
        x = torch.ones((rows, 2 * intermediate), dtype=torch.bfloat16, device="cuda")
        out = torch.empty((rows, intermediate), dtype=x.dtype, device=x.device)
        _, values = timed(lambda: torch.ops._C.silu_and_mul(out, x))
        yield {"kind": "swiglu", "entry": "torch.ops._C.silu_and_mul", "rows": rows,
               "intermediate": intermediate, "elements": rows * intermediate,
               "samples_us": values, "median_us": median(values), "vllm": vllm_version}


def capture_names(function):
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]) as prof:
        function()
        torch.cuda.synchronize()
    return [{"name": event.name, "duration_us": event.device_time_total}
            for event in prof.events() if str(event.device_type).endswith("CUDA")]


def cases(dtype, backend, smoke, factory=None):
    for j, shape in enumerate(GEOMETRIES):
        h, intermediate, e, topk = shape
        for tokens, distribution in product((1, 4, 16, 64, 129, 256, 769, 1536), ("balanced", "power_law_1.2")):
            seed = 2203 + j * 101 + tokens
            choices = route(tokens, e, topk, distribution, seed)
            generator = torch.Generator(device="cuda").manual_seed(4819 + seed)
            x = torch.randn((tokens, h), device="cuda", dtype=torch.bfloat16, generator=generator) / 4
            w13 = torch.randn((e, 2 * intermediate, h), device="cuda", dtype=torch.bfloat16, generator=generator) / (h ** .5)
            w2 = torch.randn((e, h, intermediate), device="cuda", dtype=torch.bfloat16, generator=generator) / (intermediate ** .5)
            ids = torch.tensor(choices, device="cuda", dtype=torch.int32)
            router = torch.full(ids.shape, 1 / topk, device="cuda", dtype=torch.float32)
            if factory:
                fn, runtime_route = factory(dtype, x, w13, w2, ids, router)
            else:
                fn, runtime_route = operation(dtype, backend, x, w13, w2, ids, router), {}
            result, values = timed(fn, repeats=4)
            count = Counter(expert for row in choices for expert in row)
            valid = torch.isfinite(result).all().item() and result.shape == x.shape
            relative_rms = None
            trace = []
            if tokens in (1, 129) and distribution == "balanced":
                ref = reference(x, w13, w2, ids, router)
                relative_rms = (torch.linalg.vector_norm(result.float() - ref) / torch.linalg.vector_norm(ref)).item()
            if factory or relative_rms is not None:
                trace = capture_names(fn)
            if not valid or (relative_rms is not None and relative_rms > {"bf16": .025, "fp8": .18, "fp8_dynamic": .18, "fp8_block": .18, "nvfp4": .6}[dtype]):
                raise RuntimeError(f"numerical guard failed: {dtype} {backend} {tokens} {relative_rms}")
            yield {"kind": "library_moe", "backend": backend, "precision": dtype, "histogram": [count[i] for i in range(e)],
                   "hidden_size": h, "intermediate_size": intermediate, "num_experts": e, "top_k": topk,
                   "tokens": tokens, "stage": "decode" if tokens <= 64 else "prefill", "distribution": distribution,
                   "seed": seed, "boundary": "prepared_routing_to_combined_tokens",
                   "protocol": "single_weight_cuda_graph", "source": "synthetic_routing_ops_simu_shape",
                   "vllm": vllm_version, "torch": torch.__version__, "device": torch.cuda.get_device_name(),
                   "samples_us": values, "median_us": median(values), "reference_relative_rms": relative_rms,
                   "cuda_kernel_names": sorted({event["name"] for event in trace}),
                   "cuda_kernel_trace": trace} | runtime_route
            if smoke:
                return


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--precision", choices=("bf16", "fp8", "fp8_block", "nvfp4", "activation"), required=True)
    parser.add_argument("--backend", default="vllm_triton", choices=("vllm_triton", "flashinfer_trtllm_bf16", "flashinfer_cutlass_nvfp4"))
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.backend == "flashinfer_trtllm_bf16" and args.precision != "bf16" or (
        (args.backend == "flashinfer_cutlass_nvfp4") != (args.precision == "nvfp4")
    ):
        parser.error("precision and backend do not match")
    with torch.inference_mode(), args.output.open("w") as stream:
        rows = activation_cases() if args.precision == "activation" else cases(args.precision, args.backend, args.smoke)
        for row in rows:
            row["collector_sha256"] = sha256(Path(__file__).read_bytes()).hexdigest()
            stream.write(json.dumps(row) + "\n")
            stream.flush()


if __name__ == "__main__":
    main()
