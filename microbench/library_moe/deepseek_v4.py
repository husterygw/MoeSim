"""Measure the DeepSeek V4 MXFP4 expert path on one B200 or a real EP8 group."""

import argparse
from copy import copy
from dataclasses import asdict
from datetime import timedelta
from itertools import product
import os
from pathlib import Path
from statistics import median
from types import SimpleNamespace
from unittest.mock import patch

import flashinfer
import torch
import torch.distributed as dist
import vllm
from vllm.config import ParallelConfig, VllmConfig, get_current_vllm_config_or_none, set_current_vllm_config
from vllm.config.kernel import FLASHINFER_MOE_EP_BACKENDS
from vllm.distributed.parallel_state import (
    destroy_distributed_environment, destroy_model_parallel, get_ep_group,
    init_distributed_environment, initialize_model_parallel,
)
from vllm.forward_context import get_forward_context, set_forward_context
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.config import (
    FusedMoEConfig, FusedMoEParallelConfig, RoutingMethodType,
)
from vllm.model_executor.layers.fused_moe.experts.trtllm_mxfp4_moe import TrtLlmMxfp4ExpertsModular
from vllm.model_executor.layers.fused_moe.oracle.mxfp4 import (
    Mxfp4MoeBackend, convert_weight_to_mxfp4_moe_kernel_format, make_mxfp4_moe_kernel,
    make_mxfp4_moe_quant_config,
)
from vllm.model_executor.layers.fused_moe.prepare_finalize.naive_dp_ep import _quantize_and_setup_dispatch
from vllm.model_executor.layers.fused_moe.router.fused_topk_bias_router import fused_topk_bias
from vllm.model_executor.layers.fused_moe.routed_experts import RoutedExperts
from vllm.models.deepseek_v4.quant_config import DeepseekV4FP8Config
from vllm.v1.worker.workspace import init_workspace_manager

from archive_run import capture
from collect import timed
from moe_sim.calibration.mxfp4 import PRIMITIVE_GEOMETRIES, PRIMITIVE_TOKENS
from moe_sim.cli import emit, read
from moe_sim.microarch import file_digest


ROOT = Path(__file__).resolve().parents[2]
CHECKPOINTS = ROOT.parent / "aiconfigurator/aic-core/src/aiconfigurator_core/model_configs"
CASES = (("Flash", 64), ("Pro", 64), ("Flash", 8))
TOKENS = (1, 16, 64, 256, 1024, 4096)
PRIMITIVE_CASES = (*CASES, ("Flash", 16))
TAIL_HOLDOUT_GEOMETRIES = ((4352, 1792), (5888, 2816))
MASTER_SEED = 6848


def checkpoint(model):
    path = CHECKPOINTS / f"deepseek-ai--DeepSeek-V4-{model}_config.json"
    config = read(path)
    if config["model_type"] != "deepseek_v4" or config["expert_dtype"] != "fp4":
        raise ValueError(f"expected the DeepSeek V4 MXFP4 checkpoint config at {path}")
    return config, file_digest(path)


def make_config(config, ep, rank, backend="auto"):
    parallel = FusedMoEParallelConfig(
        tp_size=1, tp_rank=0, pcp_size=1, pcp_rank=0, dp_size=ep, dp_rank=rank, ep_size=ep, ep_rank=rank,
        sp_size=1, use_ep=True, all2all_backend="allgather_reducescatter", enable_eplb=False,
    )
    return FusedMoEConfig(
        num_experts=config["n_routed_experts"], experts_per_token=config["num_experts_per_tok"],
        hidden_dim=config["hidden_size"], intermediate_size=config["moe_intermediate_size"],
        num_local_experts=config["n_routed_experts"] // ep, num_logical_experts=config["n_routed_experts"],
        in_dtype=torch.bfloat16, activation=MoEActivation.SILU, routing_method=RoutingMethodType.DeepseekV4,
        device="cuda", moe_parallel_config=parallel, moe_backend=backend,
    )


def audit(model, ep, rank=0, geometry=None):
    config, digest = checkpoint(model)
    if geometry is not None:
        config.update(hidden_size=geometry[0], moe_intermediate_size=geometry[1])
    moe = make_config(config, ep, rank)
    current = get_current_vllm_config_or_none()
    runtime = copy(current) if current is not None else VllmConfig()
    runtime.model_config = SimpleNamespace(hf_config=SimpleNamespace(**config))
    quant_config = DeepseekV4FP8Config.from_config(config["quantization_config"])
    # Selection only needs the RoutedExperts type and its MoE config.
    layer = object.__new__(RoutedExperts)
    torch.nn.Module.__init__(layer)
    layer.moe_config = moe
    with set_current_vllm_config(runtime):
        method = quant_config.get_quant_method(layer, "model.layers.3.mlp.experts")
    return config, moe, method, {
        "model": f"DeepSeek-V4-{model}", "checkpoint_sha256": digest, "vllm": vllm.__version__,
        "flashinfer": flashinfer.__version__, "torch": torch.__version__, "device": torch.cuda.get_device_name(),
        "hidden_size": moe.hidden_dim, "intermediate_size": moe.intermediate_size_per_partition,
        "global_experts": moe.num_experts, "local_experts": moe.num_local_experts,
        "global_topk": moe.experts_per_token, "shared_experts": config["n_shared_experts"],
        "weight_format": "MXFP4", "activation_format": (
            "MXFP8" if method.mxfp4_backend == Mxfp4MoeBackend.FLASHINFER_TRTLLM_MXFP4_MXFP8 else None
        ),
        "requested_moe_backend": "auto", "quant_config": type(quant_config).__name__,
        "quant_method": type(method).__name__, "moe_backend": method.mxfp4_backend.value,
        "expert_class": method.experts_cls.__name__,
        "parallel": asdict(moe.moe_parallel_config),
        "explicit_fused_backends": [
            {"backend": "deep_gemm_mega_moe", "scope": "native DeepseekV4MegaMoEExperts with EP"},
            *({"backend": name, "scope": "FlashInfer MoE-EP, owns dispatch and combine",
               "transport": "passthrough"} for name in sorted(FLASHINFER_MOE_EP_BACKENDS)),
        ],
    }


def setup_experts(config, moe, method, device):
    if (method.experts_cls is not TrtLlmMxfp4ExpertsModular
            or method.mxfp4_backend != Mxfp4MoeBackend.FLASHINFER_TRTLLM_MXFP4_MXFP8):
        raise RuntimeError(f"no prepared-routed probe for auto backend {method.mxfp4_backend}")
    e, h, i = moe.num_local_experts, moe.hidden_dim, moe.intermediate_size_per_partition
    gen = torch.Generator(device=device).manual_seed(MASTER_SEED)
    w13 = torch.randint(256, (e, 2 * i, h // 2), dtype=torch.uint8, device=device, generator=gen)
    w2 = torch.randint(256, (e, h, i // 2), dtype=torch.uint8, device=device, generator=gen)
    s13 = torch.full((e, 2 * i, h // 32), 122, dtype=torch.uint8, device=device)
    s2 = torch.full((e, h, i // 32), 122, dtype=torch.uint8, device=device)
    w13, w2, s13, s2, _, _ = convert_weight_to_mxfp4_moe_kernel_format(
        method.mxfp4_backend, torch.nn.Module(), w13, w2, s13, s2, _cache_permute_indices={},
        activation=moe.activation,
    )
    quant = make_mxfp4_moe_quant_config(method.mxfp4_backend, s13, s2, swiglu_limit=config["swiglu_limit"])
    return w13, w2, quant


def local_compute(experts, x, scale, w13, w2, ids, weights):
    out = torch.empty_like(x, dtype=torch.bfloat16)
    empty = torch.empty(0, device=x.device)
    experts.apply(out, x, w13, w2, weights, ids, experts.moe_config.activation,
                  experts.moe_config.num_experts, None, scale, None, empty, empty, None, False)
    return out


def routing_inputs(tokens, moe, device, skewed=False):
    ep_rank = moe.moe_parallel_config.ep_rank
    e, topk, global_e = moe.num_local_experts, moe.experts_per_token, moe.num_experts
    row = torch.arange(tokens, device=device, dtype=torch.int32)
    columns = torch.arange(topk, device=device, dtype=torch.int32)
    offset = ep_rank * e
    # Select two local experts per token and preserve six distinct global routes.
    remote_start = (row[:, None] * topk + columns) % (global_e - e)
    remote = (offset + e + remote_start) % global_e
    first = torch.zeros_like(row) if skewed else row % e
    second = (1 + row % (e - 1)) if skewed else (first + 1) % e
    ids = torch.cat(((offset + first)[:, None], (offset + second)[:, None], remote[:, :topk - 2]), dim=1)
    weights = torch.full_like(ids, 1 / topk, dtype=torch.float32)
    return ids.contiguous(), weights


def histogram(ids, moe):
    offset = moe.moe_parallel_config.ep_rank * moe.num_local_experts
    assert ids.ndim == 2 and ids.size(1) == moe.experts_per_token
    assert ids.min().item() >= 0 and ids.max().item() < moe.num_experts
    sorted_ids = ids.sort(dim=-1).values
    assert not (sorted_ids[:, 1:] == sorted_ids[:, :-1]).any().item()
    mask = (ids >= offset) & (ids < offset + moe.num_local_experts)
    hist = torch.bincount(ids[mask] - offset, minlength=moe.num_local_experts).tolist()
    assert sum(hist) == mask.sum().item()
    return hist, mask


def tail_routing(tokens, moe, expert_rows, device, shuffle):
    local, world, topk = moe.num_local_experts, moe.num_experts, moe.experts_per_token
    offset = moe.moe_parallel_config.ep_rank * local
    if not 0 < expert_rows <= tokens or expert_rows * local > tokens * topk:
        raise ValueError("tail workload exceeds the available top-k slots")
    rows = torch.arange(tokens, device=device, dtype=torch.int32)
    columns = torch.arange(topk, device=device, dtype=torch.int32)
    ids = (offset + local + (rows[:, None] * topk + columns) % (world - local)) % world
    slots = torch.arange(expert_rows * local, device=device, dtype=torch.int32)
    ids[slots % tokens, slots // tokens] = offset + slots // expert_rows
    if shuffle:
        gen = torch.Generator(device=device).manual_seed(MASTER_SEED)
        ids = ids[torch.randperm(tokens, device=device, generator=gen)]
    return ids.contiguous(), torch.full_like(ids, 1 / topk, dtype=torch.float32)


def time_call(call, samples, expected_shape):
    call()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.graph(graph):
            output = call()
        graph.replay()
        torch.cuda.synchronize()
    except RuntimeError as error:
        if "captur" not in str(error).lower():
            raise
        times = []
        for _ in range(samples):
            start, finish = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            output = call()
            finish.record()
            finish.synchronize()
            times.append(start.elapsed_time(finish) * 1000)
        trace = capture([call])[0]
        evidence = {"protocol": "eager_diagnostic", "capture_error": str(error)}
    else:
        trace = capture([graph.replay])[0]
        _, times = timed(call, samples=samples, repeats=1)
        evidence = {"protocol": "cuda_graph"}
    if output.shape != expected_shape or not torch.isfinite(output.float()).all().item():
        raise ValueError("invalid benchmark output")
    return evidence | {"median_us": median(times), "samples_us": times, "trace": trace}


def capture_counters(call):
    call()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = call()
    graph.replay()
    torch.cuda.synchronize()
    if not torch.isfinite(output).all().item():
        raise ValueError("invalid counter probe output")
    torch.cuda.cudart().cudaProfilerStart()
    graph.replay()
    torch.cuda.synchronize()
    torch.cuda.cudart().cudaProfilerStop()


def run_tail(split, geometry_index, ep, device, samples, counter_rows):
    if split == "diagnostic":
        geometry = None
        token_grid, rows_grid = (1024,), (16, 24, 32, 48, 64, 96, 128, 192)
    elif split == "calibration":
        geometry = PRIMITIVE_GEOMETRIES[geometry_index]
        token_grid, rows_grid = (1024,), (16, 24, 48, 64, 96, 128, 192)
    else:
        geometry = TAIL_HOLDOUT_GEOMETRIES[geometry_index]
        token_grid, rows_grid = (768, 1536), (24, 64, 128)
    config, moe, method, route = audit("Flash", ep, geometry=geometry)
    w13, w2, quant = setup_experts(config, moe, method, device)
    experts = method.experts_cls(moe, quant)
    route["split"] = f"mxfp4_tail_{split}"
    rows = []
    for tokens in token_grid:
        gen = torch.Generator(device=device).manual_seed(MASTER_SEED + 1)
        x = torch.randn((tokens, moe.hidden_dim), device=device, dtype=torch.bfloat16, generator=gen)
        a, _, scale = _quantize_and_setup_dispatch(x, quant)
        for valid, shuffle in product(counter_rows or rows_grid,
                                      (False,) if counter_rows else (False, True)):
            ids, weights = tail_routing(tokens, moe, valid, device, shuffle)
            hist, _ = histogram(ids, moe)
            if hist != [valid] * moe.num_local_experts:
                raise ValueError("tail routing failed to realize the requested expert histogram")

            def routed():
                return local_compute(experts, a, scale, w13, w2, ids, weights)

            row = {"tokens_at_experts": tokens, "distribution": "shuffled" if shuffle else "packed",
                   "histogram": hist, "rank": 0, "local_assignments": sum(hist)}
            if counter_rows:
                capture_counters(routed)
            else:
                row["routed_experts"] = time_call(routed, samples, x.shape)
            rows.append(row)
    return {"route": route, "rows": rows}


def run_local(model, ep, device, samples, smoke, geometry=None, counter_tokens=None):
    config, moe, method, route = audit(model, ep, geometry=geometry)
    w13, w2, quant = setup_experts(config, moe, method, device)
    experts = method.experts_cls(moe, quant)
    alternate_config = make_config(config, ep, 1)
    alternate = method.experts_cls(alternate_config, quant)
    gen = torch.Generator(device=device).manual_seed(MASTER_SEED + 1)
    rows = []
    tokens_list = PRIMITIVE_TOKENS if geometry else TOKENS
    if smoke:
        tokens_list = (tokens_list[0],)
    if counter_tokens is not None:
        tokens_list = (counter_tokens,)
    for tokens, skew in product(tokens_list, (False,) if counter_tokens is not None else (False, True)):
        x = torch.randn((tokens, moe.hidden_dim), device=device, dtype=torch.bfloat16, generator=gen)
        ids, weights = routing_inputs(tokens, moe, device, skew)
        hist, mask = histogram(ids, moe)
        assert sum(hist) == 2 * tokens

        def quantize():
            a, _, scale = _quantize_and_setup_dispatch(x, quant)
            return a, scale

        a, scale = quantize()

        def routed():
            return local_compute(experts, a, scale, w13, w2, ids, weights)

        if geometry is None and tokens == 16 and not skew:
            reference = routed()
            shifted = (ids + moe.num_local_experts) % moe.num_experts
            alternate_hist, _ = histogram(shifted, alternate_config)
            assert alternate_hist == hist
            torch.testing.assert_close(local_compute(alternate, a, scale, w13, w2, shifted, weights),
                                       reference, rtol=0.03, atol=0.001)
            assert torch.count_nonzero(reference).item()
            # Removing either one of the two local routes produces its complement.
            first_weights = weights.clone()
            first_weights[:, 1] = 0
            second_weights = weights.clone()
            second_weights[:, 0] = 0
            first = local_compute(experts, a, scale, w13, w2, ids, first_weights)
            second = local_compute(experts, a, scale, w13, w2, ids, second_weights)
            # Each partial is rounded to BF16 before addition. Normalize by the
            # whole output so cancellations near zero do not dominate the check.
            error = (first.float() + second.float() - reference.float()).norm() / reference.float().norm()
            assert error.item() < 0.01
            assert mask[:, :2].all().item() and not mask[:, 2:].any().item()
            route["rank_offset_check"] = {"ranks": [0, 1], "shifted_ids_match": True,
                                          "partial_sum_relative_l2": error.item()}
        row = {"tokens_at_experts": tokens, "distribution": "skewed" if skew else "balanced",
               "histogram": hist, "rank": 0, "local_assignments": sum(hist)}
        if counter_tokens is not None:
            capture_counters(routed)
        else:
            row.update(quantize=time_call(lambda: quantize()[0], samples, x.shape),
                       routed_experts=time_call(routed, samples, x.shape))
        rows.append(row)
    if geometry is not None:
        route["split"] = "mxfp4_primitive"
    return {"route": route, "rows": rows}


def gathered(value):
    pieces = [torch.empty_like(value) for _ in range(dist.get_world_size())]
    dist.all_gather(pieces, value)
    return torch.cat(pieces)


def time_collectives(call, samples):
    """Measure rank-local intervals around the actual vLLM collective calls."""
    group = get_ep_group()
    phases = ("dispatch", "combine_into_output")
    events = {phase: tuple(torch.cuda.Event(enable_timing=True, external=True) for _ in range(2))
              for phase in phases}

    def bracket(phase):
        function = getattr(group, phase)
        start, stop = events[phase]

        def measured(*args, **kwargs):
            start.record()
            result = function(*args, **kwargs)
            stop.record()
            return result

        return measured

    dist.barrier()
    graph = torch.cuda.CUDAGraph()
    with patch.object(group, phases[0], bracket(phases[0])), patch.object(group, phases[1], bracket(phases[1])):
        with torch.cuda.graph(graph):
            output = call()
    times = {phase: [] for phase in phases}
    for _ in range(samples):
        graph.replay()
        torch.cuda.synchronize()
        for phase, (start, stop) in events.items():
            times[phase].append(start.elapsed_time(stop) * 1000)
    del output
    return {phase: {"samples_us": values, "median_us": median(values)} for phase, values in times.items()}


def run_ep8(device, samples, smoke):
    rank = int(os.environ["RANK"])
    parallel = ParallelConfig(data_parallel_size=8, data_parallel_size_local=8, data_parallel_rank=rank,
                              enable_expert_parallel=True, distributed_executor_backend="external_launcher")
    config = VllmConfig(parallel_config=parallel)
    with set_current_vllm_config(config):
        init_distributed_environment(8, rank, local_rank=device.index, timeout=timedelta(seconds=120))
        initialize_model_parallel()
        try:
            assert get_ep_group().world_size == 8 and get_ep_group().rank_in_group == rank
            return measure_ep8(config, rank, device, samples, smoke)
        finally:
            destroy_model_parallel()
            destroy_distributed_environment()


def measure_ep8(config, rank, device, samples, smoke):
    checkpoint_data, moe, method, route = audit("Flash", 8, rank)
    w13, w2, quant = setup_experts(checkpoint_data, moe, method, device)
    kernel = make_mxfp4_moe_kernel(quant, moe, method.experts_cls, method.mxfp4_backend)
    experts = kernel.fused_experts
    route["prepare_finalize"] = type(kernel.impl.prepare_finalize).__name__
    gen = torch.Generator(device=device).manual_seed(MASTER_SEED + 1 + rank)
    records = []
    for tokens in (8,) if smoke else (8, 128):
        x = torch.randn((tokens, moe.hidden_dim), device=device, dtype=torch.bfloat16, generator=gen)
        topk = moe.experts_per_token
        target = ((rank * tokens + torch.arange(tokens, device=device))[:, None] * topk
                  + torch.arange(topk, device=device)) % moe.num_experts
        logits = torch.full((tokens, moe.num_experts), -12., device=device)
        logits.scatter_(1, target, torch.linspace(1., 6., topk, device=device).expand(tokens, -1))
        weights, ids = fused_topk_bias(
            x, logits, checkpoint_data["scoring_func"], torch.zeros(moe.num_experts, device=device),
            topk, checkpoint_data["norm_topk_prob"], routed_scaling_factor=checkpoint_data["routed_scaling_factor"],
        )
        assert torch.equal(ids.sort(dim=1).values, target.to(ids.dtype).sort(dim=1).values)
        all_ids, all_weights, all_x = gathered(ids), gathered(weights), gathered(x)
        hist, _ = histogram(all_ids, moe)
        a, _, scale = _quantize_and_setup_dispatch(all_x, quant)

        def routed():
            return local_compute(experts, a, scale, w13, w2, all_ids, all_weights)

        partial = routed().float()
        dist.all_reduce(partial)
        expected = partial[rank * tokens:(rank + 1) * tokens]

        def full():
            return kernel.apply(hidden_states=x, w1=w13, w2=w2, topk_weights=weights, topk_ids=ids,
                                activation=moe.activation, global_num_experts=moe.num_experts,
                                apply_router_weight_on_input=False, expert_map=None)

        with set_forward_context({}, config, num_tokens=tokens,
                                 num_tokens_across_dp=torch.full((8,), tokens, dtype=torch.int32)):
            with get_forward_context().dp_metadata.sp_local_sizes(1, use_ep=True):
                torch.testing.assert_close(full().float(), expected, rtol=0.035, atol=0.002)
                dist.barrier()
                whole = time_call(full, samples, x.shape)
                comm = time_collectives(full, samples) if whole["protocol"] == "cuda_graph" else None
        dist.barrier()
        local = time_call(routed, samples, all_x.shape)
        records.append({"input_tokens_per_rank": tokens, "gathered_tokens": all_ids.shape[0], "histogram": hist,
                        "local_assignments": sum(hist), "distributed": whole, "matched_local": local,
                        "collectives": comm})
    return {"route": route, "rows": records, "rank": rank}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("audit", "local", "ep8", "primitive", "tail"))
    parser.add_argument("--case", choices=("all", "flash64", "pro64", "flash8", "flash16"), default="all")
    parser.add_argument("--geometry-index", type=int, choices=range(len(PRIMITIVE_GEOMETRIES)))
    parser.add_argument("--counter-tokens", type=int, choices=PRIMITIVE_TOKENS)
    parser.add_argument("--tail-split", choices=("diagnostic", "calibration", "holdout"))
    parser.add_argument("--counter-rows", type=int, nargs="+", choices=(24, 64, 192))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=30)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.samples < 3:
        parser.error("--samples must be at least 3")
    if args.mode == "ep8" and int(os.environ.get("WORLD_SIZE", "1")) != 8:
        parser.error("launch EP8 with torchrun --nproc-per-node=8")
    if args.mode == "primitive" and args.geometry_index is None:
        parser.error("primitive requires --geometry-index")
    if args.counter_tokens is not None and (args.mode != "primitive" or args.case == "all"):
        parser.error("counter collection requires primitive mode and one explicit case")
    if args.case == "flash16" and args.mode not in ("primitive", "tail"):
        parser.error("flash16 is a calibration or tail case")
    if args.mode == "tail":
        if args.tail_split is None or args.case not in ("all", "flash8", "flash16"):
            parser.error("tail requires a split and supports Flash with 16 or 32 local experts")
        if args.tail_split != "diagnostic" and args.geometry_index is None:
            parser.error("tail calibration and holdout require --geometry-index")
        if args.tail_split == "holdout" and args.geometry_index >= len(TAIL_HOLDOUT_GEOMETRIES):
            parser.error("invalid tail holdout geometry")
    if args.counter_rows and (args.mode != "tail" or args.case == "all" or args.tail_split == "holdout"):
        parser.error("tail counters require one diagnostic or calibration case")
    device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", 0)))
    torch.cuda.set_device(device)
    torch.set_num_threads(1)
    init_workspace_manager(device)
    with torch.inference_mode():
        if args.mode == "ep8":
            result = run_ep8(device, args.samples, args.smoke)
            emit(result, args.out / f"rank_{result['rank']}.json")
        elif args.mode == "tail":
            sizes = (8,) if args.tail_split == "diagnostic" else (8, 16)
            emit([run_tail(args.tail_split, args.geometry_index, ep, device, args.samples, args.counter_rows)
                  for ep in sizes if args.case in ("all", f"flash{ep}")], args.out)
        else:
            primitives = args.mode == "primitive"
            geometries = PRIMITIVE_GEOMETRIES[args.geometry_index] if primitives else None
            cases = [(model, ep) for model, ep in (PRIMITIVE_CASES if primitives else CASES)
                     if args.case in ("all", f"{model.lower()}{ep}")]
            result = [audit(model, ep)[-1] if args.mode == "audit" else
                      run_local(model, ep, device, args.samples, args.smoke, geometries, args.counter_tokens)
                      for model, ep in cases]
            emit(result, args.out)


if __name__ == "__main__":
    main()
