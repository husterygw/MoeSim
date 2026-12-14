"""Run the installed vLLM selection and executor without model weights."""

import argparse
from dataclasses import asdict
from functools import partial
from hashlib import sha256
from pathlib import Path
import json

import torch
from vllm import __version__
from vllm.model_executor.layers.fused_moe.config import (
    FUSED_MOE_UNQUANTIZED_CONFIG,
    FusedMoEConfig,
    FusedMoEParallelConfig,
    MoEActivation,
    RoutingMethodType,
)
from vllm.model_executor.layers.fused_moe.modular_kernel import FusedMoEExpertsMonolithic
from vllm.model_executor.layers.fused_moe.oracle import fp8, nvfp4, unquantized
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    kFp8Dynamic128Sym, kFp8DynamicTensorSym, kFp8Static128BlockSym, kFp8StaticTensorSym,
    kNvfp4Dynamic, kNvfp4Static,
)

from collect import cases


def select(dtype, hidden, intermediate, experts, topk, routing="Renormalize",
           activation="SILU", backend_request="auto", tp=1, ep=1, dp=1, allow_vllm_cutlass=False):
    if experts % ep or (ep > 1 and tp > 1):
        raise ValueError("fixture requires divisible expert count and either TP or EP")
    parallel = FusedMoEParallelConfig(
        tp_size=tp, pcp_size=1, dp_size=dp, ep_size=ep, tp_rank=0, pcp_rank=0,
        dp_rank=0, ep_rank=0, sp_size=1, use_ep=ep > 1, all2all_backend="allgather_reducescatter",
        enable_eplb=False,
    )
    config = FusedMoEConfig(
        num_experts=experts, experts_per_token=topk, hidden_dim=hidden, intermediate_size=intermediate,
        num_local_experts=experts // ep, num_logical_experts=experts, in_dtype=torch.bfloat16,
        activation=MoEActivation[activation], routing_method=RoutingMethodType[routing],
        device="cuda", moe_parallel_config=parallel, moe_backend=backend_request,
    )
    if dtype == "bf16":
        backend, experts_class = unquantized.select_unquantized_moe_backend(config)
    elif dtype == "nvfp4":
        backend, experts_class = nvfp4.select_nvfp4_moe_backend(config, kNvfp4Static, kNvfp4Dynamic)
    else:
        weight, act = {
            "fp8": (kFp8StaticTensorSym, kFp8StaticTensorSym),
            "fp8_dynamic": (kFp8StaticTensorSym, kFp8DynamicTensorSym),
            "fp8_block": (kFp8Static128BlockSym, kFp8Dynamic128Sym),
        }[dtype]
        backend, experts_class = fp8.select_fp8_moe_backend(config, weight, act, allow_vllm_cutlass=allow_vllm_cutlass)
    mode = "monolithic" if issubclass(experts_class, FusedMoEExpertsMonolithic) else "modular"
    route = {"requested_backend": backend_request, "selected_backend": backend.value,
             "expert_class": experts_class.__name__, "implementation": mode, "precision": dtype,
             "activation": activation, "routing_method": routing, "parallel": asdict(parallel),
             "allow_vllm_cutlass": allow_vllm_cutlass,
             "hidden_size": hidden, "intermediate_size": intermediate, "num_experts": experts,
             "top_k": topk, "vllm": __version__, "source": "installed_vllm_oracle"}
    return config, backend, experts_class, route


def prepare(dtype, w13, w2, top_k, *, allow_vllm_cutlass=False, disposable=False, ep=1, storage=None):
    from collect import fp8_weight

    e, h, i = w2.shape
    config, backend, experts_class, route = select(dtype, h, i, e * ep, top_k, ep=ep,
                                                   allow_vllm_cutlass=allow_vllm_cutlass)
    layer = torch.nn.Module()
    layer.moe_config = config
    layer.activation = config.activation
    layer.intermediate_size_per_partition = i
    if dtype == "bf16":
        a, b = unquantized.convert_to_unquantized_kernel_format(backend, config, w13 if disposable else w13.clone(), w2 if disposable else w2.clone())
        kernel = unquantized.make_unquantized_moe_kernel(FUSED_MOE_UNQUANTIZED_CONFIG, config, backend, experts_class)
    elif dtype == "nvfp4":
        from flashinfer.quantization import nvfp4_quantize
        from flashinfer import SfLayout

        scale = torch.tensor([1 / (448 * 6)], device=w13.device)
        s2a = scale.expand(e).contiguous()
        s2b = s2a.clone()
        sa = s2a.clone()
        sb = s2b.clone()

        def weights(w):
            experts, n, k = w.shape
            packed = torch.empty((experts, n, k // 2), device=w.device, dtype=torch.uint8)
            scales = torch.empty((experts, n, k // 16), device=w.device, dtype=torch.float8_e4m3fn)
            chunk = max(1, (32 << 20) // (n * k))
            for start in range(0, experts, chunk):
                stop = min(start + chunk, experts)
                q, sf = nvfp4_quantize(w[start:stop].flatten(0, 1), 1 / scale, sfLayout=SfLayout.layout_linear)
                packed[start:stop].copy_(q.reshape(stop - start, n, -1))
                scales[start:stop].copy_(sf.view(torch.float8_e4m3fn).reshape(stop - start, n, -1))
            return packed, scales

        a, wa = weights(w13)
        b, wb = weights(w2)
        a, wa, s2a, sa, b, wb, s2b, sb = nvfp4.convert_to_nvfp4_moe_kernel_format(
            backend, layer, a, wa, s2a, sa, b, wb, s2b, sb, True)
        q = nvfp4.make_nvfp4_moe_quant_config(backend, wa, wb, s2a, s2b, sa, sb)
        kernel = nvfp4.make_nvfp4_moe_kernel(q, config, experts_class, backend)
        for name, value in {"w13_weight_scale_2": s2a, "w2_weight_scale_2": s2b,
                            "w13_input_scale": sa, "w2_input_scale": sb}.items():
            layer.register_parameter(name, torch.nn.Parameter(value, requires_grad=False))
        kernel.fused_experts.process_weights_after_loading(layer)
    else:
        block = dtype == "fp8_block"
        block_shape = [128, 128] if block else None
        if block:
            layer.weight_block_size = block_shape
        a, wa = fp8_weight(w13, block)
        b, wb = fp8_weight(w2, block)
        sa = torch.tensor(.003, device=w13.device) if dtype == "fp8" else None
        sb = torch.tensor(.001, device=w13.device) if dtype == "fp8" else None
        a, b, wa, wb = fp8.convert_to_fp8_moe_kernel_format(backend, layer, a, b, wa, wb, sa, sb)
        q = fp8.make_fp8_moe_quant_config(backend, wa, wb, sa, sb, block_shape=block_shape)
        kernel = fp8.make_fp8_moe_kernel(q, config, experts_class, backend)

    if storage is not None and dtype != "bf16":
        for name, tensor in (("w13", a), ("w2", b), ("scale13", wa), ("scale2", wb)):
            storage[name] = {"shape": list(tensor.shape), "bytes": tensor.nbytes, "dtype": str(tensor.dtype)}
    monolithic = route["implementation"] == "monolithic"
    route["boundary"] = ("prepared_router_logits_to_combined_tokens" if monolithic
                         else "prepared_routing_to_combined_tokens")
    route["prepare_finalize_class"] = type(kernel.impl.prepare_finalize).__name__

    def bind(x, ids=None, router=None, logits=None):
        kwargs = dict(hidden_states=x, w1=a, w2=b, activation=config.activation, global_num_experts=e * ep,
                      expert_map=None, apply_router_weight_on_input=False)
        if monolithic:
            if logits is None:
                logits = torch.full((x.size(0), e * ep), -80, device=x.device, dtype=torch.float32)
                logits.scatter_(1, ids.long(), 0.)
            return lambda: kernel.apply_monolithic(**kwargs, router_logits=logits, routing_sink=None)
        if logits is not None and ids is None:
            from vllm.model_executor.layers.fused_moe.router.fused_topk_router import fused_topk
            router, ids, _ = fused_topk(x, logits, top_k, renormalize=True)
        return lambda: kernel.apply(**kwargs, topk_weights=router, topk_ids=ids)

    return bind, route


def execute(dtype, x, w13, w2, ids, router, *, allow_vllm_cutlass=False):
    bind, route = prepare(dtype, w13, w2, ids.shape[1], allow_vllm_cutlass=allow_vllm_cutlass)
    return bind(x, ids, router), route


def model_route(path, tp, ep, dp, backend_request):
    root = json.loads(path.read_text())
    config = root.get("text_config", root)
    model_type = root["model_type"]
    quant = root.get("quantization_config", config.get("quantization_config", {}))
    role = {"model_type": model_type, "config": path.name, "config_sha256": sha256(path.read_bytes()).hexdigest(),
            "source": "installed_vllm_oracle_using_model_config", "evidence_kind": "selection_only"}
    if model_type.startswith("deepseek_v4") and config.get("expert_dtype") == "fp4":
        return role | {"precision": "mxfp4", "status": "out_of_scope",
                       "reason": "DeepSeek V4 FP4 experts are MXFP4. Native MegaMoE has a separate model entry."}
    if quant.get("quant_method") == "mxfp8":
        return role | {"precision": "mxfp8", "status": "out_of_scope",
                       "reason": "MXFP8 uses a separate quantization scheme."}
    h, i = config["hidden_size"], config["moe_intermediate_size"]
    experts = config.get("n_routed_experts", config.get("num_experts"))
    topk = config["num_experts_per_tok"]
    if quant.get("weight_block_size") == [128, 128]:
        precision = "fp8_block"
    elif quant.get("quant_method") == "fp8":
        precision = "fp8_dynamic" if quant.get("activation_scheme") == "dynamic" else "fp8"
    elif not quant:
        precision = "bf16"
    else:
        return role | {"status": "out_of_scope", "reason": "unrecognized model quantization scheme"}
    if model_type == "deepseek_v3":
        routing = "DeepSeekV3"
    else:
        routing = "Renormalize" if config.get("norm_topk_prob", True) else "Default"
    _, _, _, row = select(precision, h, i, experts, topk, routing=routing,
                          backend_request=backend_request, tp=tp, ep=ep, dp=dp)
    return row | role


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--precision", choices=("bf16", "fp8", "fp8_dynamic", "fp8_block", "nvfp4"))
    parser.add_argument("--routes-only", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--model-config", type=Path, nargs="+")
    parser.add_argument("--tp", type=int, default=1)
    parser.add_argument("--ep", type=int, default=1)
    parser.add_argument("--dp", type=int, default=1)
    parser.add_argument("--moe-backend", default="auto")
    parser.add_argument("--allow-vllm-cutlass", action="store_true")
    args = parser.parse_args()
    with args.output.open("w") as stream:
        if args.model_config:
            for path in args.model_config:
                row = model_route(path, args.tp, args.ep, args.dp, args.moe_backend)
                stream.write(json.dumps(row) + "\n")
                stream.flush()
        elif args.routes_only:
            dtypes = [args.precision] if args.precision else ("bf16", "fp8", "fp8_dynamic", "fp8_block", "nvfp4")
            for dtype in dtypes:
                variants = [("Renormalize", 1, 1, False), ("Renormalize", 4, 1, False), ("DeepSeekV3", 1, 8, False)]
                if dtype == "fp8_dynamic":
                    variants.append(("Renormalize", 1, 1, True))
                for routing, tp, ep, allow_cutlass in variants:
                    try:
                        _, _, _, row = select(dtype, 4096, 1536, 128, 8, routing=routing, tp=tp, ep=ep,
                                              allow_vllm_cutlass=allow_cutlass)
                    except (ValueError, NotImplementedError) as exc:
                        row = {"precision": dtype, "routing_method": routing, "tp": tp, "ep": ep, "error": str(exc)}
                    stream.write(json.dumps(row) + "\n")
                    stream.flush()
        else:
            if not args.precision:
                parser.error("select an executable fixture precision")
            from vllm.v1.worker.workspace import init_workspace_manager

            init_workspace_manager(torch.device("cuda", torch.cuda.current_device()))
            factory = partial(execute, allow_vllm_cutlass=args.allow_vllm_cutlass)
            with torch.inference_mode():
                for row in cases(args.precision, "vllm_auto", args.smoke, factory=factory):
                    stream.write(json.dumps(row) + "\n")
                    stream.flush()


if __name__ == "__main__":
    main()
