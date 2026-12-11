"""CUDA Graph interventions on the selected FlashInfer NVFP4 launcher."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
from unittest.mock import patch

import torch
from flashinfer import fused_moe
from flashinfer.fused_moe.core import (
    allocate_trtllm_moe_canonical_routing,
    canonicalize_trtllm_moe_routing_,
)
from vllm.model_executor.layers.fused_moe.router.fused_topk_router import fused_topk
from vllm.v1.worker.workspace import init_workspace_manager

from archive_run import capture, routing_helper, split_graph_trace
from collect import timed
from nvfp4_counter import graph_for
from production import prepare
from moe_sim.calibration import read_rows
from moe_sim.kernel.production import lower_kernels
from moe_sim.simulator.production import is_nvfp4_wide


def metadata(x, logits, ids, options):
    experts = logits.size(1)
    k = ids.size(1)
    native = allocate_trtllm_moe_canonical_routing(logits, top_k=k, tile_n=192)
    canonicalize_trtllm_moe_routing_(
        native, logits, options["routing_bias"], x, top_k=k, n_group=options["n_group"],
        topk_group=options["topk_group"], local_expert_offset=0, local_num_experts=experts,
        routed_scaling_factor=options["routed_scaling_factor"],
        routing_method_type=options["routing_method_type"], use_routing_scales_on_input=False,
        use_deep_seek_fp8=False, norm_topk_prob=True, enable_pdl=True,
    )
    if not torch.equal(ids.sort(1).values, native.routing_replay_ids.sort(1).values):
        raise ValueError("canonical and production routing selected different experts")
    _, padded, _, permuted, _, expert, limit, count = native.scratch
    n = count.item()
    valid = limit[:n].to(torch.int64) - torch.arange(n, device=x.device) * 192
    hist = torch.bincount(ids.int().flatten(), minlength=experts).tolist()
    cta_experts = expert[:n].tolist()
    valid_rows = valid.tolist()
    reconstructed = Counter()
    for expert_id, rows in zip(cta_experts, valid_rows, strict=True):
        if not 0 <= expert_id < experts or not 1 <= rows <= 192:
            raise ValueError("invalid canonical CTA metadata")
        reconstructed[expert_id] += rows
    if [reconstructed[e] for e in range(experts)] != hist or padded.item() != n * 192:
        raise ValueError("canonical CTA metadata does not conserve routed assignments")
    address_spans = []
    for j, rows in enumerate(valid_rows):
        tokens = permuted[j * 192:j * 192 + rows]
        address_spans.append((tokens.max() - tokens.min() + 1).item())
    return native, dict(histogram=hist, cta_experts=cta_experts, valid_rows=valid_rows,
                        padded_tokens=padded.item(), token_address_spans=address_spans)


def route_logits(helper, case, seed, x):
    t, e, k = (case[key] for key in ("num_tokens", "num_experts", "topk"))
    if case["distribution"] == "balanced":
        logits = helper.balanced_logits(t, e, k)
    else:
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            logits = helper.power_law_logits_v3(t, e, k, 1, float(case["distribution"].rsplit("_", 1)[1]))
    logits = logits.to(device=x.device, dtype=torch.float32)
    _, ids, _ = fused_topk(x, logits, k, renormalize=True)
    selected = torch.full_like(logits, -80.)
    selected.scatter_(1, ids.long(), logits.gather(1, ids.long()))
    return selected, ids


def observe(call, boundary, case):
    graph, output = graph_for(call)
    traces = capture([graph.replay] * 3)
    projections = []
    for trace in traces:
        stages = lower_kernels([ev["name"] for ev in trace], boundary)
        projections.append({s.kind: (ev["name"], ev["duration_us"], is_nvfp4_wide(case, s))
                            for s, ev in zip(stages, trace, strict=True) if s.tile})
    signature = {k: value[0] for k, value in projections[0].items()}
    if any({k: value[0] for k, value in row.items()} != signature for row in projections):
        raise ValueError("projection changed between identical Graph replays")
    if not torch.isfinite(output).all().item():
        raise ValueError("nonfinite MoE diagnostic output")
    _, samples = timed(call, samples=15, repeats=1)
    return output, dict(signature=signature, wide=projections[0]["w13"][2],
                        graph_us=median(samples), samples_us=samples,
                        stages_us={k: median(row[k][1] for row in projections) for k in signature})


def graph_group(functions, boundary, keep_outputs=False):
    def run():
        if keep_outputs:
            return tuple(fn() for fn in functions)
        value = None
        for fn in functions:
            value = fn()
        return value

    graph, output = graph_for(run)
    last = output[-1] if keep_outputs else output
    traces = split_graph_trace(capture([graph.replay])[0], len(functions))
    stages = []
    signatures = []
    for trace in traces:
        lowered = lower_kernels([ev["name"] for ev in trace], boundary)
        stages.append({s.kind: ev["duration_us"] for s, ev in zip(lowered, trace, strict=True) if s.tile})
        signatures.append({s.kind: ev["name"] for s, ev in zip(lowered, trace, strict=True) if s.tile})
    _, samples = timed(run, samples=18, repeats=1)
    return last, dict(stages_us=stages, signatures=signatures, graph_us=median(samples) / len(functions))


def live_graph(bind, x, routes, boundary):
    logits = routes[0].clone()
    graph, output = graph_for(bind(x, logits=logits))
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    samples = []
    traces = []
    for selected in routes:
        logits.copy_(selected)
        torch.cuda.synchronize()
        begin.record()
        graph.replay()
        end.record()
        end.synchronize()
        samples.append(begin.elapsed_time(end) * 1000.)
        trace = capture([graph.replay])[0]
        stages = lower_kernels([v["name"] for v in trace], boundary)
        traces.append({s.kind: v["duration_us"] for s, v in zip(stages, trace, strict=True) if s.tile})
    expected = bind(x, logits=routes[-1])()
    return dict(graph_us=median(samples), stages_us=traces,
                final_output_equivalent=torch.allclose(expected, output, rtol=.015, atol=.0005))


def experiment(reference, helper, device):
    case = reference["case"]
    h, i, e, k, t = (case[key] for key in ("hidden_size", "inter_size", "num_experts", "topk", "num_tokens"))
    rng = torch.Generator(device=device).manual_seed(reference["weight_seed"])
    w13 = torch.empty((e, 2 * i, h), device=device, dtype=torch.bfloat16).normal_(std=h ** -.5, generator=rng)
    w2 = torch.empty((e, h, i), device=device, dtype=torch.bfloat16).normal_(std=i ** -.5, generator=rng)
    bind, route = prepare("nvfp4", w13, w2, k, disposable=True)
    del w13, w2
    rng.manual_seed(int(case["id"][:15], 16))
    x = torch.empty((t, h), device=device, dtype=torch.bfloat16).normal_(std=.25, generator=rng)
    logits, helper_ids = route_logits(helper, case, reference["routing_seeds"][0], x)
    original = fused_moe.trtllm_fp4_block_scale_moe
    call = bind(x, logits=logits)
    launch = {}
    actual_ids = torch.full((t, k), -1, device=device, dtype=torch.int16)

    def capture_ids(**options):
        launch.update(options)
        return original(**(options | {"routing_replay_out": actual_ids}))

    with patch.object(fused_moe, "trtllm_fp4_block_scale_moe", capture_ids):
        production_output = call()
    torch.cuda.synchronize()
    if (actual_ids < 0).any().item() or (actual_ids >= e).any().item():
        raise ValueError("invalid production routing IDs")
    native, info = metadata(x, logits, actual_ids, launch)
    output, base = observe(call, route["boundary"], case)
    if not torch.equal(output, production_output):
        raise ValueError("routing diagnostics altered the baseline output")
    variants = {"production": base | info}

    token_order = torch.randperm(t, generator=rng, device=device)
    x_perm, logits_perm = x[token_order], logits[token_order]
    _, info = metadata(x_perm, logits_perm, actual_ids[token_order], launch)
    changed, measured = observe(bind(x_perm, logits=logits_perm), route["boundary"], case)
    variants["token_order"] = measured | info | {"output_equivalent": torch.allclose(
        output[token_order], changed, rtol=.015, atol=.0005)}

    # Rotate entire logical experts and their quantized weights in the same way.
    expert_order = torch.randperm(e, generator=rng, device=device)
    inverse = expert_order.argsort()
    reordered = {}
    for name, value in launch.items():
        if isinstance(value, torch.Tensor) and value.ndim and value.shape[0] == e and (
            name.startswith("gemm") or name.startswith("output")
        ):
            reordered[name] = value.index_select(0, expert_order)
    logits_perm = logits[:, expert_order].contiguous()
    ids_perm = inverse[actual_ids.long()].short()
    _, info = metadata(x, logits_perm, ids_perm, launch)
    with patch.object(fused_moe, "trtllm_fp4_block_scale_moe",
                      lambda **options: original(**(options | reordered))):
        changed, measured = observe(bind(x, logits=logits_perm), route["boundary"], case)
    variants["expert_order"] = measured | info | {"output_equivalent": torch.allclose(
        output, changed, rtol=.015, atol=.0005)}

    def routed(**options):
        options.pop("routing_logits")
        for name in ("routing_replay_out",):
            options.pop(name, None)
        return fused_moe.trtllm_fp4_block_scale_routed_moe(
            topk_ids=(actual_ids.int(), native.expert_weights), **options)

    try:
        with patch.object(fused_moe, "trtllm_fp4_block_scale_moe", routed):
            changed, measured = observe(call, route["boundary"], case)
        variants["precomputed"] = measured | {"output_equivalent": torch.allclose(
            output, changed, rtol=.015, atol=.0005)}
    except (RuntimeError, TypeError, ValueError) as exc:
        variants["precomputed"] = {"supported": False, "reason": str(exc)}
    for value in variants.values():
        if "signature" in value:
            value["matched_projections"] = value["signature"] == base["signature"]
    route_inputs = []
    for seed in reference["routing_seeds"]:
        selected, _ = route_logits(helper, case, seed, x)
        route_inputs.append(selected)
    functions = [bind(x, logits=selected) for selected in route_inputs]
    if len(functions) == 1:
        functions *= 5
    last = functions[-1]()
    groups = {}
    for name, payloads, keep in (
        ("identical_routes", [call] * len(functions), False),
        ("identical_routes_distinct_buffers", [bind(x, logits=logits.clone()) for _ in functions], False),
        ("seed_sequence", functions, False),
        ("seed_sequence_keep_outputs", functions, True),
    ):
        final, stats = graph_group(payloads, route["boundary"], keep_outputs=keep)
        expected = output if name == "identical_routes" else last
        groups[name] = stats | {"final_output_equivalent": torch.allclose(expected, final, rtol=.015, atol=.0005)}
    with patch.object(fused_moe, "trtllm_fp4_block_scale_moe",
                      lambda **options: original(**(options | {"enable_pdl": False}))):
        final, stats = graph_group(functions, route["boundary"])
    groups["seed_sequence_no_pdl"] = stats | {"final_output_equivalent": torch.allclose(
        last, final, rtol=.015, atol=.0005)}
    groups["single_node_live_logits"] = live_graph(bind, x, route_inputs, route["boundary"])
    return dict(case=case, route=route, variants=variants, matched_collector_ids=torch.equal(
        actual_ids.sort(1).values, helper_ids.short().sort(1).values),
        matched_collector_histogram=variants["production"]["histogram"] == reference["histograms"][0],
        graph_groups=groups)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, nargs="+", required=True)
    parser.add_argument("--routing-helper", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--case-id", nargs="+", required=True)
    args = parser.parse_args()
    helper = routing_helper(args.routing_helper)
    digest = sha256(args.routing_helper.read_bytes()).hexdigest()
    rows = [r for path in args.raw for r in read_rows(path) if r["case"]["id"] in args.case_id]
    if len(rows) != len(set(args.case_id)) or any(
        r["status"] != "ok" or r["routing_helper_sha256"] != digest
        or r["case"]["split"] not in {"wide_primitive", "routing_primitive"} for r in rows
    ):
        raise ValueError("routing probe requires successful independent traces and the original helper")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda", torch.cuda.current_device())
    init_workspace_manager(device)
    with torch.inference_mode(), args.out.open("w") as src:
        for row in rows:
            print(row["case"], flush=True)
            src.write(json.dumps(experiment(row, helper, device), allow_nan=False) + "\n")
            src.flush()
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
