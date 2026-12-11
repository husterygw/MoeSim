"""Resumable single-B200 run of exact ops_simu shapes or independent probes."""

import argparse
from collections import defaultdict
from functools import lru_cache
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
from statistics import mean, median
import sys
import traceback
from unittest.mock import patch

import torch
from vllm.v1.worker.workspace import init_workspace_manager
from vllm.model_executor.layers.fused_moe.router.fused_topk_router import fused_topk

from collect import timed
from production import prepare
from moe_sim.calibration import read_rows
from moe_sim.microarch import file_digest
from moe_sim.workload.archive import (
    COUNTS, DIMENSIONS, SERVICE_HISTOGRAMS, archive_cases, compact_cases, primitive_cases, service_cases,
    short_service_cases, small_expert_cases, wide_cases,
)


def routing_helper(path):
    spec = spec_from_file_location("moe_archive_routing", path)
    helper = module_from_spec(spec)
    sys.modules[spec.name] = helper
    spec.loader.exec_module(helper)
    return helper


def capture(functions):
    markers = {f"moe_fixture_route_{i}": i for i in range(len(functions))}
    cuda = torch.profiler.ProfilerActivity.CUDA
    cpu = torch.profiler.ProfilerActivity.CPU
    with torch.profiler.profile(activities=[cpu, cuda]) as profiler:
        for name, fn in zip(markers, functions):
            with torch.profiler.record_function(name):
                fn()
                torch.cuda.synchronize()
    events = profiler.events()
    windows = [(e.time_range.start, e.time_range.end, markers[e.name])
               for e in events if e.name in markers]
    traces = [[] for _ in functions]
    for event in sorted(events, key=lambda e: e.time_range.start):
        if event.name in markers or not str(event.device_type).endswith("CUDA"):
            continue
        for start, end, index in windows:
            if start <= event.time_range.start <= end:
                traces[index].append({"name": event.name, "duration_us": event.device_time_total,
                                      "start_us": event.time_range.start - start})
                break
    if any(not events for events in traces):
        raise RuntimeError("missing a CUDA profiling window")
    return traces


def split_graph_trace(events, seed_count):
    if not events:
        raise ValueError("empty measured CUDA Graph")
    first = events[0]["name"]
    starts = [i for i, event in enumerate(events) if event["name"] == first]
    if len(starts) != seed_count:
        raise ValueError(f"observed {len(starts)} seed starts for {seed_count} routing inputs")
    result = []
    for start, stop in zip(starts, starts[1:] + [len(events)], strict=True):
        start_time = events[start]["start_us"]
        result.append([event | {"start_us": event["start_us"] - start_time} for event in events[start:stop]])
    return result


def trace_graph(function, shape, seed_count):
    function()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    # CUPTI traces the payload graph without external timer nodes.
    with torch.cuda.graph(graph):
        output = function()
    graph.replay()
    torch.cuda.synchronize()
    if output.shape != shape or not torch.isfinite(output).all().item():
        raise RuntimeError("invalid CUDA Graph output")
    return split_graph_trace(capture([graph.replay])[0], seed_count), graph, output


def pdl_control(call, shape, precision, samples):
    from flashinfer import fused_moe

    name = {
        "bf16": "trtllm_bf16_moe", "fp8": "trtllm_fp8_per_tensor_scale_moe",
        "fp8_block": "trtllm_fp8_block_scale_moe", "nvfp4": "trtllm_fp4_block_scale_moe",
    }[precision]
    original = getattr(fused_moe, name)
    observations = []
    baseline = None
    for enabled in (True, False):
        interceptions = 0

        def launch(**kwargs):
            nonlocal interceptions
            interceptions += 1
            return original(**(kwargs | {"enable_pdl": enabled}))

        with patch.object(fused_moe, name, launch):
            trace, _, output = trace_graph(call, shape, 1)
            _, elapsed = timed(call, samples=samples, repeats=1)
        if not interceptions:
            raise ValueError(f"the selected MoE path did not call {name}")
        if baseline is None:
            baseline = output
        observations.append(dict(enable_pdl=enabled, trace=trace[0], samples_us=elapsed,
                                 comparable_output=torch.allclose(baseline, output, rtol=.015, atol=.0005)))
    return observations



def exact_routing(case, device):
    experts = case["num_experts"]
    pattern = SERVICE_HISTOGRAMS[case["distribution"]]
    if experts % (2 * len(pattern)) or case["topk"] != 2:
        raise ValueError("the matched fixture requires two equal expert partitions")
    counts = list(pattern) * (experts // (2 * len(pattern)))
    first = torch.arange(experts // 2, device=device, dtype=torch.int32)
    counts_device = torch.tensor(counts, device=device)
    left = first.repeat_interleave(counts_device)
    right = left.roll(left.numel() // 3) + experts // 2
    ids = torch.stack((left, right), dim=1)
    if len(ids) != case["num_tokens"]:
        raise ValueError("matched fixture does not conserve tokens")
    if case["distribution"].endswith("_shuffled"):
        generator = torch.Generator(device=device).manual_seed(4819)
        ids = ids[torch.randperm(len(ids), device=device, generator=generator)]
    return ids, counts * 2


def collect(args):
    helper = routing_helper(args.routing_helper)
    helper_sha = file_digest(args.routing_helper)
    if args.compact_suite:
        cases = compact_cases(args.compact_suite)
    elif args.wide_suite == "service_primitive":
        cases = service_cases()
    elif args.wide_suite in {"short_primitive", "short_heldout"}:
        cases = short_service_cases(args.wide_suite)
    elif args.wide_suite:
        cases = wide_cases(args.wide_suite)
    elif args.small_experts:
        cases = small_expert_cases()
    elif args.primitive:
        cases = primitive_cases()
    else:
        cases = archive_cases(args.archive)
    if args.case_id:
        cases = [case for case in cases if case["id"] in args.case_id and case["precision"] == args.precision]
        if len(cases) != len(set(args.case_id)):
            raise ValueError("case IDs must belong to the selected precision and split")
    found = {r["case"]["id"] for r in read_rows(args.output)} if args.output.exists() else set()
    baseline = {r["case"]["id"]: r for path in args.baseline for r in read_rows(path)}
    baseline_hashes = {path.name: file_digest(path) for path in args.baseline}
    groups = defaultdict(list)
    for case in cases:
        if case["precision"] != args.precision:
            continue
        groups[tuple(case[key] for key in DIMENSIONS)].append(case)
    if args.smoke:
        sizes = sorted(groups, key=lambda shape: shape[0] * shape[1] * shape[2])
        groups = {key: [rows[0], rows[-1]] for key in (sizes[0], sizes[-1]) if (rows := groups[key])}
    elif args.shard_count > 1:
        groups = {key: value for i, (key, value) in enumerate(groups.items()) if i % args.shard_count == args.shard_index}
    device = torch.device("cuda", torch.cuda.current_device())
    init_workspace_manager(device)
    timing_samples = 6 if args.smoke else (6 if args.primitive else args.samples)
    rng = torch.Generator(device=device)

    @lru_cache(maxsize=3)
    def logits_for(tokens, experts, topk, distribution, split):
        seed_value = json.dumps([tokens, experts, topk, distribution, split]).encode()
        seed = int.from_bytes(sha256(seed_value).digest()[:8], "little") >> 1
        if distribution == "balanced":
            return (helper.balanced_logits(tokens, experts, topk),), [seed]
        seeds = [seed + i for i in range(2 if args.primitive else 5)]
        values = []
        for value in seeds:
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(value)
                values.append(helper.power_law_logits_v3(tokens, experts, topk, 1,
                                                         float(distribution.rsplit("_", 1)[1])))
        return tuple(values), seeds

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with torch.inference_mode(), args.output.open("a") as stream:
        def write(row):
            stream.write(json.dumps(row, allow_nan=False) + "\n")
            stream.flush()

        for (h, i, e, topk), all_cases in groups.items():
            pending = [case for case in all_cases if case["id"] not in found]
            if not pending:
                continue
            print(f"{args.precision} geometry={(h, i, e, topk)} remaining={len(pending)}", flush=True)
            try:
                weight_seed = int.from_bytes(sha256(f"{h},{i},{e}".encode()).digest()[:8], "little") >> 1
                rng.manual_seed(weight_seed)
                w13 = torch.empty((e, 2 * i, h), device=device, dtype=torch.bfloat16).normal_(std=h ** -.5, generator=rng)
                w2 = torch.empty((e, h, i), device=device, dtype=torch.bfloat16).normal_(std=i ** -.5, generator=rng)
                bind, route = prepare(args.precision, w13, w2, topk, disposable=True)
                del w13, w2
            except (RuntimeError, ValueError, NotImplementedError, AssertionError) as exc:
                print(traceback.format_exc(), file=sys.stderr, flush=True)
                for case in pending:
                    write(dict(case=case, status="failed", phase="weight_preparation", error=str(exc)[:2600]))
                w13 = w2 = None
                torch.cuda.empty_cache()
                continue
            for case in pending:
                graph = profiled_output = None
                n = case["num_tokens"]
                phase = "routing"
                try:
                    generator_seed = int(case["id"][:15], 16)
                    rng.manual_seed(generator_seed)
                    x = torch.empty((n, h), dtype=torch.bfloat16, device=device).normal_(std=.25, generator=rng)
                    functions, histograms = [], []
                    if case["distribution"] in SERVICE_HISTOGRAMS:
                        ids, expected = exact_routing(case, device)
                        weights = torch.full_like(ids, 1 / topk, dtype=torch.float32)
                        histogram = torch.bincount(ids.flatten(), minlength=e).tolist()
                        if histogram != expected:
                            raise ValueError("matched fixture did not produce the requested histogram")
                        functions.append(bind(x, ids, weights))
                        histograms.append(histogram)
                        candidates, seeds = (), [generator_seed]
                    else:
                        candidates, seeds = logits_for(n, e, topk, case["distribution"], case["split"])
                    for logits in candidates:
                        logits = logits.to(device=device, dtype=torch.float32)
                        weights, ids, _ = fused_topk(x, logits, topk, renormalize=True)
                        histogram = torch.bincount(ids.flatten(), minlength=e).tolist()
                        if sum(histogram) != n * topk or len(histogram) != e or max(histogram) > n:
                            raise ValueError("routing did not conserve unique token/expert assignments")
                        # Preserve the collector's winning scores and break any
                        # selection ties at the monolithic interface using the vLLM router's IDs.
                        selected = torch.full_like(logits, -80.)
                        selected.scatter_(1, ids.long(), logits.gather(1, ids.long()))
                        functions.append(bind(x, ids, weights, logits=selected))
                        histograms.append(histogram)

                    def call_group():
                        output = None
                        for fn in functions:
                            output = fn()
                        return output

                    phase = "cuda_trace"
                    if args.per_route_graph:
                        traces = [trace_graph(fn, x.shape, 1)[0][0] for fn in functions]
                        protocol = "single_weight_independent_cuda_graph_per_routing_seed"
                    else:
                        traces, graph, profiled_output = trace_graph(call_group, x.shape, len(functions))
                        protocol = "single_weight_cuda_graph_routing_seeds"
                    phase = "graph_measurement"
                    previous = baseline.get(case["id"], {})
                    signature = [[event["name"] for event in trace] for trace in traces]
                    previous_signature = [[event["name"] for event in trace] for trace in previous.get("cuda_traces", [])]
                    reuse_timing = (
                        previous.get("status") == "ok" and previous.get("case") == case
                        and previous.get("histograms") == histograms and previous.get("weight_seed") == weight_seed
                        and previous.get("routing_helper_sha256") == helper_sha and previous.get("route") == route
                        and previous_signature == signature and previous.get("protocol") == protocol
                    )
                    if reuse_timing:
                        samples = previous["samples_us"]
                    elif args.per_route_graph:
                        per_route = [timed(fn, samples=timing_samples, repeats=1)[1] for fn in functions]
                        samples = [mean(values) for values in zip(*per_route, strict=True)]
                    else:
                        output, samples = timed(call_group, samples=timing_samples, repeats=1)
                        samples = [value / len(functions) for value in samples]
                    controls = ({"pdl_control": pdl_control(functions[0], x.shape, args.precision, timing_samples)}
                                if args.pdl_control else {})
                    write(dict(case=case, status="ok", kind="archive_moe", route=route, routing_helper_sha256=helper_sha,
                               routing_seeds=seeds, weight_seed=weight_seed, histograms=histograms,
                               samples_us=samples, median_us=median(samples), cuda_traces=traces,
                               protocol=protocol, trace_protocol="matching_cuda_graph_payload",
                               **({"routing_samples_us": per_route} if args.per_route_graph and not reuse_timing else {}),
                               timing_evidence="verified_prior_graph_samples" if reuse_timing else "fresh_cuda_graph_samples",
                               timing_baseline_sha256=baseline_hashes if reuse_timing else {},
                               device=torch.cuda.get_device_name(device), torch=torch.__version__, **controls))
                    functions.clear()
                    output = x = graph = profiled_output = None
                except (RuntimeError, ValueError, NotImplementedError, AssertionError) as exc:
                    assertion = traceback.extract_tb(exc.__traceback__)[-1]
                    error = str(exc) or f"{type(exc).__name__}: {assertion.line}"
                    print(f"{case['id']} {phase}: {error}", file=sys.stderr, flush=True)
                    write(dict(case=case, status="failed", phase=phase, error=error[:2600], route=route))
                    graph = profiled_output = None
                    torch.cuda.empty_cache()
            del bind
            if "fn" in locals():
                del fn
            if "functions" in locals():
                functions.clear()
            torch.cuda.empty_cache()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    split = p.add_mutually_exclusive_group(required=True)
    split.add_argument("--archive", type=Path)
    split.add_argument("--primitive", action="store_true")
    split.add_argument("--small-experts", action="store_true", help="B200 validation with 4, 6 and 32 local experts")
    split.add_argument("--compact-suite", choices=("compact_primitive", "compact_heldout", "compact_reserve",
                                                  "compact_pdl_small"))
    split.add_argument("--wide-suite", choices=("wide_primitive", "wide_heldout", "service_primitive", "service_heldout",
                                               "routing_primitive", "routing_heldout", "routing_reserve",
                                               "short_primitive", "short_heldout"))
    p.add_argument("--routing-helper", type=Path, required=True)
    p.add_argument("--precision", choices=COUNTS, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--samples", type=int, default=30)
    p.add_argument("--per-route-graph", action="store_true", help="capture and time each routing seed independently")
    p.add_argument("--pdl-control", action="store_true", help="compare first route with PDL enabled and disabled")
    p.add_argument("--case-id", nargs="+")
    p.add_argument("--baseline", type=Path, nargs="+", default=())
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--shard-count", type=int, default=1)
    p.add_argument("--shard-index", type=int, default=0)
    args = p.parse_args()
    if args.wide_suite and args.precision != "nvfp4":
        p.error("the wide-suite only contains NVFP4")
    if args.small_experts and not args.per_route_graph:
        p.error("the small-expert validation requires independent routing Graphs")
    if args.pdl_control and (args.compact_suite not in {"compact_primitive", "compact_pdl_small"}
                             or not args.per_route_graph):
        p.error("PDL controls require independent routing Graphs on the compact calibration suite")
    if args.samples < 6 or not 0 <= args.shard_index < args.shard_count:
        p.error("invalid samples or shard")
    collect(args)


if __name__ == "__main__":
    main()
