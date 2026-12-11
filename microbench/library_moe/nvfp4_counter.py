"""Capture NVFP4 projection counters on the full-tile and tail calibration suites."""

import argparse
import json
from pathlib import Path

import torch
from vllm.v1.worker.workspace import init_workspace_manager

from archive_run import exact_routing
from production import prepare
from moe_sim.workload.archive import service_cases, short_service_cases


def fixture(case, device):
    h, i, e, k, t = (case[key] for key in ("hidden_size", "inter_size", "num_experts", "topk", "num_tokens"))
    gen = torch.Generator(device=device).manual_seed(4819)
    x = torch.empty((t, h), device=device, dtype=torch.bfloat16).normal_(std=.25, generator=gen)
    w13 = torch.empty((e, 2 * i, h), device=device, dtype=torch.bfloat16).normal_(std=h ** -.5, generator=gen)
    w2 = torch.empty((e, h, i), device=device, dtype=torch.bfloat16).normal_(std=i ** -.5, generator=gen)
    ids, expected = exact_routing(case, device)
    weights = torch.full_like(ids, 1 / k, dtype=torch.float32)
    bind, details = prepare("nvfp4", w13, w2, k, disposable=True)
    histogram = torch.bincount(ids.flatten(), minlength=e).tolist()
    if histogram != expected:
        raise ValueError("counter fixture did not reproduce the Graph routing histogram")
    return bind(x, ids, weights), histogram, details


def graph_for(call):
    call()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        result = call()
    for _ in range(3):
        graph.replay()
    torch.cuda.synchronize()
    return graph, result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--case-id", nargs="+")
    parser.add_argument("--probe-index", nargs="+", type=int)
    suites = parser.add_mutually_exclusive_group(required=True)
    suites.add_argument("--service-suite", action="store_true")
    suites.add_argument("--short-suite", action="store_true")
    args = parser.parse_args()
    cases = short_service_cases("short_primitive") if args.short_suite else service_cases()
    if args.probe_index is not None:
        cases = [cases[i] for i in args.probe_index]
    if args.case_id is not None:
        cases = [case for case in cases if case["id"] in args.case_id]
        if len(cases) != len(set(args.case_id)):
            parser.error("case IDs must be present in the selected probe suite")

    device = torch.device("cuda", torch.cuda.current_device())
    init_workspace_manager(device)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w") as sink, torch.inference_mode():
        for case in cases:
            call, histogram, details = fixture(case, device)
            graph, result = graph_for(call)
            torch.cuda.cudart().cudaProfilerStart()
            graph.replay()
            torch.cuda.synchronize()
            torch.cuda.cudart().cudaProfilerStop()
            if not torch.isfinite(result).all().item():
                raise ValueError("nonfinite counter result")
            row = {"case": case, "histogram": histogram, "route": details}
            sink.write(json.dumps(row, allow_nan=False) + "\n")
            sink.flush()
            del call, graph, result
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
