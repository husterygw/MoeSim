"""Prepare a representative independent probe for Nsight Compute graph-node metrics."""

import argparse
import json

import torch

from collect import route
from production import prepare
from vllm.v1.worker.workspace import init_workspace_manager


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--precision", choices=("bf16", "fp8", "fp8_block", "nvfp4"), required=True)
    parser.add_argument("--tokens", type=int, required=True)
    parser.add_argument("--hidden", type=int, default=3072)
    parser.add_argument("--intermediate", type=int, default=1280)
    parser.add_argument("--experts", type=int, default=96)
    parser.add_argument("--topk", type=int, default=8)
    args = parser.parse_args()
    device = torch.device("cuda", torch.cuda.current_device())
    init_workspace_manager(device)
    h, i, e, k, t = args.hidden, args.intermediate, args.experts, args.topk, args.tokens
    with torch.inference_mode():
        gen = torch.Generator(device=device).manual_seed(4819)
        x = torch.empty((t, h), device=device, dtype=torch.bfloat16).normal_(std=.25, generator=gen)
        w13 = torch.empty((e, 2 * i, h), device=device, dtype=torch.bfloat16).normal_(std=h ** -.5, generator=gen)
        w2 = torch.empty((e, h, i), device=device, dtype=torch.bfloat16).normal_(std=i ** -.5, generator=gen)
        ids = torch.tensor(route(t, e, k, "balanced", 0), device=device, dtype=torch.int32)
        weights = torch.full_like(ids, 1 / k, dtype=torch.float32)
        bind, details = prepare(args.precision, w13, w2, k, disposable=True)
        del w13, w2
        call = bind(x, ids, weights)
        call()
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            result = call()
        for _ in range(3):
            graph.replay()
        torch.cuda.synchronize()
        torch.cuda.cudart().cudaProfilerStart()
        graph.replay()
        torch.cuda.synchronize()
        torch.cuda.cudart().cudaProfilerStop()
        print(json.dumps(dict(args=vars(args), route=details,
                              histogram=torch.bincount(ids.flatten(), minlength=e).tolist(),
                              finite=bool(torch.isfinite(result).all()))))


if __name__ == "__main__":
    main()
