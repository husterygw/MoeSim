"""Isolated vLLM Graph capture. Use NCU only for the counters split."""

import argparse
import json
from itertools import groupby

import torch
import vllm
from precision_collect import bind_group, v4
from vllm.v1.worker.workspace import init_workspace_manager

from experiments.within_device.flow_design import RAW, cases
from moe_sim.kernel.production import LOCAL_EXPERT_BOUNDARY


def tail_group(c, device):
    config, moe, method, route = v4.audit(
        "Pro" if c["num_experts"] == 6 else "Flash", c["ep"], geometry=(c["hidden_size"], c["inter_size"])
    )
    route["boundary"] = LOCAL_EXPERT_BOUNDARY
    w13, w2, quant = v4.setup_experts(config, moe, method, device)
    experts = method.experts_cls(moe, quant)

    def bind(x, dist):
        order, rows = dist.split("_")
        ids, weights = v4.tail_routing(len(x), moe, int(rows), device, order == "shuffled")
        hist, _ = v4.histogram(ids, moe)
        a, _, scale = v4._quantize_and_setup_dispatch(x, quant)
        return hist, lambda: v4.local_compute(experts, a, scale, w13, w2, ids, weights)

    return route, bind


def collect(split):
    if split in ("local", "blind", "direction"):
        from experiments.within_device.flow_freeze import check

        check(sealed=False)
    device = torch.device("cuda", 0)
    if torch.cuda.get_device_name(device) != "NVIDIA B200" or vllm.__version__ != "0.32.0":
        raise ValueError("requires B200 and vLLM 0.32.0")
    RAW.mkdir(exist_ok=True, parents=True)

    def group(c):
        return (
            c["precision"],
            c["hidden_size"],
            c["inter_size"],
            c["num_experts"],
            "_" in c["distribution"],
        )

    with (RAW / (split + ".jsonl")).open("x") as out:
        for key, rows in groupby(cases(split), key=group):
            print(key, flush=True)
            bind = call = None
            torch.cuda.empty_cache()
            for c in rows:
                if bind is None:
                    if key[-1]:
                        route, bind = tail_group(c, device)
                    else:
                        route, _, bind = bind_group(c, device)
                x = (
                    torch.randn(
                        (c["num_tokens"], c["hidden_size"]),
                        device=device,
                        dtype=torch.bfloat16,
                        generator=torch.Generator(device=device).manual_seed(9273),
                    )
                    * 0.25
                )
                dist = c["distribution"]
                hist, call = bind(x, dist if key[-1] else dist == "skewed")
                row = {
                    "case": c,
                    "route": route,
                    "histograms": [hist],
                    "device": torch.cuda.get_device_name(),
                    "vllm": vllm.__version__,
                    "status": "ok",
                }
                if split == "counters":
                    v4.capture_counters(call)
                else:
                    result = v4.time_call(call, 18, x.shape)
                    if result["protocol"] != "cuda_graph":
                        raise ValueError("Graph capture required")
                    row.update(cuda_traces=[result.pop("trace")], **result)
                out.write(json.dumps(row, allow_nan=False) + "\n")
                out.flush()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("splits", nargs="+", choices=("probes", "counters", "blind", "local", "direction"))
    torch.cuda.set_device(0)
    init_workspace_manager(torch.device("cuda", 0))
    with torch.inference_mode():
        for split in parser.parse_args().splits:
            collect(split)
