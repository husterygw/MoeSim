"""Counter-only checks for 64-element FFN alignment and single-token MX dispatch."""

import json
import sys

import torch
from precision_collect import bind_group, v4
from vllm.v1.worker.workspace import init_workspace_manager

from experiments.within_device.precision_design import MX, RAW
from moe_sim.workload.archive import identity


def controls(mx):
    if mx:
        yield {
            "hidden_size": 4096,
            "inter_size": 2048,
            "num_experts": 4,
            "precision": MX,
            "ep": 64,
            "global_num_experts": 256,
            "expert_offset": 0,
            "topk": 6,
            "num_tokens": 1,
            "distribution": "balanced",
        }
    else:
        for p in ("fp8", "nvfp4"):
            for t in (16, 1024):
                yield {
                    "hidden_size": 2816,
                    "inter_size": 704,
                    "num_experts": 128,
                    "precision": p,
                    "ep": 1,
                    "topk": 8,
                    "num_tokens": t,
                    "distribution": "balanced",
                }


def collect(name):
    device = torch.device("cuda", 0)
    torch.cuda.set_device(device)
    init_workspace_manager(device)
    with torch.inference_mode(), (RAW / (name + ".jsonl")).open("x") as out:
        for c in controls(name == "mx_static"):
            c["id"] = identity(c)
            route, storage, bind = bind_group(c, device)
            x = torch.randn((c["num_tokens"], c["hidden_size"]), device=device, dtype=torch.bfloat16)
            hist, call = bind(x, False)
            v4.capture_counters(call)
            out.write(
                json.dumps({"case": c, "histograms": [hist], "storage": storage, "route": route}) + "\n"
            )


if __name__ == "__main__":
    name = sys.argv[1]
    if name not in ("alignment", "mx_static"):
        raise ValueError(name)
    collect(name)
