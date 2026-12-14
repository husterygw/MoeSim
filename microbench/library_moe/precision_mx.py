"""Independent MXFP4 signature verification and fresh post-extension holdout."""

import json
import sys

import torch
from precision_collect import bind_group, v4
from vllm.v1.worker.workspace import init_workspace_manager

from experiments.within_device.precision_design import RAW
from experiments.within_device.precision_extension import designs


def collect(counters):
    device = torch.device("cuda", 0)
    torch.cuda.set_device(device)
    init_workspace_manager(device)
    if not counters:
        from experiments.within_device.precision_extension import check_extension

        check_extension(False)
    path = RAW / ("mx_counters.jsonl" if counters else "mx_fresh.jsonl")
    last = None
    with path.open("x") as f:
        for c in designs(counters):
            key = (c["hidden_size"], c["inter_size"], c["num_experts"])
            if key != last:
                route, storage, bind = bind_group(c, device)
                last = key
            rng = torch.Generator(device=device).manual_seed(int(c["id"][:15], 16))
            x = (
                torch.randn((c["num_tokens"], key[0]), device=device, dtype=torch.bfloat16, generator=rng)
                * 0.25
            )
            hist, call = bind(x, c["distribution"] == "skewed")
            row = {"case": c, "histograms": [hist], "route": route, "storage": storage, "status": "ok"}
            if counters:
                v4.capture_counters(call)
            else:
                q = v4.time_call(call, 18, x.shape)
                row.update(cuda_traces=[q.pop("trace")], **q)
            f.write(json.dumps(row, allow_nan=False) + "\n")
            f.flush()


if __name__ == "__main__":
    with torch.inference_mode():
        collect({"counters": True, "fresh": False}[sys.argv[1]])
