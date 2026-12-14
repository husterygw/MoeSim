"""Graph length and cache preconditioning controls, never used for calibration."""

import argparse
import json

import torch
from archive_run import trace_graph
from precision_collect import bind_group
from vllm.v1.worker.workspace import init_workspace_manager

from experiments.within_device.precision_design import RAW
from moe_sim.calibration import read_rows


def probe(call, shape, repeats, flush):
    def batch():
        for _ in range(repeats):
            output = call()
        return output

    traces, graph, ref = trace_graph(batch, shape, repeats)
    begin, end = (torch.cuda.Event(enable_timing=True, external=True) for _ in range(2))
    timer = torch.cuda.CUDAGraph()
    with torch.cuda.graph(timer):
        begin.record()
        result = batch()
        end.record()
    times = {"reused": [], "cache_pressure": []}
    for index in range(12):
        for name in list(times) if index % 2 == 0 else reversed(times):
            if name == "reused":
                graph.replay()
            else:
                flush.add_(1)
            timer.replay()
            end.synchronize()
            times[name].append(begin.elapsed_time(end) * 1e3 / repeats)
            if not torch.allclose(result, ref, rtol=0.015, atol=0.0005):
                raise ValueError("outputs differ")
    return {"samples_us": times, "kernels": [[x["name"] for x in t] for t in traces]}


def collect(mx):
    device = torch.device("cuda", 0)
    torch.cuda.set_device(device)
    init_workspace_manager(device)
    flush = torch.zeros(384 << 20, dtype=torch.uint8, device=device)
    source, dest = ("mx_fresh.jsonl", "mx_graph.jsonl") if mx else ("control.jsonl", "graph.jsonl")
    with (RAW / dest).open("x") as f:
        for r in read_rows(RAW / source):
            c = r["case"]
            if mx:
                if c["num_tokens"] not in (256, 512):
                    continue
            elif c["num_experts"] not in (4, 32) or c["num_tokens"] != 16:
                continue
            route, _, bind = bind_group(c, device)
            rng = torch.Generator(device=device).manual_seed(int(c["id"][:15], 16))
            x = (
                torch.randn(
                    (c["num_tokens"], c["hidden_size"]), device=device, dtype=torch.bfloat16, generator=rng
                )
                * 0.25
            )
            hist, call = bind(x, c["distribution"] == "skewed")
            if route["expert_class"] != r["route"]["expert_class"] or r["histograms"] != [hist]:
                raise ValueError("changed Graph payload")
            samples = {str(n): probe(call, x.shape, n, flush) for n in (1, 4)}
            f.write(json.dumps({"case": c, "samples": samples, "pressure_bytes": flush.nbytes}) + "\n")
            f.flush()


if __name__ == "__main__":
    with torch.inference_mode():
        parser = argparse.ArgumentParser()
        parser.add_argument("--mx", action="store_true")
        collect(parser.parse_args().mx)
