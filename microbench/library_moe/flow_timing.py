"""Audit Graph timing boundaries after scoring. Never an input to calibration."""

import json

import torch
from archive_run import trace_graph
from collect import timed
from precision_collect import bind_group
from vllm.v1.worker.workspace import init_workspace_manager

from experiments.within_device.flow_design import RAW
from moe_sim.calibration import read_rows


def collect():
    device = torch.device("cuda", 0)
    torch.cuda.set_device(device)
    init_workspace_manager(device)
    last = None
    with (RAW / "timing.jsonl").open("x") as stream:
        for row in read_rows(RAW / "local.jsonl"):
            c = row["case"]
            key = (c["precision"], c["num_experts"])
            if key != last:
                route, _, bind = bind_group(c, device)
                last = key
            x = (
                torch.randn(
                    (c["num_tokens"], c["hidden_size"]),
                    device=device,
                    dtype=torch.bfloat16,
                    generator=torch.Generator(device=device).manual_seed(9273),
                )
                * 0.25
            )
            hist, call = bind(x, c["distribution"] == "skewed")
            if [hist] != row["histograms"] or route != row["route"]:
                raise ValueError("changed payload")
            traces, graph, output = trace_graph(call, x.shape, 1)
            if [e["name"] for e in traces[0]] != [e["name"] for e in row["cuda_traces"][0]]:
                raise ValueError("changed Graph kernel")
            begin = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            samples = []
            for _ in range(18):
                graph.replay()
                begin.record()
                graph.replay()
                end.record()
                end.synchronize()
                samples.append(begin.elapsed_time(end) * 1000)
            series = {"external": samples}
            for repeats in (1, 4):
                result, times = timed(call, samples=18, repeats=repeats)
                if not torch.allclose(result, output, rtol=0.015, atol=0.0005):
                    raise ValueError("changed output")
                series[f"internal_{repeats}"] = times
            trace = traces[0]
            span = max(e["start_us"] + e["duration_us"] for e in trace) - min(e["start_us"] for e in trace)
            record = {"id": c["id"], "span_us": span, "samples_us": series}
            stream.write(json.dumps(record, allow_nan=False) + "\n")
            stream.flush()


if __name__ == "__main__":
    with torch.inference_mode():
        collect()
