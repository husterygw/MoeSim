"""B200 Graph-only projection measurements and independent event controls."""

import argparse
import json
from itertools import groupby

import torch
import vllm
from collect import timed
from precision_collect import bind_group, v4
from vllm.v1.worker.workspace import init_workspace_manager

from experiments.within_device.tiles_design import RAW, SPLITS, cases


def compare_events(call):
    results = {}
    for repeats in (1, 4, 16):
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            for _ in range(repeats):
                output = call()
        graph.replay()
        torch.cuda.synchronize()
        begin = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        samples = []
        for _ in range(24):
            graph.replay()
            begin.record()
            graph.replay()
            end.record()
            end.synchronize()
            samples.append(begin.elapsed_time(end) * 1000 / repeats)
        other, inside = timed(call, samples=24, repeats=repeats)
        if output is not None and not torch.allclose(output, other, rtol=0.015, atol=0.0005):
            raise ValueError("inconsistent repeated Graph output")
        results[str(repeats)] = {"outside": samples, "inside": inside}
    return results


def collect(split):
    if split in SPLITS:
        from experiments.within_device.tiles_freeze import check

        check(sealed=False)
    device = torch.device("cuda", 0)
    if torch.cuda.get_device_name(device) != "NVIDIA B200" or vllm.__version__ != "0.32.0":
        raise ValueError("requires B200 and vLLM 0.32.0")
    RAW.mkdir(exist_ok=True, parents=True)
    if split == "probes":
        scratch = torch.zeros(1024, device=device)
        with (RAW / "events.json").open("x") as f:
            json.dump(
                {"empty": compare_events(lambda: None), "light": compare_events(lambda: scratch.zero_())}, f
            )

    def group(c):
        return c["precision"], c["hidden_size"], c["inter_size"], c["num_experts"]

    with (RAW / (split + ".jsonl")).open("x") as out:
        for key, rows in groupby(cases(split), key=group):
            print(key, flush=True)
            bind = call = None
            torch.cuda.empty_cache()
            for c in rows:
                if bind is None:
                    route, _, bind = bind_group(c, device)
                x = (
                    torch.randn(
                        (c["num_tokens"], c["hidden_size"]),
                        device=device,
                        dtype=torch.bfloat16,
                        generator=torch.Generator(device=device).manual_seed(82741),
                    )
                    * 0.25
                )
                hist, call = bind(x, c["distribution"] == "skewed")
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
                    if split == "probes" and c["num_experts"] <= 32 and c["num_tokens"] in (128, 256, 512):
                        row["events"] = compare_events(call)
                out.write(json.dumps(row, allow_nan=False) + "\n")
                out.flush()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("splits", nargs="+", choices=("probes", "counters", *SPLITS))
    torch.cuda.set_device(0)
    init_workspace_manager(torch.device("cuda", 0))
    with torch.inference_mode():
        for split in parser.parse_args().splits:
            collect(split)
