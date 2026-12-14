"""Capture actual vLLM routes, Graph events and independent counters on one B200."""

import argparse
import json
from itertools import groupby

import deepseek_v4 as v4
import flashinfer
import torch
import vllm
from archive_run import pdl_control
from production import prepare
from vllm.v1.worker.workspace import init_workspace_manager

from experiments.within_device.precision_design import MX, RAW, cases
from moe_sim.kernel.production import LOCAL_EXPERT_BOUNDARY


def bind_group(c, device):
    h, i, e, p = c["hidden_size"], c["inter_size"], c["num_experts"], c["precision"]
    storage = {}
    rng = torch.Generator(device=device).manual_seed(4863)
    if p == MX:
        config, moe, method, route = v4.audit("Pro" if e == 6 else "Flash", c["ep"], geometry=(h, i))
        w13, w2, quant = v4.setup_experts(config, moe, method, device)
        experts = method.experts_cls(moe, quant)
        route["boundary"] = LOCAL_EXPERT_BOUNDARY
        for name, x in (("w13", w13), ("w2", w2), ("scale13", quant.w1_scale), ("scale2", quant.w2_scale)):
            storage[name] = {"shape": list(x.shape), "bytes": x.nbytes, "dtype": str(x.dtype)}

        def bind(x, skew):
            ids, weights = v4.routing_inputs(len(x), moe, device, skew)
            hist, _ = v4.histogram(ids, moe)
            a, _, scale = v4._quantize_and_setup_dispatch(x, quant)
            return hist, lambda: v4.local_compute(experts, a, scale, w13, w2, ids, weights)
    else:

        def weight(n, k):
            return torch.empty((e, n, k), device=device, dtype=torch.bfloat16).normal_(
                std=k**-0.5, generator=rng
            )

        fn, route = prepare(
            p, weight(2 * i, h), weight(h, i), c["topk"], ep=c["ep"], disposable=True, storage=storage
        )
        if route["implementation"] != "monolithic":
            raise ValueError("unverified execution boundary")

        def bind(x, skew):
            k = c["topk"]
            row = torch.arange(len(x), device=device, dtype=torch.int32)[:, None]
            col = torch.arange(k, device=device, dtype=torch.int32)[None, :]
            # In an EP group, select one local and one remote expert per token.
            local = k if c["ep"] == 1 else 1
            ids = (row * local + col) % e
            if skew:
                ids = torch.where(col == 0, 0, 1 + (row * max(1, local - 1) + col - 1) % (e - 1))
                if local == 1:
                    ids[:, 0] = torch.where(row[:, 0] % 3 == 0, row[:, 0] % e, 0)
            if local < k:
                ids[:, local:] = e + (row + col[:, local:]) % (c["global_num_experts"] - e)
            hist = torch.bincount(ids[ids < e].long(), minlength=e).tolist()
            return hist, fn(x, ids)

    return route, storage, bind


def collect(split, device):
    path = RAW / (split + ".jsonl")
    RAW.mkdir(parents=True, exist_ok=True)
    if split in ("blind", "local"):
        from experiments.within_device.precision_validation import check

        check(sealed=False)
    groups = groupby(
        cases(split), key=lambda c: (c["precision"], c["hidden_size"], c["inter_size"], c["num_experts"])
    )
    with path.open("x") as stream:
        for key, group in groups:
            print(key, flush=True)
            rows = list(group)
            bind = None
            for c in rows:
                try:
                    if bind is None:
                        route, storage, bind = bind_group(c, device)
                    rng = torch.Generator(device=device).manual_seed(int(c["id"][:15], 16))
                    x = (
                        torch.randn(
                            (c["num_tokens"], c["hidden_size"]),
                            device=device,
                            dtype=torch.bfloat16,
                            generator=rng,
                        )
                        * 0.25
                    )
                    hist, call = bind(x, c["distribution"] == "skewed")
                    row = {
                        "case": c,
                        "histograms": [hist],
                        "route": route,
                        "storage": storage,
                        "device": torch.cuda.get_device_name(),
                        "vllm": vllm.__version__,
                        "flashinfer": flashinfer.__version__,
                        "torch": torch.__version__,
                    }
                    if split == "counters":
                        v4.capture_counters(call)
                    else:
                        result = v4.time_call(call, 18, x.shape)
                        if result["protocol"] != "cuda_graph":
                            raise ValueError("no CUDA Graph")
                        trace = result.pop("trace")
                        row.update(result, cuda_traces=[trace])
                        if split == "control" and c["num_experts"] == 32 and c["precision"] != MX:
                            row["pdl"] = pdl_control(call, x.shape, c["precision"], 12)
                    row["status"] = "ok"
                except Exception as exc:
                    import traceback

                    traceback.print_exc()
                    row = {"case": c, "status": "failed", "reason": f"{type(exc).__name__}: {exc}"[:500]}
                stream.write(json.dumps(row, allow_nan=False) + "\n")
                stream.flush()
            bind = call = None
            torch.cuda.empty_cache()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("splits", nargs="+", choices=("control", "counters", "blind", "local"))
    device = torch.device("cuda", 0)
    torch.cuda.set_device(device)
    init_workspace_manager(device)
    with torch.inference_mode():
        for split in parser.parse_args().splits:
            collect(split, device)
