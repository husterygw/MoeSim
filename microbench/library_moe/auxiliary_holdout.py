"""Independent vLLM CUDA Graph validation. Do not use for calibration."""

import json
from itertools import groupby, product
from pathlib import Path

from experiments.within_device.flow_design import case
from experiments.within_device.precision_design import DTYPES, MX


def cases():
    for p, shape in product(DTYPES, ((3840, 1792), (5120, 1792))):
        experts = (4, 6, 32) if p == MX else (4, 6, 32, 64)
        for e, t, skew in product(experts, (64, 192, 512, 1024), ("balanced", "skewed")):
            yield case(p, shape, e, t, skew, "auxiliary_holdout")


def collect(output):
    import flashinfer
    import torch
    import vllm
    from archive_run import pdl_control
    from precision_collect import bind_group, v4
    from vllm.v1.worker.workspace import init_workspace_manager

    device = torch.device("cuda", 0)
    if torch.cuda.get_device_name(device) != "NVIDIA B200" or vllm.__version__ != "0.32.0":
        raise RuntimeError("requires B200 and vLLM 0.32.0")
    torch.cuda.set_device(device)
    init_workspace_manager(device)
    system = dict(
        device=torch.cuda.get_device_name(device),
        vllm=vllm.__version__,
        flashinfer=flashinfer.__version__,
        torch=torch.__version__,
    )

    def key(c):
        return c["precision"], c["hidden_size"], c["inter_size"], c["num_experts"]

    with torch.inference_mode(), output.open("x") as f:
        for group, rows in groupby(cases(), key):
            print(group, flush=True)
            torch.cuda.empty_cache()
            bind = None
            for c in rows:
                if bind is None:
                    route, _, bind = bind_group(c, device)
                gen = torch.Generator(device=device).manual_seed(int(c["id"][:15], 16))
                x = (
                    torch.randn(
                        (c["num_tokens"], c["hidden_size"]),
                        dtype=torch.bfloat16,
                        device=device,
                        generator=gen,
                    )
                    * 0.25
                )
                hist, call = bind(x, c["distribution"] == "skewed")
                values = v4.time_call(call, 18, x.shape)
                if values["protocol"] != "cuda_graph":
                    raise ValueError("unexpected execution mode")
                trace = values.pop("trace")
                if c["precision"] != MX and c["num_experts"] == 32 and c["num_tokens"] == 512:
                    values["pdl"] = pdl_control(call, x.shape, c["precision"], 18)
                record = dict(
                    case=c,
                    route=route,
                    histograms=[hist],
                    cuda_traces=[trace],
                    status="ok",
                    **system,
                    **values,
                )
                f.write(json.dumps(record, allow_nan=False) + "\n")
                f.flush()
            del bind, call


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    collect(parser.parse_args().out)
