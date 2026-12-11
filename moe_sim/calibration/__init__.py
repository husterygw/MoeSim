"""Reproducible split generation and native Grouped GEMM collection."""

import gzip
import json
import os
import subprocess
from itertools import product
from pathlib import Path
from selectors import DefaultSelector, EVENT_READ
from statistics import median

from moe_sim.workload import synthesize


def suites(split):
    if split == "primitive":
        for mode, experts, k in product(("idle", "lookup", "mma", "copy", "output"), (1, 4, 16, 48, 148, 192), (128, 512, 2048)):
            yield dict(id=f"{mode}-{experts}-{k}", mode=mode, histogram=[8] * experts, n=64, k=k)
        for workers, mode, mapping in product((1, 4, 16, 48, 148), ("idle", "lookup", "mma", "copy", "output"), ("indexed", "lookup")):
            yield dict(id=f"stride-{mode}-{workers}-{mapping}", mode=mode, mapping=mapping,
                       histogram=[128, 0, 256, 1] * 8, n=256, k=512, workers=workers)
        for experts, rows, n, k, cache in product((1, 8, 32), (1, 128), (384,), (384, 768, 1536), ("hot", "cold")):
            yield dict(id=f"ring-{experts}-{rows}-{n}-{k}-{cache}", mode="full",
                       histogram=[rows] * experts, n=n, k=k, cache=cache)
        for alias, cache in product((False, True), ("hot", "cold", "rotating")):
            yield dict(id=f"reuse-{alias}-{cache}", mode="full", histogram=[129] * 64,
                       n=512, k=1024, cache=cache, banks=3 if cache == "rotating" else 1,
                       shared_weight=alias)
        for experts, rows, mode, cache in product((1, 24, 148), (1, 128), ("idle", "output", "copy"), ("hot", "cold")):
            k = 768 if mode == "copy" else 128
            yield dict(id=f"matched-{experts}-{rows}-{mode}-{cache}", mode=mode, cache=cache,
                       histogram=[rows] * experts, n=64, k=k)
        for experts, rows, n, k, cache in product((8, 64), (3, 97), (704, 1920), (1024, 3200), ("hot", "cold")):
            yield dict(id=f"wide-{experts}-{rows}-{n}-{k}-{cache}", mode="full",
                       histogram=[rows] * experts, n=n, k=k, cache=cache, workers=148 if rows == 3 else 0)
        return
    if split != "heldout":
        raise ValueError("split must be primitive or heldout")
    shapes = ((2048, 768, 128, 8), (4096, 1536, 128, 8), (6144, 2048, 256, 8))
    for index, (h, i, experts, top_k) in enumerate(shapes):
        for tokens, dist, stage in product((2, 19, 129, 769), ("balanced", "power_law_1.2"), ("w13", "w2")):
            n, k = (2 * i, h) if stage == "w13" else (h, i)
            seed = 1709 + index * 101 + tokens
            hist = synthesize(dict(tokens=tokens, num_experts=experts, top_k=top_k, distribution=dist, seed=seed))
            cache = "hot" if tokens in (2, 129) else ("cold" if dist == "balanced" else "rotating")
            yield dict(id=f"{index}-{tokens}-{dist}-{stage}", n=n, k=k, histogram=hist,
                       mode="full", cache=cache, banks=2 if cache == "rotating" else 1,
                       workers=148 if (index + (stage == "w2") + (tokens == 19)) % 2 else 0,
                       tokens=tokens, distribution=dist, seed=seed, stage=stage)


def native_args(binary, spec, samples=12, counter=False, trace=False):
    args = [str(Path(binary).resolve()), "--hist", ",".join(map(str, spec["histogram"])),
            "--n", str(spec["n"]), "--k", str(spec["k"]), "--samples", str(samples)]
    for name in ("mode", "mapping", "workers", "cache", "banks", "shared_weight"):
        if name in spec:
            value = int(spec[name]) if name == "shared_weight" else spec[name]
            args.extend(("--" + name.replace("_", "-"), str(value)))
    if counter:
        args.extend(("--counter", "1"))
    if trace:
        args.extend(("--trace", "1"))
    return args


def read_rows(path):
    path = Path(path)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def collect(binary, split, output, gpu=None, samples=12):
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    previous = read_rows(output) if output.exists() else []
    done = {row["case"]["id"] for row in previous}
    env = dict(os.environ)
    if gpu is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    pending = [spec for spec in suites(split) if spec["id"] not in done]
    if not pending:
        return
    process = subprocess.Popen([str(Path(binary).resolve()), "--batch"], env=env,
                               stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    try:
        with output.open("a", encoding="utf-8") as stream, DefaultSelector() as wait:
            wait.register(process.stdout, EVENT_READ)
            for spec in pending:
                process.stdin.write(" ".join(native_args(binary, spec, samples)[1:]) + "\n")
                process.stdin.flush()
                if not wait.select(timeout=120):
                    raise TimeoutError(f"{spec['id']}: native benchmark exceeded 120 seconds")
                line = process.stdout.readline()
                if not line:
                    raise RuntimeError(f"{spec['id']}: native benchmark stopped before returning this case")
                result = json.loads(line)
                if not result["correct"]:
                    raise RuntimeError(f"{spec['id']}: native correctness guard failed")
                result["median_us"] = median(result["samples_us"])
                stream.write(json.dumps(dict(split=split, case=spec, result=result)) + "\n")
                stream.flush()
        process.stdin.close()
        if process.wait(timeout=90):
            raise RuntimeError("native batch exited with an error")
    finally:
        if process.poll() is None:
            process.kill()
            process.wait()
