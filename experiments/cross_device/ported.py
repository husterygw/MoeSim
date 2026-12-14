"""Zero-target validation. Every input is reduced to a timing-blind request."""

import argparse
import gzip
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import cache
from pathlib import Path
from statistics import median

from experiments.within_device.datasets import tasks
from experiments.within_device.precision_profile import spec
from experiments.within_device.resource_production import inputs
from moe_sim.calibration import read_rows
from moe_sim.ir import digest
from moe_sim.kernel.production import UnsupportedKernel
from moe_sim.lowering import fixture
from moe_sim.microarch import file_digest
from moe_sim.migration.ported import analyze, reference, sources

from .snapshots import DEVICES, TARGETS

ROOT = Path("reports/ported")
RAW = Path("datasets/raw/b200/resource")
DEVICES_TO_RUN = ("b200", *TARGETS)


@cache
def device(name):
    return json.loads((DEVICES / (name + ".json")).read_text())


def requests():
    for r in reversed(read_rows(RAW / "fixed_reserve.jsonl")):
        rec = fixture(r["case"]).export()
        yield "fixed", r["case"]["id"], rec["workload"] | {"boundary": rec["boundary"]}
    for r in read_rows(RAW / "worker_reserve.jsonl"):
        yield "worker", r["case"]["id"], inputs(r)
    for split, r in tasks():
        q = spec(r)
        yield split, q["case"].get("id", digest(q)[:20]), q


def actuals():
    for r in reversed(read_rows(RAW / "fixed_reserve.jsonl")):
        yield median(r["result"]["samples_us"])
    for r in read_rows(RAW / "worker_reserve.jsonl"):
        yield r["median_us"]
    for _, r in tasks():
        yield r["median_us"]


def freeze(rows):
    paths = [Path("moe_sim/migration") / name for name in ("resources.py", "ported.py")]
    paths.extend([Path(__file__).relative_to(Path.cwd()), Path("experiments/cross_device/snapshots.py")])
    paths.extend(DEVICES / (name + ".json") for name in DEVICES_TO_RUN)
    paths.extend(sorted(Path("moe_sim/profiles/b200").glob("*.json")))
    paths.extend(
        Path("moe_sim") / source
        for source in (
            "profiles/__init__.py",
            "engine/auxiliary.py",
            "engine/precision.py",
            "engine/flow.py",
            "engine/tiles.py",
            "lowering/auxiliary.py",
            "lowering/demand.py",
            "lowering/precision.py",
        )
    )
    paths.append(Path("datasets/splits/evidence.json"))
    return {
        "mode": "ported",
        "inputs_sha256": digest(rows),
        "sources_sha256": digest(sources()),
        "files": {str(p): file_digest(p) for p in paths},
        "records": len(rows),
        "target_timings_used": False,
    }


def evaluate(index, q, name):
    if name == "b200":
        source = reference(q)
        if source != analyze(q, device(name), sweep=False):
            raise ValueError(f"identity failure at {index}")
        return index, name, source
    try:
        out = analyze(q, device(name))
    except UnsupportedKernel as exc:
        out = {"reason": str(exc)}
    return index, name, out


def batch(tasks):
    return [evaluate(*args) for args in tasks]


def run(jobs):
    rows = list(requests())
    record = freeze(rows)
    results = [{} for _ in rows]
    work = [(i, q, k) for i, (_, _, q) in enumerate(rows) for k in DEVICES_TO_RUN]
    cutoff = next(j for j, (i, _, _) in enumerate(work) if rows[i][0] not in ("fixed", "worker"))
    batches = [[w] for w in work[:cutoff]] + [work[i : i + 40] for i in range(cutoff, len(work), 40)]
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        futures = [pool.submit(batch, b) for b in batches]
        try:
            for n, f in enumerate(as_completed(futures), 1):
                for i, k, result in f.result():
                    results[i][k] = result
                if n % 100 == 0:
                    print(n, len(batches), flush=True)
        except BaseException:
            for f in futures:
                f.cancel()
            raise
    if record != freeze(rows):
        raise RuntimeError("frozen inputs changed during run")
    ROOT.mkdir(exist_ok=True, parents=True)
    path = ROOT / "predictions.jsonl.gz"
    with gzip.GzipFile(filename=str(path), mode="wb", mtime=0) as out:
        for (split, key, q), res in zip(rows, results, strict=True):
            for k in TARGETS:
                if "reason" not in res[k] and res[k]["instructions"] != res["b200"]["instructions"]:
                    raise RuntimeError("changed ported task set")
            item = {"split": split, "id": key, "request_hash": digest(q), "predictions": res}
            out.write(
                (json.dumps(item, sort_keys=True, allow_nan=False, separators=(",", ":")) + "\n").encode()
            )
    record["predictions_sha256"] = file_digest(path)
    (ROOT / "manifest.json").write_text(json.dumps(record, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--jobs", type=int, default=8)
    run(parser.parse_args().jobs)
