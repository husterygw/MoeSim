"""Check frozen predictions and summarize paired scenario ratios, never target APE."""

import argparse
import gzip
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

import numpy as np

from moe_sim.analysis.archive import PROJECTION, archive_geometry
from moe_sim.ir import digest
from moe_sim.microarch import file_digest
from moe_sim.workload.archive import KEYS, PRECISIONS

from .audit import audit
from .ported import ROOT, TARGETS, device, freeze, requests


def archive_audit(path, rows):
    import pyarrow.parquet as pq

    snapshot = Path("datasets/processed/b300_archive_geometry.json")
    if archive_geometry(path) != json.loads(snapshot.read_text()):
        raise ValueError("B300 geometry changed")
    table = pq.read_table(
        path, columns=PROJECTION, filters=[("moe_tp_size", "=", 1), ("moe_ep_size", "=", 1)]
    )
    available = {tuple(q["case"][k] for k in KEYS) for split, _, q in rows if split == "archive"}
    counts = Counter()
    hits = Counter()
    for r in table.to_pylist():
        if r["framework"] != "VLLM" or r["op_name"] != "moe":
            raise ValueError("unexpected B300 archive scope")
        p = PRECISIONS.get(r["moe_dtype"], r["moe_dtype"])
        counts[p] += 1
        if (p, *(r[k] for k in KEYS[1:])) in available:
            hits[p] += 1
    return {
        "sha256": file_digest(path),
        "rows": table.num_rows,
        "by_precision": dict(counts),
        "versions": dict(Counter(table["version"].to_pylist())),
        "matching_low_precision_geometry": dict(hits),
        "latency_used": False,
        "paired_latency_samples": 0,
        "exclusions": [
            "vLLM 0.24 vs 0.32",
            "no rank histogram",
            "no observed projection sequence or matching timing evidence",
        ],
    }


def checked(rows):
    manifest = json.loads((ROOT / "manifest.json").read_text())
    path = ROOT / "predictions.jsonl.gz"
    if manifest != freeze(rows) | {"predictions_sha256": file_digest(path)}:
        raise ValueError("input, mapping or result checksum mismatch")
    with gzip.open(path, "rt") as stream:
        for (split, key, q), line in zip(rows, stream, strict=True):
            row = json.loads(line)
            if (row["split"], row["id"], row["request_hash"]) != (split, key, digest(q)):
                raise ValueError("unpaired workload")
            yield row["predictions"]


def stats(group):
    valid = [(a, b) for a, b in group if "time_us" in b]
    result = {
        "total": len(group),
        "supported": len(valid),
        "unsupported": dict(Counter(b["reason"] for _, b in group if "reason" in b)),
    }
    if valid:
        ratio = [b["time_us"] / a["time_us"] for a, b in valid]
        result.update(
            source_median_us=median(a["time_us"] for a, _ in valid),
            target_median_us=median(b["time_us"] for _, b in valid),
            median_ratio=median(ratio),
            p90_ratio=float(np.percentile(ratio, 90)),
            median_speedup=median(1 / x for x in ratio),
            median_stress_range_us=[median(b["scenario_range_us"][i] for _, b in valid) for i in (0, 1)],
            bottlenecks=dict(Counter(b["bottleneck"] for _, b in valid)),
        )
    return result


def summarize(rows):
    groups = defaultdict(list)
    examples = {}
    for (split, key, q), res in zip(rows, checked(rows), strict=True):
        if split == "fixed":
            p = "bf16_fixed"
            e = len(q["experts"])
            buckets = [q["boundary"], q["cache"]]
        else:
            c = q["case"]
            p = c["precision"]
            e = c["num_experts"]
            dist = c.get("distribution", "")
            buckets = ["tokens<=64" if c["num_tokens"] <= 64 else "tokens>64", f"distribution={dist}"]
            if dist == "skewed" or dist.startswith("power_law"):
                buckets.append("skewed_routing")
            if split in ("tail", "history_tail", "flow_direction"):
                buckets.append("tail_experiment")
            if e in (4, 64) and c["num_tokens"] in (16, 128, 1024) and dist == "balanced":
                examples.setdefault(
                    f"{p}_E{e}_T{c['num_tokens']}",
                    {
                        "id": key,
                        "split": split,
                        "case": c,
                        "predictions": {
                            k: {
                                f: v[f]
                                for f in ("reason", "time_us", "scenario_range_us", "bottleneck")
                                if f in v
                            }
                            for k, v in res.items()
                        },
                    },
                )
        for name in TARGETS:
            for label in ("all", f"E={e}", *buckets):
                groups[name, p, label].append((res["b200"], res[name]))
    outputs = {}
    for (name, p, label), g in groups.items():
        outputs.setdefault(name, {}).setdefault(p, {})[label] = stats(g)
    return {
        "mode": "ported",
        "status": "conditional_transfer",
        "accuracy_verified": False,
        "source_identity_count": len(rows),
        "scenarios": outputs,
        "examples": examples,
        "devices": {k: device(k) for k in ("b200", *TARGETS)},
        "manifest_sha256": file_digest(ROOT / "manifest.json"),
    }


def build(archive=None):
    rows = list(requests())
    report = summarize(rows)
    report["parameter_audit"] = audit()
    report["report_code_sha256"] = {
        f.name: file_digest(f) for f in (Path(__file__), Path(__file__).with_name("audit.py"))
    }
    archive_path = ROOT / "archive.json"
    if archive:
        archive_path.write_text(json.dumps(archive_audit(archive, rows), indent=2) + "\n")
    report["archive"] = json.loads(archive_path.read_text())
    if (
        report["archive"]["sha256"]
        != json.loads(Path("datasets/processed/b300_archive_geometry.json").read_text())["sha256"]
    ):
        raise ValueError("archive snapshot mismatch")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", type=Path)
    report = build(parser.parse_args().archive)
    (ROOT / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(report["archive"])
