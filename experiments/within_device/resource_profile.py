"""Freeze B200 primitive parameters. This module has no validation input."""

import json
from math import log2
from pathlib import Path
from statistics import median

from moe_sim.calibration import evidence_digest, read_rows
from moe_sim.ir import digest
from moe_sim.microarch import default_profile

from .resource_probes import RAW, cases

TARGET = default_profile().with_name("resource_bf16.json")


def calibrate():
    base = json.loads(Path("datasets/profiles/b200/bf16_primitives.json").read_text())
    # Preserve the immutable source digest in the published profile.
    evidence = {"moe_sim/profiles/b200/fixed_bf16.json": base["import_sha256"]}

    def rows(split):
        path = RAW / (split + ".jsonl")
        evidence[str(path)] = evidence_digest(path)
        return read_rows(path)

    # Match probes by their full design. No full-kernel measurements enter this fit.
    table = {}
    for split in ("primitive_train", "joint_calibration", "ready_control"):
        records = rows(split)
        if [r["case"] for r in records] != cases(split):
            raise ValueError("changed calibration design")
        for r in records:
            c, v = r["case"], r["result"]
            if r["split"] != split or not v["correct"] or v["resident_ctas"] != 1 or c["mode"] == "full":
                raise ValueError(c)
            table[digest({k: x for k, x in c.items() if k != "id"})] = median(v["samples_us"])

    def t(mode, k=1, w=148, m=8, n=64, **kw):
        return table[digest(dict(mode=mode, histogram=[m] * w, n=n, k=k * 64, **kw))]

    def slope(mode):
        return median(
            (t(mode, b, w) - t(mode, a, w)) / (b - a)
            for w in (1, 16, 74, 148)
            for a, b in ((4, 24), (8, 32), (4, 32))
        )

    math = slope("mma")
    issue = (slope("burst") - math) / 3
    steps = (1, 2, 4, 8, 12, 16, 24, 32)

    def delta(a, b):
        return median(t(a, k) - t(b, k) for k in steps)

    def lookup(mode, mapping, e):
        return t(mode, 2, e, n=512, mapping=mapping, workers=4) / (2 * e)

    visitor = median(lookup("lookup", "indexed", e) for e in (32, 128, 256))
    level = median(
        (lookup("lookup", "lookup", e) - lookup("lookup", "indexed", e)) / log2(e) for e in (32, 128, 256)
    )

    # A new CTA pays grid admission again. The persistent task slope
    # already includes the indexed visitor and must not pay it twice.
    def grid_slope(cache):
        return (t("idle", cache=cache, n=32 * 64) - t("idle", cache=cache)) / 31

    def ready_slope(w, cache):
        return (t("serial", 48, w, cache=cache) - t("serial", 8, w, cache=cache)) / 40

    # Hot control must fit comfortably within L2 (exclude the 148 CTA sweep).
    cold_extra = median(ready_slope(w, "cold") - ready_slope(w, "hot") for w in (16, 64))
    fixed = dict(
        direct_readmit_us=median(grid_slope(c) for c in ("hot", "cold")) - visitor,
        launch_us=median(t("idle", k) for k in steps),
        cold_protocol_us=median(
            t("idle", m=m, cache="cold") - t("idle", m=m, cache="hot") for m in (1, 128)
        ),
        task_us=visitor,
        lookup_level_us=level,
        cta_setup_us=delta("alloc", "lookup"),
        mma_issue_us=issue,
        mma_sync_us=math - issue,
        # TMA refill is on the consumer warp. Its serialized part is
        # identifiable from hot 2-credit versus MMA-only K slopes.
        refill_us=slope("ring") - math,
        store_setup_us=delta("output", "lookup") - 2 * 8 * 64 / base["output_bytes_per_us_per_cta"],
        epilogue_us=median(t("mma", k) - t("alloc", k) - math * k for k in steps),
        output_bytes_per_us_per_cta=base["output_bytes_per_us_per_cta"],
        tma_latency_us=slope("serial") - math,
        tma_dram_extra_us=cold_extra,
    )
    stream = rows("stream")
    if len(stream) != 20 or not all(r["correct"] and r["split"] == "primitive_train" for r in stream):
        raise ValueError("incomplete stream")
    store = [r for r in stream if r["mixed"] and r["tier"] == "l2"]
    memory = base["memory"]
    memory["bandwidth"]["store"] = dict(
        blocks=[0] + [r["blocks"] for r in store],
        bytes_per_us=[0] + [r["bytes"] / median(r["samples_us"]) for r in store],
    )
    signatures = set()
    routing, combine, edges, rates = [], [], [], []
    train = rows("worker_train")
    if len(train) != 24:
        raise ValueError("missing worker training")
    for row in train:
        c = row["case"]
        if (
            c["split"] != "compact_primitive"
            or c["precision"] != "bf16"
            or row["route"]["vllm"] != "0.32.0"
        ):
            raise ValueError(c)
        for h, tr in zip(row["histograms"], row["cuda_traces"], strict=True):
            signatures.add(digest([k["name"] for k in tr]))
            routing.append(tr[0]["duration_us"])
            combine.append(tr[3]["duration_us"])
            edges.extend(a["start_us"] + a["duration_us"] - b["start_us"] for a, b in zip(tr, tr[1:]))
            # Aggregate weight streaming service from individual large BMM kernels.
            for idx, projections in ((1, 2), (2, 1)):
                size = 2 * sum(x > 0 for x in h) * c["hidden_size"] * c["inter_size"] * projections
                if size >= 1e9:
                    rates.append(size / tr[idx]["duration_us"])
    worker = dict(
        signature_hashes=sorted(signatures),
        routing_us=median(routing),
        combine_us=median(combine),
        overlap_us=median(edges),
        hbm_bytes_per_us=min(median(rates), base["device"]["hbm_bytes_per_s"] / 1e6),
    )
    if min(fixed.values()) <= 0:
        raise ValueError(fixed)
    return dict(
        schema=2,
        scope="b200_sm100a_bf16_graph",
        device=base["device"],
        memory=memory,
        template_resources=base["template_resources"],
        activation=base["activation"],
        fixed=fixed,
        worker=worker,
        evidence=evidence,
        provenance=dict(
            fixed="ring_control_differences_and_slopes",
            mma_issue_us="dependent_burst_proxy",
            worker="stage_composites_no_total_latency",
            bandwidth="imported_tma_and_mixed_ldg_store",
            output_bytes_per_us_per_cta="fixed_prior",
            cache_miss="imported_gemm",
        ),
    )


if __name__ == "__main__":
    print(json.dumps(calibrate(), indent=2, allow_nan=False))
