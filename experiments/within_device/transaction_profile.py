"""Derive an optional fixed-only profile from kernel controls and sector counters."""

import json
from statistics import median

from moe_sim.calibration import evidence_digest, read_rows
from moe_sim.microarch import default_profile
from moe_sim.resources.transactions import local_bytes, scatter_bytes

from .transaction_probes import RAW, cases

BASE = default_profile().with_name("resource_bf16.json")
TARGET = BASE.with_name("transactions.json")


def calibrate():
    evidence = {}

    def panel(split, counter=False):
        path = RAW / (split + ("_counters" if counter else "") + ".jsonl")
        evidence[str(path)] = evidence_digest(path)
        rows = read_rows(path)
        if [r["case"] for r in rows] != cases(split):
            raise ValueError("incomplete control")
        for r in rows:
            c = r["case"]
            if counter:
                tiles = sum((i + 127) // 128 for i in c["histogram"]) * (c["n"] // 64)
                yield c, {k: 32 * v / tiles for k, v in r["metrics"].items() if "sectors" in k}
            else:
                if not r["result"]["correct"] or c["mode"] == "full":
                    raise ValueError("invalid primitive")
                yield c, median(r["result"]["samples_us"])

    times = {(c["mode"], c["histogram"][0], c["workers"], c["n"] // 64): v for c, v in panel("r10")}

    def cost(m, w):
        # Seven extra tasks on the same worker cancel admission and graph costs.
        def delta(mode):
            return (times[mode, m, w, 8] - times[mode, m, w, 1]) / 7

        return delta("scatter") - delta("mma")

    slope = median(
        (cost(128, w) - cost(1, w)) / (scatter_bytes(128, 64) - scatter_bytes(1, 64)) for w in (8, 74, 148)
    )
    setup = median(cost(m, w) - slope * scatter_bytes(m, 64) for w in (8, 74, 148) for m in (1, 8))
    for c, q in panel("r11", True):
        m = c["histogram"][0]
        if c["mode"] in ("linear", "packed", "scatter"):
            expected = scatter_bytes(m, 64) if c["mode"] == "scatter" else m * 128
            if q["l1tex__t_sectors_pipe_lsu_mem_global_op_st.sum"] != expected:
                raise ValueError("scalar/vector mapping changed")
    store = []
    for c, q in panel("r12", True):
        m = c["histogram"][0]
        if c["mode"] != "full":
            continue
        rd, wr = local_bytes(m)
        if (
            q["l1tex__t_sectors_pipe_lsu_mem_local_op_ld.sum"] != rd
            or q["l1tex__t_sectors_pipe_lsu_mem_local_op_st.sum"] != wr
        ):
            raise ValueError("fixed SASS changed")
        if m >= 64:
            store.append((q["lts__t_sectors_srcunit_tex_op_write.sum"] - wr) / scatter_bytes(m, 64))
    # Near-empty A isolates the TMA request factor. At full M, varying
    # worker count and aliasing measures suppression on repeated A panels.
    controls = list(panel("reuse", True))

    def read(c, q):
        return q["lts__t_sectors_srcunit_tex_op_read.sum"] / (c["k"] * 2)

    factor = median(read(c, q) / 65 for c, q in controls if c["histogram"][0] == 1)
    # Saturating overlap p = outstanding_A / (outstanding_A + half).
    # Solve for half independently at each copy-only control, then take
    # a robust center. One outstanding sector stream per active worker.
    half = []
    for c, q in controls:
        m = c["histogram"][0]
        if m not in (64, 128):
            continue
        suppression = (m + 64 - read(c, q) / factor) / m
        if not 0 < suppression < 1:
            raise ValueError("non-identifiable merge window")
        half.append(m * 128 * c["workers"] * (1 / suppression - 1))
    return dict(
        schema=2,
        scope="fixed_bf16_sm100_transactions",
        base_sha256=evidence_digest(BASE),
        evidence=evidence,
        replace_store_setup_us=setup,
        transactions=dict(
            scatter_bytes_per_us=1 / slope,
            store_fraction=median(store),
            tma_sectors_per_payload_sector=factor,
            merge_half_bytes=median(half),
        ),
    )


if __name__ == "__main__":
    print(json.dumps(calibrate(), indent=2, allow_nan=False))
