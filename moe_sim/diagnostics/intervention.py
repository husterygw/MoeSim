"""Paired scheduler contrasts. Direction is reported only above the stated dead band."""

from statistics import median

import numpy as np


def summarize(rows):
    keyed = {(r["experts"], r["workers"], r["shared"], r["order"]): r for r in rows}
    if len(keyed) != 36:
        raise ValueError("incomplete paired panel")
    pairs = {"order": [], "worker": [], "alias": []}
    for (e, w, s, o), a in keyed.items():
        comparisons = {}
        if o == "expert":
            comparisons["order"] = keyed[e, w, s, "interleaved"]
        if w != 148:
            comparisons["worker"] = keyed[e, 48 if w == 8 else 148, s, o]
        if not s:
            comparisons["alias"] = keyed[e, w, True, o]
        for key, b in comparisons.items():
            if (a["tiles"], a["steps"]) != (b["tiles"], b["steps"]):
                raise ValueError("changed task set")

            def change(k):
                return 100 * (b[k] / a[k] - 1)

            item = dict(
                control=a["id"],
                treatment=b["id"],
                experts=e,
                measured_pct=change("actual_us"),
                predicted_pct=change("predicted_us"),
                tail_delta_us=b["straggler_us"] - a["straggler_us"],
                observed_tail_delta_us=b["observed_tail_us"] - a["observed_tail_us"],
                wait_delta_us=b["worker_ready_wait_us"] - a["worker_ready_wait_us"],
            )
            if a["measured"] and b["measured"]:
                item.update(
                    hbm_predicted_pct=change("hbm_read_bytes"),
                    hbm_measured_pct=100
                    * (b["measured"]["dram__bytes_read.sum"] / a["measured"]["dram__bytes_read.sum"] - 1),
                )
            pairs[key].append(item)

    def score(items, prefix=""):
        valid = [i for i in items if abs(i.get(prefix + "measured_pct", 0)) >= 5.0]
        return dict(
            pairs=len(items),
            resolved=len(valid),
            correct=sum(i[prefix + "predicted_pct"] * i[prefix + "measured_pct"] > 0 for i in valid),
        )

    measured = [r for r in rows if r["measured"]]

    def error(key, metric, factor=1):
        values = [100 * abs(r[key] / (r["measured"][metric] * factor) - 1) for r in measured]
        return dict(p50_pct=median(values), p90_pct=float(np.percentile(values, 90)))

    checks = dict(
        count=len(measured),
        tensor_exact=sum(
            r["tensor_instructions"] == r["measured"]["smsp__inst_executed_pipe_tensor.sum"]
            for r in measured
        ),
        worker_exact=sum(r["workers"] == r["observed_sms"] for r in rows),
        hbm_read=error("hbm_read_bytes", "dram__bytes_read.sum"),
        l2_read=error("l2_read_bytes", "lts__t_sectors_op_read.sum", 32),
    )
    return dict(
        dead_band_pct=5,
        counters=checks,
        direction={
            k: dict(
                latency=score(v),
                hbm_read=score([i for i in v if "hbm_measured_pct" in i], "hbm_"),
                by_experts={str(e): score([i for i in v if i["experts"] == e]) for e in (4, 6, 32)},
            )
            for k, v in pairs.items()
        },
        pairs=pairs,
    )
