"""Matched measurement validation."""

from statistics import median

import numpy as np

from moe_sim.geometry.fixture import fixture
from moe_sim.simulator import simulate


def scores(measured, predicted):
    if not measured or len(measured) != len(predicted) or min(measured) <= 0:
        raise ValueError("scores require matched positive measurements")
    signed = [(p / m - 1) * 100 for m, p in zip(measured, predicted)]
    absolute = list(map(abs, signed))
    return {"count": len(signed), "p50_pct": median(absolute), "p90_pct": float(np.percentile(absolute, 90)),
            "median_signed_pct": median(signed), "pmax_pct": max(absolute)}


def verify(rows, profile, solver="m3"):
    data = []
    for row in rows:
        if row["split"] != "heldout" or not row["result"]["correct"]:
            raise ValueError("validation input must be a correct held-out run")
        case, result = row["case"], row["result"]
        workload, template, geometry = fixture(case, profile)
        assert result["tiles"] == len(geometry.tiles), f"tile conservation failed for {case['id']}"
        value = simulate(workload, geometry, template, profile, solver=solver)
        data.append(dict(id=case["id"], actual_us=result["median_us"], prediction_us=value["time_us"],
                         ape_pct=100 * abs(value["time_us"] / result["median_us"] - 1),
                         signed_pct=100 * (value["time_us"] / result["median_us"] - 1),
                         absolute_error_us=abs(value["time_us"] - result["median_us"]),
                         cache=workload.cache, schedule=template.scheduler, stage=case["stage"],
                         tiles=result["tiles"]))
    report = scores([d["actual_us"] for d in data], [d["prediction_us"] for d in data])
    gates = {"p50_pct": 5, "p90_pct": 10, "minimum_samples": 48}
    accepted = (report["count"] >= gates["minimum_samples"] and report["p50_pct"] <= gates["p50_pct"]
                and report["p90_pct"] <= gates["p90_pct"])
    stratified = {}
    for key in ("stage", "cache", "schedule"):
        by_key = {}
        for name in sorted({row[key] for row in data}):
            group = [row for row in data if row[key] == name]
            by_key[name] = scores([d["actual_us"] for d in group], [d["prediction_us"] for d in group])
        stratified[key] = by_key
    return {"solver": solver, "scope": "B200 fixed BF16 Grouped GEMM", "gates": gates, "accuracy_gate": accepted,
            "summary": report, "stratified": stratified, "rows": data}
