import json

import pytest

from experiments.within_device.resource_probes import RAW
from experiments.within_device.resource_production import inputs
from experiments.within_device.resource_profile import calibrate
from moe_sim.calibration import read_rows
from moe_sim.engine import replay, solve
from moe_sim.engine.ring import execute
from moe_sim.kernel.production import UnsupportedKernel
from moe_sim.lowering import fixed, fixture, restore
from moe_sim.lowering.production import production
from moe_sim.resources import Link, Placement, profile_for


def single(**kw):
    spec = dict(stage="w13", n=64, k=256, histogram=[8])
    return fixture(spec | kw)


def test_roundtrip_and_corruption():
    plan = single()
    record = json.loads(json.dumps(plan.export()))
    assert restore(record) == plan
    for key in ("workload_hash", "slot_reuse", "time_unit", "events", "task_hash", "capacity"):
        with pytest.raises(ValueError):
            restore(record | {key: None})
    with pytest.raises(ValueError):
        single(order="interleaved")
    with pytest.raises(UnsupportedKernel):
        fixed(dict(hidden_size=128, intermediate_size=256, precision="fp8", histogram=[1]))


def test_two_slots_and_one_slot():
    plan = single()
    p = profile_for("resource_ref")
    p["fixed"] = {k: 0.0 for k in p["fixed"]}
    p["fixed"].update(tma_latency_us=3.0, mma_issue_us=4.0)
    p["memory"]["cache_miss"]["fractions"] = [0.0] * 8
    for v in p["memory"]["bandwidth"].values():
        v["bytes_per_us"] = [0.0] + [1e25] * (len(v["blocks"]) - 1)
    stage = execute(plan, plan.projections[0], p, trace=True)
    assert stage["time_us"] == pytest.approx(19.0)
    assert [r["time_us"] for r in stage["timeline"] if r["kind"] == "copy"] == [0.0, 0.0, 7.0, 11.0]
    assert execute(plan, plan.projections[0], p, credits=1)["time_us"] == pytest.approx(28.0)
    with pytest.raises(ValueError):
        execute(plan, plan.projections[0], p, credits=3)


def test_dynamic_rate_and_conservation():
    link = Link([0, 10, 15])
    link.push(0, 100, "a")
    assert link.due == 10
    link.push(1, 20, "b")
    assert link.due == 7.0
    assert link.pop() == "a" and link.due == 9.0
    assert link.pop() == "b"
    assert link.submitted == link.served == 120
    assert link.busy == 9.0
    with pytest.raises(RuntimeError):
        link.pop()
    with pytest.raises(ValueError):
        link.push(12, -1, None)


def test_capacity():
    p = profile_for("resource_ref")
    plan = single()
    slots = Placement(plan, p)
    slots.acquire(0)
    with pytest.raises(ValueError):
        slots.acquire(0)
    slots.release(0)
    with pytest.raises(ValueError):
        solve(single(workers=149))
    p["template_resources"]["smem_bytes"] = 128
    with pytest.raises(ValueError):
        solve(plan, profile=p)
    with pytest.raises(ValueError):
        solve(plan, profile=profile_for("resource_compat"))
    with pytest.raises(ValueError):
        solve(plan, speedup={"tensor": -1})


def test_fills_dependents_and_dirty_eviction():
    p = profile_for("resource_ref")

    def run(shared):
        plan = single(histogram=[8, 8], cache="cold", shared_weight=shared, k=64)
        return solve(plan, trace=True, profile=p)["stages"]["w13"]

    a, b = run(False), run(True)
    assert a["resources"]["hbm_read_bytes"] - b["resources"]["hbm_read_bytes"] == 8192
    assert b["resources"]["merged_reads"] == 1
    fill = min(r["time_us"] for r in b["timeline"] if r["kind"] == "hbm_done")
    assert all(r["time_us"] >= fill for r in b["timeline"] if r["kind"] == "mma")
    p["device"]["l2_bytes"] = 512
    r = run(True)["resources"]
    assert r["hbm_write_bytes"] == r["output_write_bytes"] == 2048
    assert r["dirty_resident_bytes"] == 0


def test_alias_order_and_visitor_lifetime():
    opts = dict(mapping="indexed", n=128, workers=2, histogram=[129, 0, 129])
    a = single(**opts)
    b = single(**opts, order="interleaved")
    assert a.projections[0].report() == b.projections[0].report()
    assert set(a.projections[0].tiles) == set(b.projections[0].tiles)
    assert a.export()["task_hash"] != b.export()["task_hash"]
    result = solve(b, trace=True, profile=profile_for("resource_ref"))["stages"]["w13"]
    assert result["diagnostics"]["admissions"] == 2
    assert all(r["worker"] == r["tile"] % 2 for r in result["trace"])
    assert result["resources"]["l2_write_bytes"] == result["geometry"]["output_bytes"]


def test_zero_and_local_sensitivity():
    spec = dict(hidden_size=128, intermediate_size=64, histogram=[0])
    assert solve(fixed(spec))["time_us"] == 0
    plan = fixed(spec | {"histogram": [8, 1]})
    result = solve(plan, sensitivity=True)
    assert list(result["stages"]) == ["w13", "swiglu", "w2"]
    assert result["speedup_20pct_saved_us"]["tensor"] > 0
    assert result["time_us"] == sum(r["time_us"] for r in result["stages"].values())


def test_observed_route_and_malformed_trace():
    r = read_rows(RAW / "worker_reserve.jsonl")[0]
    spec = inputs(r)
    r["median_us"] = 0
    r["cuda_traces"][0][1]["duration_us"] = -10
    assert inputs(r) == spec
    p = profile_for("resource_ref")
    plan = production(spec["case"], spec["histograms"][0], spec["kernel_names"][0], spec["boundary"], p)
    assert restore(json.loads(json.dumps(plan.export()))) == plan
    result = replay(spec, p)
    assert result["time_us"] > 0
    assert list(result["routes"][0]["stages"]) == ["routing", "w13", "w2", "weighted_combine"]
    assert replay(spec | {"boundary": "unknown"})["status"] == "unsupported"
    spec["kernel_names"][0][2] += "_unknown"
    assert replay(spec)["time_us"] is None
    spec["histograms"][0][0] += 1
    with pytest.raises(ValueError):
        replay(spec)


def test_rebuild_profile():
    p = profile_for("resource_ref")
    assert calibrate() == p
    assert all(
        "reserve" not in name and "holdout" not in name and "intervention" not in name
        for name in p["evidence"]
    )


def test_worker_counters_and_manifest():
    from pathlib import Path

    from experiments.within_device.resource_counters import verify_workers
    from experiments.within_device.resource_validation import manifest

    assert manifest() == json.loads(Path("datasets/splits/resource.json").read_text())
    checks = verify_workers()
    assert len(checks) == 4
    assert all(r["tensor_observed"] == r["tensor_predicted"] for r in checks)


def test_cli_trace(tmp_path, monkeypatch):
    import sys

    from moe_sim.cli import main

    src = tmp_path / "case.json"
    src.write_text(json.dumps({"histogram": [8], "hidden_size": 128, "intermediate_size": 128}))
    plan = tmp_path / "plan.json"
    trace = tmp_path / "trace.jsonl"
    result = tmp_path / "out.json"
    monkeypatch.setattr(
        sys, "argv", ["moe-sim", "resource", "export-plan", "--workload", str(src), "--out", str(plan)]
    )
    main()
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "moe-sim",
            "resource",
            "predict",
            "--plan",
            str(plan),
            "--trace",
            str(trace),
            "--out",
            str(result),
        ],
    )
    main()
    events = read_rows(trace)
    assert events[-1]["kind"] == "retire"
    assert events[-1]["time_us"] == pytest.approx(
        sum(c["time_us"] for c in json.loads(result.read_text())["calls"])
    )
