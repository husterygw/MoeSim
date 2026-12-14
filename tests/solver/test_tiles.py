import json
from copy import deepcopy
from pathlib import Path

import pytest

from experiments.within_device.tiles_design import (
    MANIFEST,
    PROFILE,
    RAW,
    REPORT,
    SPLITS,
    cases,
)
from experiments.within_device.tiles_freeze import check
from experiments.within_device.tiles_profile import create
from experiments.within_device.tiles_report import models, spec, timing
from moe_sim.calibration import read_rows
from moe_sim.cli import parser
from moe_sim.diagnostics import dispatch
from moe_sim.engine import flow, tiles
from moe_sim.engine.precision_catalog import replay


def tail_plan(n, h=6144):
    return spec(
        next(
            r
            for r in read_rows(RAW / "tail.jsonl")
            if r["histograms"][0][0] == n and r["case"]["hidden_size"] == h
        )
    )


def test_mask_span_and_no_measured_duration_inputs():
    base, prior, model = models()
    q = tail_plan(193)
    assert set(q) == {"case", "kernel_names", "histograms", "boundary"}
    plan = replay(q, base)
    orig = deepcopy(plan)
    result = tiles.predict(q, base, prior, model, plan=plan)
    assert plan == orig
    assert flow.predict(q, base, prior) == tiles.predict(q, base, prior, model, "baseline")
    w, z = [s for s in result["routes"][0]["stages"] if "tile" in s]
    assert w["mask_active_steps"] == model["mask_span_k"] / w["tile"][2] < w["steps"]
    assert z["mask_steps_per_slot"] == 0 and "mask_active_steps" not in z
    assert "mask_span_k" in result["calibration_keys"]
    assert result["parameter_counts"]["total_with_shared_profile"] == len(result["calibration_keys"]) + 17
    full = tiles.predict(tail_plan(384), base, prior, model)
    assert "mask_span_k" not in full["calibration_keys"]
    assert "mask_us" not in full["calibration_keys"]
    assert full["time_us"] < result["time_us"]


@pytest.mark.parametrize("precision", ["fp8_block", "mxfp4_mxfp8"])
def test_untouched_precisions(precision):
    q = json.loads(Path(f"configs/workloads/low_precision/{precision}.json").read_text())
    assert tiles.predict(q, *models(), trace=True) == flow.predict(q, *models()[:2], trace=True)


def test_wave_period_and_expert_link():
    assert tiles.expert_link(10, 10, [1, 3]) == 12.5
    assert tiles.expert_link(10, 10, [2, 2]) == 10
    groups = [{"repeats": 2, "time_per_wave_us": 3}, {"repeats": 1, "time_per_wave_us": 2}]
    assert tiles.apply_turn(groups, 5) == 4
    assert [x["period_us"] for x in groups] == [5, 2]
    assert tiles.apply_turn(groups[:1], 5) == 2


def test_turn_in_trace_and_cli(tmp_path):
    q = tail_plan(384, 3328)
    path = tmp_path / "plan.json"
    path.write_text(json.dumps(q))
    trace = tmp_path / "trace.jsonl"
    args = parser().parse_args(
        [
            "resource",
            "predict",
            "--plan",
            str(path),
            "--trace",
            str(trace),
            "--profile",
            str(PROFILE),
            "--sensitivity",
        ]
    )
    result = dispatch(args)
    second = dispatch(
        parser().parse_args(
            ["resource", "replay-production", "--workload", str(path), "--profile", str(PROFILE)]
        )
    )
    assert second["time_us"] == result["time_us"]
    assert result["projection_speedup_20pct_saved_us"]["turn"] > 0
    assert min(result["projection_speedup_20pct_saved_us"].values()) >= -1e-8
    for s in result["routes"][0]["stages"]:
        if "tile" not in s:
            continue
        events = [e for e in read_rows(trace) if e["stage"] == s["stage"] and "group" in e]
        last = events[-1]
        assert last["release_us"] + last["period_us"] * (last["repeats"] - 1) + s[
            "accumulator_drain_us"
        ] == pytest.approx(s["end_us"])


def test_calibration_and_freeze(tmp_path):
    base, prior, model = models()
    assert create()[0] == model
    with pytest.raises(ValueError):
        tiles.verify(model | {"mask_span_k": float("nan")}, base, prior)
    with pytest.raises(ValueError):
        tiles.verify(model | {"flow_hash": "bad"}, base, prior)
    with pytest.raises(ValueError):
        tiles.predict(tail_plan(193), base, prior, model, mode="other")
    record = json.loads(MANIFEST.read_text())
    check()
    record["measurements"].clear()
    path = tmp_path / "bad.json"
    path.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="seal"):
        check(path)


def test_timing_span_ignores_origin():
    row = next(r for r in read_rows(RAW / "probes.jsonl") if "events" in r)
    before = timing([row])["fp8"]["median_us"]
    for e in row["cuda_traces"][0]:
        e["start_us"] += 10000
    assert timing([row])["fp8"]["median_us"] == pytest.approx(before)


def test_all_measurements_and_directions_accounted_for():
    r = json.loads((REPORT / "validation.json").read_text())
    assert r["counters"]["matches"] == 84
    assert r["fresh_latency"]["joint"]["count"] == 456
    assert sum(x["supported"] for v in r["results"].values() for x in v.values()) == 5007 + 456
    for split in SPLITS:
        assert sum(x["supported"] for x in r["results"][split].values()) == len(list(cases(split)))
        assert all(x["meets_latency"] for x in r["results"][split].values())
        assert all(x["passes"] for x in r["directions"][split].values())
    assert all(not x["regressions"] for x in r["gates"].values())
    assert len(r["directions"]["tail"]["nvfp4"]["pairs"]) == 72


def test_residuals_conserve_graph_error():
    report = json.loads((REPORT / "validation.json").read_text())
    for split in ("local", "flow_local", "previous_local"):
        for group in report["results"][split].values():
            sample = group["worst"]
            assert sum(sample["error_us"].values()) == pytest.approx(
                sample["predicted"]["joint"] - sample["measured"]
            )
