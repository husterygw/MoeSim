import json
from copy import deepcopy

import pytest

from experiments.within_device.precision_profile import spec
from experiments.within_device.tiles_design import (
    PROFILE,
    RAW,
)
from moe_sim.calibration import read_rows
from moe_sim.cli import parser
from moe_sim.diagnostics import dispatch
from moe_sim.engine import tiles
from moe_sim.engine.precision import lower
from moe_sim.profiles import low_profiles as models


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
    plan = lower(q, base)
    orig = deepcopy(plan)
    result = tiles.predict(q, base, prior, model, plan=plan)
    assert plan == orig
    assert all("time_us" not in s for s in plan["routes"][0]["stages"] if "tile" in s)
    w, z = [s for s in result["routes"][0]["stages"] if "tile" in s]
    assert w["mask_active_steps"] == model["mask_span_k"] / w["tile"][2] < w["steps"]
    assert z["mask_steps_per_slot"] == 0 and "mask_active_steps" not in z
    assert "mask_span_k" in result["calibration_keys"]
    assert result["parameter_counts"]["total_with_shared_profile"] == len(result["calibration_keys"]) + 17
    full = tiles.predict(tail_plan(384), base, prior, model)
    assert "mask_span_k" not in full["calibration_keys"]
    assert "mask_us" not in full["calibration_keys"]
    assert full["time_us"] < result["time_us"]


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


def test_rebuild_profiles():
    from experiments.within_device.calibrate import check

    assert len(check()) == 7


def test_scope_and_mask_validation():
    base, flow, model = models()
    for k in ("mask_us", "mask_span_k"):
        with pytest.raises(ValueError):
            tiles.verify(model | {k: 0}, base, flow)
