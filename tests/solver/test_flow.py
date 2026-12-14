import json
from copy import deepcopy

import pytest

from experiments.within_device.flow_design import (
    DTYPES,
    MANIFEST,
    MX,
    RAW,
    REPORT,
)
from experiments.within_device.flow_freeze import check
from experiments.within_device.flow_profile import arrays, estimate
from experiments.within_device.flow_report import profiles, spec
from moe_sim.calibration import read_rows
from moe_sim.cli import parser
from moe_sim.diagnostics import dispatch
from moe_sim.engine.flow import VARIANTS, features, predict, verify
from moe_sim.engine.precision_catalog import replay


@pytest.mark.parametrize("p", DTYPES)
def test_cli_uses_final_wave_policy(p, tmp_path):
    example = f"configs/workloads/low_precision/{p}.json"
    path = tmp_path / "trace.jsonl"
    predict_args = ["resource", "predict", "--plan", example]
    args = parser().parse_args([*predict_args, "--sensitivity", "--trace", str(path)])
    result = dispatch(args)
    second = dispatch(parser().parse_args(["resource", "replay-production", "--workload", example]))
    assert result["time_us"] == second["time_us"]
    assert second["scope"] == ("sm100_tile_service" if p in ("fp8", "nvfp4") else "sm100_projection_flow")
    assert min(result["projection_speedup_20pct_saved_us"].values()) >= -1e-8
    assert result["parameter_counts"]["shared_drain"] == 1
    assert result["parameter_counts"]["projection"] <= 5
    assert result["parameter_counts"]["total_with_shared_profile"] == len(result["calibration_keys"]) + 17
    events = read_rows(path)
    for s in second["routes"][0]["stages"]:
        if "tile" not in s:
            continue
        groups = s["wave_groups"]
        assert sum(g["active_clusters"] * g["repeats"] for g in groups) == s["clusters"]
        assert len(groups) <= 2
        for j, g in enumerate(groups):
            trace = [e for e in events if e["stage"] == s["stage"] and e.get("group") == j]
            assert len(trace) == s["steps"]
            assert all(e["issue_us"] <= e["ready_us"] <= e["mma_us"] <= e["release_us"] for e in trace)
            assert all(a["release_us"] <= b["issue_us"] for a, b in zip(trace, trace[s["depth"] :]))
        end = (
            trace[-1]["release_us"] + (g["repeats"] - 1) * g["time_per_wave_us"] + s["accumulator_drain_us"]
        )
        assert end == pytest.approx(s["end_us"])


def test_masks_with_full_tiles_and_inactive_experts():
    base, model, _ = profiles()
    row = next(
        r
        for r in read_rows(RAW / "blind.jsonl")
        if r["case"]["precision"] == MX
        and r["case"]["num_experts"] == 6
        and r["case"]["num_tokens"] == 256
        and r["case"]["distribution"] == "skewed"
    )
    request = spec(row)
    result = predict(request, base, model)
    w13, w2 = [s for s in result["routes"][0]["stages"] if "tile" in s]
    assert w13["mask_steps_per_slot"] > 0 and w2["mask_steps_per_slot"] == 0
    assert w13["padded_rows"] == sum(w13["empty_by_expert"]) == 832
    assert w13["sector_read_bytes"] <= w13["unicast_read_bytes"]
    assert w13["sector_read_bytes"] % 32 == 0
    raw = replay(request, base)["routes"][0]["stages"][1]
    assert raw["mask_steps_per_slot"] == 0
    _, detail = features(
        raw, [192, 192, 0, 0, 0, 128], MX, base["precision"][MX], base["resources"], "joint"
    )
    assert detail["empty_by_expert"] == [0, 0, 0, 0, 0, 64]
    assert predict(request | {"boundary": "invalid"}, base, model)["time_us"] is None


@pytest.mark.parametrize("p", DTYPES)
def test_fit_equivalence_and_ablation_independence(p):
    base, model, _ = profiles()
    old = deepcopy(base)
    for r in [r for r in read_rows(RAW / "blind.jsonl") if r["case"]["precision"] == p][::10]:
        q = spec(r)
        plan = replay(q, base)
        out = predict(q, base, model)
        for src, dst in zip(plan["routes"][0]["stages"], out["routes"][0]["stages"], strict=True):
            if "tile" not in src:
                assert src["time_us"] == dst["time_us"]
                continue
            parts, _ = features(
                src, q["histograms"][0], p, base["precision"][p], base["resources"], "joint"
            )
            data = arrays(
                [
                    (
                        parts + [(0,) * 7] * (2 - len(parts)),
                        src["steps"],
                        src["depth"],
                        src["scheduling"] == "static",
                        4 * src["tile"][0] * src["tile"][1],
                        0,
                    )
                ]
            )
            fitted = estimate(
                data, list(model["rates"][p].values()), p in ("nvfp4", MX), model["drain_us_per_byte"]
            )
            assert fitted[0] == pytest.approx(dst["time_us"])
        assert predict(q, base, model, "baseline") == plan
        for variant in VARIANTS:
            assert predict(q, base, model, variant, plan=plan)["time_us"] > 0
    assert old == base


def test_profile_and_measurement_integrity(tmp_path):
    base, model, _ = profiles()
    with pytest.raises(ValueError):
        verify(model | {"base_hash": "invalid"}, base)
    with pytest.raises(ValueError):
        verify(model | {"drain_us_per_byte": float("nan")}, base)
    record = json.loads(MANIFEST.read_text())
    record["direction"]["minimum_pct"] = 30
    path = tmp_path / "changed.json"
    path.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="frozen"):
        check(path)
    report = json.loads((REPORT / "validation.json").read_text())
    assert report["counters"]["matches"] == 88
    for split, n in (("blind", 324), ("local", 108), ("direction", 108), ("archive", 3807), ("tail", 192)):
        assert sum(q["supported"] for q in report["results"][split].values()) == n
    assert all(not g["regressions"] for g in report["gates"].values())
    assert all(g["passes"] for g in report["directions"].values())
