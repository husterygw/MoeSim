import json
from pathlib import Path

import numpy as np
import pytest

from experiments.within_device.precision_design import DTYPES, MANIFEST, MX, RAW, REPORT
from experiments.within_device.precision_extension import (
    FRESH,
    check_extension,
    extension,
)
from experiments.within_device.precision_profile import audit, closed_form, create, spec
from experiments.within_device.precision_validation import check
from moe_sim.calibration import read_rows
from moe_sim.cli import parser
from moe_sim.diagnostics import dispatch
from moe_sim.engine.precision import load_profile, reserve
from moe_sim.engine.precision_catalog import extended_profile, replay


def example(p):
    return Path(f"configs/workloads/low_precision/{p}.json")


@pytest.mark.parametrize("p", DTYPES)
def test_same_plan_in_both_commands(p, tmp_path):
    trace = tmp_path / "events.jsonl"
    args = parser().parse_args(
        ["resource", "predict", "--plan", str(example(p)), "--trace", str(trace), "--sensitivity"]
    )
    result = dispatch(args)
    direct = dispatch(parser().parse_args(["resource", "replay-production", "--workload", str(example(p))]))
    assert result["time_us"] == direct["time_us"] > 0
    assert all(x >= -1.0e-9 for x in result["projection_speedup_20pct_saved_us"].values())
    stages = direct["routes"][0]["stages"]
    steps = [s for s in read_rows(trace) if "step" in s]
    assert len(steps) == sum(len(s.get("wave_groups", [])) * s.get("steps", 0) for s in stages)
    for stage in stages:
        if "steps" not in stage:
            continue
        events = [ev for ev in steps if ev["stage"] == stage["stage"]]
        assert all(
            stage["start_us"]
            <= ev["issue_us"]
            <= ev["ready_us"]
            <= ev["mma_us"]
            <= ev["release_us"]
            <= stage["end_us"] + 1e-9
            for ev in events
        )
        assert stage["issued_flops"] >= stage["logical_flops"]
    assert ("outside_boundary_input_quantization_us" in result) == (p == MX)
    assert result["parameter_counts"]["projection"] <= 5
    assert result["parameter_counts"]["total_with_shared_profile"] == len(result["calibration_keys"]) + 17


def test_kernel_evidence_is_required_and_timing_is_not_an_input():
    row = read_rows(RAW / "control.jsonl")[0]
    request = spec(row)
    pred = replay(request)
    row["median_us"] = 1e30
    row["cuda_traces"][0][0]["duration_us"] = 1e30
    assert replay(spec(row)) == pred
    assert replay(request | {"boundary": "unknown"})["status"] == "unsupported"
    names = request["kernel_names"][0]
    names[2] = names[2].replace("_sm100f", "_unknown")
    assert replay(request)["time_us"] is None
    with pytest.raises(ValueError):
        replay(request | {"histograms": [[99]]})


def test_normalized_partition_and_block_fp8():
    request = json.loads(example("fp8_block").read_text())
    c = request["case"]
    assert c["global_num_experts"] == 384 and len(request["histograms"][0]) == 6
    assert sum(request["histograms"][0]) == c["num_tokens"]
    assert replay(request)["time_us"] > 0
    with pytest.raises(ValueError):
        replay(request | {"case": c | {"ep": 1}})
    request["kernel_names"][0].pop(-3)
    assert replay(request)["time_us"] is None


@pytest.mark.parametrize("fp4", [False, True])
def test_closed_form_matches_credit_ring(fp4):
    rng = np.random.default_rng(871)
    data = rng.uniform(0.1, 50, (9, 200))
    data[5] = rng.integers(1, 65, 200)
    data[6] = rng.integers(1, 9, 200)
    data[7] = rng.integers(0, 2, 200)
    predicted = closed_form(data, [4, 1, 1, 1, 0.5], fp4)
    for value, (t, l, h, r, m, k, d, static, _) in zip(predicted, data.T, strict=True):
        terms = {
            "tensor": t,
            "l2": l,
            "hbm": h,
            "ready": r * (0.5 if static and not fp4 else 1),
            "gather": 0.5 * m if fp4 else 0,
        }
        assert reserve(terms, {"steps": int(k), "depth": int(d)}, 4, False)[0] == pytest.approx(value)


def test_profile_and_counter_evidence():
    assert create() == load_profile()
    assert len(audit(load_profile())) == 16
    assert len(extension()[1]) == 10
    request = next(spec(r) for r in read_rows(FRESH) if "splitK2" in spec(r)["kernel_names"][0][1])
    assert replay(request, load_profile())["status"] == "unsupported"
    w = replay(request, extended_profile())["routes"][0]["stages"][1]
    assert sum(w["k_steps_by_partner"]) == w["k"] // 256
    assert max(w["k_steps_by_partner"]) == w["steps"]


def test_seal_and_coverage(tmp_path):
    check_extension()
    manifest = json.loads(MANIFEST.read_text())
    manifest["limits"]["fp8"][1] += 1
    altered = tmp_path / "altered.json"
    altered.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="frozen"):
        check(altered)
    from experiments.within_device.precision_report import archive_rows

    assert sum(1 for _ in archive_rows()) == 3807


def test_verified_alignment_and_unchanged_frozen_results():
    from experiments.within_device.precision_alignment import verify_alignment
    from experiments.within_device.precision_report import archive_rows

    assert verify_alignment()["matches"] == 432
    row = next(r for r in archive_rows() if r["case"]["inter_size"] == 704)
    request = spec(row)
    assert replay(request)["time_us"] > 0
    request["case"]["inter_size"] += 32
    assert replay(request)["status"] == "unsupported"


def test_r09_to_r12_controls():
    from experiments.within_device.precision_evidence import evidence

    report = evidence()
    assert len(report["graph_controls"]) == 6
    assert len(report["graph_length"]["rows"]) == 8
    assert all(item["supports_extra_wait"] for item in report["wait"])
    assert report["tail_calibration"][MX]["pairs"] == 72
    assert report["tail_calibration"]["nvfp4"]["pairs"] == 144
    assert report == json.loads((REPORT / "evidence.json").read_text())
