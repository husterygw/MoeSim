import json
from pathlib import Path

import pytest

from experiments.cross_device.ported import device
from experiments.within_device import auxiliary_validation as validation
from experiments.within_device.auxiliary_profile import primitives
from experiments.within_device.precision_design import DTYPES, MX
from moe_sim.engine import tiles
from moe_sim.engine.auxiliary import demand, service, waves
from moe_sim.migration.ported import analyze, migrate
from moe_sim.migration.resources import sources


def sample(p):
    return json.loads(Path(f"configs/workloads/low_precision/{p}.json").read_text())


def test_frozen_controls_and_independent_graphs():
    results = validation.holdout_summary()
    assert sum(v["count"] for v in results.values()) == 240
    report = json.loads(validation.REPORT.read_text())
    assert report["cases"] == 5703
    assert all(q["passed"] for q in report["precision"].values())
    assert report["primitives"] == primitives()
    assert report["primitives"]["controls"]["atomic_single_address_penalty"] > 1


@pytest.mark.parametrize("precision", DTYPES)
def test_auxiliary_counts_and_shared_setup(precision):
    q = sample(precision)
    src = sources()
    result = tiles.predict(q, src["base"], src["flow"], src["tiles"])
    keys = set(result["calibration_keys"])
    counts = result["parameter_counts"]
    assert counts["total_with_shared_profile"] == 17 + len(keys) <= 33
    assert (
        counts["auxiliary_and_edges"]
        == counts["auxiliary_primitives"] + counts["auxiliary_composite_and_edges"]
    )
    assert counts["outside_boundary"] == (2 if precision == MX else 0)
    for route in result["routes"]:
        previous = 0
        for stage in route["stages"]:
            assert stage["start_us"] == pytest.approx(previous + stage["graph_adjustment_us"])
            previous = max(previous, stage["end_us"])
            if "tile" in stage:
                continue
            aux = stage["auxiliary"]
            assert aux["read_bytes"] + aux["write_bytes"] == stage["payload_bytes"]
            assert stage["time_us"] == pytest.approx(aux["setup_us"] + max(aux["service_us"].values()))
        assert previous == pytest.approx(route["time_us"])
    assert not any("Kernel" in k or "/" in k for k in keys)


def test_local_distribution_and_scale_layout():
    c = dict(
        precision=MX,
        num_tokens=4,
        hidden_size=1024,
        inter_size=512,
        num_experts=4,
        global_num_experts=256,
        topk=6,
    )
    local = demand(c, [0, 1, 0, 2], "routing", "")
    assert local["operations"] == {"atomic": 3}
    assert local["write_bytes"] == 8 * 3 + 4 * 256
    c["precision"] = "fp8_block"
    q = demand(c, [3, 1, 0, 2], "input_quantization", "")
    assert q["write_bytes"] == 4 * (1024 + 4 * 8)
    f = demand(c, [3, 1, 0, 2], "activation_and_quantization", "")
    assert f["read_bytes"] == 4 * 6 * 512 and f["operations"]["exp2"] == 6 * 512
    assert f["write_bytes"] == 6 * (512 + 4 * 4)
    assert waves(0, 148) == 0 and waves(148 * 256 + 1, 148) == 2


def test_service_scales_independent_resources_and_preserves_aliases():
    src = sources()["base"]
    p = src["auxiliary_model"]
    d = device("b200")
    c = sample("fp8_block")["case"]
    h = [200] * c["num_experts"]

    def work(target):
        return service(c, h, "activation_and_quantization", "", target, p)[1]

    original = work(d)
    reduced = work(d | {"hbm_bytes_per_s": d["hbm_bytes_per_s"] / 2})
    assert reduced["service_us"]["memory"] == 2 * original["service_us"]["memory"]
    assert reduced["service_us"]["exp2"] == original["service_us"]["exp2"]
    faster = work(d | {"auxiliary_rate_per_sm": {"exp2": 2}})
    assert faster["service_us"]["exp2"] == original["service_us"]["exp2"] / 2
    assert faster["setup_us"] == original["setup_us"]
    assert work(d | {"sm_count": 32})["lane_waves"]["exp2"] > original["lane_waves"]["exp2"]


@pytest.mark.parametrize("precision", DTYPES)
def test_dependency_overlap(precision):
    s = sources()
    result = tiles.predict(sample(precision), s["base"], s["flow"], s["tiles"])
    fraction = s["base"]["mx_overlap"] if precision == MX else s["base"]["auxiliary_model"]["overlap"]
    for route in result["routes"]:
        stages = route["stages"]
        for x, y in zip(stages, stages[1:]):
            expected = (
                0 if y["stage"] == "routing_workspace" else -fraction * min(x["time_us"], y["time_us"])
            )
            assert y["graph_adjustment_us"] == pytest.approx(expected)


def test_auxiliary_target_validation_and_intervention():
    q = sample("fp8_block")
    d = device("dv100p")
    out = migrate(q, d, sensitivity=True)
    assert not out["accuracy_verified"]
    assert out["target"]["saved_us_20pct"]["auxiliary_lanes"] >= 0
    for ratios in ({"fma": 0}, {"reduce": float("nan")}, {"clock": 2}, 42):
        with pytest.raises(ValueError, match="auxiliary"):
            analyze(q, d | {"auxiliary_rate_per_sm": ratios}, sweep=False)
