import json
from argparse import Namespace
from statistics import mean

import pytest

from experiments.within_device.residency_profile import TARGET, calibrate
from experiments.within_device.residency_validation import MANIFEST, check
from moe_sim.diagnostics import dispatch as run
from moe_sim.engine import solve
from moe_sim.engine.residency import sequence
from moe_sim.lowering import fixed, fixture, restore
from moe_sim.resources import profile_for


def profile():
    return profile_for("resource_ref", TARGET)


def sample(**execution):
    return fixture(
        dict(
            stage="w2",
            histogram=[8, 8],
            shared_weight=True,
            k=128,
            n=64,
            cache="rotating",
            banks=2,
            execution=dict(weight_sequence=[0, 0, 1], repeats=6, warmup_cycles=0) | execution,
        )
    )


def test_calibration_and_opt_in():
    assert json.loads(TARGET.read_text()) == calibrate()
    assert len(profile()["residency"]) == 2
    check(MANIFEST)
    plan = sample()
    assert restore(json.loads(json.dumps(plan.export()))) == plan
    assert solve(plan) == solve(plan, profile=profile())
    for bad in (
        dict(weight_sequence=[]),
        dict(repeats=4),
        dict(warmup_cycles=-1),
        dict(weight_sequence=[2]),
        dict(weight_sequence=[True]),
        dict(reuse_activation=1),
        dict(unknown=0),
    ):
        with pytest.raises(ValueError):
            sample(**bad)


def test_panels_and_dirty_overwrites():
    plan = sample()
    p = profile()
    result = sequence(plan, p)
    assert result == sequence(plan, p, accelerate=False)
    parts = [c["stages"]["w2"]["resources"] for c in result["calls"]]
    b = 128 * 64 * 2
    assert [q["weight_hbm_bytes"] for q in parts] == [b, 0, b, 0, 0, 0]
    assert [q["panels"]["a"]["hbm_bytes"] for q in parts] == [4096, 0, 0, 0, 0, 0]
    assert parts[0]["panels"]["b"]["merges"] > 0
    assert parts[1]["panels"]["b"]["hits_fraction"] == 1
    assert parts[1]["rewritten_bytes"] == parts[0]["dirty_resident_bytes"]
    # Hits update LRU at issue, initial fills at completion. Only the next
    # period confirms that the LRU order has stabilized.
    assert result["stable_cycle_us"] is None
    longer = sample(repeats=12)
    stable = sequence(longer, p)
    assert stable == sequence(longer, p, accelerate=False)
    assert stable["stable_cycle_us"] == mean(c["time_us"] for c in stable["calls"][-3:])
    other = sequence(sample(reuse_activation=False), p)
    assert [c["activation_bank"] for c in other["calls"]] == list(range(6))
    assert all(c["stages"]["w2"]["resources"]["panels"]["a"]["hbm_bytes"] == 4096 for c in other["calls"])
    assert other["stable_cycle_us"] is None


def test_local_producer_and_eviction():
    plan = fixed(
        dict(
            histogram=[8],
            hidden_size=128,
            intermediate_size=128,
            execution=dict(warmup_cycles=0, repeats=2),
        )
    )
    p = profile()
    result = solve(plan, profile=p)
    first = result["first_call"]["stages"]
    assert first["w2"]["resources"]["panels"]["a"]["hits_fraction"] == 1
    for name in ("w13", "w2"):
        assert (
            first[name]["resources"]["weight_hbm_bytes"]
            == result["stages"][name]["geometry"]["logical_weight_bytes"]
        )
    assert result["calls"][1]["stages"]["w13"]["resources"]["weight_hbm_bytes"] == 0
    p["device"]["l2_bytes"] = 128
    q = solve(plan, profile=p)["calls"][1]["stages"]["w2"]["resources"]
    assert q["evictions"] > 0 and q["dirty_resident_bytes"] == 0
    assert q["hbm_write_bytes"] == q["output_write_bytes"]
    assert q["panels"]["a"]["hits"] == 0


def test_graph_amortization_and_cold():
    p = profile()

    def avg(n):
        return sequence(sample(repeats=n, weight_sequence=[0], warmup_cycles=3), p)["time_us"]

    assert avg(1) - avg(8) == pytest.approx(7 / 8 * p["residency"]["graph_us"])
    c = dict(stage="w2", histogram=[8], k=128, n=64, cache="cold")
    result = sequence(fixture(c), p)
    assert len(result["calls"]) == 1 and result["stable_cycle_us"] is None
    with pytest.raises(ValueError):
        fixture(c | dict(execution=dict(repeats=2)))
    assert sequence(fixture(c | dict(histogram=[0])), p)["time_us"] == 0


@pytest.mark.parametrize("warmup", [0, 2])
def test_measured_trace_only(tmp_path, warmup):
    plan = sample(warmup_cycles=warmup)
    src = tmp_path / "plan.json"
    src.write_text(json.dumps(plan.export()))
    path = tmp_path / "events.jsonl"
    result = run(
        Namespace(
            action="predict", plan=src, solver="resource_ref", profile=TARGET, trace=path, sensitivity=False
        )
    )
    events = list(map(json.loads, path.read_text().splitlines()))
    assert {e["call"] for e in events} == set(range(6))
    assert all(e["time_us"] >= sum(c["time_us"] for c in result["calls"][: e["call"]]) for e in events)
    assert result["time_us"] == solve(plan, profile=profile())["time_us"]


def test_profile_integrity_and_sequence_args(tmp_path):
    from experiments.within_device.residency_probes import cases
    from moe_sim.calibration import native_args

    case = cases("r16")[-1]
    args = native_args("probe", case, counter=True)
    assert args[args.index("--sequence") + 1] == "0,1,2,3"
    assert args[args.index("--reuse-activation") + 1] == "0"
    assert args[args.index("--warmup-cycles") + 1] == "3"
    corrupt = json.loads(TARGET.read_text())
    corrupt["residency"]["l2_fraction"] = 1.1
    path = tmp_path / "invalid.json"
    path.write_text(json.dumps(corrupt))
    with pytest.raises(ValueError, match="residency"):
        profile_for("resource_ref", path)
    manifest = json.loads(MANIFEST.read_text())
    manifest["design"]["reserve"] = "invalid"
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="design"):
        check(path)


def test_replay_controls_match_collected_modes():
    from experiments.within_device.residency_validation import controls

    probe = controls()
    assert probe["r17_full"]["predicted_us"]["count"] == 20
    cold, warm = probe["panels"]["r15"][:2]
    assert cold["hbm_read_per_payload"] > 0.95
    assert warm["hbm_read_per_payload"] < 0.05
