"""Reference is the oracle even when an extension is installed."""

import json
from pathlib import Path

import pytest

from moe_sim import engine, fast
from moe_sim.cli import parser
from moe_sim.diagnostics import dispatch
from moe_sim.engine import tiles
from moe_sim.engine.precision_catalog import replay
from moe_sim.lowering import fixed, fixture
from moe_sim.migration import ported
from moe_sim.resources import profile_for

WORK = Path("configs/workloads")
PROFILES = Path("moe_sim/profiles/b200")


@pytest.fixture
def native():
    if not list(Path(fast.__file__).parent.glob("_native*.so")):
        pytest.skip("run python -m moe_sim.fast.build for native parity")
    backend, reason = fast.availability()
    assert not reason
    return backend


def args_for(q, *more):
    return parser().parse_args(
        [
            "resource",
            "replay-production",
            "--workload",
            str(q),
            "--solver",
            "resource_fast",
            *map(str, more),
        ]
    )


def test_missing_extension_and_trace(monkeypatch, tmp_path):
    q = WORK / "low_precision/fp8.json"
    args = args_for(q)
    monkeypatch.setattr(fast, "availability", lambda: (None, "missing"))
    expected = dispatch(args_for(q, "--solver", "resource_ref"))
    assert fast.dispatch(args) == expected | {
        "requested_solver": "resource_fast",
        "solver": "resource_ref",
        "fallback_reason": "missing",
    }
    trace = tmp_path / "timeline.jsonl"
    result = fast.dispatch(args_for(q, "--trace", trace))
    assert trace.stat().st_size and "trace" in result["fallback_reason"]
    d = json.loads(Path("configs/devices/b300_148.json").read_text())
    result = fast.migrate(json.loads(q.read_text()), d)
    assert result["solver"] == "resource_ref" and result["target"]


def test_default_and_removed_entrypoints():
    cli = parser()
    assert cli.parse_args(["resource", "predict", "--plan", "case.json"]).solver == "resource_ref"
    for command in ("predict", "migrate", "replay-production", "v2"):
        with pytest.raises(SystemExit):
            cli.parse_args([command, "--help"])
    with pytest.raises(SystemExit):
        cli.parse_args(["resource", "predict", "--plan", "case.json", "--solver", "resource_compat"])


@pytest.mark.parametrize("workers", [None, 2])
@pytest.mark.parametrize("profile", ["resource_bf16", "transactions", "residency"])
def test_ordered_ring(native, workers, profile):
    p = profile_for("resource_ref", PROFILES / (profile + ".json"))
    p["device"]["sm_count"] = 2
    p["device"]["l2_bytes"] = 32768
    plan = fixture(
        {
            "stage": "w13",
            "n": 128,
            "k": 192,
            "histogram": [1, 129, 0, 8],
            "shared_weight": True,
            "workers": workers,
            "cache": "cold",
        }
    )
    assert native.bf16.solve(plan, profile=p, trace=True) == engine.solve(plan, profile=p, trace=True)


def test_graph_recurrence_dirty_swiglu_and_sensitivity(native):
    p = ported.sources()["fixed"]
    q = {
        "hidden_size": 128,
        "intermediate_size": 64,
        "histogram": [4, 15],
        "banks": 2,
        "cache": "rotating",
        "execution": {"weight_sequence": [0, 0, 1], "repeats": 6, "warmup_cycles": 1},
    }
    plan = fixed(q)
    for options in [{"trace": True}, {"sensitivity": True}]:
        assert native.bf16.solve(plan, profile=p, **options) == engine.solve(plan, profile=p, **options)


def test_production_ring(native):
    spec = json.loads((WORK / "bf16_observed.json").read_text())
    spec["kernel_names"] = spec["kernel_names"][:1]
    spec["histograms"] = spec["histograms"][:1]
    assert native.bf16.replay(spec, trace=True) == engine.replay(spec, trace=True)


@pytest.mark.parametrize("path", sorted((WORK / "low_precision").glob("*.json")))
def test_all_low_routes(native, path):
    q = json.loads(path.read_text())
    src = ported.sources()
    base, prior, model = (src[k] for k in ("base", "flow", "tiles"))
    assert native.low.replay(q, base, trace=True) == replay(q, base, trace=True)
    expected = tiles.predict(q, base, prior, model, trace=True)
    assert expected["time_us"] is not None
    assert native.low.predict(q, base, prior, model, trace=True) == expected
    args = args_for(path, "--profile", PROFILES / "tiles.json")
    out = fast.dispatch(args)
    assert out["solver"] == "resource_fast" and out["time_us"] == expected["time_us"]
    d = json.loads(Path("configs/devices/dv105.json").read_text())
    assert native.migrate(q, d, sensitivity=True) == ported.migrate(q, d, sensitivity=True)


def test_same_shape_recomputes_route_and_rechecks_catalog(native):
    spec = json.loads((WORK / "low_precision/fp8.json").read_text())
    src = ported.sources()
    profiles = (src["base"], src["flow"], src["tiles"])
    original = native.low.predict(spec, *profiles)
    spec["histograms"] = [[1024, 1024, 0, 0, 0, 0]]
    changed = native.low.predict(spec, *profiles)
    assert changed == tiles.predict(spec, *profiles)
    assert original["time_us"] != changed["time_us"]
    profile = json.loads(json.dumps(src["base"]))
    profile["precision"]["fp8"]["catalog"]["w13"] = []
    assert native.low.replay(spec, profile)["status"] == "unsupported"


def test_predict_native_metadata_and_reference_isolation(native, tmp_path):
    path = tmp_path / "plan.json"
    q = fixture({"stage": "w13", "n": 64, "k": 192, "histogram": [9, 3]})
    path.write_text(json.dumps(q.export()))
    args = parser().parse_args(["resource", "predict", "--plan", str(path), "--solver", "resource_fast"])
    out = fast.dispatch(args)
    assert out["solver"] == "resource_fast" and out["fallback_reason"] is None
    assert out["stages"] == engine.solve(q)["stages"]
    assert engine.solve.__globals__["execute"] is engine.execute
    assert ported.compact_bf.__globals__["solve"] is engine.solve
