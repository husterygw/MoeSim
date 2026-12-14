import json
import sys
from pathlib import Path

import pytest

from experiments.cross_device.ported import device
from moe_sim.cli import main
from moe_sim.ir import digest
from moe_sim.migration.ported import analyze, migrate, reference
from moe_sim.migration.resources import map_resources, sources


def sample(name):
    return json.loads(Path(f"configs/workloads/low_precision/{name}.json").read_text())


SMALL = {"hidden_size": 256, "intermediate_size": 128, "histogram": [31, 7, 1, 0], "cache": "cold"}


@pytest.mark.parametrize("precision", ["fp8", "fp8_block", "nvfp4", "mxfp4_mxfp8"])
def test_self_port_low(precision):
    q = sample(precision)
    assert analyze(q, device("b200"), sweep=False) == reference(q)


def test_bf16_remaps_and_preserves_work():
    q = SMALL | {"histogram": [1] * 32}
    out = migrate(q, device("dv100p"), sensitivity=True)
    a, b = out["source"], out["target"]
    assert a["instructions"] == b["instructions"]
    assert a["max_workers"] == 128 and b["max_workers"] == 80
    assert "scheduler" in b["saved_us_20pct"]
    assert not out["accuracy_verified"]
    assert analyze(q, device("b200"), sweep=False) == a


def test_bf16_worker_self_port():
    q = json.loads(Path("configs/workloads/bf16_observed.json").read_text())
    out = migrate(q, device("b200"))
    assert all(v == out["target"][k] for k, v in out["source"].items())
    assert out["paired_speedup"] == 1


@pytest.mark.parametrize(
    ("field", "limit"),
    [
        ("registers_per_sm", 4800),
        ("smem_per_block_bytes", 49279),
        ("tmem_columns_per_sm", 63),
        ("max_threads_per_sm", 127),
    ],
)
def test_explicit_illegal_templates(field, limit):
    d = device("dv105")
    out = migrate(SMALL, d | {"limits": d["limits"] | {field: limit}})
    assert out["status"] == "unsupported" and out["target"] is None


def test_rejects_overcommit_unknown_and_disabled():
    d = device("dv100p")
    assert "workers" in migrate(SMALL | {"schedule": "static_strided", "workers": 81}, d)["reason"]
    assert "mechanism" in migrate(SMALL, d | {"architecture": "sm90"})["reason"]
    assert "MXFP4" in migrate(sample("mxfp4_mxfp8"), d)["reason"]
    q = sample("nvfp4")
    assert "cluster" in migrate(q, d | {"cluster_shapes": []})["reason"]
    assert "storage" in migrate(q, d | {"memory_capacity_bytes": 1024})["reason"]
    assert "rate" in migrate(q, d | {"tensor_flops_per_s": {}})["reason"]
    with pytest.raises(ValueError):
        analyze(q, d | {"sm_count": 0})
    q["boundary"] = "unsupported"
    assert migrate(q, d)["status"] == "unsupported"


def test_hbm_tensor_mapping_and_no_mutation():
    before = digest(sources())
    d = device("dv105")
    p = sources()["fixed"]
    mapped = map_resources(p, d)
    l2, hbm = (mapped["memory"]["bandwidth"][x] for x in ("l2", "hbm"))
    assert l2 == p["memory"]["bandwidth"]["l2"]
    assert hbm["bytes_per_us"][-1] == pytest.approx(
        p["memory"]["bandwidth"]["hbm"]["bytes_per_us"][-1] * 0.6144 / 7.7
    )
    assert mapped["fixed"]["mma_issue_us"] / p["fixed"]["mma_issue_us"] == pytest.approx(
        (2.25 / 148) / (0.3 / 80)
    )
    q = sample("nvfp4")
    m = migrate(q, device("b300_148"), sensitivity=True)
    assert m["source"]["tensor_service_us"] / m["target"]["tensor_service_us"] == pytest.approx(14 / 9)
    assert m["source"]["waves"] == m["target"]["waves"]
    assert m["source"]["waves"] != analyze(q, d, sweep=False)["waves"]
    assert before == digest(sources())


def test_independent_perturbations_and_no_timing_leakage():
    q = sample("fp8")
    d = device("dv105")
    result = analyze(q, d)
    assert analyze(q | {"samples_us": [9e10], "median_us": 9e10}, d) == result
    t = result["time_us"]
    lo, hi = result["scenario_range_us"]
    assert lo <= t <= hi
    delta = result["saved_us_20pct"]
    assert "scheduler" in result["unidentified"] and "scheduler" not in delta
    assert t - delta["hbm"] == pytest.approx(
        analyze(q, d | {"hbm_bytes_per_s": d["hbm_bytes_per_s"] * 1.2}, sweep=False)["time_us"]
    )
    assert t - delta["tensor"] == pytest.approx(
        analyze(q, d | {"tensor_flops_per_s": {"fp8": d["tensor_flops_per_s"]["fp8"] * 1.2}}, sweep=False)[
            "time_us"
        ]
    )
    assert delta["hbm"] > 0 and delta["tensor"] >= 0
    slow = d | {"hbm_bytes_per_s": d["hbm_bytes_per_s"] / 2}
    assert analyze(q, slow, sweep=False)["time_us"] > t


def test_cli(tmp_path, monkeypatch):
    output = tmp_path / "result.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "moe-sim",
            "resource",
            "migrate",
            "--workload",
            "configs/workloads/low_precision/nvfp4.json",
            "--target",
            "configs/devices/dv100p.json",
            "--sensitivity",
            "--out",
            str(output),
        ],
    )
    main()
    assert json.loads(output.read_text()) == migrate(sample("nvfp4"), device("dv100p"), sensitivity=True)


def test_original_b300_snapshot(tmp_path, monkeypatch):
    output = tmp_path / "result.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "moe-sim",
            "resource",
            "migrate",
            "--workload",
            "configs/workloads/low_precision/fp8.json",
            "--target",
            "configs/devices/b300_148.json",
            "--out",
            str(output),
        ],
    )
    main()
    assert json.loads(output.read_text())["target_spec"] == device("b300_148")


def test_target_cache_recomputed():
    q = sample("nvfp4")
    d = device("b200")
    hot = analyze(q, d, sweep=False)
    cold = analyze(q, d | {"l2_bytes": 1024}, sweep=False)
    assert hot["instructions"] == cold["instructions"]
    assert cold["traffic_bytes"]["hbm_weight_bytes"] > hot["traffic_bytes"]["hbm_weight_bytes"]


def test_fixed_residency_capacity():
    d = device("b200")
    q = SMALL | {"cache": "hot"}
    hot = analyze(q, d, sweep=False)
    cold = analyze(q, d | {"l2_bytes": 8192}, sweep=False)
    assert hot["traffic_bytes"]["hbm_read_bytes"] < cold["traffic_bytes"]["hbm_read_bytes"]
    assert hot["instructions"] == cold["instructions"]


def test_bad_signature_no_fallback():
    q = sample("fp8")
    q["kernel_names"][0][0] = "not_a_kernel"
    out = migrate(q, device("b300_148"))
    assert out["status"] == "unsupported" and out["target"] is None


def test_paired_summary_and_sealed_inputs():
    from experiments.cross_device.report import ROOT, build

    report = json.loads((ROOT / "summary.json").read_text())
    assert report == build()
    assert report["source_identity_count"] == 5535
    assert not report["accuracy_verified"]
    assert report["archive"]["paired_latency_samples"] == 0
    assert sum(report["archive"]["matching_low_precision_geometry"].values()) == 3807
    for name, precisions in report["scenarios"].items():
        assert sum(x["all"]["total"] for x in precisions.values()) == 5535
        for p, buckets in precisions.items():
            overall = buckets["all"]
            if name.startswith("dv") and p == "mxfp4_mxfp8":
                assert overall["supported"] == 0
                assert overall["unsupported"] == {"MXFP4 tensor core disabled": 400}
            else:
                assert overall["supported"] == overall["total"]
                assert sum(overall["bottlenecks"].values()) == overall["total"]
                assert overall["median_speedup"] > 0
