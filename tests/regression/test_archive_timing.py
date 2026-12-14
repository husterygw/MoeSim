from moe_sim.workload.archive import compact_cases


def test_compact_calibration_and_blind_geometries_are_disjoint():
    manifests = [
        compact_cases(s)
        for s in ("compact_primitive", "compact_heldout", "compact_reserve", "compact_pdl_small")
    ]
    geometries = [{(c["hidden_size"], c["inter_size"]) for c in cases} for cases in manifests]
    assert sum(map(len, geometries)) == len(set.union(*geometries))


def test_recheck_uses_fresh_device_time_not_trace_span(tmp_path):
    import json

    from moe_sim.analysis.archive_replay import timing_rechecks

    case = {"id": "sample"}
    graph = [[{"start_us": 0.0, "duration_us": 10.0}]]
    initial = {
        "case": case,
        "status": "ok",
        "median_us": 25.0,
        "cuda_traces": graph,
        "histograms": [[1]],
        "routing_seeds": [0],
        "weight_seed": 1,
        "route": {"backend": "test"},
    }
    fresh = initial | {"median_us": 18.0, "timing_evidence": "fresh_cuda_graph_samples"}
    path = tmp_path / "repeat.jsonl"
    path.write_text(json.dumps(fresh) + "\n")
    rows, required = timing_rechecks({"sample": initial}, [path])
    assert required == {"sample"}
    assert rows["sample"]["median_us"] == 18.0
    assert timing_rechecks({"sample": fresh | {"median_us": 11.0}}, [])[1] == set()
