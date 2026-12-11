from collections import Counter

from experiments.within_device.b200_small_experts import summarize
from moe_sim.workload.archive import small_expert_cases


def test_small_expert_manifest_keeps_exact_widths_and_legal_topk():
    cases = small_expert_cases()
    assert len({case["id"] for case in cases}) == len(cases) == 1056
    assert Counter(case["num_experts"] for case in cases) == {4: 280, 6: 280, 8: 80, 16: 80, 32: 336}
    for case in cases:
        assert case["tp"] == case["ep"] == 1
        assert 1 <= case["topk"] <= case["num_experts"]
        if case["topk"] == case["num_experts"]:
            assert case["distribution"] == "balanced"


def test_small_expert_summary_counts_measurement_and_prediction_gaps():
    case = {"num_tokens": 1}
    failed = {"case": case, "measurement": "failed", "prediction": "unavailable",
              "failure_phase": "cuda_trace", "reason": "unsupported expert count"}
    unsupported = {"case": case, "measurement": "ok", "prediction": "unsupported",
                   "expert_class": "ExampleExperts", "reason": "unclassified kernel"}
    estimated = {"case": case, "measurement": "ok", "prediction": "estimated", "expert_class": "ExampleExperts",
                 "measured_us": 10., "predicted_us": 10., "measured_projection_us": {}}
    summary = summarize([failed, unsupported, estimated])
    assert (summary["expected"], summary["measured"], summary["modeled"]) == (3, 2, 1)
    assert summary["overall"]["p90_pct"] == 0
    assert summary["measurement_failures"] == {"cuda_trace": 1}
    assert summary["unsupported"] == {"unclassified kernel": 1}
