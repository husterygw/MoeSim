import pytest
from moe_sim.calibration.production import fit_production
from moe_sim.microarch import load
from moe_sim.simulator.production import replay
from moe_sim.workload.archive import primitive_cases


BOUNDARY = "prepared_router_logits_to_combined_tokens"
ROUTE = "void moe::dev::routing::routingCustom::routingIndicesBlockKernel<Config>"
FINALIZE = "void moe::dev::finalize::finalizeKernel<Config>"
W13 = "bmm_E2m1_E2m1E2m1_Fp32_t128x8x512u2_s5_et128x8_m128x8x64_c1x1x1_rM_TN_transOut_schedS_swiGlu"
W2_SPLIT = "bmm_Bfloat16_E2m1E2m1_Fp32_t128x8x512_s5_et128x8_m128x8x64_c1x1x2_rM_splitK2_TN_transOut_schPdx3"


def test_calibration_rejects_heldout_and_eager_trace():
    case = primitive_cases()[0]
    with pytest.raises(ValueError, match="independent"):
        fit_production([{"case": case | {"split": "archive_heldout"}}], load())
    with pytest.raises(ValueError, match="Graph"):
        fit_production([{"case": case, "status": "ok", "trace_protocol": "eager"}], load())


def test_replay_requires_independently_calibrated_services():
    case = dict(precision="nvfp4", hidden_size=1536, inter_size=768, num_experts=2, num_tokens=3, topk=1)
    profile = {"resources": load(), "services": {}}
    result = replay(case, [(3, 0)], [[ROUTE, W13, W2_SPLIT, FINALIZE]], BOUNDARY, profile)
    assert result["status"] == "unsupported"
    assert result["time_us"] is None
    assert "no independently calibrated" in result["reason"]
