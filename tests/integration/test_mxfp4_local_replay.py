import pytest

from experiments.within_device.b200 import PROFILE
from moe_sim.cli import read
from moe_sim.kernel.production import LOCAL_EXPERT_BOUNDARY
from moe_sim.simulator.production import MXFP4, activation_bytes, replay, weight_bytes


TRACE = [
    "void moe::dev::routing::routingCustom::routingIndicesClusterKernel",
    "bmm_MxE4m3_MxE2m1MxE4m3_Fp32_Ab32_Bb32_Cb32_t128x8x512u2_s3_et128x8_m128x8x32_c1x1x1_rM_transOut_schPd_swiGlu",
    "bmm_Bfloat16_MxE2m1MxE4m3_Fp32_Ab32_Bb32_Cb32_t128x8x512u2_s3_et128x8_m128x8x32_c1x1x1_rM_transOut_schPd",
    "void moe::dev::finalize::finalizeKernel",
]
CASE = {"precision": MXFP4, "hidden_size": 4096, "inter_size": 2048, "num_tokens": 2,
        "num_experts": 4, "global_num_experts": 256, "expert_offset": 4, "topk": 6}


@pytest.fixture
def calibrated_model():
    base = read(PROFILE)
    return {
        "resources": base["resources"] | {"mxfp4_tensor_rate_factor": 2},
        "services": {f"{MXFP4}/{name}": {"start_us": 1., "multipliers": [1.] * length}
                     for name, length in (("routing", 1), ("weighted_combine", 1), ("input_quantization", 1),
                                          ("w13", 4), ("w2", 4))},
        "graph_edges": {},
    }


def test_local_replay_accepts_partial_global_topk(calibrated_model):
    result = replay(CASE, [[2, 0, 0, 2]], [TRACE], LOCAL_EXPERT_BOUNDARY, calibrated_model, include_plan=True)
    assert result["status"] == "estimated"
    assert result["input_quantization_us"] > 0
    assert result["kernel_plan"][0][1]["logical_flops"] == 2 * 4 * 4096 * 4096
    assert weight_bytes(MXFP4, 1, 32) == 17
    assert activation_bytes(MXFP4, 1, 32) == 33


def test_local_replay_checks_offset_counts_and_signature(calibrated_model):
    with pytest.raises(ValueError, match="expert layout"):
        replay(CASE | {"expert_offset": 253}, [[2, 0, 0, 2]], [TRACE], LOCAL_EXPERT_BOUNDARY, calibrated_model)
    with pytest.raises(ValueError, match="histogram"):
        replay(CASE, [[3, 0, 0, 1]], [TRACE], LOCAL_EXPERT_BOUNDARY, calibrated_model)
    wrong_trace = [name.replace("MxE2m1MxE4m3", "E2m1E2m1") for name in TRACE]
    result = replay(CASE, [[2, 0, 0, 2]], [wrong_trace], LOCAL_EXPERT_BOUNDARY, calibrated_model)
    assert result["status"] == "unsupported"


def test_unmodified_profile_has_no_mxfp4_prediction():
    result = replay(CASE, [[2, 0, 0, 2]], [TRACE], LOCAL_EXPERT_BOUNDARY, read(PROFILE))
    assert result["status"] == "unsupported"
    assert result["time_us"] is None


def test_shared_tail_wait_only_applies_to_partial_wide_w13(calibrated_model):
    symbols = [
        TRACE[0],
        "bmm_MxE4m3_MxE2m1MxE4m3_t128x192x256u2_s3_et128x32_m256x192x32_c2x1x1_transOut_schPd_swiGlu",
        "bmm_Bfloat16_MxE2m1MxE4m3_t128x192x256u2_s3_et128x64_m256x192x32_c2x1x1_transOut_schPd",
        TRACE[-1],
    ]
    case = CASE | {"num_tokens": 1024, "num_experts": 32, "expert_offset": 32}
    profile = calibrated_model | {"mxfp4_w13_tail": {"empty_row_k_step_us": 0.003}}
    for valid in (24, 192):
        base = replay(case, [[valid] * 32], [symbols], LOCAL_EXPERT_BOUNDARY, calibrated_model)
        result = replay(case, [[valid] * 32], [symbols], LOCAL_EXPERT_BOUNDARY, profile)
        expected = 0.003 * (192 - valid) * 32 * 16 * 16 / 74
        assert result["stages_us"]["w13"] - base["stages_us"]["w13"] == pytest.approx(expected)
        assert result["stages_us"]["w2"] == base["stages_us"]["w2"]
    narrow = replay(case, [[24] * 32], [TRACE], LOCAL_EXPERT_BOUNDARY, profile)
    narrow_base = replay(case, [[24] * 32], [TRACE], LOCAL_EXPERT_BOUNDARY, calibrated_model)
    assert narrow == narrow_base
    multi_tile = [[216] + [24] * 31]
    assert (replay(case, multi_tile, [symbols], LOCAL_EXPERT_BOUNDARY, profile)
            == replay(case, multi_tile, [symbols], LOCAL_EXPERT_BOUNDARY, calibrated_model))
