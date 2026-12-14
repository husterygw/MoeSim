from moe_sim.kernel.production import lower_kernels
from moe_sim.lowering.demand import projection_demand, route_context
from moe_sim.resources import profile_for

BOUNDARY = "prepared_router_logits_to_combined_tokens"
ROUTE = "void moe::dev::routing::routingCustom::routingIndicesBlockKernel<Config>"
FINALIZE = "void moe::dev::finalize::finalizeKernel<Config>"
W13 = "bmm_E2m1_E2m1E2m1_Fp32_t128x8x512u2_s5_et128x8_m128x8x64_c1x1x1_rM_TN_transOut_schedS_swiGlu"
W2_SPLIT = (
    "bmm_Bfloat16_E2m1E2m1_Fp32_t128x8x512_s5_et128x8_m128x8x64_c1x1x2_rM_splitK2_TN_transOut_schPdx3"
)


def test_exact_split_k_and_issued_geometry():
    plan = lower_kernels([ROUTE, W13, W2_SPLIT, FINALIZE], BOUNDARY)
    assert plan[1].tile == (8, 128, 512)
    assert plan[1].fused_activation
    assert plan[2].cluster == (1, 1, 2)
    case = dict(precision="nvfp4", hidden_size=1536, inter_size=768, num_experts=2, num_tokens=3, topk=1)
    hist = (3, 0)
    resources = profile_for("resource_ref")
    demands, work = projection_demand(
        case, hist, plan[2], resources, route_context(case, [hist], resources)
    )
    assert work["issued_flops"] == 2 * 8 * 1536 * 1024
    assert work["logical_flops"] == 2 * 3 * 1536 * 768
    assert len(demands) == 4 and min(demands) >= 0
