import pytest
from moe_sim.kernel.production import UnsupportedKernel, lower_kernels
from moe_sim.microarch import load, transfer_resources
from moe_sim.simulator.production import graph_adjustment, projection_factors


BOUNDARY = "prepared_router_logits_to_combined_tokens"
ROUTE = "void moe::dev::routing::routingCustom::routingIndicesBlockKernel<Config>"
FINALIZE = "void moe::dev::finalize::finalizeKernel<Config>"
W13 = "bmm_E2m1_E2m1E2m1_Fp32_t128x8x512u2_s5_et128x8_m128x8x64_c1x1x1_rM_TN_transOut_schedS_swiGlu"
W2_SPLIT = "bmm_Bfloat16_E2m1E2m1_Fp32_t128x8x512_s5_et128x8_m128x8x64_c1x1x2_rM_splitK2_TN_transOut_schPdx3"


def test_unknown_runtime_stage_is_not_an_estimate():
    with pytest.raises(UnsupportedKernel, match="unclassified"):
        lower_kernels([ROUTE, W13, W2_SPLIT, "opaque_kernel", FINALIZE], BOUNDARY)


def test_compact_rates_preserve_memory_and_use_nominal_tensor():
    old = {"multipliers": [2., .8, 1.2, 1.1]}
    compact = {"resource_factors": dict(l2=.8, hbm=1.2, pipeline=1.1)}
    assert projection_factors(old) == [2., .8, 1.2, 1.1]
    assert projection_factors(compact) == (1., .8, 1.2, 1.1)


def test_shared_graph_handoff_preserves_duration_scaling():
    shared = {"graph_handoffs": {"dispatch": {"shorter_overlap_fraction": .06}}}
    assert graph_adjustment(shared, {"handoff": "dispatch"}, 100.) == pytest.approx(-6.)
    assert graph_adjustment(shared, {"gap_us": .2}, 1.) == pytest.approx(.2)
    assert graph_adjustment(shared, {}, 5.) == 0.


def test_same_architecture_rate_scaling_changes_only_hbm_curve():
    src = load()
    dev = src["device"] | {"hbm_bytes_per_s": 2 * src["device"]["hbm_bytes_per_s"]}
    target = transfer_resources(src, dev)
    assert target["memory"]["bandwidth"]["l2"] == src["memory"]["bandwidth"]["l2"]
    assert target["memory"]["bandwidth"]["hbm"]["bytes_per_us"] == [
        2 * x for x in src["memory"]["bandwidth"]["hbm"]["bytes_per_us"]
    ]
    with pytest.raises(ValueError, match="SM100"):
        transfer_resources(src, dev | {"architecture": "sm90"})


def test_jsonl_gzip_evidence_can_be_read(tmp_path):
    import gzip
    from moe_sim.calibration import read_rows

    p = tmp_path / "sample.jsonl.gz"
    p.write_bytes(gzip.compress(b'{"status": "ok"}\n'))
    assert read_rows(p) == [{"status": "ok"}]
