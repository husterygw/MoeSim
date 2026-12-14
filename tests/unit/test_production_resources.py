import pytest

from moe_sim.kernel.production import UnsupportedKernel, lower_kernels

BOUNDARY = "prepared_router_logits_to_combined_tokens"
ROUTE = "void moe::dev::routing::routingCustom::routingIndicesBlockKernel<Config>"
FINALIZE = "void moe::dev::finalize::finalizeKernel<Config>"
W13 = "bmm_E2m1_E2m1E2m1_Fp32_t128x8x512u2_s5_et128x8_m128x8x64_c1x1x1_rM_TN_transOut_schedS_swiGlu"
W2_SPLIT = (
    "bmm_Bfloat16_E2m1E2m1_Fp32_t128x8x512_s5_et128x8_m128x8x64_c1x1x2_rM_splitK2_TN_transOut_schPdx3"
)


def test_unknown_runtime_stage_is_not_an_estimate():
    with pytest.raises(UnsupportedKernel, match="unclassified"):
        lower_kernels([ROUTE, W13, W2_SPLIT, "opaque_kernel", FINALIZE], BOUNDARY)


def test_jsonl_gzip_evidence_can_be_read(tmp_path):
    import gzip

    from moe_sim.calibration import read_rows

    p = tmp_path / "sample.jsonl.gz"
    p.write_bytes(gzip.compress(b'{"status": "ok"}\n'))
    assert read_rows(p) == read_rows(p.with_suffix("")) == [{"status": "ok"}]
    p.with_suffix("").write_text("{}")
    with pytest.raises(ValueError, match="duplicate evidence"):
        read_rows(p.with_suffix(""))
