


def test_observed_block_fp8_separate_activation():
    from moe_sim.analysis.library import trace_stages

    row = dict(hidden_size=2048, intermediate_size=768, histogram=[2, 7],
               cuda_kernel_trace=[
                   {"name": "per_token_group_quant_8bit_register_kernel", "duration_us": 2.},
                   {"name": "bmm_E4m3_t128x8x128u2_s8_m64x8x32_c1x1x1_transOut_dsFp8", "duration_us": 3.},
                   {"name": "activationDeepSeekKernel", "duration_us": 4.},
                   {"name": "bmm_Bfloat16_t128x8x128u2_s8_m64x8x32_c1x1x1_transOut_dsFp8", "duration_us": 5.},
               ])
    trace = trace_stages(row)
    assert [entry["stage"] for entry in trace] == ["input_quantization", "w13",
                                                  "swiglu_and_intermediate_quantization", "w2"]
    assert trace[1]["tile"] == [8, 128, 128]
    assert trace[1]["swiglu_fused"] is False
    assert trace[1]["geometric_output_tiles"] == 24
    assert trace[3]["geometric_output_tiles"] == 32
