"""Legacy grouped timing formula evaluated on the same issued tile geometry."""

from math import ceil

# B200 BF16 published legacy coefficients from LLMInferSim
# llm_sim/hardware/calibrations/b200.json, moe_services.bfloat16.
LEGACY = {"tensor_efficiency": .38, "memory_efficiency": .9, "padding_scale": .37, "wave_scale": .09}


def legacy(geometry, device):
    if not geometry.tiles:
        return 0.
    logical_bytes = geometry.logical_weight_bytes + geometry.activation_footprint + geometry.output_bytes
    bandwidth_us = logical_bytes * 1e6 / (device["hbm_bytes_per_s"] * LEGACY["memory_efficiency"])
    nominal_per_us = device["bf16_flops_per_s"] * LEGACY["tensor_efficiency"] / 1e6
    useful = max(geometry.logical_flops / nominal_per_us, bandwidth_us)
    issued = max(geometry.issued_flops / nominal_per_us, bandwidth_us)
    blocks = len(geometry.tiles)
    wave = issued * ceil(blocks / device["sm_count"]) * device["sm_count"] / blocks
    return useful + (issued - useful) * LEGACY["padding_scale"] + (wave - issued) * LEGACY["wave_scale"]
