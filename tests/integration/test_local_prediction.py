import pytest
from moe_sim import predict_local
from moe_sim.microarch import load


@pytest.fixture
def profile():
    return load()


def test_precision_accounting_and_scope(profile):
    spec = dict(hidden_size=128, intermediate_size=64, histogram=[5, 0], precision="nvfp4")
    result = predict_local(spec, profile)
    assert result["status"] == "unsupported"
    assert result["time_us"] is None
    assert result["storage"]["w13"]["weight_payload_per_object"] == 128 * 64
    assert result["storage"]["w13"]["weight_scale_bytes_per_object"] == 128 * 8 + 4
    zero = predict_local(spec | {"precision": "bf16", "histogram": [0, 0]}, profile)
    assert zero["time_us"] == 0


def test_library_route_never_falls_back_to_fixed_prediction(profile):
    spec = dict(hidden_size=2048, intermediate_size=768, histogram=[2, 3], precision="bf16",
                backend="vllm_auto", selected_backend="FlashInfer TRTLLM")
    result = predict_local(spec, profile)
    assert result["status"] == "unsupported"
    assert result["time_us"] is None
    assert result["backend"] == "FlashInfer TRTLLM"
