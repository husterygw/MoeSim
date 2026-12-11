import pytest
from moe_sim.microarch import load, transfer
from moe_sim.workload import synthesize


@pytest.fixture
def profile():
    return load()


@pytest.mark.parametrize("distribution", ["balanced", "uniform", "hotspot", "power_law_1.2"])
def test_synthetic_uses_integer_unique_choices(distribution):
    spec = dict(tokens=23, top_k=8, num_experts=16, seed=213, distribution=distribution)
    histogram = synthesize(spec)
    assert histogram == synthesize(spec)
    assert max(histogram) <= 23
    assert sum(histogram) == 23 * 8


def test_migration_scales_resources_independently(profile):
    device = dict(profile["device"], sku="target", hbm_bytes_per_s=2 * profile["device"]["hbm_bytes_per_s"],
                  bf16_flops_per_s=2 * profile["device"]["bf16_flops_per_s"])
    target = transfer(profile, device)
    assert target["fixed"]["mma_issue_us"] == profile["fixed"]["mma_issue_us"] / 2
    assert target["fixed"]["mma_sync_us"] == profile["fixed"]["mma_sync_us"]
    assert target["memory"]["bandwidth"]["hbm"]["bytes_per_us"][-1] == 2 * profile["memory"]["bandwidth"]["hbm"]["bytes_per_us"][-1]
    assert target["memory"]["bandwidth"]["l2"] == profile["memory"]["bandwidth"]["l2"]
    with pytest.raises(ValueError):
        transfer(profile, device | {"architecture": "sm90"})
