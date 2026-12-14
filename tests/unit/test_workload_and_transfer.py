import pytest

from moe_sim.workload import synthesize


@pytest.mark.parametrize("distribution", ["balanced", "uniform", "hotspot", "power_law_1.2"])
def test_synthetic_uses_integer_unique_choices(distribution):
    spec = dict(tokens=23, top_k=8, num_experts=16, seed=213, distribution=distribution)
    histogram = synthesize(spec)
    assert histogram == synthesize(spec)
    assert max(histogram) <= 23
    assert sum(histogram) == 23 * 8
