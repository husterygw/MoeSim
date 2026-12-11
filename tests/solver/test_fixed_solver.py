import pytest
from moe_sim.geometry import lower
from moe_sim.kernel import fixed_template
from moe_sim.microarch import load
from moe_sim.microarch.cache import Panels
from moe_sim.scheduler import queues
from moe_sim.simulator import simulate
from moe_sim.workload import Workload


@pytest.fixture
def profile():
    return load()


def test_queue_tail_and_trace(profile):
    spec = dict(hidden_size=128, intermediate_size=64, histogram=[0, 9, 129, 1],
                schedule="static_strided", workers=3)
    work = Workload.parse(spec)
    template = fixed_template(spec, profile)
    geometry = lower(work, template, "w13")
    count, paths = queues(geometry, template, profile["device"], 1)
    assert count == 3
    assert [list(path) for path in paths] == [list(range(worker, len(geometry.tiles), 3)) for worker in range(3)]
    report = simulate(work, geometry, template, profile, trace=True)
    assert sorted(e["tile"] for e in report["trace"]) == list(range(len(geometry.tiles)))
    assert all(e["tile"] % 3 == e["worker"] for e in report["trace"])
    assert report["time_us"] >= report["bounds_us"]["issued_tensor"]


def test_cold_cache_reuses_shared_weight(profile):
    spec = dict(hidden_size=128, intermediate_size=64, cache="cold",
                experts=[{"id": 7, "rows": 1, "weight": "w"}, {"id": 3, "rows": 2, "weight": "w"}])
    work = Workload.parse(spec)
    template = fixed_template(spec, profile)
    geometry = lower(work, template, "w13")
    cache = Panels(work, geometry, profile)
    for tile in geometry.tiles:
        for step in range(geometry.steps):
            cache.step(tile, geometry.k, template.bk, step)
    assert cache.hbm_bytes == geometry.logical_weight_bytes + geometry.activation_footprint
    assert cache.hbm_bytes < cache.l2_bytes


def test_producer_output_seeds_w2_activation_cache(profile):
    spec = dict(hidden_size=128, intermediate_size=64, histogram=[3, 5], cache="cold")
    work = Workload.parse(spec)
    template = fixed_template(spec, profile)
    geometry = lower(work, template, "w2")
    isolated = simulate(work, geometry, template, profile)
    produced = simulate(work, geometry, template, profile, activation_produced=True)
    reduction = isolated["resources"]["hbm_read_bytes"] - produced["resources"]["hbm_read_bytes"]
    assert reduction == geometry.activation_footprint
