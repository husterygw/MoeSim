from dataclasses import replace

import pytest

from moe_sim.geometry import lower
from moe_sim.kernel import fixed_template
from moe_sim.resources import profile_for
from moe_sim.workload import Workload


@pytest.fixture
def profile():
    return profile_for("resource_ref")


def test_design_geometry(profile):
    workload = Workload.parse(
        dict(hidden_size=4096, intermediate_size=1536, histogram=[1, 7, 16, 31, 64, 100, 128, 165])
    )
    reference = replace(fixed_template({}, profile), bm=64, bn=128)
    w13, w2 = [lower(workload, reference, stage) for stage in ("w13", "w2")]
    assert (len(w13.tiles), len(w2.tiles)) == (288, 384)
    assert w13.padded_rows == w2.padded_rows == 768
    assert w13.logical_flops + w2.logical_flops == 19_327_352_832
    assert w13.issued_flops + w2.issued_flops == 28_991_029_248
    assert (w13.logical_weight_bytes, w2.logical_weight_bytes) == (192 * 2**20, 96 * 2**20)


def test_aligned_tails_separate_valid_storage_and_issued(profile):
    workload = Workload.parse(
        dict(
            hidden_size=72,
            intermediate_size=40,
            cache="cold",
            experts=[{"id": 19, "rows": 0, "capacity": 128}, {"id": 7, "rows": 129, "capacity": 256}],
        )
    )
    template = fixed_template({}, profile)
    geometry = lower(workload, template, "w13")
    assert [(tile.expert, tile.valid_m, tile.valid_n) for tile in geometry.tiles] == [
        (7, 128, 64),
        (7, 128, 16),
        (7, 1, 64),
        (7, 1, 16),
    ]
    assert geometry.logical_flops == 2 * 129 * 80 * 72
    assert geometry.tensor_instructions == 4 * 2 * 4
    assert (
        geometry.storage_bytes
        > geometry.activation_footprint + geometry.output_bytes + geometry.logical_weight_bytes
    )
    assert geometry.smem_fill_bytes > geometry.requested_bytes
