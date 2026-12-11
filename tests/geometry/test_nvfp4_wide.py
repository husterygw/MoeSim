from dataclasses import replace

import pytest

from moe_sim.kernel.production import Stage
from moe_sim.microarch import load
from moe_sim.simulator.production import is_nvfp4_m64, masked_service_us, projection_demand, route_context
from moe_sim.workload.archive import SERVICE_HISTOGRAMS, primitive_cases, service_cases, short_service_cases, wide_cases


WIDE = Stage("w13", "test", (192, 128, 256), (1, 2, 1), 3, "persistent", True)


def demands(rows, *, stage=WIDE, correction=None):
    case = dict(precision="nvfp4", hidden_size=3584, inter_size=1024, num_experts=len(rows),
                num_tokens=sum(rows), topk=1)
    resources = load()
    return projection_demand(case, rows, stage, resources, route_context(case, [rows], resources),
                             wide_activation_reuse=correction)


def test_masked_and_full_ctas_issue_same_work_but_read_full_gather_packets():
    full = [384] * 64
    tails = [193] * 64
    _, original = demands(tails)
    _, matched_full = demands(full, correction=.6237)
    _, corrected = demands(tails, correction=.6237)
    assert corrected["issued_flops"] == matched_full["issued_flops"]
    assert corrected["requested_l2_read_bytes"] == pytest.approx(matched_full["requested_l2_read_bytes"])
    assert corrected["requested_l2_read_bytes"] > original["requested_l2_read_bytes"]
    assert corrected["wide_masked_gather_slots"] > 0
    assert matched_full["wide_masked_gather_slots"] == 0


def test_varied_tail_masks_have_less_coincident_mask_exposure():
    _, uniform = demands([254, 254, 254, 254])
    _, ragged = demands([253, 254, 254, 255])
    assert uniform["issued_flops"] == ragged["issued_flops"]
    assert uniform["logical_flops"] == ragged["logical_flops"]
    assert ragged["wide_masked_gather_slots"] < uniform["wide_masked_gather_slots"]


def test_unrelated_projection_never_uses_wide_correction():
    stage = replace(WIDE, kind="w2", fused_activation=False)
    assert demands([256] * 64, stage=stage) == demands([256] * 64, stage=stage, correction=.6237)


def test_blind_wide_geometries_are_disjoint():
    def geometry(rows):
        return {(c["hidden_size"], c["inter_size"]) for c in rows}

    train = wide_cases("wide_primitive")
    blind = wide_cases("wide_heldout")
    assert len(train) == 72 and len(blind) == 120
    assert geometry(blind).isdisjoint(geometry(train) | geometry(primitive_cases()))
    service = service_cases()
    assert len({case["id"] for case in service}) == len(service)
    assert geometry(wide_cases("service_heldout")).isdisjoint(
        geometry(service) | geometry(train) | geometry(blind) | geometry(primitive_cases())
    )


def test_service_mask_controls_conserve_issued_tiles_and_valid_rows():
    ref = demands([256] * 64, correction=.65)[1]
    for key in ("paired224_288", "paired193_319", "spread_32", "single_hot", "range_hot"):
        pattern = SERVICE_HISTOGRAMS[key]
        matched = demands(list(pattern) * (64 // len(pattern)), correction=.65)[1]
        assert matched["logical_flops"] == ref["logical_flops"]
        assert matched["issued_flops"] == ref["issued_flops"]
        assert matched["wide_masked_rows_per_cluster_slot"] == ref["wide_masked_rows_per_cluster_slot"]


def test_nvfp4_mask_ramp_caps_at_the_measured_k_depth():
    work = {"masked_rows_per_cluster_slot": 1000., "projection_k_steps": 8}
    model = {"masked_row_cluster_us": .65, "masked_overlap_fraction": .5, "masked_k_saturation_steps": 16}
    assert masked_service_us(100., work, model) == pytest.approx(275.)
    assert masked_service_us(100., work | {"projection_k_steps": 16}, model) == pytest.approx(600.)
    assert masked_service_us(100., work | {"projection_k_steps": 24}, model) == pytest.approx(600.)
    assert masked_service_us(100., work | {"masked_rows_per_cluster_slot": 0.}, model) == 0.


def test_m64_gather_model_is_scoped_to_the_observed_unrolled_w13():
    stage = replace(WIDE, symbol="bmm_t128x64x512u2_s4", tile=(64, 128, 512), stages=4)
    case = {"precision": "nvfp4"}
    assert is_nvfp4_m64(case, stage)
    assert not is_nvfp4_m64(case, replace(stage, symbol="bmm_t128x64x512_s4"))
    assert not is_nvfp4_m64(case, replace(stage, kind="w2"))
    assert not is_nvfp4_m64({"precision": "bf16"}, stage)
    assert not {s["id"] for s in short_service_cases("short_primitive")} & {
        s["id"] for s in short_service_cases("short_heldout")
    }
