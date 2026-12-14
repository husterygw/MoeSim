import json

import pytest

from experiments.within_device.transaction_profile import TARGET
from experiments.within_device.transaction_validation import MANIFEST, check
from moe_sim.engine import solve
from moe_sim.engine.ring import execute
from moe_sim.lowering import fixture
from moe_sim.resources import profile_for
from moe_sim.resources.transactions import coordinate, local_bytes, scatter_bytes


def params():
    return profile_for("resource_ref", TARGET)


def sample(**kw):
    return fixture(
        dict(stage="w2", histogram=[129] * 4, k=1024, n=512, cache="cold", workers=8, mapping="indexed")
        | kw
    )


def test_frozen_design_and_profile(tmp_path):
    check(MANIFEST)
    p = json.loads(TARGET.read_text())
    assert len(p["transactions"]) <= 4
    p["base_sha256"] = "0" * 64
    path = tmp_path / "changed.json"
    path.write_text(json.dumps(p))
    with pytest.raises(ValueError):
        profile_for("resource_ref", path)


@pytest.mark.parametrize("rows,cols", [(1, 8), (8, 16), (63, 24), (127, 56), (128, 64)])
def test_scalar_sectors_by_warp(rows, cols):
    seen = set()
    sectors = 0
    for warp in range(0, 128, 32):
        for i in range(64):
            addresses = set()
            for lane in range(warp, warp + 32):
                r, c = coordinate(lane, i)
                seen.add((r, c))
                if r < rows and c < cols:
                    addresses.add((r * cols + c) // 16)
            sectors += len(addresses)
    assert len(seen) == 128 * 64
    assert sectors * 32 == scatter_bytes(rows, cols)
    assert scatter_bytes(rows, cols) == 4 * rows * cols * 2


def test_no_traffic_double_charge():
    plan = sample()
    g = plan.projections[0]
    p = params()
    p["device"]["l2_bytes"] = 8192
    r = execute(plan, g, p, trace=True)
    q = r["resources"]
    assert q["hbm_write_bytes"] + q["dirty_resident_bytes"] == pytest.approx(g.output_bytes)
    assert q["scalar_store_sector_bytes"] == g.output_bytes * 4
    assert q["local_store_bytes"] == len(g.tiles) * local_bytes(128)[1]
    assert q["l2_write_bytes"] == pytest.approx(
        q["local_store_bytes"] + q["global_l2_store_bytes"] + q["fabric_write_bytes"]
    )
    assert q["tma_service_bytes"] + q["merged_activation_bytes"] == pytest.approx(
        q["l2_input_payload_bytes"]
    )
    assert r["diagnostics"]["worker_ready_wait_us"] == pytest.approx(
        q["first_ready_wait_us"] + q["refill_wait_us"]
    )
    for tile in range(len(g.tiles)):
        events = [e["kind"] for e in r["timeline"] if e["tile"] == tile]
        assert events[-5:] == ["readout", "convert", "scalar_store", "store_complete", "retire"]


def test_ablations_and_reuse():
    p = params()
    a = sample()
    b = sample(order="interleaved")
    g = a.projections[0]

    def run(ablate=None):
        return execute(a, g, p, ablate=ablate)["resources"]

    normal = run()
    assert normal["merged_activation_bytes"] > 0
    assert run("merge")["merged_activation_bytes"] == 0
    assert run("local")["local_store_bytes"] == 0
    assert run("store")["scalar_store_sector_bytes"] == g.output_bytes
    assert (
        execute(b, b.projections[0], p)["resources"]["merged_activation_bytes"]
        < normal["merged_activation_bytes"]
    )
    assert (
        solve(a, profile=profile_for("resource_ref"))["stages"]["w2"]["resources"]["l2_write_bytes"]
        == g.output_bytes
    )
    assert solve(a, profile=p)["stages"]["w2"]["resources"]["l2_write_bytes"] > g.output_bytes
