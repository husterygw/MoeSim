"""Offline import of nominal specifications. No target timing or calibration files."""

import json
from pathlib import Path

from moe_sim.microarch import file_digest

DEVICES = Path("configs/devices")
TARGETS = ("b300_148", "b300_160", "dv100p", "dv105")


def snapshots():
    root = Path("..")
    llm = root / "llminfersim/llm_sim/hardware/profiles"

    def read(p):
        return json.loads(p.read_text())

    for key in ("b200", *TARGETS):
        path = llm / (key.split("_")[0] + ".json")
        physical = read(path)["physical"]
        evidence = [path]
        limits = physical["resources"]
        if not limits:
            limits = read(llm / "b200.json")["physical"]["resources"]
            evidence.append(llm / "b200.json")
        rates = dict(physical["tensor_rates"])
        bf = physical["bf16_tensor_flops_s"]
        d = {
            "sku": key.split("_")[0],
            "name": physical["name"],
            "architecture": physical["architecture"],
            "sm_count": physical["num_sms"],
            "l2_bytes": physical["l2_capacity_bytes"],
            "memory_capacity_bytes": physical["memory_capacity_bytes"],
            "hbm_bytes_per_s": physical["hbm_bandwidth_Bps"],
        }
        if key == "b200":
            path = Path("moe_sim/profiles/b200/resource_bf16.json")
            d.update(read(path)["device"])
            evidence.append(path)
        if key == "b300_148":
            path = root / "gemm-sim/data/profiles/b300/v1/device.json"
            gemm = read(path)
            d.update(read(DEVICES / "b300.json"))
            evidence.extend([path, DEVICES / "b300.json"])
            rates = gemm["compute"]["dense_flops_per_s"]
            bf = rates["bf16"]
        d["bf16_flops_per_s"] = bf
        d["tensor_flops_per_s"] = {"fp8": rates["fp8"], "nvfp4": rates.get("nvfp4", rates.get("fp4"))}
        if physical.get("mxfp4_tensor_core", True):
            # Conditional mixed-format rate from the B200 profile, not native FP4.
            d["tensor_flops_per_s"]["mxfp4_mxfp8"] = 2 * bf
        d.update(
            scenario=key,
            mechanism="sm100a",
            limits=limits,
            limits_source="b200_proxy" if not physical["resources"] else "llminfersim_physical",
            cluster_shapes=[[1, 1, 1], [1, 2, 1], [1, 1, 2]],
            mxfp4_tensor_core=physical.get("mxfp4_tensor_core", True),
            sources={str(p): file_digest(p) for p in evidence},
        )
        yield key, d


if __name__ == "__main__":
    for key, d in snapshots():
        (DEVICES / (key + ".json")).write_text(json.dumps(d, indent=2) + "\n")
