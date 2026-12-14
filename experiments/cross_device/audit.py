"""Enumerate numerical prediction inputs, excluding evidence counts and signatures."""

from moe_sim.migration.resources import sources


def audit():
    source = sources()
    entries = []

    def add(name, unit, rule, scope, keys):
        entries.append(
            {"profile": name, "unit": unit, "rule": rule, "scope": scope, "fields": sorted(keys)}
        )

    for path in ("fixed", "worker", "base"):
        profile = source[path]
        resources = profile["resources"] if path == "base" else profile
        for field, unit, rule in (
            ("sm_count", "SM", "rebuild slots"),
            ("l2_bytes", "B", "recompute locality"),
            ("bf16_flops_per_s", "FLOP/s", "target precision rate"),
            ("hbm_bytes_per_s", "B/s", "nominal ratio"),
        ):
            add(path, unit, rule, "device", ["device." + field])
        mem = resources["memory"]
        for tier in mem["bandwidth"]:
            prefix = f"memory.bandwidth.{tier}."
            add(
                path,
                "concurrency",
                "preserve observed axis; reevaluate target pressure",
                tier,
                [prefix + "blocks"],
            )
            add(
                path,
                "B/us",
                "nominal ratio" if tier == "hbm" else "conditional same service",
                tier,
                [prefix + "bytes_per_us"],
            )
        add(
            path,
            "ratio",
            "reuse at target footprint/capacity",
            "L2",
            ["memory.cache_miss." + k for k in mem["cache_miss"]],
        )
        if path == "base":
            add(
                path,
                "us",
                "conditional latency",
                "projection",
                ["memory.tma_ready_us." + k for k in mem["tma_ready_us"]],
            )
            add(
                path,
                "ratio",
                "replace B200 factors with independent target rates",
                "tensor",
                ["mxfp4_tensor_rate_factor", "DENSE_RATE_FACTOR"],
            )
            continue
        if path == "fixed":
            add(path, "us", "per-SM rate inverse", "CTA", ["fixed.mma_issue_us"])
            add(
                path,
                "us",
                "conditional latency",
                "CTA",
                ["fixed." + k for k in profile["fixed"] if k.endswith("_us") and k != "mma_issue_us"],
            )
            add(path, "us", "conditional latency", "graph", ["residency.graph_us", "activation.launch_us"])
            add(path, "elements/us", "conditional service", "activation", ["activation.elements_per_us"])
            add(
                path,
                "ratio",
                "conditional fraction",
                "L2",
                [
                    "residency.l2_fraction",
                    "transactions.store_fraction",
                    "transactions.tma_sectors_per_payload_sector",
                ],
            )
            add(path, "B", "conditional coalescing", "L2", ["transactions.merge_half_bytes"])
            add(path, "B/us", "conditional service", "CTA", ["transactions.scatter_bytes_per_us"])
            for k in profile["template_resources"]:
                unit = {
                    "smem_bytes": "B",
                    "tmem_columns": "columns",
                    "registers_per_thread": "registers/thread",
                }.get(k, "count")
                add(
                    path,
                    unit,
                    "compare source demand with target limits",
                    "CTA",
                    ["template_resources." + k],
                )
        else:
            add(path, "B/us", "nominal ratio", "HBM cap", ["worker.hbm_bytes_per_us"])
            add(
                path,
                "us",
                "conditional latency",
                "worker",
                [
                    "fixed." + k
                    for k in ("launch_us", "cta_setup_us", "tma_latency_us", "tma_dram_extra_us")
                ],
            )
            add(
                path,
                "us",
                "conditional composite",
                "graph",
                ["worker." + k for k in ("routing_us", "combine_us", "overlap_us")],
            )
    for p, policy in source["base"]["precision"].items():
        for key in source["flow"]["rates"][p]:
            unit = {"startup_us": "us", "mask_us": "us/empty-row-step"}.get(key, "ratio")
            rule = (
                "superseded by tiles.mask_us"
                if p == "nvfp4" and key == "mask_us"
                else "conditional composite"
            )
            add("flow", unit, rule, p, [f"rates.{p}.{key}"])
        prefix = f"precision.{p}."
        for field, unit in (("start_us", "us"), ("per_unit", "ratio")):
            add(
                "base",
                unit,
                "conditional composite; reevaluate payload at target HBM rate",
                p,
                [prefix + "auxiliary." + k + "." + field for k in policy["auxiliary"]],
            )
        for edge, values in policy["edges"].items():
            for k in values:
                if k == "primitive_observations":
                    continue
                path = (
                    "graph_handoffs." + values[k] if k == "handoff" else prefix + "edges." + edge + "." + k
                )
                add("base", "us" if k == "gap_us" else "ratio", "conditional overlap or gap", p, [path])
    add("flow", "us/B", "conditional composite", "accumulator", ["drain_us_per_byte"])
    add("tiles", "K elements", "conditional saturation", "nvfp4", ["mask_span_k"])
    add("tiles", "us/empty-row-step", "conditional composite", "nvfp4", ["mask_us"])
    return {
        "files": {
            "fixed": "residency + transactions + resource_bf16",
            "worker": "resource_bf16",
            "base": "low_precision + observed signatures",
            "flow": "flow",
            "tiles": "tiles",
        },
        "evidence": {
            "conditional": "B200 only; unverified on target",
            "nominal": "target snapshot; no latency fitting",
        },
        "fields": entries,
    }
