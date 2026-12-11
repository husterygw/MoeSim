"""Identify fixed-template services from B200 probes, keeping validation locked."""

from math import ceil, log, log2
from pathlib import Path
from statistics import median


from moe_sim.calibration import read_rows
from moe_sim.geometry.fixture import fixture
from moe_sim.microarch import file_digest
from moe_sim.simulator import simulate


def fit(profile, primitive_path, activation_path=None):
    rows = read_rows(primitive_path)
    if any(row["split"] != "primitive" or not row["result"]["correct"] for row in rows):
        raise ValueError("calibration input must contain only successful primitive probes")
    samples = {row["case"]["id"]: row["result"] for row in rows}
    if len(samples) != len(rows):
        raise ValueError("duplicate calibration case identifier")
    retention = {key: {row["result"][key] for row in rows if key in row["result"]}
                 for key in ("sm_count", "l2_bytes", "resident_ctas", "smem_bytes", "registers")}
    if any(len(values) != 1 for values in retention.values()):
        raise ValueError("calibration device or register/residency footprint varied")
    for key in ("sm_count", "l2_bytes"):
        if profile["device"][key] != next(iter(retention[key])):
            raise ValueError(f"imported device differs in {key}")
    profile["template_resources"] = {
        "threads": 128, "tmem_columns": 64, "resident_ctas": next(iter(retention["resident_ctas"])),
        "smem_bytes": next(iter(retention["smem_bytes"])), "registers_per_thread": next(iter(retention["registers"])),
    }

    def us(key):
        return samples[key]["median_us"]

    counts = (1, 4, 16, 48, 148)
    ks = (128, 512, 2048)
    launch = median(us(f"idle-{e}-{k}") for e in counts for k in ks)
    lookup = median((us(f"lookup-{e}-{k}") - us(f"idle-{e}-{k}")) / ceil(log2(e))
                    for e in counts[1:] for k in ks)
    strided = median(us(f"stride-idle-{w}-indexed") / ceil(samples[f"stride-idle-{w}-indexed"]["tiles"] / w)
                     for w in (1, 4))
    step = median((us(f"mma-{e}-{2048}") - us(f"mma-{e}-{512}")) / 24 for e in counts)
    device = profile["device"]
    issue = 2 * 128 * 64 * 64 * device["sm_count"] * 1e6 / device["bf16_flops_per_s"]
    # Upper bound the per-CTA issue service by the measured complete MMA-only step.
    issue = min(step, issue)
    prepare = median(us(f"mma-{e}-128") - us(f"lookup-{e}-128") - 2 * step for e in counts)
    cold_pairs = [us(key) - us(key.replace("-cold", "-hot")) for key in samples
                  if key.startswith("matched-") and key.endswith("-idle-cold")]
    output_pairs = [us(key) - us(key.replace("-128-output-", "-1-output-")) for key in samples
                    if key.startswith("matched-") and key.endswith("-128-output-hot")]
    # Output probe uses one 64-column panel. Positive delta isolates incremental stores.
    output_rate = 2 * 127 * 64 / max(.2, median(output_pairs) if output_pairs else 1.)
    dr_extra = profile["memory"]["tma_ready_us"]["hbm"] - profile["memory"]["tma_ready_us"]["l2"]
    profile["fixed"] = {
        "launch_us": launch, "cold_protocol_us": max(0., median(cold_pairs)) if cold_pairs else 2.,
        "task_us": max(.05, strided - launch / 32.),
        "lookup_level_us": max(0., lookup), "cta_setup_us": max(0., prepare * .65),
        "mma_issue_us": issue, "mma_sync_us": max(0., step - issue),
        "epilogue_us": max(.1, prepare * .35), "output_bytes_per_us_per_cta": output_rate,
        "tma_latency_us": profile["memory"]["tma_ready_us"]["l2"], "tma_dram_extra_us": dr_extra,
    }
    ring_rows = [row for row in rows if row["case"]["id"].startswith("ring-")
                 and row["case"]["k"] != 768 and len(row["case"]["histogram"]) <= 8]
    wide_rows = [row for row in rows if row["case"]["id"].startswith("wide-")
                 and ((row["case"]["n"] == 704) == (row["case"]["k"] == 3200))
                 and (len(row["case"]["histogram"]) == 8 or row["case"]["histogram"][0] == 3)]
    groups = [[(fixture(row["case"], profile), row["result"]["median_us"]) for row in group]
              for group in (ring_rows, wide_rows) if group]
    fixed = profile["fixed"]

    def loss():
        losses = []
        for group in groups:
            errors = [abs(log(simulate(f[0], f[2], f[1], profile)["time_us"] / reference))
                      for f, reference in group]
            losses.append(sum(errors) / len(group))
        return sum(losses) / len(losses)

    if groups:
        dimensions = {"tma_latency_us": (.12, 1.3), "tma_dram_extra_us": (0., 1.),
                      "epilogue_us": (.1, 4.)}
        for radius in (.30, .12, .05):
            for key, (low, high) in dimensions.items():
                center = fixed[key]
                candidates = []
                for offset in (-1, 0, 1):
                    fixed[key] = max(low, min(high, center + offset * radius * (high - low)))
                    candidates.append((loss(), abs(fixed[key] - center), fixed[key]))
                fixed[key] = min(candidates)[2]
    profile["scope"]["status"] = "diagnostic_b200"
    profile["evidence"]["calibration"] = dict(
        file=Path(primitive_path).name, sha256=file_digest(primitive_path), samples=len(rows),
        uses=["idle", "indexed", "lookup", "mma", "copy", "output", "fixed ring"],
        ring_train_subset=[row["case"]["id"] for row in ring_rows + wide_rows],
        cta_setup_split="fixed partition of the MMA-only intercept; not independently identified",
        mma_issue="nominal per-SM BF16 lower bound; MMA-only slope includes wait and barriers",
    )
    if activation_path:
        activation = read_rows(activation_path)
        if any(row["kind"] != "swiglu" for row in activation):
            raise ValueError("activation calibration expects independent SwiGLU probes")
        small = [row["median_us"] for row in activation if row["elements"] < 20000]
        large = [row for row in activation if row["elements"] > 1e6]
        if not small or not large:
            raise ValueError("activation calibration needs both launch and streaming samples")
        base = median(small)
        element_rate = median(row["elements"] / (row["median_us"] - base) for row in large if row["median_us"] > base)
        profile["activation"] = {"launch_us": base, "elements_per_us": element_rate}
        profile["evidence"]["activation"] = {"file": Path(activation_path).name, "sha256": file_digest(activation_path),
                                              "samples": len(activation), "entry": activation[0]["entry"]}
    profile.pop("gemm_ring_prior", None)
    return profile
