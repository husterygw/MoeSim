"""Auxiliary service by SM issue, memory and dependency bounds."""

from math import ceil, isfinite

from moe_sim.lowering.auxiliary import demand


def waves(n, sms):
    # Equivalent 256-lane service quanta, not reconstructed kernel grid dimensions.
    return ceil(n / (256 * sms))


def bounds(work, device, profile, stress=1.0):
    """Logical bandwidth floor and per-lane issue limits (microseconds)."""
    sm = device["sm_count"]
    traffic = work["read_bytes"] + work["write_bytes"]
    times = {"memory": traffic * 1e6 / device["hbm_bytes_per_s"]}
    relative = device.get("auxiliary_rate_per_sm", {})
    for k, amount in work["operations"].items():
        ratio = relative.get(k, 1.0)
        if type(ratio) not in (int, float) or not isfinite(ratio) or ratio <= 0:
            raise ValueError("invalid auxiliary rate ratio")
        issued = waves(amount, sm) * 256
        times[k] = issued / (profile["rates_per_sm"][k] * ratio * stress)
    return times


def service(c, hist, kind, symbol, device, profile, stress=1.0):
    work = demand(c, hist, kind, symbol)
    name = work["family"]
    times = bounds(work, device, profile, stress)
    keys = {"rate." + k for k in work["operations"]}
    setup = "elementwise" if kind in ("routing_workspace", "input_quantization") else "collective"
    start = profile["setup_us"][setup] / stress
    keys.add("setup." + setup)
    if name in ("pack", "vector_sum"):
        times["memory"] *= profile["stream_factor"]
        keys.add("stream_factor")
    if name in profile["per_sm_us"]:
        # Kernel-level dependency throughput, separately identifiable from peak lane rates.
        n = work["items"]
        sm = device["sm_count"]
        units = ceil(n / sm) if name == "scores" else 256 * waves(n, sm)
        times["dependency"] = profile["per_sm_us"][name] * units / stress
        keys.add("dependency." + name)
    duration = start + max(times.values())
    label = max(times, key=times.get)
    if label == "exp2":
        label = "fused_swiglu_quantization"
    return (
        duration,
        work
        | dict(
            service_us=times,
            setup_us=start,
            limiter=label,
            lane_waves={k: waves(n, device["sm_count"]) for k, n in work["operations"].items()},
        ),
        keys,
    )
