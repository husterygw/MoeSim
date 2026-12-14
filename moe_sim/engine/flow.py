"""Sector transactions, compressed waves and per-step credit reservations."""

from math import ceil, isfinite, prod

from moe_sim.lowering.demand import MXFP4
from moe_sim.microarch import bandwidth

SCOPE = "sm100_projection_flow"


def verify(profile, base):
    if profile.get("scope") != SCOPE or set(profile["rates"]) != set(base["precision"]):
        raise ValueError("incomplete flow profile")
    for p, rates in profile["rates"].items():
        keys = {"startup_us", "l2", "hbm", "ready"}
        if p == MXFP4:
            keys.add("mask_us")
        elif p != "nvfp4":
            keys.add("static_ready")
        if set(rates) != keys:
            raise ValueError("unexpected calibration fields")
        for value in rates.values():
            if type(value) not in (int, float) or not isfinite(value) or value <= 0:
                raise ValueError("nonpositive service rate")
    drain = profile["drain_us_per_byte"]
    if type(drain) not in (int, float) or not isfinite(drain) or drain < 0:
        raise ValueError("invalid accumulator service")
    return profile


def transactions(s, hist, p):
    """Separate logical bytes, per-CTA sector demand and estimated DRAM weights."""
    m, n, k = s["tile"]
    cm, cn, ck = s["cluster"]
    rows = sum(hist)
    mtiles = sum(ceil(x / (m * cm)) for x in hist)
    ntiles = ceil(s["n"] / (n * cn))
    weights = (
        s["packed_weight_bytes_per_expert"]
        + s["weight_scale_bytes_per_expert"]
        + s["weight_global_scale_bytes_per_expert"]
    )
    activation = s["activation_payload_bytes"] + s["activation_scale_bytes"]

    # Only round the contiguous payload of a tile, not individual scale values.
    def sectors(size):
        return 32 * ceil(size / 32)

    # The N partners in a transposed wide cluster can share a gathered A
    # panel. Bound this estimate by the unicast demand.
    padded = (rows + s["padded_rows"]) * s["k"] * s["input_bits"] // 8
    shared = cn > 1 and m > n and p == MXFP4
    copies = ntiles * (1 if shared else cn)
    panel = sectors(padded) + sectors(s["activation_scale_bytes"])
    weight_read = mtiles * cm * sectors(weights)
    read = weight_read + copies * panel
    return {
        "logical_input_bytes": activation + weights * sum(x > 0 for x in hist),
        "sector_read_bytes": read,
        "weight_read_bytes": weight_read,
        "unicast_read_bytes": weight_read + ntiles * cn * panel,
        "hbm_weight_bytes": s["estimated_hbm_weight_bytes"],
    }


def features(s, hist, p, resources):
    terms = s["resource_us"]
    tensor, l2, hbm, ready = (terms[k] for k in ("tensor", "l2", "hbm", "ready"))
    steps, depth = s["steps"], s["depth"]
    clusters, slots = s["clusters"], s["cluster_slots"]
    m, n, k = s["tile"]
    cm, cn, ck = s["cluster"]
    accounting = transactions(s, hist, p)
    l2 *= (accounting["sector_read_bytes"] + s["output_bytes"]) / s["requested_l2_bytes"]
    # Per-expert tail rows survive when another expert spans several M tiles.
    empty = [(-x) % (m * cm) for x in hist]
    gather = s["stage"] == "w13" and s["fused_activation"] and "_rgTma_" in s["kernel"]
    eligible = (p == MXFP4 and m > n) or (p == "nvfp4" and (m > n or (cn > 1 and m == 64)))
    mask = (
        sum(empty) * ceil(s["n"] / (n * cn)) * steps / min(clusters, slots) if gather and eligible else 0.0
    )
    accounting.update(empty_by_expert=empty, mask_steps_per_slot=mask)
    # Compress equal full waves. A residual wave has its own bandwidth and
    # pays one full K-loop per active cluster, including pipeline drain.
    count, last = divmod(clusters, slots)
    pressure = prod(s["cluster"]) * max(1.0, min(depth, steps) / 2)
    peak = bandwidth(resources, s["active_clusters"] * pressure)
    parts = []
    for repeats, active in ((count, slots), (1, last)):
        if not repeats or not active:
            continue
        link = peak if active == s["active_clusters"] else bandwidth(resources, active * pressure)
        share = active / clusters
        parts.append(
            (
                repeats,
                active,
                tensor * s["active_clusters"] / clusters,
                l2 * share * peak["l2"] / link["l2"],
                hbm * share * peak["hbm"] / link["hbm"],
                ready / s["waves"],
                mask * share,
            )
        )
    return parts, accounting


def reserve(terms, work, start, trace):
    """One homogeneous wave repeated at mean payload, with per-step credits.

    Resource totals include all waves. Time here runs in summed wave time
    so the per-wave ring restarts without serializing independent CTAs.
    """
    steps, depth = work["steps"], work["depth"]
    slot = [start] * depth
    service_end = mma_end = start
    issue_cost = max(terms["l2"], terms["hbm"], terms["gather"]) / steps
    latency = terms["ready"] / ceil(steps / depth)
    compute = terms["tensor"] / steps
    events = []
    wait = 0.0
    for index in range(steps):
        pos = index % depth
        issue = max(service_end, slot[pos])
        service_end = issue + issue_cost
        ready = max(service_end, issue + latency)
        consume = max(ready, mma_end)
        wait += consume - mma_end
        mma_end = consume + compute
        slot[pos] = mma_end
        if trace:
            events.append(
                {
                    "step": index,
                    "slot": pos,
                    "issue_us": issue,
                    "ready_us": ready,
                    "mma_us": consume,
                    "release_us": mma_end,
                }
            )
    return mma_end, events, wait


def solve(s, parts, rates, trace, accelerate):
    offset = rates["startup_us"]
    wait = 0.0
    events = []
    groups = []
    combined = dict.fromkeys(("tensor", "l2", "hbm", "ready", "gather"), 0.0)
    bound = rates.get("static_ready", rates["ready"]) if s["scheduling"] == "static" else rates["ready"]
    for repeats, active, t, l, h, r, g in parts:
        terms = {
            "tensor": t,
            "l2": l * rates["l2"],
            "hbm": h * rates["hbm"],
            "ready": r * bound,
            "gather": g * rates.get("mask_us", 0.0),
        }
        if accelerate in terms:
            terms[accelerate] /= 1.2
        for name, value in terms.items():
            combined[name] += value * repeats
        # Tail stalls serialize the producer of the affected slots with the
        # regular transfers. The consumer can overlap with that producer.
        effective = terms | {"gather": terms["l2"] + terms["gather"]}
        duration, timeline, stalls = reserve(effective, s, 0.0, trace)
        groups.append({"repeats": repeats, "active_clusters": active, "time_per_wave_us": duration})
        if trace:
            for event in timeline:
                events.append(
                    dict(
                        group=len(groups) - 1,
                        repeats=repeats,
                        period_us=duration,
                        **{
                            key: value + offset if key.endswith("_us") else value
                            for key, value in event.items()
                        },
                    )
                )
        offset += duration * repeats
        wait += stalls * repeats
    return dict(
        time_us=offset,
        resource_us=combined,
        bottleneck=max(combined, key=combined.get),
        data_wait_us=wait,
        wave_groups=groups,
        **({"timeline": events} if trace else {}),
    )
