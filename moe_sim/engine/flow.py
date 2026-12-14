"""Opt-in low precision wave and transaction model on the frozen Graph plan."""

from math import ceil, isfinite, prod
from statistics import mean

from moe_sim.engine.precision import reserve
from moe_sim.engine.precision_catalog import replay as reference
from moe_sim.ir import digest
from moe_sim.microarch import bandwidth
from moe_sim.lowering.demand import MXFP4, graph_adjustment

SCOPE = "sm100_projection_flow"
VARIANTS = ("baseline", "tail", "waves", "traffic", "joint_fixed", "rates_only", "joint")


def verify(profile, base):
    if profile.get("scope") != SCOPE or profile.get("base_hash") != digest(base):
        raise ValueError("incompatible flow profile")
    if set(profile["rates"]) != set(base["precision"]):
        raise ValueError("incomplete flow profile")
    for p, rates in profile["rates"].items():
        if set(rates) != set(base["precision"][p]["rates"]):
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


def features(s, hist, p, base, resources, variant):
    # Recover the unscaled resource totals from the immutable reference plan.
    rates = base["rates"]
    bound = "static_ready" if s["scheduling"] == "static" and "static_ready" in rates else "ready"
    terms = s["resource_us"]
    tensor = terms["tensor"]
    l2 = terms["l2"] / rates["l2"]
    hbm = terms["hbm"] / rates["hbm"]
    ready = terms["ready"] / rates[bound]
    steps, depth = s["steps"], s["depth"]
    clusters, slots = s["clusters"], s["cluster_slots"]
    m, n, k = s["tile"]
    cm, cn, ck = s["cluster"]
    tail = variant in ("joint", "tail")
    waves = variant in ("joint", "waves")
    traffic = variant in ("joint", "traffic")
    accounting = transactions(s, hist, p)
    if traffic:
        l2 *= (accounting["sector_read_bytes"] + s["output_bytes"]) / s["requested_l2_bytes"]
    # Per-expert tail rows survive when another expert spans several M tiles.
    empty = [(-x) % (m * cm) for x in hist]
    mask = s["mask_steps_per_slot"]
    if tail:
        gather = s["stage"] == "w13" and s["fused_activation"] and "_rgTma_" in s["kernel"]
        eligible = (p == MXFP4 and m > n) or (p == "nvfp4" and (m > n or (cn > 1 and m == 64)))
        mask = (
            sum(empty) * ceil(s["n"] / (n * cn)) * steps / min(clusters, slots)
            if gather and eligible
            else 0.0
        )
    accounting.update(empty_by_expert=empty, mask_steps_per_slot=mask)
    if not waves:
        return [(1, s["active_clusters"], tensor, l2, hbm, ready, mask)], accounting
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


def solve(s, parts, rates, variant, trace, accelerate):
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
        effective = terms
        if variant in ("joint", "tail"):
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


def predict(spec, base, profile, variant="joint", *, trace=False, accelerate=None, plan=None):
    if variant not in VARIANTS:
        raise ValueError("unknown ablation")
    if plan is None:
        verify(profile, base)
        plan = reference(
            spec,
            base,
            trace=trace and variant == "baseline",
            accelerate=accelerate if variant == "baseline" else None,
        )
    if plan["time_us"] is None or variant == "baseline":
        return plan
    p = plan["precision"]
    policy = base["precision"][p]
    calibrated = variant in ("joint", "rates_only")
    rates = profile["rates"][p] if calibrated else policy["rates"]
    drain = profile["drain_us_per_byte"] if calibrated else 0.0
    mechanism = "joint" if variant == "joint_fixed" else variant
    routes = []
    reads = set(plan["calibration_keys"]) - {"mask_us"}
    for route, hist in zip(plan["routes"], spec["histograms"], strict=True):
        stages = []
        cursor = 0.0
        for old in route["stages"]:
            s = old.copy()
            if "tile" in s:
                groups, detail = features(s, hist, p, policy, base["resources"], mechanism)
                if detail["mask_steps_per_slot"]:
                    reads.add("mask_us")
                s.update(detail)
                # A final CTA consumes a tile of FP32 accumulator values once,
                # without another wave behind which to hide its epilogue.
                s["accumulator_drain_us"] = 4 * prod(s["tile"][:2]) * drain
                if accelerate == "drain":
                    s["accumulator_drain_us"] /= 1.2
                if drain:
                    reads.add("drain_us_per_byte")
                s.update(solve(s, groups, rates, mechanism, trace, accelerate))
                s["time_us"] += s["accumulator_drain_us"]
            edge = policy["edges"].get(stages[-1]["stage"] + "/" + s["stage"]) if stages else None
            adjustment = (
                graph_adjustment(base, edge, min(stages[-1]["time_us"], s["time_us"])) if edge else 0.0
            )
            start = cursor + adjustment
            s.update(start_us=start, end_us=start + s["time_us"], graph_adjustment_us=adjustment)
            for event in s.get("timeline", []):
                for key in ("issue_us", "ready_us", "mma_us", "release_us"):
                    event[key] += start
            cursor = max(cursor, s["end_us"])
            stages.append(s)
        routes.append({"time_us": cursor, "stages": stages})
    counts = plan["parameter_counts"].copy()
    for k in ("projection", "total_with_shared_profile"):
        counts[k] += len(reads) - len(plan["calibration_keys"])
    counts["projection"] -= int(bool(drain))
    counts["shared_drain"] = int(bool(drain))
    return plan | {
        "scope": SCOPE,
        "variant": variant,
        "profile_hash": digest(profile),
        "routes": routes,
        "parameter_counts": counts,
        "calibration_keys": sorted(reads),
        "time_us": mean(q["time_us"] for q in routes),
        "stages_us": {
            k: sum(s["time_us"] for q in routes for s in q["stages"] if s["stage"] == k) / len(routes)
            for k in plan["stages_us"]
        },
    }
