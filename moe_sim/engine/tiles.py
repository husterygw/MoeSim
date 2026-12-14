"""Bound sustained tile throughput and retain distinct expert memory demands."""

from math import ceil, isfinite, prod
from statistics import mean

from moe_sim.engine import flow
from moe_sim.engine.precision import lower
from moe_sim.ir import digest
from moe_sim.lowering.demand import MXFP4

SCOPE = "sm100_tile_service"
SUPPORTED = ("fp8", "nvfp4")


def verify(model, base, wave_profile):
    flow.verify(wave_profile, base)
    if set(model) != {"scope", "mask_span_k", "mask_us"} or model["scope"] != SCOPE:
        raise ValueError("incompatible tile profile")
    for k in ("mask_span_k", "mask_us"):
        if type(model[k]) not in (float, int) or not isfinite(model[k]) or model[k] <= 0:
            raise ValueError("invalid tile service")
    return model


def work(s, hist):
    size = s["tile"][0] * s["cluster"][0]
    return [ceil(x / size) for x in hist if x]


def expert_link(l2, hbm, blocks):
    """First weight read per active expert, repeated panels per M block.

    A given expert's link demands overlap. Different experts with different
    reuse distances need not reach the same bottleneck at the same time.
    """
    if not hbm or min(blocks) == max(blocks):
        return max(l2, hbm)
    panel = l2 / sum(blocks)
    cold = hbm / len(blocks)
    return sum(max(panel * n, cold) for n in blocks)


def turn_bytes(s):
    # Each CTA has an independent accumulator drain.
    return 4 * prod(s["tile"][:2])


def apply_turn(groups, turn):
    # Only the separation of successive waves is bounded by the turn.
    # The existing drain handles the last one.
    extra = 0.0
    for i, g in enumerate(groups):
        duration = g["time_per_wave_us"]
        gap = max(0.0, turn - duration) if i < len(groups) - 1 or g["repeats"] > 1 else 0.0
        g["turn_wait_us"] = gap
        g["period_us"] = duration + gap
        extra += gap * (g["repeats"] - int(i == len(groups) - 1))
    return extra


def projection(stage, hist, p, base, wave_profile, model, trace, accelerate):
    parts, detail = flow.features(stage, hist, p, base["resources"])
    rates = wave_profile["rates"][p].copy()
    if p not in SUPPORTED:
        drain = (
            turn_bytes(stage) * wave_profile["drain_us_per_byte"] / (1.2 if accelerate == "drain" else 1.0)
        )
        solved = flow.solve(stage, parts, rates, trace, accelerate)
        solved["time_us"] += drain
        return stage | detail | solved | {"accumulator_drain_us": drain}
    tail = p == "nvfp4" and detail["mask_steps_per_slot"] > 0
    if tail:
        rates["mask_us"] = model["mask_us"]
        detail["mask_active_steps"] = min(stage["steps"], model["mask_span_k"] / stage["tile"][2])
    blocks = work(stage, hist)
    if accelerate in ("tensor", "l2", "hbm", "ready", "gather"):
        index = ("tensor", "l2", "hbm", "ready", "gather").index(accelerate) + 2
        parts = [tuple(v / 1.2 if j == index else v for j, v in enumerate(part)) for part in parts]
    adjusted = []
    exposed = 0.0
    for count, active, t, l, h, r, g in parts:
        if tail:
            # A masked panel can overlap its own L2 service only. The
            # remaining, complete panels continue to occupy the link.
            fraction = sum(x > 0 for x in detail["empty_by_expert"]) / sum(blocks)
            covered = detail["mask_active_steps"] / stage["steps"]
            g = max(0.0, g * covered - fraction * l * rates["l2"] / rates["mask_us"])
        hot = l * rates["l2"] + g * rates.get("mask_us", 0.0)
        cold = h * rates["hbm"]
        cost = max(0.0, expert_link(hot, cold, blocks) - max(hot, cold))
        exposed += count * cost
        if cost:
            h = (max(hot, cold) + cost) / rates["hbm"]
        adjusted.append((count, active, t, l, h, r, g))
    solved = flow.solve(stage, adjusted, rates, trace, None)
    # The exposed time limits issue. Keep resource totals as pure link service.
    solved["resource_us"]["hbm"] = sum(part[0] * part[4] for part in parts) * rates["hbm"]
    solved["bottleneck"] = max(solved["resource_us"], key=solved["resource_us"].get)
    turn = turn_bytes(stage) * wave_profile["drain_us_per_byte"] if stage["fused_activation"] else 0.0
    if accelerate == "turn":
        turn /= 1.2
    wait = apply_turn(solved["wave_groups"], turn)
    drain = turn_bytes(stage) * wave_profile["drain_us_per_byte"] / (1.2 if accelerate == "drain" else 1.0)
    solved.update(
        time_us=solved["time_us"] + wait + drain,
        accumulator_drain_us=drain,
        turn_wait_us=wait,
        expert_link_exposure_us=exposed,
    )
    return stage | detail | solved


def schedule(stages, stage, base, p, keys, cursor):
    shift = 0.0
    if stages and stage["stage"] != "routing_workspace":
        mx = p == MXFP4
        overlap = base["mx_overlap"] if mx else base["auxiliary_model"]["overlap"]
        keys.add("mxfp4_local" if mx else "aux.overlap")
        shift = -overlap * min(stages[-1]["time_us"], stage["time_us"])
    start = cursor + shift
    stage.update(start_us=start, end_us=start + stage["time_us"], graph_adjustment_us=shift)
    for event in stage.get("timeline", []):
        j = event["group"]
        groups = stage["wave_groups"]
        offset = start + sum(g.get("turn_wait_us", 0) * g["repeats"] for g in groups[:j])
        event["period_us"] = groups[j].get("period_us", event["period_us"])
        for field in ("issue_us", "ready_us", "mma_us", "release_us"):
            event[field] += offset
    stages.append(stage)
    return max(cursor, stage["end_us"])


def parameter_counts(keys, memory, p):
    shared = sum(len(curve["bytes_per_us"]) - 1 for curve in memory["bandwidth"].values())
    shared += len(memory["tma_ready_us"]) + len(memory["cache_miss"]["fractions"]) - 1
    auxiliary = sum(k.startswith("aux.") or k == "mxfp4_local" for k in keys)
    primitives = sum(k.startswith("aux.rate.") and k != "aux.rate.exp2" for k in keys)
    return dict(
        projection=len(keys) - auxiliary - 1 - int("mask_span_k" in keys),
        auxiliary_and_edges=auxiliary,
        auxiliary_primitives=primitives,
        auxiliary_composite_and_edges=auxiliary - primitives,
        shared_memory_profile=shared,
        shared_drain=1,
        total_with_shared_profile=len(keys) + shared,
        outside_boundary=2 if p == MXFP4 else 0,
        **({"mask_span": int("mask_span_k" in keys)} if p in SUPPORTED else {}),
    )


def predict(spec, base, wave_profile, model, *, trace=False, accelerate=None, plan=None):
    if plan is None:
        verify(model, base, wave_profile)
        plan = lower(spec, base)
    if plan["status"] == "unsupported":
        return plan
    p = plan["precision"]
    routes = []
    keys = set(plan["calibration_keys"])
    totals = {}
    for route, hist in zip(plan["routes"], spec["histograms"], strict=True):
        stages = []
        end = 0.0
        for stage in route["stages"]:
            s = stage.copy()
            if "tile" in s:
                s = projection(stage, hist, p, base, wave_profile, model, trace, accelerate)
                static = s["scheduling"] == "static" and "static_ready" in wave_profile["rates"][p]
                keys.update(
                    ("startup_us", "l2", "hbm", "static_ready" if static else "ready", "drain_us_per_byte")
                )
                if s["mask_steps_per_slot"]:
                    keys.add("mask_us")
                    if p == "nvfp4":
                        keys.add("mask_span_k")
            end = schedule(stages, s, base, p, keys, end)
            totals[s["stage"]] = totals.get(s["stage"], 0) + s["time_us"]
        routes.append({"time_us": end, "stages": stages})
    return plan | dict(
        scope=SCOPE if p in SUPPORTED else flow.SCOPE,
        profile_hash=digest([base, wave_profile, model]),
        time_us=mean(r["time_us"] for r in routes),
        routes=routes,
        parameter_counts=parameter_counts(keys, base["resources"]["memory"], p),
        calibration_keys=sorted(keys),
        stages_us={k: v / len(routes) for k, v in totals.items()},
    )
