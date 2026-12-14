"""Bound sustained tile throughput and retain distinct expert memory demands."""

from math import ceil, isfinite, prod
from statistics import mean

from moe_sim.engine import flow
from moe_sim.engine.precision_catalog import replay
from moe_sim.ir import digest
from moe_sim.lowering.demand import graph_adjustment

SCOPE = "sm100_tile_service"
MODES = ("baseline", "complete", "tail", "local", "joint")
SUPPORTED = ("fp8", "nvfp4")


def verify(model, base, prior):
    flow.verify(prior, base)
    if (
        set(model) != {"scope", "flow_hash", "mask_span_k", "mask_us"}
        or model["scope"] != SCOPE
        or model["flow_hash"] != digest(prior)
    ):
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


def projection(old, hist, p, base, prior, model, mode, trace, accelerate):
    parts, detail = flow.features(old, hist, p, base["precision"][p], base["resources"], "joint")
    rates = prior["rates"][p].copy()
    tail = p == "nvfp4" and mode in ("tail", "joint") and detail["mask_steps_per_slot"] > 0
    if tail:
        rates["mask_us"] = model["mask_us"]
        detail["mask_active_steps"] = min(old["steps"], model["mask_span_k"] / old["tile"][2])
    blocks = work(old, hist)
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
            covered = detail["mask_active_steps"] / old["steps"]
            g = max(0.0, g * covered - fraction * l * rates["l2"] / rates["mask_us"])
        if mode in ("local", "joint"):
            hot = l * rates["l2"] + g * rates.get("mask_us", 0.0)
            cold = h * rates["hbm"]
            cost = max(0.0, expert_link(hot, cold, blocks) - max(hot, cold))
            exposed += count * cost
            if cost:
                h = (max(hot, cold) + cost) / rates["hbm"]
        adjusted.append((count, active, t, l, h, r, g))
    solved = flow.solve(old, adjusted, rates, "joint", trace, None)
    # The exposed time limits issue. Keep resource totals as pure link service.
    solved["resource_us"]["hbm"] = sum(part[0] * part[4] for part in parts) * rates["hbm"]
    solved["bottleneck"] = max(solved["resource_us"], key=solved["resource_us"].get)
    turn = (
        turn_bytes(old) * prior["drain_us_per_byte"]
        if mode in ("complete", "joint") and old["fused_activation"]
        else 0.0
    )
    if accelerate == "turn":
        turn /= 1.2
    wait = apply_turn(solved["wave_groups"], turn)
    drain = turn_bytes(old) * prior["drain_us_per_byte"] / (1.2 if accelerate == "drain" else 1.0)
    solved.update(
        time_us=solved["time_us"] + wait + drain,
        accumulator_drain_us=drain,
        turn_wait_us=wait,
        expert_link_exposure_us=exposed,
    )
    return old | detail | solved


def predict(spec, base, prior, model, mode="joint", *, trace=False, accelerate=None, plan=None):
    if mode not in MODES:
        raise ValueError("unknown tile ablation")
    if plan is None:
        verify(model, base, prior)
    p = spec["case"]["precision"]
    if mode == "baseline" or p not in SUPPORTED:
        return flow.predict(spec, base, prior, trace=trace, accelerate=accelerate, plan=plan)
    if plan is None:
        plan = replay(spec, base)
    if plan["time_us"] is None:
        return plan
    routes = []
    keys = set(plan["calibration_keys"]) - {"mask_us"}
    for route, hist in zip(plan["routes"], spec["histograms"], strict=True):
        stages = []
        end = 0.0
        for old in route["stages"]:
            s = old.copy()
            if "tile" in old:
                s = projection(old, hist, p, base, prior, model, mode, trace, accelerate)
                if mode in ("tail", "joint") and s["mask_steps_per_slot"]:
                    keys.add("mask_span_k")
                if s["mask_steps_per_slot"]:
                    keys.add("mask_us")
                keys.add("drain_us_per_byte")
            edge = (
                base["precision"][p]["edges"].get(stages[-1]["stage"] + "/" + s["stage"])
                if stages
                else None
            )
            shift = graph_adjustment(base, edge, min(stages[-1]["time_us"], s["time_us"])) if edge else 0.0
            start = end + shift
            s.update(start_us=start, end_us=start + s["time_us"], graph_adjustment_us=shift)
            for event in s.get("timeline", []):
                j = event["group"]
                offset = start + sum(g["turn_wait_us"] * g["repeats"] for g in s["wave_groups"][:j])
                event["period_us"] = s["wave_groups"][j]["period_us"]
                for field in ("issue_us", "ready_us", "mma_us", "release_us"):
                    event[field] += offset
            end = max(end, s["end_us"])
            stages.append(s)
        routes.append({"time_us": end, "stages": stages})
    counts = plan["parameter_counts"].copy()
    counts.update(
        projection=len(keys.intersection(prior["rates"][p])),
        mask_span=int("mask_span_k" in keys),
        shared_drain=1,
        total_with_shared_profile=len(keys) + counts["shared_memory_profile"],
    )
    return plan | {
        "scope": SCOPE,
        "variant": mode,
        "profile_hash": digest(model),
        "time_us": mean(r["time_us"] for r in routes),
        "routes": routes,
        "parameter_counts": counts,
        "calibration_keys": sorted(keys),
        "stages_us": {
            k: sum(s["time_us"] for r in routes for s in r["stages"] if s["stage"] == k) / len(routes)
            for k in plan["stages_us"]
        },
    }
