"""Scoped admission and fluid, work-conserving shared bandwidth."""

import json
from collections import deque
from math import inf, isfinite
from pathlib import Path

import numpy as np

from moe_sim.microarch import default_profile, file_digest


def profile_for(solver, path=None):
    if solver != "resource_ref":
        raise ValueError(solver)
    p = json.loads(
        (default_profile().with_name("resource_bf16.json") if path is None else Path(path)).read_text()
    )
    if p.get("scope") == "fixed_bf16_sm100_residency":
        base = default_profile().with_name("transactions.json")
        params = p["residency"]
        if (
            p["schema"] != 2
            or file_digest(base) != p["base_sha256"]
            or set(params) != {"l2_fraction", "graph_us"}
            or not all(isfinite(x) and x > 0 for x in params.values())
            or params["l2_fraction"] > 1
        ):
            raise ValueError("invalid residency profile or mismatched base")
        full = profile_for(solver, base)
        if params["graph_us"] >= 8 * full["fixed"]["launch_us"]:
            raise ValueError("nonpositive per-node launch")
        full["residency"] = params
        full["evidence"].update(p["evidence"])
        return full
    if p.get("scope") == "fixed_bf16_sm100_transactions":
        base = default_profile().with_name("resource_bf16.json")
        params = p["transactions"]
        if (
            p["schema"] != 2
            or file_digest(base) != p["base_sha256"]
            or not all(isfinite(v) and v > 0 for v in params.values())
            or not 0 < params["store_fraction"] <= 1
        ):
            raise ValueError("invalid transaction profile or mismatched base")
        full = json.loads(base.read_text())
        full["fixed"]["store_setup_us"] = p["replace_store_setup_us"]
        full["transactions"] = params
        full["evidence"].update(p["evidence"])
        p = full
    if (
        p["schema"] != 2
        or p["scope"] != "b200_sm100a_bf16_graph"
        or p["device"]["architecture"] != "sm100a"
    ):
        raise ValueError("expected B200 BF16 graph primitive profile")
    if not all(isfinite(x) and x > 0 for x in p["fixed"].values()):
        raise ValueError("invalid primitive")
    return p


def rates(profile, capacity, production, speeds):
    domain = {}
    for name, curve in profile["memory"]["bandwidth"].items():
        axis = curve["blocks"]
        y = curve["bytes_per_us"]
        if axis[0] != 0 or y[0] != 0 or any(a >= b for a, b in zip(axis, axis[1:])):
            raise ValueError("invalid concurrency axis")
        # Six independent pipeline credits can expose several requests per SM.
        values = np.interp(np.arange(capacity + 1), axis, y)
        if production and name == "hbm":
            values = np.minimum(values, profile["worker"]["hbm_bytes_per_us"])
        if not np.all(np.isfinite(values)) or np.any(values[1:] <= 0):
            raise ValueError("invalid rate")
        domain[name] = (values * speeds.get("l2" if name == "store" else name, 1.0)).tolist()
    return domain


class Placement:
    """Validated one-CTA worker slots. Direct re-admits, persistent holds across visits."""

    def __init__(self, plan, p):
        f = p["template_resources"]
        t = plan.template
        if t.cluster != (1, 1, 1) or p["device"]["sm_count"] < 1:
            raise ValueError("unsupported placement")
        if not plan.symbols and (
            f["resident_ctas"] != 1
            or f["threads"] != 128
            or f["smem_bytes"] < 2 * (t.bm + t.bn) * t.bk * t.stages
            or f["smem_bytes"] > 227 * 1024
            or not 0 < f["registers_per_thread"] <= 255
            or f["tmem_columns"] != t.bn
        ):
            raise ValueError("illegal fixed SM resources")
        self.slots = set()
        self.limit = p["device"]["sm_count"]
        self.admissions = 0

    def acquire(self, w):
        if not 0 <= w < self.limit or w in self.slots:
            raise ValueError("occupied SM")
        self.slots.add(w)
        self.admissions += 1

    def release(self, w):
        self.slots.remove(w)


class Link:
    """FIFO sector packets. Re-price unfinished work at *every* arrival/departure."""

    def __init__(self, rates, store_rates=None):
        self.rates = rates
        self.store_rates = store_rates or rates
        self.queue = deque()
        self.last = self.served = self.rate = self.submitted = self.busy = 0.0
        self.due = inf
        self.peak = 0

    def _advance(self, now):
        if now < self.last or now > self.due + 1e-8:
            raise RuntimeError("skipped service event")
        if self.queue:
            dt = now - self.last
            self.served += dt * self.rate
            self.busy += dt
        self.last = now

    def depth(self):
        return len(self.queue)

    def _reschedule(self):
        n = self.depth()
        self.peak = max(self.peak, n)
        if n:
            goal, store, _ = self.queue[0]
            rates = self.store_rates if store else self.rates
            self.rate = rates[min(n, len(rates) - 1)]
            self.due = self.last + max(0.0, goal - self.served) / self.rate
        else:
            self.due = inf

    def push(self, now, size, event, store=False):
        if not isfinite(size) or size <= 0:
            raise ValueError("invalid packet")
        self._advance(now)
        self.submitted += size
        self.queue.append((self.submitted, store, event))
        self._reschedule()

    def pop(self):
        if not self.queue:
            raise RuntimeError("no completion")
        self._advance(self.due)
        self.served, _, event = self.queue.popleft()
        self._reschedule()
        return event
