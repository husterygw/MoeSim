"""Opt-in native execution with explicit, observable reference fallback."""

import json
from argparse import Namespace
from functools import cache
from importlib import import_module

from moe_sim import diagnostics
from moe_sim.migration import ported

_SCOPES = {
    "b200_sm100a_bf16_graph",
    "fixed_bf16_sm100_residency",
    "sm100_tile_service",
}


@cache
def availability():
    try:
        native = import_module("._native", __name__)
    except (ImportError, OSError) as error:
        return None, f"native extension unavailable: {error}"
    required = ("execute", "Cache", "Tiles", "geometry", "blocks", "costs", "reserve")
    if getattr(native, "abi", None) != 1 or not all(hasattr(native, name) for name in required):
        return None, "native extension ABI mismatch"
    return import_module(".backend", __name__), None


def label(result, reason):
    solver = "resource_ref" if reason else "resource_fast"
    # The reference wrappers label individual BF16 routes as well.
    for route in result.get("routes", []):
        if "solver" in route:
            route["solver"] = solver
    return result | {"requested_solver": "resource_fast", "solver": solver, "fallback_reason": reason}


def dispatch(args):
    args = Namespace(**(vars(args) | {"solver": "resource_ref"}))
    if args.trace:
        reason = "full trace requires resource_ref"
    elif args.profile and json.loads(args.profile.read_text()).get("scope") not in _SCOPES:
        reason = "profile not validated for native execution"
    else:
        backend, reason = availability()
    result = (diagnostics if reason else backend).dispatch(args)
    return label(result, reason)


def migrate(q, d, *, sensitivity=False):
    backend, reason = availability()
    result = (backend or ported).migrate(q, d, sensitivity=sensitivity)
    return label(result, reason)
