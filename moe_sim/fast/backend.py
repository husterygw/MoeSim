"""Reuse validated command, lowering and target mapping code with native kernels."""

from functools import partial
from types import SimpleNamespace

from moe_sim import diagnostics
from moe_sim.migration import ported

from . import bf16, low
from .bindings import bind


def tiles_api(predict):
    return SimpleNamespace(predict=predict, SCOPE=low.tiles.SCOPE, SUPPORTED=low.tiles.SUPPORTED)


def dispatch(args):
    return diagnostics.dispatch(args, bf16=bf16, low=low)


compact_bf = bind(ported.compact_bf, solve=bf16.solve)
compact_replay = partial(low.replay, compact=True)
low_plan = bind(ported.low_plan, replay=compact_replay)


def compact_predict(spec, base, prior, model, *, plan=None, accelerate=None):
    if plan is None:
        plan = compact_replay(spec, base)
    return low.predict(spec, base, prior, model, plan=plan, accelerate=accelerate)


reference = bind(ported.reference, compact_bf=compact_bf, tiles=tiles_api(compact_predict))
analyze = bind(ported.analyze, compact_bf=compact_bf, tiles=tiles_api(compact_predict), low_plan=low_plan)
migrate = bind(ported.migrate, reference=reference, analyze=analyze)
