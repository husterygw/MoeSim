"""Reuse validated command, lowering and target mapping code with native kernels."""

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
low_plan = bind(ported.low_plan, lower=low.lower)
compact_predict = bind(low.predict, digest=lambda _: None)
reference = bind(ported.reference, compact_bf=compact_bf, tiles=tiles_api(compact_predict))
analyze = bind(ported.analyze, compact_bf=compact_bf, tiles=tiles_api(compact_predict), low_plan=low_plan)
migrate = bind(ported.migrate, reference=reference, analyze=analyze)
