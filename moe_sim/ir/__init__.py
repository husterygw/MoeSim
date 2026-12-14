"""Serializable physical recipes. No runtime queues, clock or cache state here."""

import json
from dataclasses import asdict, dataclass
from hashlib import sha256

from moe_sim.geometry import Geometry
from .execution import Execution
from moe_sim.kernel import Template
from moe_sim.workload import Workload


def digest(value):
    return sha256(
        json.dumps(value, allow_nan=False, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


@dataclass(frozen=True)
class EventSpec:
    name: str
    scope: str
    unit: str
    after: tuple[str, ...] = ()


RING = (
    EventSpec("admit", "sm", "cta"),
    EventSpec("visit", "worker", "task", ("admit",)),
    EventSpec("copy_a", "device", "bytes", ("visit",)),
    EventSpec("copy_b", "device", "bytes", ("visit",)),
    EventSpec("ready", "worker", "us", ("copy_a", "copy_b")),
    EventSpec("mma", "sm", "instructions", ("ready",)),
    EventSpec("readout", "worker", "us", ("mma",)),
    EventSpec("store", "device", "bytes", ("readout",)),
    EventSpec("retire", "sm", "cta", ("store",)),
)


@dataclass(frozen=True)
class Plan:
    workload: Workload
    template: Template
    projections: tuple[Geometry, ...]
    boundary: str
    order: str = "expert"
    mapping: str = "lookup"
    symbols: tuple[str, ...] = ()
    execution: Execution | None = None

    def export(self):
        # Regenerate tiles deterministically instead of storing millions of K-step events.
        w = self.workload
        spec = dict(
            hidden_size=w.hidden_size,
            intermediate_size=w.intermediate_size,
            precision=w.precision.name,
            layout=w.layout,
            cache=w.cache,
            banks=w.banks,
            experts=[asdict(e) for e in w.experts],
            source=w.source,
            stage_shapes=dict(w13=w.w13, w2=w.w2),
            schedule=self.template.scheduler,
            workers=self.template.workers,
            mapping=self.mapping,
            order=self.order,
        )
        if self.execution is not None:
            spec["execution"] = asdict(self.execution)
        stages = [g.stage for g in self.projections]
        if self.symbols:
            stages = ["routing", "w13", "w2", "weighted_combine"]
        elif len(stages) == 2:
            stages.insert(1, "swiglu")
        record = dict(
            stages=stages,
            capacity=dict(
                scope="sm",
                cta_slots=1,
                ring_slots=self.template.stages,
                source="proxy" if self.symbols else "cuda_occupancy",
            ),
            access=dict(
                a="expert,m,k",
                b="physical_weight,n,k",
                sector_bytes=32,
                mapping="gather_proxy" if self.symbols else "tma_pointer_array",
            ),
            evidence="observed_symbols" if self.symbols else "fixed_native",
            task_hash=digest(
                [
                    [(t.expert, t.weight, t.m, t.n, t.valid_m, t.valid_n) for t in g.tiles]
                    for g in self.projections
                ]
            ),
            schema_version=2,
            boundary=self.boundary,
            workload=spec,
            workload_hash=digest(spec),
            template=asdict(self.template),
            symbols=self.symbols,
            projections={g.stage: g.report() for g in self.projections},
            events=[asdict(e) for e in RING],
            slot_reuse="after_mma",
            time_unit="us",
        )
        return record | dict(plan_hash=digest(record))
