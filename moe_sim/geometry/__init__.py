"""Logical sizes, storage, and issued tiles for the same execution plan."""

from dataclasses import dataclass
from math import ceil


@dataclass(frozen=True)
class Tile:
    expert: int
    weight: str
    m: int
    n: int
    valid_m: int
    valid_n: int


@dataclass(frozen=True)
class Geometry:
    stage: str
    n: int
    k: int
    steps: int
    tiles: tuple[Tile, ...]
    logical_flops: int
    issued_flops: int
    tensor_instructions: int
    smem_fill_bytes: int
    padded_rows: int
    storage_bytes: int
    requested_bytes: int
    logical_weight_bytes: int
    activation_footprint: int
    output_bytes: int

    def report(self):
        return {
            "n": self.n, "k": self.k, "k_steps": self.steps,
            "tiles": len(self.tiles), "logical_flops": self.logical_flops,
            "issued_flops": self.issued_flops, "tensor_instructions": self.tensor_instructions,
            "smem_fill_bytes": self.smem_fill_bytes, "valid_geometry_ratio": (
                self.logical_flops / self.issued_flops if self.issued_flops else None
            ),
            "padded_rows": self.padded_rows, "storage_bytes": self.storage_bytes,
            "requested_bytes": self.requested_bytes,
            "logical_weight_bytes": self.logical_weight_bytes,
            "output_bytes": self.output_bytes,
        }


def lower(workload, template, stage):
    n, k = getattr(workload, stage)
    bm, bn, bk = template.bm, template.bn, template.bk
    mt = [ceil(e.rows / bm) for e in workload.experts]
    nt, steps = ceil(n / bn), ceil(k / bk)
    tiles = tuple(
        Tile(e.id, e.weight, m, j, min(bm, e.rows - m * bm), min(bn, n - j * bn))
        for e, count in zip(workload.experts, mt) for m in range(count) for j in range(nt)
    )
    valid = sum(e.rows for e in workload.experts)
    allocated = sum(e.capacity for e in workload.experts)
    weights = len({e.weight for e in workload.experts if e.rows})
    # BF16 fixed template. Out-of-bounds loads are zero padded by TMA.
    requested = sum(2 * k * (t.valid_m + t.valid_n) for t in tiles)
    return Geometry(
        stage, n, k, steps, tiles, 2 * valid * n * k,
        2 * len(tiles) * steps * bm * bn * bk,
        len(tiles) * steps * (bk // template.instruction_k),
        len(tiles) * steps * (bm + bn) * bk * 2, bm * sum(mt),
        2 * (allocated * k + len({e.weight for e in workload.experts}) * n * k + valid * n),
        requested, 2 * weights * n * k, 2 * valid * k, 2 * valid * n,
    )
