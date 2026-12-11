"""Locality of physical input and weight panels within one kernel invocation."""

from collections import OrderedDict
from math import ceil

from . import interpolated


class Panels:
    def __init__(self, workload, geometry, profile, *, activation_produced=False):
        self.capacity = profile["device"]["l2_bytes"]
        self.entries = OrderedDict()
        self.used = 0
        total = geometry.logical_weight_bytes * workload.banks + geometry.activation_footprint + geometry.output_bytes
        curve = profile["memory"]["cache_miss"]
        self.first_miss = 1.0 if workload.cache == "cold" else interpolated(
            curve["ratios"], curve["fractions"], total / self.capacity)
        # The preceding SwiGLU has just written the W2 inputs. Use its
        # footprint to seed first-touch input locality within the local DAG.
        self.activation_first_miss = interpolated(
            curve["ratios"], curve["fractions"], geometry.activation_footprint / self.capacity
        ) if activation_produced else self.first_miss
        self.first = set()
        self.hbm_bytes = 0.0
        self.l2_bytes = 0

    def request(self, key, value):
        # Memory counters count 32-byte sectors. No sector is attributed to TMA zero fill.
        size = value
        self.l2_bytes += size
        previous = self.entries.pop(key, 0)
        if previous:
            self.entries[key] = previous
            return 0
        initial = self.activation_first_miss if key[0] == "a" else self.first_miss
        miss = size if key in self.first else size * initial
        self.first.add(key)
        self.entries[key] = size
        self.used += size
        while self.used > self.capacity:
            _, old = self.entries.popitem(last=False)
            self.used -= old
        self.hbm_bytes += miss
        return miss

    def step(self, tile, k, bk, step):
        extent = min(bk, k - step * bk)
        row_bytes = 32 * ceil(2 * extent / 32)
        a = tile.valid_m * row_bytes
        b = tile.valid_n * row_bytes
        miss_a = self.request(("a", tile.expert, tile.m, step), a)
        miss_b = self.request(("b", tile.weight, tile.n, step), b)
        # The mbarrier is ready when both TMA operations finish. The slower
        # tier matters whenever either panel has a compulsory miss.
        any_miss = 1 - (1 - miss_a / a) * (1 - miss_b / b)
        return a + b, miss_a + miss_b, any_miss
