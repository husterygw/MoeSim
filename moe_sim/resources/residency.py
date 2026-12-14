"""One physical cache per graph replay. Pending fills never cross a kernel boundary."""

from collections import OrderedDict
from math import ceil

from .cache import Cache


class Residency(Cache):
    def __init__(self, capacity, *, cold_latency=False):
        self.capacity = capacity
        self.cold_latency = cold_latency
        self.entries = OrderedDict()
        self.pending = {}
        self.dirty_keys = set()
        self.used = self.dirty = self.writeback = 0
        self.first_miss = self.activation_first_miss = 1.0

    def begin(self, g, bank, activation):
        if self.pending or self.writeback:
            raise RuntimeError("undrained cache")
        self.g, self.bank, self.activation = g, bank, activation
        self.first = set()
        self.hbm_bytes = self.l2_bytes = self.weight_hbm = 0
        self.hits = self.merges = self.refills = self.rewritten = self.evictions = 0
        self.roles = {k: dict(requests=0, hits=0, merges=0, hbm_bytes=0) for k in ("a", "b")}

    def read(self, key, size, packet):
        role, *panel = key
        allocation = self.activation if role == "a" else self.bank
        physical = (role, self.g.stage, allocation, *panel)
        counters = self.roles[role]
        counters["requests"] += 1
        counters["hits"] += physical in self.entries
        counters["merges"] += physical in self.pending
        miss = super().read(physical, size, packet)
        counters["hbm_bytes"] += size * miss
        return miss

    def submit(self, *args):
        payload, dram, miss = super().submit(*args)
        return payload, dram, 1 if self.cold_latency else miss

    def insert(self, key, size, dirty=False):
        if key in self.entries:
            old = self.entries.pop(key)
            self.used -= old
            if key in self.dirty_keys:
                self.dirty_keys.remove(key)
                self.dirty -= old
                self.rewritten += old
        self.entries[key] = size
        self.used += size
        if dirty:
            self.dirty_keys.add(key)
            self.dirty += size
        while self.used > self.capacity:
            victim, old = self.entries.popitem(last=False)
            self.evictions += 1
            self.used -= old
            if victim in self.dirty_keys:
                self.dirty_keys.remove(victim)
                self.dirty -= old
                self.writeback += old

    def store(self, index, size):
        tile = self.g.tiles[index]
        self.insert(("out", self.g.stage, tile.expert, tile.m, tile.n), size, True)

    def swiglu(self, w2, bk):
        # Streaming producer. Its calibrated time already includes this traffic.
        reads = 0
        for t in self.g.tiles:
            key = ("out", self.g.stage, t.expert, t.m, t.n)
            if key in self.entries:
                self.entries.move_to_end(key)
            else:
                reads += 2 * t.valid_m * t.valid_n
        for t in w2.tiles:
            if t.n == 0:
                for step in range(w2.steps):
                    width = 32 * ceil(min(bk, w2.k - step * bk) / 16)
                    self.insert(("a", w2.stage, 0, t.expert, t.m, step), width * t.valid_m, True)
        written = self.writeback
        self.writeback = 0
        return dict(hbm_read_bytes=reads, hbm_write_bytes=written, dirty_resident_bytes=self.dirty)

    def report(self):
        for counters in self.roles.values():
            for k in ("hits", "merges"):
                counters[k + "_fraction"] = counters[k] / max(1, counters["requests"])
        return dict(
            panels=self.roles,
            resident_bytes=self.used,
            evictions=self.evictions,
            rewritten_bytes=self.rewritten,
        )

    def signature(self):
        return tuple(self.entries.items()), frozenset(self.dirty_keys)
