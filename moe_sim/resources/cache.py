"""Physical sector accounting with coalesced outstanding fills and a dirty LRU."""

from math import ceil

from moe_sim.microarch.cache import Panels


class Cache(Panels):
    def __init__(self, *args, **kw):
        super().__init__(*args, **kw)
        self.pending = {}
        self.dirty = 0
        self.writeback = 0
        self.hits = self.merges = self.refills = 0
        self.weight_hbm = 0.0

    def insert(self, key, size):
        self.entries[key] = size
        self.used += size
        while self.used > self.capacity:
            victim, old = self.entries.popitem(last=False)
            self.used -= old
            if victim[0] == "out":
                self.writeback += old
                self.dirty -= old

    def store(self, index, size):
        self.dirty += size
        self.insert(("out", index), size)

    def read(self, key, size, packet):
        self.l2_bytes += size
        if key in self.entries:
            self.hits += 1
            self.entries.move_to_end(key)
            return 0.0
        if key in self.pending:
            self.merges += 1
            self.pending[key].append(packet)
            packet.wait += 1
            return 0.0
        if key in self.first:
            fraction = 1.0
            self.refills += 1
        else:
            self.first.add(key)
            fraction = self.activation_first_miss if key[0] == "a" else self.first_miss
        if fraction:
            self.pending[key] = []
            packet.fills.append((key, size))
            self.hbm_bytes += size * fraction
            if key[0] == "b":
                self.weight_hbm += size * fraction
        else:
            self.insert(key, size)
        return fraction

    def submit(self, tile, step, geometry, template, packet):
        width = 32 * ceil(min(template.bk, geometry.k - step * template.bk) / 16)
        a, b = tile.valid_m * width, tile.valid_n * width
        ma = self.read(("a", tile.expert, tile.m, step), a, packet)
        mb = self.read(("b", tile.weight, tile.n, step), b, packet)
        return a + b, a * ma + b * mb, 1 - (1 - ma) * (1 - mb)

    def filled(self, packet):
        for key, size in packet.fills:
            self.insert(key, size)
            yield from self.pending.pop(key)
