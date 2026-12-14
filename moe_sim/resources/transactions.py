"""Sector model for the compiled 128x64 SM100 scalar-store epilogue."""

from math import ceil


def coordinate(lane, i):
    """CuTe SM100_TMEM_LOAD_16dp256b2x register -> CTA row and column."""
    row = 32 * (lane // 32) + (lane % 32) // 4 + 8 * ((i >> 1) & 1) + 16 * ((i >> 3) & 1)
    col = (lane % 4) * 2 + (i & 1) + 8 * ((i >> 2) & 1) + 16 * (i // 16)
    return row, col


def scatter_bytes(rows, cols):
    # Each scalar instruction groups four lanes on one row, at BF16
    # offsets 0,2,4,6 or 1,3,5,7. N is aligned to eight BF16 elements.
    if cols % 8:
        raise ValueError("unaligned fixed output")
    return rows * (cols // 8) * 2 * 32


def local_bytes(rows):
    # Compiled frame: 64 FP32 temporaries + 28 spill bytes per thread.
    # R12 full - copy verifies 256 B/thread stores. Each pair of valid
    # rows activates another 16-sector local reload group.
    return 128 * 36 + ceil(rows / 2) * 16 * 32, 128 * (256 + 28)


class Transactions:
    def __init__(self, params, ablate=None):
        self.ablate = ablate
        self.p = params
        self.local_read = self.local_write = self.global_store = self.store_l2 = 0
        self.merged = self.copy = self.forwarded = 0.0
        self.inflight = {}

    def request(self, tile, step, size, dram, at, latency, active, index):
        # Group concurrent requests for one activation panel before it
        # becomes ready. Physical cache fills are handled separately.
        key = (tile.expert, tile.m, step)
        expires, previous = self.inflight.get(key, (0.0, index))
        if at < expires and self.ablate != "merge":
            a = size * tile.valid_m / (tile.valid_m + tile.valid_n)
            # A request every d consecutive task slots leaves ~1/d of
            # the live grid able to share this activation stream.
            distance = max(1, abs(index - previous))
            outstanding = active * a / distance
            reduction = a * outstanding / (outstanding + self.p["merge_half_bytes"])
            self.merged += reduction
            size -= reduction
        self.inflight[key] = (expires if at < expires else at + latency, index)
        self.copy += size
        # Internal forwarding is a second LTS observation, not an HBM access.
        self.forwarded += dram / 2
        return size

    def output(self, tile):
        requested = scatter_bytes(tile.valid_m, tile.valid_n)
        load, store = local_bytes(tile.valid_m)
        global_l2 = requested * self.p["store_fraction"]
        if self.ablate == "local":
            load = store = 0
        if self.ablate == "store":
            global_l2 = requested = 2 * tile.valid_m * tile.valid_n
        self.local_read += load
        self.local_write += store
        self.global_store += requested
        self.store_l2 += global_l2
        return load, store, global_l2, requested / self.p["scatter_bytes_per_us"]

    def report(self):
        writes = self.store_l2 + self.local_write
        reads = self.copy * self.p["tma_sectors_per_payload_sector"] + self.local_read
        return dict(
            local_load_bytes=self.local_read,
            local_store_bytes=self.local_write,
            scalar_store_sector_bytes=self.global_store,
            global_l2_store_bytes=self.store_l2,
            merged_activation_bytes=self.merged,
            tma_service_bytes=self.copy,
            fabric_read_bytes=self.forwarded,
            fabric_write_bytes=writes / 2,
            l2_read_bytes=reads + self.forwarded,
            l2_write_bytes=writes * 1.5,
        )
