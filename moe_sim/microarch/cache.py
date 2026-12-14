"""Initial footprint and cache miss fractions for non-resident launches."""

from collections import OrderedDict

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
