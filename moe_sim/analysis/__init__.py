"""Matched measurement validation."""

from statistics import median

import numpy as np


def scores(measured, predicted):
    if not measured or len(measured) != len(predicted) or min(measured) <= 0:
        raise ValueError("scores require matched positive measurements")
    signed = [(p / m - 1) * 100 for m, p in zip(measured, predicted)]
    absolute = list(map(abs, signed))
    return {
        "count": len(signed),
        "p50_pct": median(absolute),
        "p90_pct": float(np.percentile(absolute, 90)),
        "median_signed_pct": median(signed),
        "pmax_pct": max(absolute),
    }
