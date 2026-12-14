"""Identify production stage service rates on independently profiled probes."""

import numpy as np


def objective(predicted, measured):
    residual = np.abs(np.log(np.maximum(0.1, predicted) / measured))
    # Let the dominant resource and nonzero launch floor survive profiler outliers.
    return float(np.mean(np.where(residual < 0.20, residual**2, 0.4 * residual - 0.04)))
