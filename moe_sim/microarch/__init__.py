"""Frozen, scoped resource profiles and compatible GEMM evidence."""

from hashlib import sha256
from pathlib import Path

import numpy as np


def file_digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def default_profile():
    return Path(__file__).resolve().parents[1] / "profiles" / "b200" / "residency.json"


def interpolated(axis, values, x):
    return float(np.interp(x, axis, values))


def bandwidth(profile, homes):
    curves = profile["memory"]["bandwidth"]
    return {tier: interpolated(values["blocks"], values["bytes_per_us"], homes)
            for tier, values in curves.items()}
