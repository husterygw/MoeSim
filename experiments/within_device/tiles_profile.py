"""Independent probe calibration. Only projection durations enter the loss."""

from collections import defaultdict

import numpy as np

from moe_sim.calibration import read_rows
from moe_sim.calibration.production import objective
from moe_sim.engine.precision import lower
from moe_sim.engine.tiles import SCOPE, projection

from .precision_profile import spec
from .tiles_design import PROBES, RAW


def measurements(base):
    for row in read_rows(RAW / "probes.jsonl"):
        c = row["case"]
        raw = lower(spec(row), base)
        if raw["status"] == "unsupported":
            raise ValueError(raw["reason"])
        for s, e in zip(raw["routes"][0]["stages"], row["cuda_traces"][0], strict=True):
            if "tile" in s:
                yield c, row["histograms"][0], s, e["duration_us"]


def create(base, prior, seed):
    model = {
        "scope": SCOPE,
        "mask_span_k": 1.0,
        "mask_us": seed,
    }

    pairs = defaultdict(list)
    for c, h, s, t in measurements(base):
        geometry = (c["hidden_size"], c["inter_size"])
        if geometry == PROBES[-1]:
            continue
        p = c["precision"]
        if p == "nvfp4" and s["stage"] == "w13" and len(set(h)) == 1:
            pairs[geometry, len(h), s["kernel"], s["tensor_instructions"], s["clusters"]].append((s, h, t))
    matched = []
    for rows in pairs.values():
        anchors = [r for r in rows if not r[0]["padded_rows"]]
        if len(anchors) != 1:
            continue
        s, h, t = anchors[0]
        ref = projection(s, h, "nvfp4", base, prior, model, False, None)
        for tile, hist, measured in rows:
            if tile["padded_rows"]:
                matched.append((tile, hist, t - ref["time_us"], measured))

    def mask_loss(rate):
        candidate = model | {"mask_us": float(rate)}
        pred = [
            bias + projection(s, h, "nvfp4", base, prior, candidate, False, None)["time_us"]
            for s, h, bias, _ in matched
        ]
        return objective(np.array(pred), np.array([r[-1] for r in matched]))

    rates = np.geomspace(0.01, 0.08, 51)
    old = model["mask_us"]
    scores = []
    for span in sorted({s["steps"] * s["tile"][2] for s, *_ in matched}):
        model["mask_span_k"] = span
        rate = float(min([old, *rates], key=mask_loss))
        scores.append((mask_loss(rate), span, rate))
    _, model["mask_span_k"], model["mask_us"] = min(scores)
    if scores[-1][0] <= min(scores)[0]:
        raise ValueError("no evidence for gather saturation")
    return model
