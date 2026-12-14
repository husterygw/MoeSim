"""Independent probe calibration. Only projection durations enter the loss."""

import json
from collections import defaultdict

import numpy as np

from moe_sim.calibration import read_rows
from moe_sim.calibration.production import objective
from moe_sim.engine.precision_catalog import replay
from moe_sim.engine.tiles import SCOPE, projection, turn_bytes
from moe_sim.ir import digest

from .flow_report import profiles
from .precision_profile import spec
from .tiles_design import PROBES, PROFILE, RAW, REPORT


def measurements(base):
    for row in read_rows(RAW / "probes.jsonl"):
        c = row["case"]
        raw = replay(spec(row), base)
        if raw["time_us"] is None:
            raise ValueError(raw["reason"])
        for s, e in zip(raw["routes"][0]["stages"], row["cuda_traces"][0], strict=True):
            if "tile" in s:
                yield c, row["histograms"][0], s, e["duration_us"]


def create():
    base, prior, _ = profiles()
    model = {
        "scope": SCOPE,
        "flow_hash": digest(prior),
        "mask_span_k": 1.0,
        "mask_us": prior["rates"]["nvfp4"]["mask_us"],
    }
    full = []
    pairs = defaultdict(list)
    for c, h, s, t in measurements(base):
        geometry = (c["hidden_size"], c["inter_size"])
        if geometry == PROBES[-1]:
            continue
        p = c["precision"]
        stage = projection(s, h, p, base, prior, model, "local", False, None)
        if stage["fused_activation"] and not stage["padded_rows"] and stage["waves"] > 1:
            full.append(
                (
                    stage["time_us"],
                    stage["wave_groups"][0]["time_per_wave_us"],
                    stage["waves"] - 1,
                    turn_bytes(stage),
                    t,
                )
            )
        if p == "nvfp4" and s["stage"] == "w13" and len(set(h)) == 1:
            pairs[geometry, len(h), s["kernel"], s["tensor_instructions"], s["clusters"]].append((s, h, t))
    initial, period, repeats, volume, observed = np.asarray(full).T

    def loss(rate):
        return objective(initial + repeats * np.maximum(0.0, rate * volume - period), observed)

    matched = []
    for rows in pairs.values():
        anchors = [r for r in rows if not r[0]["padded_rows"]]
        if len(anchors) != 1:
            continue
        s, h, t = anchors[0]
        ref = projection(s, h, "nvfp4", base, prior, model, "joint", False, None)
        for tile, hist, measured in rows:
            if tile["padded_rows"]:
                matched.append((tile, hist, t - ref["time_us"], measured))

    def mask_loss(rate):
        candidate = model | {"mask_us": float(rate)}
        pred = [
            bias + projection(s, h, "nvfp4", base, prior, candidate, "joint", False, None)["time_us"]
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
    return model, {
        "full_stages": len(full),
        "masked_pairs": len(matched),
        "full_loss_before": loss(0.0),
        "full_loss_after": loss(prior["drain_us_per_byte"]),
        "span_candidates": [{"loss": x, "mask_span_k": k, "mask_us": v} for x, k, v in scores],
        "held_out_geometry": PROBES[-1],
    }


if __name__ == "__main__":
    profile, report = create()
    print(profile, report)
    REPORT.mkdir(exist_ok=True, parents=True)
    (REPORT / "calibration.json").write_text(json.dumps(report, indent=2) + "\n")
    PROFILE.write_text(json.dumps(profile, indent=2) + "\n")
