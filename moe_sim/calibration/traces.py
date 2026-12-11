"""Collect tile-to-worker and residency witnesses from the physical device."""

from collections import defaultdict
import json
import os
from pathlib import Path
import subprocess

from . import native_args


def collect_traces(binary, device, output):
    variants = [(0, 1), (91, 1), (148, 2)]
    with Path(output).open("w") as stream:
        for workers, factor in variants:
            histogram = [0, 1, 127, 129] * 4 * factor
            case = dict(id=f"worker-grid-{workers}", histogram=histogram,
                        n=512, k=192, workers=workers)
            result = subprocess.check_output(native_args(binary, case, 6, trace=True), timeout=120,
                                             env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(device)), text=True)
            stream.write(json.dumps({"case": case, "result": json.loads(result)}) + "\n")
            stream.flush()


def validate_traces(rows, profile):
    from moe_sim.geometry.fixture import fixture

    summary = []
    for row in rows:
        case, result = row["case"], row["result"]
        _, template, geometry = fixture(case, profile)
        observed = result["witness"]
        expected = [(tile.expert, tile.m, tile.n) for tile in geometry.tiles]
        assert [tuple(event[:3]) for event in observed] == expected
        assert all(event[3] == i % result["workers"] and event[6] >= event[5] for i, event in enumerate(observed))
        occupancy = defaultdict(list)
        for expert, m, n, worker, sm, start, end in observed:
            occupancy[sm].extend(((start, 1), (end, -1)))
        maximum = 0
        for events in occupancy.values():
            active = 0
            for _, change in sorted(events):
                active += change
                maximum = max(maximum, active)
        assert maximum <= profile["template_resources"]["resident_ctas"]
        summary.append(dict(case=case["id"], scheduler=template.scheduler, tiles=len(observed),
                            observed_sms=len(occupancy), maximum_active_ctas_per_sm=maximum,
                            task_mapping_match=True))
    return summary
