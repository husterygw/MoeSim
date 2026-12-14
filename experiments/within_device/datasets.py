"""Score the sealed Graph measurements without fitting or kernel reselection."""

from moe_sim.analysis.archive_replay import timing_rechecks
from moe_sim.calibration import read_rows
from moe_sim.ir import digest

from . import flow_design, tiles_design
from .b200 import VALIDATION, archive_measurement_paths
from .precision_design import MX, RAW
from .precision_profile import load_probe, mx_rows

MX_REGRESSION = VALIDATION / "mxfp4/deepseek_v4/local_all.json.gz"
FRESH = RAW / "mx_fresh.jsonl"

# digest(sorted(archive_cases(ARCHIVE), key=lambda c:c["id"])) from ops_simu.
ARCHIVE_CASES = "34f6d6860d958a6da15c431a75a22b8184cd7f93563fec6a7493131cf80ab14c"


def archive_rows():
    files, rechecks = archive_measurement_paths()
    raw = [r for path in files for r in read_rows(path)]
    if digest(sorted([r["case"] for r in raw], key=lambda c: c["id"])) != ARCHIVE_CASES:
        raise ValueError("archive shape mismatch")
    initial = {r["case"]["id"]: r for r in raw}
    initial.update(timing_rechecks(initial, rechecks)[0])
    for row in initial.values():
        if row["case"]["precision"] == "bf16":
            continue
        if (
            row["device"] != "NVIDIA B200"
            or row["route"]["vllm"] != "0.32.0"
            or row["trace_protocol"] != "matching_cuda_graph_payload"
            or "cuda_graph" not in row["protocol"]
        ):
            raise ValueError("incorrect archived execution protocol")
        yield row


def mx_regression(paths):
    for path in paths:
        samples = (r for group in load_probe(path) for r in group["rows"])
        for row, raw in zip(mx_rows([path]), samples, strict=True):
            row["case"]["distribution"] = raw["distribution"]
            yield row


def observations():
    for s in ("blind", "local"):
        for r in read_rows(RAW / (s + ".jsonl")):
            if s == "blind" and r["case"]["precision"] == MX:
                yield "mx_replay", r
            else:
                yield s, r
    for r in read_rows(FRESH):
        yield "blind", r
    for r in archive_rows():
        yield "archive", r
    for r in mx_regression([MX_REGRESSION]):
        yield "checkpoint", r
    for r in mx_regression(sorted((VALIDATION / "mxfp4/tail").glob("holdout_*.json.gz"))):
        yield "tail", r
    for r in read_rows(VALIDATION / "nvfp4/short_heldout_0.jsonl"):
        yield "tail", r


def tasks():
    """Ordered records for the B200 and device-transfer panels."""
    for name in tiles_design.SPLITS:
        for row in read_rows(tiles_design.RAW / (name + ".jsonl")):
            yield name, row
    for name in ("blind", "local", "direction"):
        for row in read_rows(flow_design.RAW / (name + ".jsonl")):
            yield "flow_" + name, row
    for name, row in observations():
        yield (
            {"blind": "previous_blind", "local": "previous_local", "tail": "history_tail"}.get(name, name),
            row,
        )
