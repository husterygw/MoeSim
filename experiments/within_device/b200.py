"""Reproduce B200 calibration or validation from the retained measurements."""

import argparse
from pathlib import Path

from moe_sim.analysis import verify
from moe_sim.analysis.archive_replay import validate_archive
from moe_sim.analysis.library import audit
from moe_sim.analysis.nvfp4_wide import validate_wide
from moe_sim.calibration import read_rows
from moe_sim.calibration.compact import calibrate_compact, validate_compact
from moe_sim.calibration.counters import check
from moe_sim.calibration.fit import fit
from moe_sim.calibration.nvfp4_service import calibrate_service
from moe_sim.calibration.nvfp4_tiles import calibrate_tiles, tile_accuracy, tile_observations
from moe_sim.calibration.production import fit_production
from moe_sim.calibration.traces import validate_traces
from moe_sim.cli import emit, read
from moe_sim.microarch import file_digest, import_gemm, load


ROOT = Path(__file__).resolve().parents[2]
REPORTS = ROOT / "reports"
FIXED = ROOT / "datasets/raw/b200/fixed_grouped"
PRODUCTION = ROOT / "datasets/raw/b200/production"
CALIBRATION = PRODUCTION / "calibration"
VALIDATION = PRODUCTION / "validation"
MXFP4_CALIBRATION = CALIBRATION / "mxfp4"
V4_EVIDENCE = VALIDATION / "mxfp4/deepseek_v4"
V4_ROUTE_AUDIT = PRODUCTION / "routes/deepseek_v4/audit.json"
REFERENCES = ROOT / "datasets/profiles/b200/references"
PROFILE = ROOT / "moe_sim/profiles/b200/production_vllm032.json"
ARCHIVE = ROOT.parent / "ops_simu/data/moe/calibration/b200_sxm/vllm/0.24.0/moe_perf.parquet"


def archive_measurement_paths():
    archive = VALIDATION / "archive"
    rechecks = VALIDATION / "rechecks"
    return (sorted(archive.glob("archive_*.jsonl.gz")) + sorted(archive.glob("nvfp4/archive_*.jsonl.gz")),
            sorted(rechecks.glob("recheck_*.jsonl")) + sorted(rechecks.glob("nvfp4/recheck_*.jsonl")))


def reproduce_calibration(gemm, out):
    fixed = fit(import_gemm(gemm), FIXED / "fixed_primitive.jsonl", FIXED / "swiglu.jsonl")
    emit(fixed, out / "fixed_bf16.json")
    if fixed != load():
        raise ValueError("fixed BF16 refit differs from the shipped profile")

    paths = sorted((CALIBRATION / "services").glob("production_primitive_*.jsonl"))
    base = fit_production([row for path in paths for row in read_rows(path)], fixed)
    base["evidence"]["raw_sha256"] = {path.name: file_digest(path) for path in paths}

    full = CALIBRATION / "nvfp4/full_tile"
    full_tile = calibrate_service(base, sorted(full.glob("primitive_*.jsonl")),
                                  full / "counter_cases.jsonl", full / "counter_launches.csv")
    reference = read(REFERENCES / "nvfp4_full_tile.json")
    # The full-tile snapshot predates two diagnostic fields on individual observations.
    reference_wide = reference.pop("nvfp4_wide_w13")
    measured_wide = full_tile["nvfp4_wide_w13"]
    if base != reference or any(measured_wide[key] != value for key, value in reference_wide.items()
                                if key != "evidence"):
        raise ValueError("NVFP4 full-tile refit differs from the frozen reference")

    tails = CALIBRATION / "nvfp4/tile_tails"
    pre_compact = calibrate_tiles(base, full_tile, sorted(tails.glob("short_primitive_*.jsonl")),
                                  tails / "short_counter_cases.jsonl", tails / "short_counter_launches.csv")
    pre_compact.pop("nvfp4_tile_evidence")
    if pre_compact != read(REFERENCES / "pre_compact_production.json"):
        raise ValueError("NVFP4 tile refit differs from the frozen reference")

    candidate = calibrate_compact(pre_compact, sorted((CALIBRATION / "compact").glob("pdl_*.jsonl")))
    emit(candidate, out / "production_calibration.json")
    candidate.pop("compact_evidence")
    emit(candidate, out / PROFILE.name)
    if candidate != read(PROFILE):
        raise ValueError("compacted production refit differs from the shipped profile")


def reproduce_validation(archive, out):
    profile = read(PROFILE)
    digest = file_digest(PROFILE)
    paths, rechecks = archive_measurement_paths()
    regression = validate_archive(paths, archive, profile, recheck_paths=rechecks,
                                  require_independent_nvfp4=True)
    emit(regression | {"frozen_profile_sha256": digest}, out / "b200_production_archive.json")

    blind = validate_compact(sorted((VALIDATION / "blind").glob("compact_reserve_*.jsonl")),
                             profile, suite="compact_reserve")
    emit(blind | {"frozen_profile_sha256": digest}, out / "b200_moe_compact_blind.json")
    if not regression["overall"]["accuracy_gate"] or not all(
        group["accuracy_gate"] for group in regression["precision"].values()
    ) or not blind["accepted"]:
        raise ValueError("production archive or blind validation did not pass")

    nvfp4 = VALIDATION / "nvfp4"
    wide = validate_wide([row for path in sorted(nvfp4.glob("routing_reserve_*.jsonl")) for row in read_rows(path)],
                         read(REFERENCES / "nvfp4_full_tile.json"), profile, suite="routing_reserve")
    emit(wide | {"frozen_profile_sha256": digest}, out / "b200_nvfp4_wide_validation.json")
    stages = tile_accuracy(tile_observations(sorted(nvfp4.glob("short_heldout_*.jsonl")),
                                            profile, "short_heldout"), profile)
    emit(stages | {"frozen_profile_sha256": digest}, out / "b200_nvfp4_stage_validation.json")
    fixed = load()
    report = verify(read_rows(FIXED / "fixed_heldout.jsonl"), fixed, "m3")
    report["counters"] = check(read_rows(FIXED / "fixed_counters.jsonl"), fixed)
    report["worker_traces"] = validate_traces(read_rows(FIXED / "fixed_worker_traces.jsonl"), fixed)
    emit(report, out / "b200_fixed_validation.json")
    emit(audit(sorted((PRODUCTION / "routes").glob("vllm_auto_*.jsonl"))), out / "b200_vllm_library.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    tasks = parser.add_subparsers(dest="task", required=True)
    fit_task = tasks.add_parser("calibrate")
    fit_task.add_argument("--gemm-sim", type=Path, default=ROOT.parent / "gemm-sim")
    replay_task = tasks.add_parser("validate")
    replay_task.add_argument("--archive", type=Path, default=ARCHIVE)
    for task in (fit_task, replay_task):
        task.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.task == "calibrate":
        reproduce_calibration(args.gemm_sim, args.out_dir)
    else:
        reproduce_validation(args.archive, args.out_dir)


if __name__ == "__main__":
    main()
