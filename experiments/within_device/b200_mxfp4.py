"""Calibrate and independently validate MXFP4×MXFP8 rank-local production replay."""

import argparse
from math import prod
from pathlib import Path

from experiments.within_device.b200 import MXFP4_CALIBRATION, PROFILE, V4_EVIDENCE
from experiments.within_device.b200_mxfp4_tail import compare
from moe_sim.analysis.mxfp4 import load_probe, validate
from moe_sim.calibration.counters import extract_counters
from moe_sim.calibration.mxfp4 import fit, local_workload
from moe_sim.cli import emit, read
from moe_sim.kernel.production import LOCAL_EXPERT_BOUNDARY
from moe_sim.microarch import file_digest
from moe_sim.simulator.production import trace_services


def counter_audit(cases_path, resources):
    group, = read(cases_path)
    row, = group["rows"]
    pair, = extract_counters([row], cases_path.with_suffix(".csv"))
    case = local_workload(group["route"], row)
    projections = pair["projections"]
    symbols = [stage["symbol"] for stage in projections] + ["moe::dev::finalize::finalizeKernel"]
    schedule, = trace_services(case, [row["histogram"]], [symbols], LOCAL_EXPERT_BOUNDARY, resources)
    rows = []
    for (stage, _, demand), observed in zip(schedule[:2], projections, strict=True):
        counts = observed["metrics"]
        rows.append({
            "stage": stage.kind, "tile": stage.tile, "kernel": stage.symbol, "clusters": demand["clusters"],
            "estimated_tensor_instructions": demand["issued_flops"] // (2 * prod(stage.instruction)),
            "measured_tensor_instructions": counts["smsp__inst_executed_pipe_tensor.sum"],
            "launched_ctas": counts["sm__ctas_launched.sum"],
            "modeled_l2_read_bytes": demand["requested_l2_read_bytes"],
            "measured_l2_read_bytes_all_sectors": 32 * counts["lts__t_sectors_op_read.sum"],
            "modeled_hbm_weight_read_bytes": demand["estimated_hbm_weight_bytes"],
            "measured_dram_read_bytes": counts["dram__bytes_read.sum"],
            "kernel_time_us_under_ncu": counts["gpu__time_duration.sum"] / 1000,
        })
    return {"case": case, "projections": rows, "case_sha256": file_digest(cases_path),
            "counter_sha256": file_digest(cases_path.with_suffix(".csv"))}


def calibrate_profile(base, paths=None, counters=None):
    paths = paths or sorted(MXFP4_CALIBRATION.glob("primitive_*.json.gz"))
    counters = counters or sorted((MXFP4_CALIBRATION / "counters").glob("counter_*.json"))
    profile = fit([group for path in paths for group in load_probe(path)], read(base)["resources"])
    profile["evidence"].update(base_profile_sha256=file_digest(base),
                               primitive_sha256={path.name: file_digest(path) for path in paths},
                               counter_audit=[counter_audit(path, profile["resources"]) for path in counters])
    return profile


def reproduce(base, out):
    before_tail = out / "mxfp4_before_tail.json"
    emit(calibrate_profile(base), before_tail)
    tail_report, validation = compare(before_tail, out / "mxfp4_mxfp8.json")
    emit(tail_report, out / "b200_mxfp4_tail.json")
    if validation is not None:
        emit(validation, out / "b200_mxfp4_validation.json")
    if not tail_report["promote"]:
        raise ValueError("MXFP4 reproduction did not pass the release checks")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    tasks = parser.add_subparsers(dest="task", required=True)
    calibrate = tasks.add_parser("calibrate")
    calibrate.add_argument("--base", type=Path, default=PROFILE)
    calibrate.add_argument("--raw", type=Path, nargs="+")
    calibrate.add_argument("--counters", type=Path, nargs="+")
    validate_task = tasks.add_parser("validate")
    validate_task.add_argument("--profile", type=Path, required=True)
    validate_task.add_argument("--evidence", type=Path, default=V4_EVIDENCE)
    reproduce_task = tasks.add_parser("reproduce")
    reproduce_task.add_argument("--base", type=Path, default=PROFILE)
    reproduce_task.add_argument("--out-dir", type=Path, required=True)
    for task in (calibrate, validate_task):
        task.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.task == "calibrate":
        emit(calibrate_profile(args.base, args.raw, args.counters), args.out)
    elif args.task == "reproduce":
        reproduce(args.base, args.out_dir)
    else:
        emit(validate(args.profile, args.evidence), args.out)


if __name__ == "__main__":
    main()
