"""Command-line entry points for offline evidence and prediction."""

import argparse
import json
from pathlib import Path
import subprocess

from .analysis import verify
from .analysis.archive import archive_geometry
from .analysis.archive_replay import validate_archive
from .analysis.library import audit
from .analysis.nvfp4_wide import validate_wide
from .calibration import collect, read_rows
from .calibration.counters import capture, check
from .calibration.fit import fit
from .calibration.production import fit_production
from .calibration.compact import calibrate_compact, validate_compact
from .calibration.nvfp4_service import calibrate_service
from .calibration.nvfp4_tiles import calibrate_tiles, tile_accuracy, tile_observations
from .calibration.traces import validate_traces
from .microarch import file_digest, import_gemm, load
from .migration import predict_target, replay_target
from .operators import predict_local
from .simulator.production import replay


def read(path):
    return json.loads(Path(path).read_text())


def emit(value, target):
    serialized = json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    if not target:
        print(serialized, end="")
        return
    path = Path(target)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(serialized)


def inventory(index):
    command = ["nvidia-smi", f"--id={index}",
               "--query-gpu=name,uuid,compute_cap,memory.total,driver_version,pci.bus_id",
               "--format=csv,noheader,nounits"]
    fields = subprocess.check_output(command, text=True).strip().split(", ")
    return dict(zip(("name", "uuid", "compute_capability", "memory_mib", "driver", "pci_bus"), fields))


def parser():
    argument = argparse.ArgumentParser(prog="moe-sim")
    command = argument.add_subparsers(dest="command", required=True)

    inspect = command.add_parser("inspect-device")
    inspect.add_argument("--device", type=int, default=0)

    source = command.add_parser("import-gemm-profile")
    source.add_argument("--input", required=True, help="gemm-sim checkout")

    bench = command.add_parser("bench")
    native = bench.add_subparsers(dest="probe", required=True)
    grouped = native.add_parser("grouped")
    grouped.add_argument("--split", choices=("primitive", "heldout"), required=True)
    grouped.add_argument("--samples", type=int, default=12)
    group_counters = native.add_parser("counters")
    group_counters.add_argument("--ncu", default="ncu")
    for probe in (grouped, group_counters):
        probe.add_argument("--binary", required=True)
        probe.add_argument("--device", type=int, required=True)
        probe.add_argument("--out", required=True)

    calibrate = command.add_parser("calibrate")
    calibrate.add_argument("--base", required=True)
    calibrate.add_argument("--raw", required=True)
    calibrate.add_argument("--activation")

    validate = command.add_parser("validate")
    validate.add_argument("--raw", required=True)
    validate.add_argument("--counters")
    validate.add_argument("--worker-traces")
    validate.add_argument("--profile")

    predict = command.add_parser("predict")
    predict.add_argument("--workload", required=True)
    predict.add_argument("--profile")
    migrate = command.add_parser("migrate")
    migrate.add_argument("--workload", required=True)
    migrate.add_argument("--profile")
    migrate.add_argument("--target", required=True)
    for p in (validate, predict, migrate):
        p.add_argument("--solver", choices=("m0", "legacy", "m2", "m3"), default="m3")

    archived = command.add_parser("archive-geometry")
    archived.add_argument("--input", required=True)

    library = command.add_parser("audit-library")
    library.add_argument("--raw", type=Path, nargs="+", required=True)

    production = command.add_parser("calibrate-production")
    production.add_argument("--raw", type=Path, nargs="+", required=True)
    production.add_argument("--base")
    production_validate = command.add_parser("validate-archive")
    production_validate.add_argument("--archive", type=Path, required=True)
    production_validate.add_argument("--raw", type=Path, nargs="+", required=True)
    production_validate.add_argument("--profile", required=True)
    production_validate.add_argument("--recheck", type=Path, nargs="+", default=())
    production_validate.add_argument("--require-independent-nvfp4", action="store_true")
    production_predict = command.add_parser("replay-production")
    production_predict.add_argument("--workload", required=True)
    production_predict.add_argument("--profile", type=Path,
                                    default=Path(__file__).parent / "profiles/b200/production_vllm032.json")
    production_predict.add_argument("--target", type=Path, help="conditional replay on a same-architecture target")
    wide_service = command.add_parser("calibrate-wide-nvfp4-service")
    tile_cal = command.add_parser("calibrate-nvfp4-tiles")
    tile_eval = command.add_parser("validate-nvfp4-tiles")
    tile_eval.add_argument("--raw", type=Path, nargs="+", required=True)
    tile_eval.add_argument("--profile", required=True)
    tile_cal.add_argument("--wide-profile", required=True)
    compact_cal = command.add_parser("calibrate-compact-production")
    compact_cal.add_argument("--base", type=Path, required=True)
    compact_cal.add_argument("--pdl", type=Path, nargs="+", required=True)
    compact_cal.add_argument("--method", choices=("pooled_combined",), default="pooled_combined")
    compact_eval = command.add_parser("validate-compact-production")
    compact_eval.add_argument("--raw", type=Path, nargs="+", required=True)
    compact_eval.add_argument("--profile", type=Path, required=True)
    compact_eval.add_argument("--suite", choices=("compact_primitive", "compact_heldout", "compact_reserve"), required=True)
    for p in (wide_service, tile_cal):
        p.add_argument("--raw", type=Path, nargs="+", required=True)
        p.add_argument("--counter-cases", type=Path, required=True)
        p.add_argument("--counter-launches", type=Path, required=True)
        p.add_argument("--base", required=True)
    wide_eval = command.add_parser("validate-wide-nvfp4")
    wide_eval.add_argument("--raw", type=Path, nargs="+", required=True)
    wide_eval.add_argument("--base", required=True)
    wide_eval.add_argument("--profile", required=True)
    wide_eval.add_argument("--suite", choices=("wide_heldout", "service_heldout", "routing_heldout", "routing_reserve"),
                          default="wide_heldout")
    for p in (inspect, source, calibrate, validate, predict, migrate, archived, library,
              production, production_validate, production_predict, wide_service, wide_eval, tile_cal, tile_eval,
              compact_cal, compact_eval):
        p.add_argument("--out")
    return argument


def main():
    args = parser().parse_args()
    if args.command == "inspect-device":
        value = inventory(args.device)
    elif args.command == "import-gemm-profile":
        value = import_gemm(args.input)
    elif args.command == "bench":
        if args.probe == "grouped":
            if args.samples < 3:
                raise SystemExit("--samples must be at least 3")
            collect(args.binary, args.split, args.out, args.device, args.samples)
        else:
            capture(args.binary, args.ncu, args.device, args.out)
        return
    elif args.command == "calibrate":
        value = fit(read(args.base), args.raw, args.activation)
    elif args.command == "validate":
        profile = load(args.profile)
        value = verify(read_rows(args.raw), profile, args.solver)
        if args.counters:
            value["counters"] = check(read_rows(args.counters), profile)
        if args.worker_traces:
            value["worker_traces"] = validate_traces(read_rows(args.worker_traces), profile)
    elif args.command == "predict":
        value = predict_local(read(args.workload), load(args.profile), solver=args.solver)
    elif args.command == "migrate":
        value = predict_target(read(args.workload), load(args.profile), read(args.target), solver=args.solver)
    elif args.command == "audit-library":
        value = audit(args.raw)
    elif args.command == "calibrate-production":
        value = fit_production([row for path in args.raw for row in read_rows(path)], load(args.base))
        value["evidence"]["raw_sha256"] = {path.name: file_digest(path) for path in args.raw}
    elif args.command == "validate-archive":
        value = validate_archive(args.raw, args.archive, read(args.profile), recheck_paths=args.recheck,
                                 require_independent_nvfp4=args.require_independent_nvfp4)
        value["frozen_profile_sha256"] = file_digest(args.profile)
    elif args.command == "calibrate-wide-nvfp4-service":
        value = calibrate_service(read(args.base), args.raw, args.counter_cases, args.counter_launches)
    elif args.command == "calibrate-nvfp4-tiles":
        value = calibrate_tiles(read(args.base), read(args.wide_profile), args.raw, args.counter_cases,
                                args.counter_launches)
    elif args.command == "validate-nvfp4-tiles":
        profile = read(args.profile)
        value = tile_accuracy(tile_observations(args.raw, profile, "short_heldout"), profile)
        value["frozen_profile_sha256"] = file_digest(args.profile)
    elif args.command == "calibrate-compact-production":
        value = calibrate_compact(read(args.base), args.pdl, method=args.method)
    elif args.command == "validate-compact-production":
        value = validate_compact(args.raw, read(args.profile), suite=args.suite)
        value["frozen_profile_sha256"] = file_digest(args.profile)
    elif args.command == "validate-wide-nvfp4":
        value = validate_wide([row for path in args.raw for row in read_rows(path)],
                              read(args.base), read(args.profile), suite=args.suite)
        value["frozen_profile_sha256"] = file_digest(args.profile)
    elif args.command == "replay-production":
        spec = read(args.workload)
        profile = read(args.profile)
        if args.target:
            value = replay_target(spec, profile, read(args.target), include_plan=True)
        else:
            value = replay(spec["case"], spec["histograms"], spec["kernel_names"], spec["boundary"],
                           profile, include_plan=True)
    else:
        value = archive_geometry(args.input)
    emit(value, args.out)


if __name__ == "__main__":
    main()
