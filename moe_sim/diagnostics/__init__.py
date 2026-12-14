"""One public path per execution boundary."""

import json
from pathlib import Path

from moe_sim import engine
from moe_sim.engine import tiles
from moe_sim.lowering import LOCAL, SINGLE, fixed, restore
from moe_sim.lowering.precision import LAYOUTS
from moe_sim.microarch import default_profile
from moe_sim.resources import profile_for

from .precision import production_profile


def register(command):
    group = command.add_parser("resource").add_subparsers(dest="action", required=True)
    export = group.add_parser("export-plan")
    export.add_argument("--workload", required=True, type=Path)
    export.add_argument("--template", default="fixed_bf16_sm100", choices=["fixed_bf16_sm100"])
    export.add_argument("--boundary", choices=[LOCAL, *SINGLE], default=LOCAL)
    predict = group.add_parser("predict")
    predict.add_argument("--plan", required=True, type=Path)
    predict.add_argument("--sensitivity", action="store_true")
    worker = group.add_parser("replay-production")
    migrate = group.add_parser("migrate")
    migrate.add_argument("--target", type=Path, required=True)
    migrate.add_argument("--sensitivity", action="store_true")
    for sub in (worker, migrate):
        sub.add_argument("--workload", type=Path, required=True)
    for sub in (predict, worker, migrate):
        sub.add_argument("--solver", choices=("resource_ref", "resource_fast"), default="resource_ref")
    for sub in (predict, worker):
        sub.add_argument("--profile", type=Path)
        sub.add_argument("--trace", type=Path)
    validate = group.add_parser("validate")
    validate.add_argument("--jobs", type=int, default=8)
    for sub in (export, predict, worker, migrate, validate):
        sub.add_argument("--out", type=Path)


def dispatch(args, *, bf16=engine, low=tiles):
    if args.action == "validate":
        from experiments.within_device.validate import validate

        return validate(args.jobs)
    if args.action == "export-plan":
        spec = json.loads(args.workload.read_text())
        if spec.get("template", args.template) != args.template:
            raise ValueError("conflicting template")
        return fixed(spec, args.boundary).export()
    predict = args.action == "predict"
    spec = json.loads((args.plan if predict else args.workload).read_text())
    if spec.get("case", {}).get("precision") in LAYOUTS:
        return low_precision(args, spec, low)
    worker = not predict or bool(spec.get("symbols"))
    path = args.profile or (None if worker else default_profile())
    profile = profile_for("resource_ref", path)
    if not worker and "residency" not in profile:
        raise ValueError("fixed BF16 requires the residency profile")
    if predict:
        plan = restore(spec, profile)
        result = bf16.solve(plan, profile=profile, trace=bool(args.trace), sensitivity=args.sensitivity)
    else:
        result = bf16.replay(spec, profile, trace=bool(args.trace))
    if args.trace and result["time_us"] is not None:
        args.trace.parent.mkdir(exist_ok=True, parents=True)
        with args.trace.open("w") as stream:
            for route, output in enumerate(result.get("routes", [result])):
                offset = 0.0
                if "first_call" in output and output["execution"]["warmup_cycles"]:
                    for r in output["first_call"]["stages"].values():
                        r.pop("trace", None)
                        r.pop("timeline", None)
                for index, call in enumerate(output.get("calls", [output])):
                    for stage, r in call["stages"].items():
                        r.pop("trace", None)
                        for event in r.pop("timeline", []):
                            shift = offset + r["start_us"] + r["launch_us"]
                            event["time_us"] += shift
                            if "end_us" in event:
                                event["end_us"] += shift
                            if "calls" in output:
                                event["call"] = index
                            stream.write(json.dumps(dict(route=route, stage=stage, **event)) + "\n")
                    offset += call["time_us"]
    return result


def low_precision(args, spec, low):
    base = production_profile()
    root = default_profile().parent
    prior = json.loads((root / "flow.json").read_text())
    model = json.loads((args.profile or root / "tiles.json").read_text())
    resources = ("tensor", "l2", "hbm", "gather", "ready", "drain")
    if spec["case"]["precision"] in tiles.SUPPORTED:
        resources += ("turn",)

    def solve(q, p, **kw):
        return low.predict(q, p, prior, model, **kw)

    result = solve(spec, base, trace=bool(args.trace))
    if result["time_us"] is None:
        return result
    if getattr(args, "sensitivity", False):
        result["projection_speedup_20pct_saved_us"] = {
            k: result["time_us"] - solve(spec, base, accelerate=k)["time_us"] for k in resources
        }
    if args.trace:
        args.trace.parent.mkdir(exist_ok=True, parents=True)
        with args.trace.open("w") as f:
            for i, route in enumerate(result["routes"]):
                for stage in route["stages"]:
                    timeline = stage.pop("timeline", [])
                    f.write(json.dumps(dict(route=i, **stage)) + "\n")
                    for event in timeline:
                        f.write(json.dumps(dict(route=i, stage=stage["stage"], **event)) + "\n")
    return result
