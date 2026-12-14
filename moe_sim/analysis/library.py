"""Match observed CUDA launches to vLLM MoE stage and kernel evidence."""

from collections import Counter, defaultdict
from math import ceil
import re
from statistics import median

from moe_sim.calibration import read_rows
from moe_sim.microarch import file_digest


TRTLLM_TILE = re.compile(
    r"_[tT](?P<a>\d+)x(?P<b>\d+)x(?P<k>\d+)[a-z\d]*_s(?P<stages>\d+).*?"
    r"_c(?P<c0>\d+)x(?P<c1>\d+)x(?P<c2>\d+)"
)


def projection_kind(name):
    lower = name.lower()
    if "bmm_" in lower and TRTLLM_TILE.search(name):
        return "flashinfer_trtllm"
    if lower == "fused_moe_kernel":
        return "triton"
    if "cutlass" in lower and (
        "gemmuniversal" in lower or "gemm_kernel" in lower or "cutlass_3x_group_gemm" in lower
    ):
        return "cutlass"
    return None


def observed_backend(row):
    kinds = {projection_kind(event["name"]) for event in row.get("cuda_kernel_trace", [])} - {None}
    return "+".join(sorted(kinds)) if kinds else "unclassified"


def trace_stages(row):
    """Use the launched kernel, including runtime fallback, as the route evidence."""
    stages = []
    events = row.get("cuda_kernel_trace", [])
    projection_positions = [index for index, event in enumerate(events) if projection_kind(event["name"])]
    projections = dict(zip(projection_positions, ("w13", "w2"))) if len(projection_positions) == 2 else {}
    for index, event in enumerate(events):
        name = event["name"]
        match = TRTLLM_TILE.search(name)
        if index in projections and match:
            m = int(match["b"] if "_transOut_" in name else match["a"])
            n = int(match["a"] if "_transOut_" in name else match["b"])
            fused = "swiglu" in name.lower()
            stage = projections[index]
            projection_n, projection_k = (
                (2 * row["intermediate_size"], row["hidden_size"])
                if stage == "w13"
                else (row["hidden_size"], row["intermediate_size"])
            )
            tasks = sum(ceil(rows / m) for rows in row["histogram"]) * ceil(projection_n / n)
            stages.append(
                dict(
                    stage=stage,
                    tile=[m, n, int(match["k"])],
                    stages=int(match["stages"]),
                    cluster=[int(match[coordinate]) for coordinate in ("c0", "c1", "c2")],
                    swiglu_fused=fused,
                    duration_us=event["duration_us"],
                    kernel=name,
                    geometric_output_tiles=tasks,
                    logical_flops=2 * sum(row["histogram"]) * projection_n * projection_k,
                )
            )
        elif index in projections:
            stages.append(dict(stage=projections[index], duration_us=event["duration_us"], kernel=name))
        elif "routing" in name.lower() and "finalize" not in name.lower():
            stages.append(dict(stage="routing_and_dispatch", duration_us=event["duration_us"], kernel=name))
        elif "activationdeepseek" in name.lower():
            stages.append(
                dict(
                    stage="swiglu_and_intermediate_quantization",
                    duration_us=event["duration_us"],
                    kernel=name,
                )
            )
        elif "act_and_mul_kernel" in name.lower():
            stages.append(dict(stage="swiglu", duration_us=event["duration_us"], kernel=name))
        elif any(term in name.lower() for term in ("quant", "cvt_fp16_to_fp4", "absmax_reduction")):
            phase = (
                "input_quantization"
                if not projection_positions or index < projection_positions[0]
                else "intermediate_quantization"
            )
            stages.append(dict(stage=phase, duration_us=event["duration_us"], kernel=name))
        elif "finalize" in name.lower() or "moe_sum" in name.lower():
            stages.append(dict(stage="weighted_combine", duration_us=event["duration_us"], kernel=name))
        else:
            stages.append(dict(stage="other", duration_us=event["duration_us"], kernel=name))
    return stages


def audit(paths):
    groups = defaultdict(list)
    sources = []
    for path in paths:
        sources.append({"file": path.name, "sha256": file_digest(path)})
        for row in read_rows(path):
            if row["kind"] != "library_moe":
                raise ValueError("library report requires production MoE records")
            key = (
                row["precision"],
                row.get("selected_backend", row["backend"]),
                observed_backend(row),
                row["boundary"],
                row["protocol"],
            )
            groups[key].append(row)
    result = []
    for (precision, backend, observed, boundary, protocol), rows in groups.items():
        phase_counts = Counter(row["stage"] for row in rows)
        intervals = defaultdict(list)
        joint = Counter()
        for row in rows:
            traced = trace_stages(row)
            by_stage = {stage["stage"]: stage for stage in traced if "tile" in stage}
            if "w13" in by_stage and "w2" in by_stage:
                joint.update(
                    (
                        (
                            tuple(by_stage["w13"]["tile"]),
                            by_stage["w13"]["stages"],
                            tuple(by_stage["w2"]["tile"]),
                            by_stage["w2"]["stages"],
                        ),
                    )
                )
            for stage in traced:
                intervals[stage["stage"]].append(stage["duration_us"])
        result.append(
            {
                "precision": precision,
                "backend": backend,
                "observed_backend": observed,
                "boundary": boundary,
                "protocol": protocol,
                "samples": len(rows),
                "phase_counts": dict(phase_counts),
                "trace_count": sum(bool(row.get("cuda_kernel_trace")) for row in rows),
                "gate": "requires_backend_specific_calibration",
                "median_graph_us": {
                    phase: median(row["median_us"] for row in rows if row["stage"] == phase)
                    for phase in phase_counts
                },
                "profiled_eager_median_us": {stage: median(values) for stage, values in intervals.items()},
                "observed_templates": [
                    {"w13_tile": a, "w13_stages": sa, "w2_tile": b, "w2_stages": sb, "count": count}
                    for (a, sa, b, sb), count in sorted(joint.items())
                ],
            }
        )
    return {"groups": result, "datasets": sources}
