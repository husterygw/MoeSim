"""Reproduce paired Graph latency, projection diagnostics and intervention tests."""

import json
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import cache
from statistics import median

from moe_sim.analysis import scores
from moe_sim.analysis.archive_replay import (
    metrics,
    stage_measurements,
)
from moe_sim.calibration import read_rows
from moe_sim.calibration.counters import METRICS, extract_counters
from moe_sim.engine.precision_catalog import replay
from moe_sim.engine.tiles import MODES, SCOPE, SUPPORTED, predict
from moe_sim.ir import digest

from .flow_design import MANIFEST as FLOW_MANIFEST
from .flow_report import profiles, sources, spec, timing_audit
from .tiles_design import MANIFEST, PROBES, PROFILE, RAW, REPORT, SPLITS, cases
from .tiles_freeze import check


@cache
def models():
    return (*profiles()[:2], json.loads(PROFILE.read_text()))


def tasks():
    for name in SPLITS:
        for row in read_rows(RAW / (name + ".jsonl")):
            yield name, row
    for name, row in sources():
        yield (
            {
                "local": "flow_local",
                "blind": "flow_blind",
                "direction": "flow_direction",
                "tail": "history_tail",
            }.get(name, name),
            row,
        )


def score(task):
    name, row = task
    q = spec(row)
    c = q["case"]
    p = c["precision"]
    base, prior, model = models()
    plan = replay(q, base)
    item = {
        "split": name,
        "precision": p,
        "id": c.get("id", digest(q)[:20]),
        "E": c["num_experts"],
        "tokens": c["num_tokens"],
        "h": c["hidden_size"],
        "i": c["inter_size"],
        "distribution": c.get("distribution"),
        "measured": row["median_us"],
    }
    if name in SPLITS or name == "flow_direction":
        item.update(
            rows=q["histograms"][0][0], mad=median(abs(x - item["measured"]) for x in row["samples_us"])
        )
    if plan["time_us"] is None:
        return item | {"reason": plan["reason"]}

    def run(mode):
        return predict(q, base, prior, model, mode, plan=plan)

    baseline = run("baseline")
    joint = run("joint") if p in SUPPORTED else baseline
    predicted = dict.fromkeys(MODES, baseline["time_us"])
    if p in SUPPORTED:
        predicted.update({k: run(k)["time_us"] for k in ("complete", "tail", "local")})
        predicted["joint"] = joint["time_us"]
    obs = stage_measurements(row["cuda_traces"], q["boundary"])
    stages = joint["routes"][0]["stages"]
    projections = [s for s in stages if "tile" in s]
    if name in ("local", "flow_local", "previous_local"):
        item["error_us"] = residuals(row, joint)
    return item | {
        "predicted": predicted,
        "params": joint["parameter_counts"]["total_with_shared_profile"],
        "signature": digest([s["kernel"] for s in stages]),
        "issued": digest([(s["clusters"], s["tensor_instructions"]) for s in projections]),
        "tile": projections[0]["tile"][0],
        "masked": bool(projections[0]["mask_steps_per_slot"]),
        "projections": {
            k: [obs[k], baseline["stages_us"][k], joint["stages_us"][k]] for k in ("w13", "w2")
        },
    }


def summary(rows, limits, minimum):
    valid = [x for x in rows if "predicted" in x]

    def latency(group, mode):
        return metrics([(x["measured"], x["predicted"][mode]) for x in group])

    result = {
        "expected": len(rows),
        "supported": len(valid),
        "unsupported": dict(Counter(x["reason"] for x in rows if "reason" in x)),
        "latency": {k: latency(valid, k) for k in MODES},
        "limits": limits,
    }
    for mode, key in (("baseline", "baseline_pass"), ("joint", "meets_latency")):
        stat = result["latency"][mode]
        result[key] = (
            len(valid) == len(rows) >= minimum
            and stat["p50_pct"] < limits[0]
            and stat["p90_pct"] < limits[1]
        )
    if not valid:
        return result
    result.update(
        parameter_counts=sorted({x["params"] for x in valid}),
        worst=max(valid, key=lambda x: abs(x["predicted"]["joint"] / x["measured"] - 1)),
        projections={
            stage: {
                k: metrics([(x["projections"][stage][0], x["projections"][stage][i]) for x in valid])
                for i, k in enumerate(("baseline", "joint"), 1)
            }
            for stage in ("w13", "w2")
        },
        buckets={},
    )
    for key in ("E", "tokens", "distribution", "tile", "masked"):
        subsets = defaultdict(list)
        for x in valid:
            subsets[str(x[key])].append(x)
        result["buckets"][key] = {label: latency(group, "joint") for label, group in subsets.items()}
    if "error_us" in valid[0]:

        def breakdown(rows):
            return {
                "count": len(rows),
                "median_us": {k: median(x["error_us"][k] for x in rows) for k in valid[0]["error_us"]}
                if rows
                else {},
            }

        result["signed_errors"] = {
            "all": breakdown(valid),
            "above_p90_limit": breakdown(
                [x for x in valid if 100 * abs(x["predicted"]["joint"] / x["measured"] - 1) > limits[1]]
            ),
        }
    return result


def directions(rows, policy, tail):
    groups = defaultdict(dict)
    for x in rows:
        key = (x["h"], x["i"], x["E"], x["distribution"].split("_")[0] if tail else x["tokens"])
        groups[key][x["rows"] if tail else x["distribution"]] = x
    pairs = []
    for group in groups.values():
        for a, b in policy["pairs"] if tail else [("skewed", "balanced")]:
            if a not in group or b not in group:
                continue
            x, y = group[a], group[b]
            threshold = max(
                policy["absolute_us"],
                policy["fraction"] * (x["measured"] + y["measured"]) / 2,
                policy["mad_factor"] * max(x["mad"], y["mad"]),
            )
            delta = x["measured"] - y["measured"]
            pair = {"ids": [x["id"], y["id"]], "delta_us": delta, "threshold_us": threshold}
            if (
                "reason" in x
                or "reason" in y
                or x["signature"] != y["signature"]
                or (tail and x["issued"] != y["issued"])
            ):
                pairs.append(pair | {"status": "unmatched"})
            else:
                pairs.append(
                    pair
                    | {
                        "status": "noise" if abs(delta) <= threshold else "resolved",
                        "predicted": {k: x["predicted"][k] - y["predicted"][k] for k in MODES},
                    }
                )
    valid = [x for x in pairs if x["status"] == "resolved"]
    correct = {k: sum(x["delta_us"] * x["predicted"][k] > 0 for x in valid) for k in MODES}
    return {
        "pairs": pairs,
        "status": dict(Counter(x["status"] for x in pairs)),
        "denominator": len(valid),
        "positive": sum(x["delta_us"] > 0 for x in valid),
        "correct": correct,
        "passes": bool(valid and correct["joint"] * 100 >= len(valid) * policy["minimum_pct"]),
    }


def counters(probes):
    lookup = {x["case"]["id"]: x for x in probes}
    observations = extract_counters(read_rows(RAW / "counters.jsonl"), RAW / "counters.csv")
    checks = []
    for case, record in zip(cases("counters"), observations, strict=True):
        row = lookup[case["id"]]
        if record["case"] != case or any(row[k] != record[k] for k in ("histograms", "route")):
            raise ValueError("counter pair mismatch")
        result = predict(spec(row), *models())
        projections = [s for s in result["routes"][0]["stages"] if "tile" in s]
        for s, obs in zip(projections, record["projections"], strict=True):
            values = obs["metrics"]
            if obs["symbol"] != s["kernel"] or values[METRICS[2]] != s["tensor_instructions"]:
                raise ValueError("counter signature or instruction mismatch")
            checks.append(
                {
                    "id": case["id"],
                    "stage": s["stage"],
                    "rows": row["histograms"][0][0],
                    "E": case["num_experts"],
                    "estimated": s["sector_read_bytes"],
                    "observed": 32 * values[METRICS[1]],
                    "metrics": values,
                }
            )
    return {
        "matches": len(checks),
        "sector_error": scores([x["observed"] for x in checks], [x["estimated"] for x in checks]),
        "rows": checks,
    }


def residuals(row, out):
    """Signed terms add back to the Graph prediction error on each record."""
    (trace,) = row["cuda_traces"]
    (route,) = out["routes"]
    span = max(e["start_us"] + e["duration_us"] for e in trace) - min(e["start_us"] for e in trace)
    terms = Counter()
    for s, e in zip(route["stages"], trace, strict=True):
        terms[s["stage"] if "tile" in s else "auxiliary"] += s["time_us"] - e["duration_us"]
    terms["edges"] = out["time_us"] - span - sum(terms.values())
    terms["boundary"] = span - row["median_us"]
    return dict(terms)


def timing(probes):
    def times(record):
        return {
            f"{side}_{n}": median(record[str(n)][side])
            for n in (1, 4, 16)
            for side in ("inside", "outside")
        }

    result = {k: times(v) for k, v in json.loads((RAW / "events.json").read_text()).items()}
    groups = defaultdict(list)
    for r in probes:
        if "events" not in r:
            continue
        out = predict(spec(r), *models())
        error = residuals(r, out)
        span = r["median_us"] + error["boundary"]
        groups[out["precision"]].append(
            times(r["events"])
            | {
                "single": r["median_us"],
                "span": span,
                "graph_minus_span": r["median_us"] - span,
                "projection_error": error["w13"] + error["w2"],
                "auxiliary_error": error["auxiliary"],
                "edge_error": error["edges"],
                "prediction": out["time_us"],
            }
        )
    for p, group in groups.items():
        result[p] = {
            "count": len(group),
            "median_us": {k: median(x[k] for x in group) for k in group[0]},
            "errors": {
                k: metrics([(x[k], x["prediction"]) for x in group])
                for k in ("single", "inside_1", "inside_4", "inside_16", "span")
            },
        }
    return result


def validate(path=MANIFEST, jobs=4):
    if jobs < 1:
        raise ValueError("jobs must be positive")
    manifest = check(path)
    models.cache_clear()
    probes = read_rows(RAW / "probes.jsonl")
    report = {
        "scope": SCOPE,
        "status": "diagnostic",
        "profile_hash": digest(models()[2]),
        "counters": counters(probes),
        "timing": timing(probes),
        "results": {},
        "gates": {},
        "directions": {},
    }
    groups = defaultdict(list)
    if jobs == 1:
        scored = list(map(score, tasks()))
    else:
        with ProcessPoolExecutor(max_workers=min(16, jobs)) as pool:
            scored = list(pool.map(score, tasks(), chunksize=32))
    for x in scored:
        groups[x["split"], x["precision"]].append(x)
    for (split, p), rows in groups.items():
        minimum = manifest["minimum_blind"] if split in SPLITS else 1
        report["results"].setdefault(split, {})[p] = summary(rows, manifest["limits"][p], minimum)
        if split in SPLITS:
            report["directions"].setdefault(split, {})[p] = directions(
                rows, manifest["direction"], split == "tail"
            )
    report["flow_local_timing"] = timing_audit([x for x in scored if x["split"] == "flow_local"])
    previous = json.loads(FLOW_MANIFEST.read_text())["direction"]
    report["directions"]["flow_direction"] = {}
    for p in ("nvfp4", "mxfp4_mxfp8"):
        report["directions"]["flow_direction"][p] = directions(groups["flow_direction", p], previous, True)
    report["fresh_latency"] = {
        mode: metrics(
            [
                (x["measured"], x["predicted"][mode])
                for x in scored
                if x["split"] in SPLITS and "predicted" in x
            ]
        )
        for mode in MODES
    }
    for p in manifest["limits"]:
        failed = [k for k, v in report["results"].items() if p in v and not v[p]["meets_latency"]]
        report["gates"][p] = {
            "failed_latency": failed,
            "regressions": [s for s in failed if report["results"][s][p]["baseline_pass"]],
            "failed_direction": [
                k for k, v in report["directions"].items() if p in v and not v[p]["passes"]
            ],
            "default_changed": False,
        }
    report["probe_holdout"] = {
        p: summary(
            [
                score(("probe", x))
                for x in probes
                if x["case"]["precision"] == p
                and (x["case"]["hidden_size"], x["case"]["inter_size"]) == PROBES[-1]
            ],
            manifest["limits"][p],
            1,
        )
        for p in SUPPORTED
    }
    return report


if __name__ == "__main__":
    result = validate(jobs=8)
    (REPORT / "validation.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(result["gates"])
