"""Same-shape Graph replay, post-freeze ablations and counter evidence."""

import json
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import cache
from statistics import median

from moe_sim.analysis import scores
from moe_sim.analysis.archive_replay import metrics, stage_measurements
from moe_sim.calibration import read_rows
from moe_sim.calibration.counters import METRICS, extract_counters
from moe_sim.diagnostics.precision import production_profile
from moe_sim.engine.flow import SCOPE, VARIANTS, predict
from moe_sim.engine.precision_catalog import replay
from moe_sim.ir import digest
from moe_sim.microarch import file_digest

from .flow_design import DTYPES, MANIFEST, PROFILE, RAW, REPORT, cases
from .flow_freeze import SPLITS, check
from .precision_profile import spec
from .precision_report import observations

MODES = (*VARIANTS, "no_drain")


@cache
def profiles():
    model = json.loads(PROFILE.read_text())
    (zero,) = [
        r for r in json.loads((REPORT / "calibration.json").read_text()) if r["drain_us_per_byte"] == 0
    ]
    return production_profile(), model, model | {"rates": zero["rates"], "drain_us_per_byte": 0.0}


def sources():
    for name in SPLITS:
        for row in read_rows(RAW / (name + ".jsonl")):
            yield name, row
    for name, row in observations():
        if name != "initial_mx":
            yield ("previous_" + name if name in SPLITS else name), row


def score(task):
    name, row = task
    base, model, zero = profiles()
    request = spec(row)
    c = request["case"]
    baseline = replay(request, base)
    item = {
        "split": name,
        "precision": c["precision"],
        "id": c.get("id", digest([c, row["histograms"]])[:20]),
        "E": c["num_experts"],
        "tokens": c["num_tokens"],
        "h": c["hidden_size"],
        "i": c["inter_size"],
        "distribution": c.get("distribution"),
        "boundary": request["boundary"],
        "measured": row["median_us"],
    }
    if baseline["time_us"] is None:
        return item | {"reason": baseline["reason"]}
    predicted = {}
    for mode in MODES:
        out = predict(
            request,
            base,
            zero if mode == "no_drain" else model,
            "joint" if mode == "no_drain" else mode,
            plan=baseline,
        )
        predicted[mode] = out["time_us"]
        if mode == "joint":
            measured = stage_measurements(row["cuda_traces"], request["boundary"])
            item.update(
                params=out["parameter_counts"]["total_with_shared_profile"],
                projections={
                    k: [measured[k], baseline["stages_us"][k], out["stages_us"][k]] for k in ("w13", "w2")
                },
            )
    stages = baseline["routes"][0]["stages"]
    item["signature"] = digest([[s["stage"], s["kernel"]] for s in stages])[:16]
    if name in ("direction", "blind", "local"):
        item["mad"] = median(abs(v - row["median_us"]) for v in row["samples_us"])
    if name == "direction":
        item["projection_pair"] = digest(
            [[s["kernel"], s["clusters"], s["tensor_instructions"]] for s in stages if "tile" in s]
        )
        item["rows"] = row["histograms"][0][0]
    return item | {"predicted": predicted}


def summary(group, limits, minimum):
    paired = [r for r in group if "predicted" in r]

    def stats(rows, k):
        return metrics([(r["measured"], r["predicted"][k]) for r in rows])

    result = {
        "expected": len(group),
        "measured": len(group),
        "supported": len(paired),
        "unsupported": dict(Counter(r["reason"] for r in group if "reason" in r)),
        "latency": {k: stats(paired, k) for k in MODES},
        "limits": limits,
    }

    def passes(m):
        return bool(
            m
            and m["p50_pct"] < limits[0]
            and m["p90_pct"] < limits[1]
            and len(paired) == len(group)
            and len(paired) >= minimum
        )

    result["meets_latency"] = passes(result["latency"]["joint"])
    result["baseline_pass"] = passes(result["latency"]["baseline"])
    if not paired:
        return result
    result["parameter_counts"] = sorted({r["params"] for r in paired})
    result["worst"] = max(paired, key=lambda r: abs(r["predicted"]["joint"] / r["measured"] - 1))
    result["projections"] = {
        stage: {
            mode: metrics([(r["projections"][stage][0], r["projections"][stage][i]) for r in paired])
            for mode, i in (("baseline", 1), ("joint", 2))
        }
        for stage in ("w13", "w2")
    }
    result["buckets"] = {}
    for key in ("E", "tokens", "distribution", "signature", "boundary"):
        buckets = defaultdict(list)
        for r in paired:
            buckets[str(r[key])].append(r)
        result["buckets"][key] = {label: stats(items, "joint") for label, items in sorted(buckets.items())}
    return result


def directions(rows, policy):
    # A shorter tail and a full tile must execute the same kernel sequence
    # and issue identical Tensor instructions. Noise thresholds use Graph MAD.
    groups = defaultdict(dict)
    for r in rows:
        if "predicted" in r:
            key = (r["h"], r["i"], r["E"], r["distribution"].split("_")[0])
            groups[key][r["rows"]] = r
    results = []
    for group in groups.values():
        for a, b in policy["pairs"]:
            if a not in group or b not in group:
                continue
            x, y = group[a], group[b]
            delta = x["measured"] - y["measured"]
            threshold = max(
                policy["absolute_us"],
                policy["fraction"] * (x["measured"] + y["measured"]) / 2,
                policy["mad_factor"] * max(x["mad"], y["mad"]),
            )
            matched = x["signature"] == y["signature"] and x["projection_pair"] == y["projection_pair"]
            status = "unmatched" if not matched else "noise" if abs(delta) <= threshold else "resolved"
            results.append(
                {
                    "ids": [x["id"], y["id"]],
                    "rows": [a, b],
                    "status": status,
                    "delta_us": delta,
                    "threshold_us": threshold,
                    "model_delta_us": {k: x["predicted"][k] - y["predicted"][k] for k in MODES},
                }
            )
    usable = [r for r in results if r["status"] == "resolved"]
    correct = {k: sum(r["delta_us"] * r["model_delta_us"][k] > 0 for r in usable) for k in MODES}
    return {
        "candidate_pairs": len(results),
        "status": dict(Counter(r["status"] for r in results)),
        "short_slower": sum(r["delta_us"] > 0 for r in usable),
        "correct": correct,
        "denominator": len(usable),
        "passes": bool(usable and correct["joint"] * 100 >= policy["minimum_pct"] * len(usable)),
        "pairs": results,
    }


def counters():
    rows = read_rows(RAW / "counters.jsonl")
    raw = extract_counters(rows, RAW / "counters.csv")
    lookup = {r["case"]["id"]: r for r in read_rows(RAW / "probes.jsonl")}
    base, model, _ = profiles()
    checks = []
    for c, record in zip(cases("counters"), raw, strict=True):
        r = lookup[c["id"]]
        if record["case"] != c or r["route"] != record["route"] or r["histograms"] != record["histograms"]:
            raise ValueError("unpaired NCU sample")
        out = predict(spec(r), base, model)
        stages = [s for s in out["routes"][0]["stages"] if "tile" in s]
        for s, obs in zip(stages, record["projections"], strict=True):
            q = obs["metrics"]
            if obs["symbol"] != s["kernel"] or s["tensor_instructions"] != q[METRICS[2]]:
                raise ValueError("unverified projection")
            checks.append(
                {
                    "id": c["id"],
                    "stage": s["stage"],
                    "precision": c["precision"],
                    "signature": s["kernel"],
                    "instructions": s["tensor_instructions"],
                    "clusters": s["clusters"],
                    "slots": s["cluster_slots"],
                    "logical_input_bytes": s["logical_input_bytes"],
                    "requested_bytes": s["requested_l2_read_bytes"],
                    "sector_estimate": s["sector_read_bytes"],
                    "sector_observed": q[METRICS[1]] * 32,
                    "weight_hbm_estimate": s["hbm_weight_bytes"],
                    "metrics": q,
                }
            )

    def errors(k):
        return scores([s["sector_observed"] for s in checks], [s[k] for s in checks])

    return {
        "matches": len(checks),
        "requested_vs_sectors": errors("requested_bytes"),
        "estimated_vs_sectors": errors("sector_estimate"),
        "rows": checks,
    }


def redistribution(rows, policy):
    # Exploratory intervention: same shape, tokens, boundary and symbols.
    # Cluster counts may change because the expert histogram is the treatment.
    groups = defaultdict(dict)
    for r in rows:
        groups[r["h"], r["i"], r["E"], r["tokens"]][r["distribution"]] = r
    counts = Counter()
    for v in groups.values():
        a, b = v["balanced"], v["skewed"]
        if "reason" in a or "reason" in b or a["signature"] != b["signature"]:
            counts["unmatched"] += 1
            continue
        delta = b["measured"] - a["measured"]
        threshold = max(
            policy["absolute_us"],
            policy["fraction"] * (a["measured"] + b["measured"]) / 2,
            policy["mad_factor"] * max(a["mad"], b["mad"]),
        )
        if abs(delta) <= threshold:
            counts["noise"] += 1
            continue
        counts["resolved"] += 1
        for mode in ("baseline", "joint"):
            counts[mode] += int(delta * (b["predicted"][mode] - a["predicted"][mode]) > 0)
    return dict(counts)


def timing_audit(items):
    path = RAW / "timing.jsonl"
    by_p = defaultdict(list)
    for r, record in zip(items, read_rows(path), strict=True):
        if record["id"] != r["id"] or any(
            len(q) != 18 or min(q) <= 0 for q in record["samples_us"].values()
        ):
            raise ValueError("timing audit mismatch")
        times = {k: median(v) for k, v in record["samples_us"].items()}
        by_p[r["precision"]].append(
            times
            | {
                "original": r["measured"],
                "trace": record["span_us"],
                "predicted": r["predicted"]["joint"],
                "graph_minus_span": times["internal_1"] - record["span_us"],
            }
        )
    return {
        "sha256": file_digest(path),
        "latency": {
            p: {
                key: metrics([(x[key], x["predicted"]) for x in rows])
                for key in ("original", "external", "internal_1", "internal_4", "trace")
            }
            for p, rows in by_p.items()
        },
        "median_us": {
            p: {key: median(x[key] for x in rows) for key in rows[0]} for p, rows in by_p.items()
        },
    }


def validate(path=MANIFEST, jobs=4):
    if jobs < 1:
        raise ValueError("jobs must be positive")
    manifest = check(path)
    profiles.cache_clear()
    if jobs == 1:
        scored = list(map(score, sources()))
    else:
        with ProcessPoolExecutor(max_workers=min(16, jobs)) as pool:
            scored = list(pool.map(score, sources(), chunksize=32))
    groups = defaultdict(list)
    for r in scored:
        groups[r["split"], r["precision"]].append(r)
    report = {
        "scope": SCOPE,
        "profile_hash": digest(profiles()[1]),
        "status": "diagnostic",
        "results": {},
        "directions": {},
        "gates": {},
        "counters": counters(),
    }
    for (split, p), rows in groups.items():
        minimum = manifest["minimum_blind"] if split == "blind" else 1
        report["results"].setdefault(split, {})[p] = summary(rows, manifest["limits"][p], minimum)
        if split == "direction":
            report["directions"][p] = directions(rows, manifest["direction"])
    report["timing_diagnostic"] = timing_audit([r for r in scored if r["split"] == "local"])
    report["exploratory_redistribution"] = {
        p: redistribution(
            [r for r in scored if r["precision"] == p and r["split"] in ("local", "blind")],
            manifest["direction"],
        )
        for p in DTYPES
    }
    for p in DTYPES:
        failed = [k for k, g in report["results"].items() if p in g and not g[p]["meets_latency"]]
        report["gates"][p] = {
            "failed_latency": failed,
            "regressions": [k for k in failed if report["results"][k][p]["baseline_pass"]],
            "direction_pass": report["directions"].get(p, {}).get("passes"),
            "default_changed": False,
        }
    return report


if __name__ == "__main__":
    result = validate(jobs=8)
    (REPORT / "validation.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(result["gates"])
