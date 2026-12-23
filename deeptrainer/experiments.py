"""Bounded local sweeps. Content identifies a trial, never its position in a view."""
import csv
import itertools
import json
import math
import random
import statistics
import time
import uuid
from collections import defaultdict
from pathlib import Path

from .common import atomic_json, digest, file_sha, fixture, guard


def read_prompts(path, limit=4 << 20):
    path = Path(path)
    guard(path.stat().st_size, limit)
    with path.open(encoding="utf-8-sig", newline="") as src:
        if path.suffix.lower() == ".csv":
            return list(csv.DictReader(src))
        if path.suffix.lower() == ".jsonl":
            return [json.loads(line) for line in src if line.strip()]
    raise ValueError("Use a CSV or JSONL dataset")


def split_report(rows):
    seen = defaultdict(list)
    for row in rows:
        # Equal source IDs OR equal text across splits indicate possible reuse.
        seen[("text", row["text"])].append(row)
        if row.get("source"):
            seen[("source", row["source"])].append(row)
    overlap = set()
    for group in seen.values():
        if len({r.get("split", "discovery") for r in group}) > 1:
            overlap.update(r["id"] for r in group)
    held_out = [r["id"] for r in rows if r.get("split") in ("validation", "test", "held_out")
                and r["id"] not in overlap]
    return {"overlap": sorted(overlap), "held_out": held_out,
            "scope": "eligible held-out subset" if held_out else "exploratory only"}


def paired_statistics(pairs, *, independent_unit="prompt", seed=7, confidence=.95, samples=1000):
    """Average repeats within each independent unit, then resample complete units."""
    if not 0 < confidence < 1 or not 1 <= samples <= 10000:
        raise ValueError("Invalid bootstrap interval settings")
    groups = defaultdict(list)
    changes = []
    for row in pairs:
        a, b = row["baseline"], row["score"]
        delta = None if a is None or b is None else b - a
        changes.append(delta)
        if delta is not None:
            if not math.isfinite(delta):
                raise ValueError("Invalid measurement")
            groups[row[independent_unit]].append(delta)
    values = [statistics.fmean(groups[k]) for k in sorted(groups)]
    n = len(values)
    interval = None
    if n:
        rng = random.Random(seed)
        draws = sorted(statistics.fmean(rng.choices(values, k=n)) for _ in range(samples))
        lower = int(samples * (1 - confidence) * .5)
        interval = [draws[lower], draws[-1 - lower]]
    return {"mean": statistics.fmean(values) if n else None, "changes": changes,
            "complete": len(changes) - changes.count(None), "total": len(changes),
            "missing": changes.count(None), "independent_unit": independent_unit, "units": n,
            "interval": interval, "confidence": confidence, "samples": samples, "seed": seed}


def _integer(value, name, minimum=1):
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


def _nonnegative(value, name):
    if type(value) not in (int, float) or value < 0 or not math.isfinite(value):
        raise ValueError(f"Invalid {name}")
    return value


def _prepare(params, ctx):
    rows = (read_prompts(params["dataset"], min(ctx.memory, 4 << 20)) if params.get("dataset")
            else params.get("prompts", fixture("CHANNEL")))
    exclude = set(params.get("exclude", []))
    excluded, included, ids = [], [], set()
    for i, item in enumerate(rows):
        if not isinstance(item, dict):
            raise ValueError("Expected a prompt object")
        row = {"split": "discovery", **item, "id": str(item.get("id", i))}
        if row["id"] in ids:
            raise ValueError("Duplicate prompt ID")
        ids.add(row["id"])
        if row["id"] in exclude or not isinstance(row.get("text"), str) or not row["text"]:
            excluded.append({"id": row["id"], "reason": "excluded" if row["id"] in exclude else "empty"})
        else:
            included.append(row)
    included.sort(key=lambda r: r["id"])
    if not included:
        raise ValueError("No included prompts")
    if params.get("network") or params.get("paid") or params.get("remote"):
        raise ValueError("Remote cost unknown. Only local CPU execution is supported.")
    if params.get("concurrency", 1) != 1:
        raise ValueError("This worker supports one trial at a time")
    model_paths = params.get("models", [params.get("model", "")])
    if not model_paths or not isinstance(model_paths, list):
        raise ValueError("Select at least one checkpoint")
    models = {}
    for path in model_paths:
        if path:
            from .models import inspect_model
            metadata = inspect_model(path, ctx)
            if not metadata["capabilities"]["text"]:
                raise ValueError("Select a local text-capable Pythia model")
            revision = metadata["revision"]
            guard(metadata["bytes"], ctx.memory)
            from .real import tokenizer as load_tokenizer
            tokenizer = load_tokenizer(path)
            limit = metadata["config"]["max_positions"]
            for row in included:
                if len(tokenizer.encode(row["text"]).ids) + max(len(tokenizer.encode(c, add_special_tokens=False).ids) for c in (" 3", " 7")) - 1 > limit:
                    raise ValueError(f"Context overflow for {row['id']}")
        else:
            revision = digest(fixture("ROUTE"))
            if any(r.get("recipient", r["id"]) not in ("A", "B") for r in included):
                raise ValueError("ROUTE requires recipient A or B on each prompt")
        if revision in models:
            raise ValueError("Duplicate model revision")
        models[revision] = path
    analytic = list(models.values()) == [""]
    if not analytic and "" in models.values():
        raise ValueError("Keep analytic controls separate from text models")
    hooks = ["head_output"] if analytic else []
    if set(params.get("hooks", [])) - set(hooks):
        raise ValueError("Unsupported hook")
    factors = dict(params.get("factors", {}))
    factors.setdefault("strength", params.get("strengths", [0, .5, 1] if analytic else [0]))
    factors.setdefault("seed", params.get("seeds", [7, 11] if analytic else [7]))
    factors.setdefault("head", [0])
    factors["revision"] = sorted(models)
    if set(factors) - {"strength", "seed", "head", "revision"}:
        raise ValueError("Unsupported factor")
    for key, values in factors.items():
        if not isinstance(values, list) or not values or len(set(values)) != len(values):
            raise ValueError(f"Supply distinct values for {key}")
    for value in factors["seed"]:
        _integer(value, "seed", 0)
    for value in factors["strength"]:
        if not math.isfinite(value):
            raise ValueError("Nonfinite strength")
    if any(type(head) is not int or head not in (0, 1) for head in factors["head"]):
        raise ValueError("ROUTE exposes only heads 0 and 1")
    controls = params.get("controls", ["identity", "other_head", "reverse"] if analytic else [])
    if len(set(controls)) != len(controls) or set(controls) - {"identity", "other_head", "reverse"}:
        raise ValueError("Invalid control")
    if not analytic and (controls or factors["strength"] != [0] or factors["head"] != [0]):
        raise ValueError("Text checkpoint profile supports observational comparisons only")
    repeats = _integer(params.get("repeats", 1), "repeats")
    available = math.prod(map(len, factors.values()))
    count = _integer(params.get("sample", available), "sample")
    primary_count = count * len(included) * repeats
    attempts = primary_count * (1 + len(controls))
    if count > available or available > 100000 or attempts > 10000:
        raise ValueError("Grid exceeds limits or sample exceeds grid size")
    guard(attempts * 4096, ctx.memory)
    cap = _integer(params.get("trial_cap", 10000), "trial cap")
    if attempts > cap:
        raise ValueError(f"Trial cap {cap} exceeded by {attempts} trials including controls")
    projection = {"trials": attempts, "cost": 0, "bytes": attempts * 4096 + len(json.dumps(included).encode()) * 3,
                  "seconds": None}
    if "seconds_per_trial" in params:
        projection["seconds"] = attempts * _nonnegative(params["seconds_per_trial"], "seconds per trial")
    limits = {"bytes": ctx.disk, **params.get("limits", {})}
    limits["bytes"] = min(ctx.disk, limits["bytes"])
    for key, limit in limits.items():
        _nonnegative(limit, key)
        if projection.get(key) is None or projection[key] > limit:
            raise ValueError(f"Unknown or excessive {key} for configured ceiling")
    stats = {"seed": 7, "confidence": .95, "samples": 1000, "independent_unit": "prompt",
             **params.get("statistics", {})}
    if stats["independent_unit"] not in ("prompt", "source"):
        raise ValueError("Use prompt or source as the independent unit")
    if stats["independent_unit"] == "source" and any(not r.get("source") for r in included):
        raise ValueError("Every prompt requires an independent source ID")
    paired_statistics([], **stats)
    spec = {"statistics": stats, "schema": "DEEPTRAINER.experiment/1.0", "prompts": included, "factors": factors,
            "sample": count, "sample_seed": params.get("sample_seed", 7), "repeats": repeats,
            "controls": controls, "trial_cap": cap, "limits": params.get("limits", {}),
            "hypothesis": params.get("hypothesis", "Does the ordered candidate margin increase?"),
            "direction": params.get("direction", "higher"), "comparisons": params.get("comparisons", ["paired"]),
            "multiplicity": params.get("multiplicity", "exploratory, no significance claims"),
            "parent": params.get("parent"), "worker": "ROUTE/1" if analytic else "Pythia/1",
            "precision": "fp64" if analytic else "fp32", "device": "cpu", "decoding": "teacher-forced",
            "capture": [], "hooks": hooks, "metric": "logit_margin", "candidate_order": [" 3", " 7"]}
    if "seconds_per_trial" in params:
        spec["seconds_per_trial"] = params["seconds_per_trial"]
    if not spec["hypothesis"] or not spec["multiplicity"] or spec["direction"] not in ("higher", "lower"):
        raise ValueError("Specify hypothesis, metric direction and multiplicity policy")
    plan_id = digest(spec)
    keys = sorted(factors)
    selected = set(random.Random(spec["sample_seed"]).sample(range(available), count))
    trials = []
    for index, values in enumerate(itertools.product(*(factors[k] for k in keys))):
        if index not in selected:
            continue
        for row, repeat, role in itertools.product(included, range(repeats), ["primary", *controls]):
            trial = dict(zip(keys, values), prompt=row["id"], repeat=repeat, role=role,
                         input=digest(row["text"]), target=digest(row.get("target")), plan=plan_id)
            trials.append({"key": digest(trial), **trial})
    trials.sort(key=lambda t: t["role"] != "primary")
    return ({"plan": spec, "digest": plan_id, "excluded": excluded, "projection": projection,
             "splits": split_report(included), "primary_count": primary_count,
             "control_count": attempts - primary_count}, trials, models)


def preview(params, ctx):
    report, trials, _ = _prepare(params, ctx)
    report["preview"] = trials[:20]
    return report


def _evaluate(trial, row, model, ctx):
    if model:
        from .real import channel
        result = channel({"model": model, "prompts": [row]}, ctx)
        if result["revision"] != trial["revision"]:
            raise ValueError("Checkpoint changed since preflight")
        return {"score": result["observations"][0]["margin"], "baseline": None}
    data = fixture("ROUTE")
    recipient = row.get("recipient", row["id"])
    a, b = data["head_A"], data["head_B"]
    source, target = (a, b) if recipient == "B" else (b, a)
    head = trial["head"]
    if trial["role"] == "reverse":
        source, target = target, source
    elif trial["role"] == "identity":
        source = target
    elif trial["role"] == "other_head":
        head = 1 - head
    patched = target.copy()
    patched[head] += trial["strength"] * (source[head] - target[head])

    def margin(heads):
        return sum(value * (x - y) for value, (x, y) in zip(heads, data["output_projection"]))

    return {"score": margin(patched), "baseline": margin(target)}


def _read_json(path, limit):
    guard(path.stat().st_size, limit)
    return json.loads(path.read_text(encoding="utf-8"))


def _checkpoint(path, plan_id, attempts, limit):
    data = {"plan": plan_id, "attempts": attempts}
    payload = {**data, "checksum": digest(data)}
    guard(len(json.dumps(payload).encode()), limit)
    atomic_json(path, payload)


def _export(report, trials, attempts, work, redactions):
    if set(redactions) - {"prompts", "targets", "hypothesis"}:
        raise ValueError("Unknown redaction")
    omitted = sorted(set(redactions))
    spec = json.loads(json.dumps(report["plan"]))
    if "prompts" in omitted:
        spec.pop("prompts")
    if "targets" in omitted:
        for row in spec.get("prompts", []):
            row.pop("alternative", None)
            row.pop("target", None)
    if "hypothesis" in omitted:
        spec.pop("hypothesis")
    # Keep all user-provided fields out of tabular cells and Markdown directives.
    atomic_json(work / "plan.json", spec)
    scores = {a["key"]: a["score"] for a in attempts if a["state"] == "succeeded"}
    atomic_json(work / "scores.json", scores)
    with (work / "results.csv").open("w", newline="", encoding="utf-8") as out:
        writer = csv.writer(out)
        writer.writerow(["trial", "role", "repeat", "head", "strength", "seed", "revision", "logit_margin"])
        for t in trials:
            writer.writerow([t[k] for k in ("key", "role", "repeat", "head", "strength", "seed", "revision")]
                            + [scores.get(t["key"])])
    replayable = not omitted and spec["worker"] == "ROUTE/1" and len(scores) == len(trials)
    manifest = {"plan": report["digest"], "worker": spec["worker"], "omitted": omitted,
                "replayable": replayable, "revisions": spec["factors"]["revision"],
                "files": {name: file_sha(work / name) for name in ["plan.json", "scores.json", "results.csv"]}}
    atomic_json(work / "manifest.json", manifest)
    instructions = ("Run replay_experiment with this folder as bundle." if replayable else
                    "Full replay unavailable. Check omissions, incomplete trials and external model dependencies.")
    question = json.dumps(spec.get("hypothesis", "redacted"), ensure_ascii=True).replace("<", "&lt;")
    safe_rows = "".join("    " + json.dumps(r, ensure_ascii=True).replace("<", "&lt;") + "\n"
                        for r in spec.get("prompts", []))
    (work / "report.md").write_text(
        f"# Candidate margin study\n\n    {question}\n\n{len(scores)} of {len(trials)} measurements available. "
        f"Candidate 3 minus candidate 7 in logit units.\n\n{instructions}\n\n"
        f"## Prompt records (quoted data)\n\n{safe_rows}", encoding="utf-8")
    return manifest


def experiment(params, ctx):
    if set(params.get("redact", [])) - {"prompts", "targets", "hypothesis"}:
        raise ValueError("Unknown redaction")
    report, trials, models = _prepare(params, ctx)
    plan_id = report["digest"]
    prompts = {r["id"]: r for r in report["plan"]["prompts"]}
    ledger = ctx.work / "ledger.json"
    attempts = []
    if params.get("resume"):
        old = _read_json(Path(params["resume"]), ctx.memory)
        if old.pop("checksum") != digest(old) or old["plan"] != plan_id:
            raise ValueError("Changed plan or damaged attempt history")
        attempts = old["attempts"]
        valid = {t["key"] for t in trials}
        previous = {}
        for a in attempts:
            old = previous.get(a["key"])
            if (a["key"] not in valid or a.get("previous") != (old["id"] if old else None)
                    or a["state"] not in ("failed", "succeeded") or old and old["state"] == "succeeded"
                    or a["state"] == "succeeded" and not math.isfinite(a["score"])):
                raise ValueError("Invalid attempt history")
            previous[a["key"]] = a
    by_key = {a["key"]: a for a in attempts}
    first = len(attempts)
    limit = _integer(params.get("run_limit", len(trials)), "run limit")
    start = time.monotonic()
    for trial in trials:
        ctx.check()
        key = trial["key"]
        prior = by_key.get(key)
        if prior and (prior["state"] == "succeeded" or not params.get("retry_failed")):
            continue
        if len(attempts) - first >= limit or time.monotonic() - start >= report["plan"]["limits"].get("seconds", math.inf):
            break
        if params.get("pause_between") and len(attempts) > first:
            ctx.pause({"completed": len(by_key), "next_trial": key})
        ctx.check()
        attempt = {"id": uuid.uuid4().hex, "key": key, "previous": prior["id"] if prior else None}
        try:
            measured = _evaluate(trial, prompts[trial["prompt"]], models[trial["revision"]], ctx)
            if not math.isfinite(measured["score"]):
                raise ArithmeticError("Nonfinite score")
            attempt.update(state="succeeded", **measured)
        except (ValueError, ArithmeticError, OSError, RuntimeError) as exc:
            ctx.check()
            attempt.update(state="failed", reason=str(exc)[:500])
        attempts.append(attempt)
        by_key[key] = attempt
        _checkpoint(ledger, plan_id, attempts, ctx.disk)
        ctx.progress(len(by_key) / len(trials), f"{len(by_key)} of {len(trials)} trials attempted")
    main = trials[:report["primary_count"]]
    keys = {t["key"] for t in main}
    pairs = [{**t, "baseline": by_key.get(t["key"], {}).get("baseline"),
              "score": by_key.get(t["key"], {}).get("score")} for t in main]
    for row in pairs:
        row["source"] = prompts[row["prompt"]].get("source")
    metrics = paired_statistics(pairs, **report["plan"]["statistics"])
    if len(metrics["changes"]) > 100:
        metrics["changes"] = metrics["changes"][:100]
        metrics["truncated"] = True
    export = _export(report, trials, attempts, ctx.work, params.get("redact", []))
    report.pop("plan")
    return {**report, "ledger": "ledger.json", "manifest": export, "unit": "logit margin",
            "primary_attempts": sum(a["key"] in keys for a in attempts),
            "pending_primary": sum(t["key"] not in by_key for t in main),
            "failures": sum(a["state"] == "failed" for a in by_key.values()),
            "attempts": len(attempts), "statistics": metrics, "observations": [
                {**t, **by_key.get(t["key"], {"state": "pending"})} for t in trials[:32]]}


def replay(params, ctx):
    bundle = Path(params["bundle"]).resolve()
    for name in ("manifest.json", "scores.json", "plan.json", "results.csv"):
        source = bundle / name
        if source.is_symlink() or not source.is_file():
            raise ValueError(f"Missing or unsafe {name}")
    manifest = _read_json(bundle / "manifest.json", ctx.memory)
    if not manifest.get("replayable"):
        raise ValueError("Incomplete bundle. Missing inputs or external dependencies.")
    for name in ("scores.json", "plan.json", "results.csv"):
        if file_sha(bundle / name) != manifest["files"][name]:
            raise ValueError(f"Corrupt {name}")
    spec = _read_json(bundle / "plan.json", ctx.memory)
    if spec["worker"] != "ROUTE/1" or digest(spec) != manifest["plan"]:
        raise ValueError("Incompatible plan")
    # A bundle is data. Never accept paths, executable options or extra operations from it.
    args = {k: spec[k] for k in ("statistics", "prompts", "sample", "sample_seed", "repeats", "controls", "trial_cap",
            "limits", "hypothesis", "direction", "comparisons", "multiplicity", "parent", "hooks", "factors",
            "seconds_per_trial") if k in spec}
    if preview(args, ctx)["digest"] != manifest["plan"]:
        raise ValueError("Changed dependencies")
    result = experiment(args, ctx)
    result["matched"] = file_sha(ctx.work / "scores.json") == manifest["files"]["scores.json"]
    return result


_DEFAULT = {"strengths": [0, .5, 1], "seeds": [7, 11], "controls": ["identity", "other_head", "reverse"],
            "trial_cap": 48, "hypothesis": "Does replacing the source head change the ordered margin?"}
OPERATIONS = {"experiment_preview": preview, "experiment": experiment, "replay_experiment": replay}
EXAMPLES = {"experiment_preview": dict(_DEFAULT), "experiment": dict(_DEFAULT), "replay_experiment": {"bundle": ""}}
