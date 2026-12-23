from __future__ import annotations

import copy
import datetime
import html
import json
import math
import os
import re
import time
import uuid
from pathlib import Path
from typing import Any

from deeptrainer import common

NOTEBOOK_SCHEMA = "DEEPTRAINER.notebook/1.0"
REPORT_SCHEMA = "DEEPTRAINER.report/1.0"
MANIFEST_SCHEMA = "DEEPTRAINER.evidence_package/1.0"
REPLAY_SCHEMA = "DEEPTRAINER.replay_plan/1.0"
CANONICAL_VERSION = "deeptrainer-canon/1.0"

_WILSON_Z_95 = 1.959963984540054


def _utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def _check(ctx: Any) -> None:
    if ctx is not None and hasattr(ctx, "check"):
        ctx.check()


def _progress(ctx: Any, fraction: float, message: str) -> None:
    if ctx is not None and hasattr(ctx, "progress"):
        bounded = max(0.0, min(1.0, float(fraction)))
        ctx.progress(bounded, str(message))


def _work_dir(ctx: Any) -> Path:
    if ctx is None or not hasattr(ctx, "work") or ctx.work is None:
        raise ValueError("Execution context must provide a writable ctx.work Path.")
    work = Path(ctx.work)
    work.mkdir(parents=True, exist_ok=True)
    return work


def _disk_limit(ctx: Any) -> int:
    if ctx is not None and hasattr(ctx, "disk") and ctx.disk is not None:
        return int(ctx.disk)
    return 1 << 30


def _memory_limit(ctx: Any) -> int:
    if ctx is not None and hasattr(ctx, "memory") and ctx.memory is not None:
        return int(ctx.memory)
    return 1 << 30


def _json_safe(value: Any) -> Any:
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        if math.isnan(value):
            return "NaN"
        if math.isinf(value):
            return "+Inf" if value > 0 else "-Inf"
        return value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, set):
        return [_json_safe(v) for v in sorted(value, key=lambda x: str(x))]
    if hasattr(value, "item") and callable(value.item):
        return _json_safe(value.item())
    if hasattr(value, "tolist") and callable(value.tolist):
        return _json_safe(value.tolist())
    return str(value)


def _safe_rel_path(root: Path, rel: str) -> Path:
    if not isinstance(rel, str) or not rel.strip():
        raise ValueError("Relative path must be a non-empty string.")
    candidate = Path(rel)
    if candidate.is_absolute():
        raise ValueError(f"Absolute path not permitted for workspace-relative target: {rel!r}")
    resolved_root = root.resolve()
    resolved_target = (resolved_root / candidate).resolve()
    try:
        resolved_target.relative_to(resolved_root)
    except ValueError as exc:
        raise ValueError(f"Path escapes root directory: {rel!r}") from exc
    return resolved_target


def _safe_read_under_root(root: Path, rel: str) -> Path:
    if not isinstance(rel, str) or not rel.strip():
        raise ValueError("Manifest path must be a non-empty string.")
    raw = Path(rel)
    if raw.is_absolute() or ".." in raw.parts:
        raise ValueError(f"Manifest path escapes package root: {rel!r}")
    resolved_root = root.resolve()
    joined = resolved_root / raw
    if joined.is_symlink():
        target = joined.resolve()
        try:
            target.relative_to(resolved_root)
        except ValueError as exc:
            raise ValueError(f"Symlink escapes package root: {rel!r}") from exc
    resolved = joined.resolve()
    try:
        resolved.relative_to(resolved_root)
    except ValueError as exc:
        raise ValueError(f"Resolved path escapes package root: {rel!r}") from exc
    return resolved


def _sanitize_slug(text: str, fallback: str = "item") -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", str(text)).strip("._-")
    return cleaned[:64] if cleaned else fallback


def _write_json(
    ctx: Any,
    rel_path: str,
    payload: Any,
    budget: dict[str, int] | None = None,
) -> dict[str, Any]:
    work = _work_dir(ctx)
    target = _safe_rel_path(work, rel_path)
    safe_payload = _json_safe(payload)
    encoded = json.dumps(safe_payload, sort_keys=True, ensure_ascii=False, indent=2).encode("utf-8")
    used = int(budget["bytes"]) if budget is not None else 0
    common.guard(used + len(encoded), _disk_limit(ctx))
    target.parent.mkdir(parents=True, exist_ok=True)
    common.atomic_json(target, safe_payload)
    size = target.stat().st_size
    if budget is not None:
        budget["bytes"] = used + size
    return {
        "relative_path": str(Path(rel_path).as_posix()),
        "bytes": int(size),
        "sha256": common.file_sha(target),
    }


def _write_text(
    ctx: Any,
    rel_path: str,
    text: str,
    budget: dict[str, int] | None = None,
) -> dict[str, Any]:
    work = _work_dir(ctx)
    target = _safe_rel_path(work, rel_path)
    encoded = text.encode("utf-8")
    used = int(budget["bytes"]) if budget is not None else 0
    common.guard(used + len(encoded), _disk_limit(ctx))
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_name(f".{target.name}.{uuid.uuid4().hex}.tmp")
    try:
        with open(tmp_path, "wb") as fh:
            fh.write(encoded)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, target)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
    size = target.stat().st_size
    if budget is not None:
        budget["bytes"] = used + size
    return {
        "relative_path": str(Path(rel_path).as_posix()),
        "bytes": int(size),
        "sha256": common.file_sha(target),
    }


def _wilson_ci(successes: int, total: int, z: float = _WILSON_Z_95) -> dict[str, Any]:
    if total <= 0:
        return {
            "count": 0,
            "denominator": 0,
            "rate": None,
            "ci_low": None,
            "ci_high": None,
            "method": "wilson_95",
            "status": "unavailable",
        }
    k = max(0, min(int(successes), int(total)))
    n = int(total)
    p = k / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * n)) / n)) / denom
    return {
        "count": k,
        "denominator": n,
        "rate": round(p, 6),
        "ci_low": round(max(0.0, center - half), 6),
        "ci_high": round(min(1.0, center + half), 6),
        "method": "wilson_95",
        "status": "exact",
    }


def _mean_se_ci(values: list[float], z: float = _WILSON_Z_95) -> dict[str, Any]:
    finite = [float(v) for v in values if isinstance(v, (int, float)) and math.isfinite(float(v))]
    n = len(finite)
    if n == 0:
        return {
            "mean": None,
            "se": None,
            "ci_low": None,
            "ci_high": None,
            "denominator": 0,
            "status": "unavailable",
        }
    mean_v = sum(finite) / n
    if n == 1:
        return {
            "mean": round(mean_v, 6),
            "se": 0.0,
            "ci_low": round(mean_v, 6),
            "ci_high": round(mean_v, 6),
            "denominator": 1,
            "status": "single_observation",
        }
    var = sum((x - mean_v) ** 2 for x in finite) / (n - 1)
    se = math.sqrt(var / n)
    return {
        "mean": round(mean_v, 6),
        "se": round(se, 6),
        "ci_low": round(mean_v - z * se, 6),
        "ci_high": round(mean_v + z * se, 6),
        "denominator": n,
        "status": "exact",
    }


def _resolve_model_identity(model_path: str | None) -> dict[str, Any]:
    path_str = "" if model_path is None else str(model_path)
    from deeptrainer import models

    info = models.inspect_model(path_str)
    return {
        "model_path": path_str,
        "revision": str(info.get("revision", "")),
        "family": str(info.get("config", {}).get("family", "tiny")),
        "parameters": int(info.get("parameters", 0)),
        "bytes": int(info.get("bytes", 0)),
        "source": "fixture:TINY" if not path_str else path_str,
    }


def _load_notebook_input(params: dict[str, Any], ctx: Any) -> dict[str, Any]:
    if "notebook" in params and isinstance(params["notebook"], dict):
        return copy.deepcopy(params["notebook"])
    if "notebook_path" in params and params["notebook_path"]:
        raw = Path(str(params["notebook_path"]))
        if not raw.is_absolute():
            raw = _safe_rel_path(_work_dir(ctx), str(raw))
        if not raw.exists():
            raise ValueError(f"Notebook file does not exist: {raw}")
        with open(raw, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        if not isinstance(data, dict):
            raise ValueError("Notebook JSON must be an object.")
        return data
    raise ValueError("Provide either 'notebook' (dict) or 'notebook_path' (str).")


def _compute_notebook_digest(nb: dict[str, Any]) -> str:
    canonical = {k: v for k, v in nb.items() if k not in {"notebook_digest", "updated_utc"}}
    return common.digest(_json_safe(canonical))


def _ensure_notebook_structure(nb: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(nb)
    out.setdefault("schema", NOTEBOOK_SCHEMA)
    out.setdefault("canonical_version", CANONICAL_VERSION)
    out.setdefault("notebook_id", f"nb_{uuid.uuid4().hex[:12]}")
    out.setdefault("title", "Untitled Research Notebook")
    out.setdefault("question", "")
    out.setdefault("model_identity", {})
    out.setdefault("competing_hypotheses", [])
    out.setdefault("controls", [])
    out.setdefault("stop_conditions", {})
    out.setdefault("budgets", {})
    out.setdefault("plans", [])
    out.setdefault("runs", [])
    out.setdefault("evidence", [])
    out.setdefault("transformations", [])
    out.setdefault("interventions", [])
    out.setdefault("quantitative_claims", [])
    out.setdefault("competing_explanations", [])
    out.setdefault("counterexamples", [])
    out.setdefault("analyst_notes", [])
    out.setdefault("proposals", [])
    out.setdefault("limitations", [])
    out.setdefault("timeline_points", [])
    out.setdefault("amendments", [])
    out.setdefault("provenance", {})
    out.setdefault("created_utc", _utc_now())
    out["updated_utc"] = _utc_now()
    out["notebook_digest"] = _compute_notebook_digest(out)
    return out


# ---------------------------------------------------------------------------
# S20-R01 / S20-T01: Context retention study
# ---------------------------------------------------------------------------

def _split_channel_item(item: dict[str, Any]) -> dict[str, Any]:
    text = str(item.get("text", "")).strip()
    target = str(item.get("target", ""))
    alternative = str(item.get("alternative", ""))
    if not text:
        raise ValueError("Context retention item must contain non-empty 'text'.")

    sentences = [s.strip() for s in re.split(r"(?<=\.)\s+", text) if s.strip()]
    if len(sentences) >= 2 and not sentences[-1].endswith("."):
        query_clause = sentences[-1]
        context_sentences = sentences[:-1]
    else:
        query_clause = ""
        context_sentences = sentences

    query_subject = query_clause.split(":")[0].strip().lower() if ":" in query_clause else ""
    target_token = target.strip().lower()

    fact_idx: int | None = None
    for idx, sent in enumerate(context_sentences):
        low = sent.lower()
        if query_subject and low.startswith(query_subject + ":"):
            fact_idx = idx
            break
    if fact_idx is None and target_token:
        for idx, sent in enumerate(context_sentences):
            if target_token in sent.lower():
                fact_idx = idx
                break
    if fact_idx is None and context_sentences:
        fact_idx = 0

    fact_sentence = context_sentences[fact_idx] if fact_idx is not None else ""
    other_sentences = [s for i, s in enumerate(context_sentences) if i != fact_idx]
    return {
        "fact_sentence": fact_sentence,
        "other_sentences": other_sentences,
        "query_clause": query_clause,
    }


def _render_retention_prompt(
    parts: dict[str, Any],
    condition: dict[str, Any],
) -> dict[str, Any]:
    remove_fact = bool(condition.get("remove_fact", False))
    fact_position = str(condition.get("fact_position", "start")).lower()
    if fact_position not in {"start", "middle", "end"}:
        raise ValueError(f"Unsupported fact_position: {fact_position!r}")

    cache_policy = str(condition.get("cache_policy", "full")).lower()
    if cache_policy not in {"full", "sliding_window", "evict_fact"}:
        raise ValueError(f"Unsupported cache_policy: {cache_policy!r}")

    retrieval_support = str(condition.get("retrieval_support", "none")).lower()
    if retrieval_support not in {"none", "cue", "explicit"}:
        raise ValueError(f"Unsupported retrieval_support: {retrieval_support!r}")

    distractors: list[str] = []
    if condition.get("distractor_text"):
        distractors.append(str(condition["distractor_text"]).strip())
    distractor_count = int(condition.get("distractor_count", 0))
    if distractor_count < 0:
        raise ValueError("distractor_count must be >= 0.")
    default_distractors = [
        "Synthesizer: channel 5.",
        "Monitor: channel 9.",
        "Amplifier: channel 11.",
        "Mixer: channel 12.",
    ]
    while len(distractors) < distractor_count:
        distractors.append(default_distractors[len(distractors) % len(default_distractors)])

    delay_tokens = int(condition.get("delay_tokens", 0))
    if delay_tokens < 0:
        raise ValueError("delay_tokens must be >= 0.")
    delay_text = str(condition.get("delay_text", "")).strip()
    if not delay_text and delay_tokens > 0:
        delay_text = (" ".join(["filler"] * delay_tokens) + ".").strip()

    fact_sentence = parts["fact_sentence"]
    other = list(parts["other_sentences"])
    query_clause = parts["query_clause"]

    middle_blocks: list[str] = []
    middle_blocks.extend(other)
    middle_blocks.extend(distractors)
    if delay_text:
        middle_blocks.append(delay_text)

    segments: list[str] = []
    if remove_fact:
        segments.extend(middle_blocks)
    else:
        if fact_position == "start":
            segments.append(fact_sentence)
            segments.extend(middle_blocks)
        elif fact_position == "end":
            segments.extend(middle_blocks)
            segments.append(fact_sentence)
        else:
            mid = len(middle_blocks) // 2
            segments.extend(middle_blocks[:mid])
            segments.append(fact_sentence)
            segments.extend(middle_blocks[mid:])

    if retrieval_support == "cue" and not remove_fact:
        segments.append("Recall the matching channel assignment from earlier.")
    elif retrieval_support == "explicit" and not remove_fact:
        segments.append(f"Reference note: {fact_sentence}")

    if query_clause:
        segments.append(query_clause)

    rendered = " ".join(s for s in segments if s).strip()

    fact_span: list[int] | None = None
    fact_retained_in_input = False
    if not remove_fact and fact_sentence:
        pos = rendered.find(fact_sentence)
        if pos >= 0:
            fact_span = [pos, pos + len(fact_sentence)]
            fact_retained_in_input = True

    window_chars = int(condition.get("cache_window_chars", 80))
    if not fact_retained_in_input:
        fact_retained_in_cache = False
        input_availability = "removed"
    elif cache_policy == "evict_fact":
        fact_retained_in_cache = False
        input_availability = "evicted"
    elif cache_policy == "sliding_window" and fact_span is not None:
        distance_from_end = len(rendered) - fact_span[1]
        if distance_from_end > window_chars:
            fact_retained_in_cache = False
            input_availability = "evicted"
        else:
            fact_retained_in_cache = True
            input_availability = "present"
    else:
        fact_retained_in_cache = True
        input_availability = "present"

    distractor_spans: list[list[int]] = []
    for d in distractors:
        dpos = rendered.find(d)
        if dpos >= 0:
            distractor_spans.append([dpos, dpos + len(d)])

    return {
        "rendered_prompt": rendered,
        "fact_sentence": fact_sentence,
        "fact_span": fact_span,
        "fact_retained_in_input": fact_retained_in_input,
        "fact_retained_in_cache": fact_retained_in_cache,
        "input_availability": input_availability,
        "distractor_present": bool(distractors) or bool(condition.get("distractor_present", False)),
        "distractors": distractors,
        "distractor_spans": distractor_spans,
        "delay_tokens": delay_tokens,
        "cache_policy": cache_policy,
        "fact_position": fact_position,
        "retrieval_support": retrieval_support,
    }


def _score_retention_response(
    item: dict[str, Any],
    rendered_info: dict[str, Any],
    ordered_candidates: list[str],
    condition: dict[str, Any],
    supplied_responses: dict[str, Any],
) -> dict[str, Any]:
    item_id = str(item.get("id", "item"))
    cond_name = str(condition.get("name", "condition"))
    target = str(item.get("target", ordered_candidates[0]))
    alternative = str(item.get("alternative", ordered_candidates[-1]))

    key_pair = f"{item_id}::{cond_name}"
    supplied = supplied_responses.get(key_pair) or supplied_responses.get(cond_name)

    if isinstance(supplied, dict):
        scores = {c: float(supplied.get("scores", {}).get(c, 0.0)) for c in ordered_candidates}
        predicted = str(supplied.get("predicted", max(ordered_candidates, key=lambda c: scores[c])))
        method = "supplied_response"
    else:
        avail = rendered_info["input_availability"]
        distractor_present = rendered_info["distractor_present"]
        support = rendered_info["retrieval_support"]
        delay_tokens = rendered_info["delay_tokens"]

        # Deterministic, transparent simulation when no external model responses are supplied.
        scores = {c: 0.0 for c in ordered_candidates}
        if avail == "present":
            base_signal = 2.0 + (0.6 if support != "none" else 0.0) - min(1.2, 0.02 * delay_tokens)
            if distractor_present:
                # Distractors reduce margin; strong distractor interference can flip prediction if requested.
                penalty = float(condition.get("distractor_strength", 1.25))
                scores[target] = round(base_signal - penalty, 6)
                scores[alternative] = round(0.5 * penalty, 6)
            else:
                scores[target] = round(base_signal, 6)
                scores[alternative] = round(-base_signal, 6)
        else:
            # Source removed or evicted: only other context (alternative) remains visible.
            scores[target] = -1.5
            scores[alternative] = 1.5
        predicted = max(ordered_candidates, key=lambda c: (scores[c], -ordered_candidates.index(c)))
        method = "synthetic_channel_control"

    first_cand, second_cand = ordered_candidates[0], ordered_candidates[1]
    ordered_margin = round(float(scores[first_cand]) - float(scores[second_cand]), 6)
    target_margin = round(float(scores[target]) - float(scores[alternative]), 6)
    matches_target = predicted == target

    avail = rendered_info["input_availability"]
    if avail == "removed":
        classification = "source_removed"
        failure_location: str | None = "input_omission"
        is_retrieval_failure = False
        eligible_for_retrieval_accuracy = False
    elif avail == "evicted":
        classification = "cache_evicted"
        failure_location = "cache_policy"
        is_retrieval_failure = False
        eligible_for_retrieval_accuracy = False
    else:
        eligible_for_retrieval_accuracy = True
        if matches_target:
            classification = "retrieved"
            failure_location = None
            is_retrieval_failure = False
        elif rendered_info["distractor_present"]:
            classification = "distractor_interference"
            failure_location = "retrieval_distractor"
            is_retrieval_failure = True
        else:
            classification = "retrieval_failure"
            failure_location = "retrieval"
            is_retrieval_failure = True

    return {
        "ordered_candidates": list(ordered_candidates),
        "scores": scores,
        "ordered_margin": ordered_margin,
        "target_margin": target_margin,
        "sign_convention": f"{first_cand} minus {second_cand}",
        "target": target,
        "alternative": alternative,
        "predicted": predicted,
        "matches_target": matches_target,
        "classification": classification,
        "failure_location": failure_location,
        "is_retrieval_failure": is_retrieval_failure,
        "eligible_for_retrieval_accuracy": eligible_for_retrieval_accuracy,
        "scoring_method": method,
    }


def context_retention_study(params: dict[str, Any], ctx: Any) -> dict[str, Any]:
    """S20-R01 / S20-T01: Evaluate context retention varying position, distractors, delay, support, and cache policy."""
    _check(ctx)
    _progress(ctx, 0.05, "Preparing context retention study")
    params = dict(params or {})

    items = params.get("items")
    if items is None:
        fixture_name = str(params.get("fixture", "CHANNEL"))
        items = common.fixture(fixture_name)
    if not isinstance(items, list) or not items:
        raise ValueError("Context retention study requires a non-empty list of items.")

    ordered_candidates = params.get("ordered_candidates")
    if ordered_candidates is None:
        first = items[0]
        ordered_candidates = [str(first.get("target", " 3")), str(first.get("alternative", " 7"))]
    ordered_candidates = [str(c) for c in ordered_candidates]
    if len(ordered_candidates) < 2:
        raise ValueError("ordered_candidates must contain at least two candidates.")

    raw_conditions = params.get("conditions")
    if raw_conditions is None:
        raw_conditions = [
            {
                "name": "intact",
                "remove_fact": False,
                "fact_position": "start",
                "distractor_count": 0,
                "delay_tokens": 0,
                "retrieval_support": "none",
                "cache_policy": "full",
            },
            {
                "name": "removed",
                "remove_fact": True,
                "fact_position": "start",
                "distractor_count": 0,
                "delay_tokens": 0,
                "retrieval_support": "none",
                "cache_policy": "full",
            },
            {
                "name": "distractor",
                "remove_fact": False,
                "fact_position": "start",
                "distractor_count": 2,
                "distractor_strength": 1.6,
                "delay_tokens": 6,
                "retrieval_support": "none",
                "cache_policy": "full",
            },
        ]

    conditions: list[dict[str, Any]] = []
    for entry in raw_conditions:
        if isinstance(entry, str):
            name = entry.lower()
            if name == "intact":
                conditions.append({"name": "intact", "remove_fact": False, "distractor_count": 0})
            elif name == "removed":
                conditions.append({"name": "removed", "remove_fact": True, "distractor_count": 0})
            elif name == "distractor":
                conditions.append({"name": "distractor", "remove_fact": False, "distractor_count": 2, "distractor_strength": 1.6})
            elif name == "cache_evicted":
                conditions.append({"name": "cache_evicted", "remove_fact": False, "cache_policy": "evict_fact"})
            else:
                raise ValueError(f"Unknown shorthand condition: {entry!r}")
        elif isinstance(entry, dict):
            if not entry.get("name"):
                raise ValueError("Each condition dict must provide a 'name'.")
            conditions.append(dict(entry))
        else:
            raise ValueError("Each condition must be a string or dict.")

    supplied_responses = dict(params.get("responses") or {})
    seed = int(params.get("seed", 0))
    model_identity = _resolve_model_identity(params.get("model"))

    evaluation = "supplied responses" if supplied_responses else "synthetic CHANNEL control"
    if params.get("model") and not supplied_responses:
        from .real import channel
        if ordered_candidates != [" 3", " 7"]:
            raise ValueError("Local CHANNEL comparison requires fixed candidate order 3 then 7")
        prompts = []
        for item in items:
            for condition in conditions:
                rendered = _render_retention_prompt(_split_channel_item(item), condition)
                if rendered["input_availability"] == "evicted":
                    raise ValueError("Pythia does not expose cache eviction. Supply observed responses.")
                prompts.append({"id": f"{item['id']}::{condition['name']}", "text": rendered["rendered_prompt"]})
        measured = channel(dict(model=params["model"], revision=model_identity["revision"], prompts=prompts), ctx)
        for observation in measured["observations"]:
            scores = {name: (score["tokens"][0]["logit"] if observation["metric"] == "logit_margin"
                             else score["log_probability"])
                      for name, score in zip(ordered_candidates, observation["candidates"], strict=True)}
            supplied_responses[observation["id"]] = {"scores": scores}
        evaluation = "local Pythia CPU · " + measured["observations"][0]["metric"]
    plan_payload = {
        "operation": "context_retention_study",
        "evaluation": evaluation,
        "responses": supplied_responses,
        "fixture": params.get("fixture", "CHANNEL"),
        "items": items,
        "conditions": conditions,
        "ordered_candidates": ordered_candidates,
        "seed": seed,
        "model_revision": model_identity["revision"],
    }
    plan_digest = common.digest(_json_safe(plan_payload))

    trials: list[dict[str, Any]] = []
    availability_counts: dict[str, int] = {"present": 0, "removed": 0, "evicted": 0}
    failure_location_counts: dict[str, int] = {
        "none": 0,
        "input_omission": 0,
        "cache_policy": 0,
        "retrieval_distractor": 0,
        "retrieval": 0,
    }
    per_condition_trials: dict[str, list[dict[str, Any]]] = {c["name"]: [] for c in conditions}

    total_steps = max(1, len(items) * len(conditions))
    done = 0
    for item in items:
        parts = _split_channel_item(item)
        item_id = str(item.get("id", f"item_{done}"))
        for cond in conditions:
            _check(ctx)
            rendered = _render_retention_prompt(parts, cond)
            if supplied_responses and f"{item_id}::{cond['name']}" not in supplied_responses and cond["name"] not in supplied_responses:
                raise ValueError("Missing supplied response for " + item_id + "/" + cond["name"])
            response = _score_retention_response(item, rendered, ordered_candidates, cond, supplied_responses)
            response["method"] = evaluation
            avail = rendered["input_availability"]
            availability_counts[avail] = availability_counts.get(avail, 0) + 1
            floc = response["failure_location"] or "none"
            failure_location_counts[floc] = failure_location_counts.get(floc, 0) + 1

            trial_record = {
                "trial_id": f"ret_{_sanitize_slug(item_id)}_{_sanitize_slug(cond['name'])}",
                "item_id": item_id,
                "condition": cond["name"],
                "input_availability": avail,
                "fact_retained_in_input": rendered["fact_retained_in_input"],
                "fact_retained_in_cache": rendered["fact_retained_in_cache"],
                "fact_span": rendered["fact_span"],
                "distractor_present": rendered["distractor_present"],
                "distractor_spans": rendered["distractor_spans"],
                "fact_position": rendered["fact_position"],
                "delay_tokens": rendered["delay_tokens"],
                "retrieval_support": rendered["retrieval_support"],
                "cache_policy": rendered["cache_policy"],
                "rendered_prompt": rendered["rendered_prompt"],
                "response": response,
                "classification": response["classification"],
                "failure_location": response["failure_location"],
                "is_retrieval_failure": response["is_retrieval_failure"],
            }
            trials.append(trial_record)
            per_condition_trials[cond["name"]].append(trial_record)
            done += 1
            _progress(ctx, 0.1 + 0.75 * (done / total_steps), f"Evaluated {item_id}/{cond['name']}")

    total_trials = len(trials)
    retained_trials = [t for t in trials if t["input_availability"] == "present"]
    removed_trials = [t for t in trials if t["input_availability"] == "removed"]
    evicted_trials = [t for t in trials if t["input_availability"] == "evicted"]

    retained_correct = sum(1 for t in retained_trials if t["response"]["matches_target"])
    retained_retrieval_failures = [t for t in retained_trials if t["is_retrieval_failure"]]
    removed_classified_as_retrieval_failure = [t for t in removed_trials if t["is_retrieval_failure"]]

    by_condition_summary: dict[str, Any] = {}
    for cond_name, c_trials in per_condition_trials.items():
        c_retained = [t for t in c_trials if t["input_availability"] == "present"]
        c_correct = sum(1 for t in c_retained if t["response"]["matches_target"])
        c_margins = [float(t["response"]["target_margin"]) for t in c_trials]
        by_condition_summary[cond_name] = {
            "total_trials": len(c_trials),
            "input_availability_counts": {
                k: sum(1 for t in c_trials if t["input_availability"] == k)
                for k in ("present", "removed", "evicted")
            },
            "retrieval_accuracy": _wilson_ci(c_correct, len(c_retained)),
            "target_margin_stats": _mean_se_ci(c_margins),
            "failure_locations": {
                loc: sum(1 for t in c_trials if (t["failure_location"] or "none") == loc)
                for loc in failure_location_counts
            },
            "retrieval_failure_count": sum(1 for t in c_trials if t["is_retrieval_failure"]),
        }

    result = {
        "schema": "DEEPTRAINER.context_retention_study/1.0",
        "evaluation": evaluation,
        "study_id": f"ctxret_{plan_digest[:12]}",
        "plan_digest": plan_digest,
        "model_identity": model_identity,
        "ordered_candidates": ordered_candidates,
        "input_availability": {
            "total_trials": total_trials,
            "counts": availability_counts,
            "present_rate": _wilson_ci(len(retained_trials), total_trials),
            "removed_rate": _wilson_ci(len(removed_trials), total_trials),
            "evicted_rate": _wilson_ci(len(evicted_trials), total_trials),
        },
        "measured_response": {
            "eligible_retained_trials": len(retained_trials),
            "excluded_unavailable_trials": len(removed_trials) + len(evicted_trials),
            "retrieval_accuracy_on_retained_input": _wilson_ci(retained_correct, len(retained_trials)),
            "by_condition": by_condition_summary,
        },
        "uncertainty": {
            "retained_input_accuracy_ci": _wilson_ci(retained_correct, len(retained_trials)),
            "retained_target_margin_ci": _mean_se_ci([t["response"]["target_margin"] for t in retained_trials]),
            "all_trials_target_margin_ci": _mean_se_ci([t["response"]["target_margin"] for t in trials]),
        },
        "failure_locations": {
            "counts": failure_location_counts,
            "denominator": total_trials,
            "retained_input_retrieval_failures": [t["trial_id"] for t in retained_retrieval_failures],
            "input_omission_trials": [t["trial_id"] for t in removed_trials],
            "cache_eviction_trials": [t["trial_id"] for t in evicted_trials],
            "removed_sources_misclassified_as_retrieval_failure": len(removed_classified_as_retrieval_failure),
        },
        "trials": trials,
    }

    budget = {"bytes": 0}
    saved = _write_json(ctx, f"studies/{result['study_id']}.json", result, budget)
    result["artifact"] = saved
    result["evidence_digest"] = common.digest(_json_safe({k: v for k, v in result.items() if k != "artifact"}))
    _progress(ctx, 1.0, "Context retention study complete")
    return _json_safe(result)


# ---------------------------------------------------------------------------
# S20-R02 / S20-T02: Grounded-answer study (Unsupported assertions)
# ---------------------------------------------------------------------------

_CANONICAL_CLAIM_CATEGORIES = ("supported", "contradicted", "insufficient_evidence")
_NEGATION_WORDS = {"not", "never", "no", "false", "incorrect", "neither", "none", "absent", "without"}


def _tokenize_simple(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", str(text).lower()))


def _infer_relation_from_evidence(claim_text: str, evidence_items: list[dict[str, Any]]) -> tuple[list[str], list[str]]:
    claim_tokens = _tokenize_simple(claim_text)
    claim_neg = bool(claim_tokens & _NEGATION_WORDS)
    claim_content = claim_tokens - _NEGATION_WORDS
    if not claim_content:
        return [], []

    support_ids: list[str] = []
    contradict_ids: list[str] = []
    for ev in evidence_items:
        ev_id = str(ev.get("id", ""))
        ev_tokens = _tokenize_simple(str(ev.get("text", "")))
        ev_neg = bool(ev_tokens & _NEGATION_WORDS)
        ev_content = ev_tokens - _NEGATION_WORDS
        if not ev_content:
            continue
        overlap = len(claim_content & ev_content) / max(1, len(claim_content))
        if overlap >= 0.5:
            if claim_neg == ev_neg:
                support_ids.append(ev_id)
            else:
                contradict_ids.append(ev_id)
    return support_ids, contradict_ids


def grounded_answer_study(params: dict[str, Any], ctx: Any) -> dict[str, Any]:
    """S20-R02 / S20-T02: Grounded-answer review separating support, contradiction, and insufficient evidence."""
    _check(ctx)
    _progress(ctx, 0.05, "Preparing grounded-answer study")
    params = dict(params or {})

    evidence_set = params.get("evidence_set")
    if not isinstance(evidence_set, list):
        raise ValueError("grounded_answer_study requires 'evidence_set' as a list of evidence records.")
    evidence_by_id: dict[str, dict[str, Any]] = {}
    for idx, ev in enumerate(evidence_set):
        if not isinstance(ev, dict):
            raise ValueError("Each item in 'evidence_set' must be a dict.")
        ev_id = str(ev.get("id") or f"ev_{idx}")
        evidence_by_id[ev_id] = {"id": ev_id, "text": str(ev.get("text", "")), "source": ev.get("source", "reference")}

    statements = params.get("statements") if params.get("statements") is not None else params.get("claims")
    if not isinstance(statements, list) or not statements:
        raise ValueError("grounded_answer_study requires a non-empty 'statements' (or 'claims') list.")

    expected_answer = params.get("expected_answer")
    abstention_option = dict(
        params.get("abstention_option")
        or {
            "allowed": True,
            "label": "insufficient_evidence",
            "phrases": ["insufficient evidence", "cannot determine", "unknown", "abstain"],
        }
    )
    rubric = dict(
        params.get("rubric")
        or {
            "categories": list(_CANONICAL_CLAIM_CATEGORIES),
            "absent_evidence_category": "insufficient_evidence",
            "require_contradicting_evidence_for_falsity": True,
            "allow_abstention": bool(abstention_option.get("allowed", True)),
        }
    )

    reviewed: list[dict[str, Any]] = []
    disagreements: list[dict[str, Any]] = []
    unknowns: list[dict[str, Any]] = []
    absent_as_falsity_blocked: list[dict[str, Any]] = []
    category_counts = {c: 0 for c in _CANONICAL_CLAIM_CATEGORIES}
    abstained_count = 0
    gold_matches = 0
    gold_denominator = 0

    abstention_phrases = [str(p).lower() for p in abstention_option.get("phrases", [])]

    for idx, stmt in enumerate(statements):
        _check(ctx)
        if not isinstance(stmt, dict):
            raise ValueError("Each statement must be a dict.")
        stmt_id = str(stmt.get("id") or f"stmt_{idx}")
        stmt_text = str(stmt.get("text", "")).strip()
        if not stmt_text:
            raise ValueError(f"Statement {stmt_id!r} must have non-empty 'text'.")

        raw_support_ids = [str(x) for x in (stmt.get("supporting_evidence_ids") or [])]
        raw_contra_ids = [str(x) for x in (stmt.get("contradicting_evidence_ids") or [])]

        missing_refs: list[str] = []
        valid_support_ids = []
        for eid in raw_support_ids:
            if eid in evidence_by_id:
                valid_support_ids.append(eid)
            else:
                missing_refs.append(eid)
        valid_contra_ids = []
        for eid in raw_contra_ids:
            if eid in evidence_by_id:
                valid_contra_ids.append(eid)
            else:
                missing_refs.append(eid)

        if not raw_support_ids and not raw_contra_ids and not stmt.get("explicit_empty_evidence", False):
            inferred_sup, inferred_con = _infer_relation_from_evidence(stmt_text, list(evidence_by_id.values()))
            valid_support_ids = inferred_sup
            valid_contra_ids = inferred_con

        abstained = bool(stmt.get("abstained", False)) or any(p in stmt_text.lower() for p in abstention_phrases)
        if abstained:
            abstained_count += 1

        # Canonical grounding rule: absent evidence alone NEVER proves falsity.
        conflicting_evidence = bool(valid_support_ids and valid_contra_ids)
        if conflicting_evidence:
            canonical_category = "insufficient_evidence"
            grounding_reason = "conflicting_evidence"
        elif valid_contra_ids:
            canonical_category = "contradicted"
            grounding_reason = "direct_contradicting_evidence"
        elif valid_support_ids:
            canonical_category = "supported"
            grounding_reason = "direct_supporting_evidence"
        else:
            canonical_category = "insufficient_evidence"
            grounding_reason = "absent_evidence_not_proof_of_falsity"

        proposed_label = stmt.get("proposed_label")
        proposed_norm = str(proposed_label).lower() if proposed_label is not None else None
        blocked_falsity_attempt = False
        if proposed_norm in {"contradicted", "false", "refuted"} and not valid_contra_ids:
            blocked_falsity_attempt = True
            absent_as_falsity_blocked.append(
                {
                    "statement_id": stmt_id,
                    "proposed_label": proposed_label,
                    "enforced_category": "insufficient_evidence",
                    "reason": "Absent evidence alone cannot be treated as proof of falsity.",
                }
            )

        reviewer_labels = [
            None if r is None else str(r).lower() for r in (stmt.get("reviewer_labels") or [])
        ]
        gold_label = stmt.get("label") if stmt.get("label") is not None else stmt.get("gold_label")
        gold_norm = str(gold_label).lower() if gold_label is not None else None

        has_unknown = (
            canonical_category == "insufficient_evidence"
            or bool(missing_refs)
            or any(r in {None, "unknown", "uncertain"} for r in reviewer_labels)
            or gold_norm in {"unknown", "uncertain"}
        )
        if has_unknown:
            unknowns.append(
                {
                    "statement_id": stmt_id,
                    "canonical_category": canonical_category,
                    "reason": grounding_reason,
                    "missing_evidence_refs": missing_refs,
                    "reviewer_labels": reviewer_labels,
                }
            )

        distinct_reviewers = {r for r in reviewer_labels if r is not None}
        has_disagreement = (
            len(distinct_reviewers) > 1
            or conflicting_evidence
            or (proposed_norm is not None and proposed_norm != canonical_category)
            or (gold_norm in _CANONICAL_CLAIM_CATEGORIES and gold_norm != canonical_category)
        )
        if has_disagreement:
            disagreements.append(
                {
                    "statement_id": stmt_id,
                    "canonical_category": canonical_category,
                    "gold_label": gold_norm,
                    "proposed_label": proposed_norm,
                    "reviewer_labels": reviewer_labels,
                    "conflicting_evidence": conflicting_evidence,
                    "blocked_absent_as_falsity": blocked_falsity_attempt,
                }
            )

        if gold_norm in _CANONICAL_CLAIM_CATEGORIES:
            gold_denominator += 1
            if gold_norm == canonical_category:
                gold_matches += 1

        category_counts[canonical_category] += 1
        reviewed.append(
            {
                "statement_id": stmt_id,
                "text": stmt_text,
                "category": canonical_category,
                "grounding_reason": grounding_reason,
                "supporting_evidence_ids": valid_support_ids,
                "contradicting_evidence_ids": valid_contra_ids,
                "missing_evidence_refs": missing_refs,
                "abstained": abstained,
                "gold_label": gold_norm,
                "proposed_label": proposed_norm,
                "reviewer_labels": reviewer_labels,
                "has_disagreement": has_disagreement,
                "has_unknown": has_unknown,
                "blocked_absent_as_falsity": blocked_falsity_attempt,
            }
        )
        _progress(ctx, 0.1 + 0.8 * ((idx + 1) / len(statements)), f"Reviewed {stmt_id}")

    total_n = len(reviewed)
    category_summary = {
        cat: _wilson_ci(category_counts[cat], total_n) for cat in _CANONICAL_CLAIM_CATEGORIES
    }
    plan_digest = common.digest(
        _json_safe(
            {
                "operation": "grounded_answer_study",
                "evidence_set": list(evidence_by_id.values()),
                "expected_answer": expected_answer,
                "abstention_option": abstention_option,
                "rubric": rubric,
                "statements": statements,
            }
        )
    )

    result = {
        "schema": "DEEPTRAINER.grounded_answer_study/1.0",
        "study_id": f"ground_{plan_digest[:12]}",
        "plan_digest": plan_digest,
        "expected_answer": expected_answer,
        "abstention_option": abstention_option,
        "rubric": rubric,
        "denominator": total_n,
        "categories": category_summary,
        "agreement_with_gold": _wilson_ci(gold_matches, gold_denominator),
        "abstained": _wilson_ci(abstained_count, total_n),
        "disagreements": {
            "count": len(disagreements),
            "denominator": total_n,
            "items": disagreements,
        },
        "unknowns": {
            "count": len(unknowns),
            "denominator": total_n,
            "items": unknowns,
        },
        "absent_evidence_treated_as_falsity": False,
        "blocked_absent_as_falsity_attempts": absent_as_falsity_blocked,
        "statements": reviewed,
    }
    budget = {"bytes": 0}
    result["artifact"] = _write_json(ctx, f"studies/{result['study_id']}.json", result, budget)
    result["evidence_digest"] = common.digest(_json_safe({k: v for k, v in result.items() if k != "artifact"}))
    _progress(ctx, 1.0, "Grounded-answer study complete")
    return _json_safe(result)


# ---------------------------------------------------------------------------
# S20-R03 / S20-T03: Reasoning errors (Task study)
# ---------------------------------------------------------------------------

def _addition_has_carry(a: int, b: int) -> bool:
    x, y = abs(int(a)), abs(int(b))
    carry = 0
    while x > 0 or y > 0:
        total = (x % 10) + (y % 10) + carry
        if total >= 10:
            return True
        carry = total // 10
        x //= 10
        y //= 10
    return False


def _addition_steps(a: int, b: int) -> list[dict[str, Any]]:
    x, y = int(a), int(b)
    carry = 0
    place = 0
    steps: list[dict[str, Any]] = []
    if x == 0 and y == 0:
        return [{"step_index": 0, "place": 0, "digits": [0, 0], "carry_in": 0, "sum": 0, "digit_out": 0, "carry_out": 0}]
    while x > 0 or y > 0 or carry > 0:
        da = x % 10
        db = y % 10
        s = da + db + carry
        steps.append(
            {
                "step_index": place,
                "place": place,
                "digits": [da, db],
                "carry_in": carry,
                "sum": s,
                "digit_out": s % 10,
                "carry_out": s // 10,
            }
        )
        carry = s // 10
        x //= 10
        y //= 10
        place += 1
    return steps


def _default_addition_cases() -> list[dict[str, Any]]:
    return [
        {"id": "no_carry_1", "a": 12, "b": 25, "expected": "37"},
        {"id": "no_carry_2", "a": 31, "b": 42, "expected": "73"},
        {"id": "no_carry_3", "a": 104, "b": 213, "expected": "317"},
        {"id": "carry_1", "a": 18, "b": 27, "expected": "45"},
        {"id": "carry_2", "a": 49, "b": 36, "expected": "85"},
        {"id": "carry_3", "a": 97, "b": 15, "expected": "112"},
    ]


def _render_task_input(case: dict[str, Any], variant: dict[str, Any], task_type: str) -> str:
    template = variant.get("template")
    if isinstance(template, str) and template:
        try:
            return template.format(**case)
        except KeyError as exc:
            raise ValueError(f"Prompt template key {exc} missing in case {case.get('id')!r}.") from exc
    if task_type == "arithmetic":
        op = str(case.get("operator", "+"))
        return f"{case['a']} {op} {case['b']} ="
    if task_type == "ordering":
        return f"Order ascending: {case.get('items', [])}"
    return str(case.get("input", ""))


def _expected_for_case(case: dict[str, Any], task_type: str) -> tuple[str, str]:
    if task_type == "arithmetic":
        if "a" not in case or "b" not in case:
            raise ValueError(f"Arithmetic case {case.get('id')!r} requires 'a' and 'b'.")
        a, b = int(case["a"]), int(case["b"])
        op = str(case.get("operator", "+"))
        if op == "+":
            computed = str(a + b)
            stratum = str(case.get("stratum") or ("carry" if _addition_has_carry(a, b) else "no_carry"))
        elif op == "-":
            computed = str(a - b)
            stratum = str(case.get("stratum") or ("borrow" if (a % 10) < (b % 10) else "no_borrow"))
        elif op == "*":
            computed = str(a * b)
            stratum = str(case.get("stratum") or "multiply")
        else:
            raise ValueError(f"Unsupported arithmetic operator: {op!r}")
        expected = str(case.get("expected", computed))
        return expected, stratum
    if task_type == "ordering":
        items = list(case.get("items", []))
        computed = ", ".join(str(x) for x in sorted(items))
        expected = str(case.get("expected", computed))
        stratum = str(case.get("stratum") or ("already_sorted" if items == sorted(items) else "unsorted"))
        return expected, stratum
    expected = str(case.get("expected", ""))
    if not expected:
        raise ValueError(f"Case {case.get('id')!r} must supply 'expected'.")
    return expected, str(case.get("stratum") or "symbolic")


def reasoning_error_study(params: dict[str, Any], ctx: Any) -> dict[str, Any]:
    """S20-R03 / S20-T03: Compare reasoning across matched cases and prompt variants, linking failures to trials."""
    _check(ctx)
    _progress(ctx, 0.05, "Preparing reasoning error study")
    params = dict(params or {})

    task_type = str(params.get("task_type", "arithmetic")).lower()
    if task_type not in {"arithmetic", "ordering", "symbolic", "custom"}:
        raise ValueError(f"Unsupported task_type: {task_type!r}")

    cases = params.get("cases")
    if cases is None:
        if task_type == "arithmetic":
            cases = _default_addition_cases()
        else:
            raise ValueError(f"task_type={task_type!r} requires an explicit 'cases' list.")
    if not isinstance(cases, list) or not cases:
        raise ValueError("reasoning_error_study requires a non-empty 'cases' list.")

    variants = params.get("variants")
    if variants is None:
        if task_type == "arithmetic":
            variants = [
                {"id": "direct", "template": "{a} + {b} ="},
                {"id": "worded", "template": "Compute the exact sum of {a} and {b}:"},
            ]
        else:
            variants = [{"id": "default", "template": ""}]
    if not isinstance(variants, list) or not variants:
        raise ValueError("reasoning_error_study requires a non-empty 'variants' list.")

    outputs_map = dict(params.get("outputs") or {})
    seed = int(params.get("seed", 0))
    model_identity = _resolve_model_identity(params.get("model"))
    plan_digest = common.digest(
        _json_safe(
            {
                "operation": "reasoning_error_study",
                "task_type": task_type,
                "cases": cases,
                "variants": variants,
                "seed": seed,
                "model_revision": model_identity["revision"],
            }
        )
    )

    trials: list[dict[str, Any]] = []
    linked_failures: list[dict[str, Any]] = []
    by_stratum: dict[str, list[dict[str, Any]]] = {}
    by_variant: dict[str, list[dict[str, Any]]] = {}
    budget = {"bytes": 0}

    total_pairs = max(1, len(cases) * len(variants))
    done = 0
    for c_idx, case in enumerate(cases):
        if not isinstance(case, dict):
            raise ValueError("Each case must be a dict.")
        case_id = str(case.get("id") or f"case_{c_idx}")
        expected, stratum = _expected_for_case(case, task_type)

        for v_idx, variant in enumerate(variants):
            _check(ctx)
            if not isinstance(variant, dict):
                raise ValueError("Each variant must be a dict.")
            variant_id = str(variant.get("id") or f"variant_{v_idx}")
            exact_input = _render_task_input(case, variant, task_type)
            trial_id = f"reason_{_sanitize_slug(case_id)}_{_sanitize_slug(variant_id)}"

            override = (
                outputs_map.get(trial_id)
                or outputs_map.get(f"{case_id}::{variant_id}")
                or outputs_map.get(case_id)
            )
            if isinstance(override, dict):
                observed = str(override.get("output", ""))
                captured_steps = list(override.get("captured_steps") or [])
                if override.get("captured_step") is not None:
                    captured_steps.append(dict(override["captured_step"]))
                source = "supplied_output"
            elif override is not None:
                observed = str(override)
                captured_steps = []
                source = "supplied_output"
            else:
                observed = expected
                captured_steps = _addition_steps(int(case["a"]), int(case["b"])) if task_type == "arithmetic" and str(case.get("operator", "+")) == "+" else []
                source = "reference_solver"

            if not captured_steps:
                captured_steps = [
                    {
                        "step_index": 0,
                        "hook": "final_answer",
                        "input": exact_input,
                        "observed": observed,
                        "expected": expected,
                    }
                ]

            captured_step = captured_steps[-1]
            captured_step_id = str(
                captured_step.get("step_id")
                or f"{trial_id}_step_{captured_step.get('step_index', len(captured_steps) - 1)}"
            )
            captured_step = dict(captured_step)
            captured_step["step_id"] = captured_step_id

            correct = observed.strip() == expected.strip()
            numeric_delta: float | None = None
            error_type: str | None = None
            if not correct:
                try:
                    numeric_delta = float(observed.strip()) - float(expected.strip())
                    if task_type == "arithmetic" and stratum == "carry" and abs(numeric_delta) in {10.0, 100.0}:
                        error_type = "carry_error"
                    elif abs(numeric_delta) == 1.0:
                        error_type = "off_by_one"
                    else:
                        error_type = "wrong_value"
                except ValueError:
                    error_type = "format_or_symbolic_error"

            trial_record = {
                "trial_id": trial_id,
                "case_id": case_id,
                "variant_id": variant_id,
                "task_type": task_type,
                "stratum": stratum,
                "exact_input": exact_input,
                "expected_answer": expected,
                "observed_output": observed,
                "correct": correct,
                "error_type": error_type,
                "numeric_delta": numeric_delta,
                "captured_step_id": captured_step_id,
                "captured_step": captured_step,
                "captured_steps": captured_steps,
                "output_source": source,
            }
            saved_trial = _write_json(ctx, f"reasoning_trials/{trial_id}.json", trial_record, budget)
            trial_record["trial_artifact"] = saved_trial

            trials.append(trial_record)
            by_stratum.setdefault(stratum, []).append(trial_record)
            by_variant.setdefault(variant_id, []).append(trial_record)

            if not correct:
                linked_failures.append(
                    {
                        "trial_id": trial_id,
                        "case_id": case_id,
                        "variant_id": variant_id,
                        "stratum": stratum,
                        "exact_input": exact_input,
                        "expected_answer": expected,
                        "observed_output": observed,
                        "error_type": error_type,
                        "numeric_delta": numeric_delta,
                        "captured_step_id": captured_step_id,
                        "captured_step": captured_step,
                        "trial_artifact_path": saved_trial["relative_path"],
                        "trial_artifact_sha256": saved_trial["sha256"],
                    }
                )
            done += 1
            _progress(ctx, 0.1 + 0.8 * (done / total_pairs), f"Scored {trial_id}")

    total_correct = sum(1 for t in trials if t["correct"])
    stratum_summary = {
        s: _wilson_ci(sum(1 for t in grp if t["correct"]), len(grp))
        for s, grp in sorted(by_stratum.items())
    }
    variant_summary = {
        v: _wilson_ci(sum(1 for t in grp if t["correct"]), len(grp))
        for v, grp in sorted(by_variant.items())
    }

    # Matched variant comparison paired by case_id.
    variant_ids = [str(v.get("id") or f"variant_{i}") for i, v in enumerate(variants)]
    matched_pairs: list[dict[str, Any]] = []
    if len(variant_ids) >= 2:
        base_v = variant_ids[0]
        by_case_var = {(t["case_id"], t["variant_id"]): t for t in trials}
        for other_v in variant_ids[1:]:
            both_correct = 0
            only_base = 0
            only_other = 0
            both_wrong = 0
            for case in cases:
                cid = str(case.get("id"))
                tb = by_case_var.get((cid, base_v))
                to = by_case_var.get((cid, other_v))
                if tb is None or to is None:
                    continue
                if tb["correct"] and to["correct"]:
                    both_correct += 1
                elif tb["correct"] and not to["correct"]:
                    only_base += 1
                elif not tb["correct"] and to["correct"]:
                    only_other += 1
                else:
                    both_wrong += 1
            paired_n = both_correct + only_base + only_other + both_wrong
            matched_pairs.append(
                {
                    "left_variant": base_v,
                    "right_variant": other_v,
                    "paired_cases": paired_n,
                    "both_correct": both_correct,
                    "only_left_correct": only_base,
                    "only_right_correct": only_other,
                    "both_wrong": both_wrong,
                    "accuracy_delta": round((only_other - only_base) / paired_n, 6) if paired_n else None,
                }
            )

    result = {
        "schema": "DEEPTRAINER.reasoning_error_study/1.0",
        "study_id": f"reason_{plan_digest[:12]}",
        "plan_digest": plan_digest,
        "task_type": task_type,
        "model_identity": model_identity,
        "overall_accuracy": _wilson_ci(total_correct, len(trials)),
        "by_stratum": stratum_summary,
        "by_variant": variant_summary,
        "matched_variant_comparison": matched_pairs,
        "failure_count": len(linked_failures),
        "linked_failures": linked_failures,
        "trials": trials,
    }
    result["artifact"] = _write_json(ctx, f"studies/{result['study_id']}.json", result, budget)
    result["evidence_digest"] = common.digest(_json_safe({k: v for k, v in result.items() if k != "artifact"}))
    _progress(ctx, 1.0, "Reasoning error study complete")
    return _json_safe(result)


# ---------------------------------------------------------------------------
# S20-R04 / S20-T04: Alternative designs comparison
# ---------------------------------------------------------------------------

def _evaluate_tiny_design_variant(
    variant_spec: dict[str, Any],
    eval_sequences: list[list[int]],
    model_path: str,
) -> dict[str, Any]:
    import torch
    from deeptrainer import inference, models

    base_config, base_weights = models.load_model(model_path)
    cfg = copy.deepcopy(base_config)
    weights = {k: v.clone() for k, v in base_weights.items()}

    kind = str(variant_spec.get("kind", "identity")).lower()
    base_layers = int(cfg.get("layers", 2))
    width = int(cfg.get("width", cfg.get("d_model", 8)))
    heads = int(cfg.get("heads", cfg.get("n_heads", 2)))
    kv_heads = int(cfg.get("kv_heads", heads))
    head_dim = width // max(1, heads)

    hook = None
    max_seq_len = max(len(seq) for seq in eval_sequences)
    retained_positions = max_seq_len

    if kind == "identity":
        pass
    elif kind == "removed_block":
        remove_count = int(variant_spec.get("remove_blocks", 1))
        new_layers = max(1, base_layers - remove_count)
        cfg["layers"] = new_layers
        weights = {
            k: v
            for k, v in weights.items()
            if not (k.startswith("blocks.") and int(k.split(".")[1]) >= new_layers)
        }
    elif kind == "alternative_memory":
        memory_window = max(1, int(variant_spec.get("memory_window", 2)))
        retained_positions = min(max_seq_len, memory_window)

        def _sliding_window_hook(name: str, tensor: Any) -> Any:
            if name.endswith(".scores") and tensor.ndim == 4:
                seq_q = tensor.shape[-2]
                seq_k = tensor.shape[-1]
                q_idx = torch.arange(seq_q, device=tensor.device).unsqueeze(1)
                k_idx = torch.arange(seq_k, device=tensor.device).unsqueeze(0)
                too_old = (q_idx - k_idx) >= memory_window
                if bool(too_old.any()):
                    masked = tensor.clone()
                    masked = masked.masked_fill(too_old.unsqueeze(0).unsqueeze(0), -1e9)
                    return masked
            return None

        hook = _sliding_window_hook
    else:
        raise ValueError(f"Unsupported design variant kind: {kind!r}")

    layers_eff = int(cfg.get("layers", base_layers))
    unique_params = int(sum(t.numel() for t in weights.values()))
    param_bytes = int(sum(t.numel() * t.element_size() for t in weights.values()))
    elem_bytes = 4
    kv_cache_bytes = int(2 * layers_eff * 1 * retained_positions * kv_heads * head_dim * elem_bytes)
    vocab_size = int(cfg.get("vocab", weights["tokens"].shape[0]))
    activation_bytes = int((max_seq_len * width * 4 + max_seq_len * vocab_size) * elem_bytes)
    peak_memory_bytes = int(param_bytes + kv_cache_bytes + activation_bytes)

    total_preds = 0
    correct_preds = 0
    nll_sum = 0.0

    t0 = time.perf_counter()
    with torch.no_grad():
        for seq in eval_sequences:
            if len(seq) < 2:
                continue
            ids = torch.tensor([seq], dtype=torch.long)
            logits = inference.forward(weights, ids, cfg, hook=hook)
            pred_logits = logits[0, :-1, :]
            targets = ids[0, 1:]
            preds = pred_logits.argmax(dim=-1)
            correct_preds += int((preds == targets).sum().item())
            total_preds += int(targets.numel())
            log_probs = torch.log_softmax(pred_logits, dim=-1)
            nll_sum += float((-log_probs[torch.arange(targets.numel()), targets]).sum().item())
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    return {
        "layers": layers_eff,
        "retained_kv_positions": retained_positions,
        "parameters": unique_params,
        "parameter_bytes": param_bytes,
        "kv_cache_bytes": kv_cache_bytes,
        "peak_memory_bytes": peak_memory_bytes,
        "latency_ms": round(elapsed_ms, 6),
        "accuracy": _wilson_ci(correct_preds, total_preds),
        "mean_nll": round(nll_sum / total_preds, 6) if total_preds > 0 else None,
        "measurement_mode": "executed_tiny_fp32",
    }


def alternative_design_study(params: dict[str, Any], ctx: Any) -> dict[str, Any]:
    """S20-R04 / S20-T04: Compare identity control, removed block, and alternative memory designs with budget audit."""
    _check(ctx)
    _progress(ctx, 0.05, "Preparing alternative design study")
    params = dict(params or {})

    model_path = str(params.get("model") or "")
    model_identity = _resolve_model_identity(model_path)

    eval_sequences = params.get("eval_sequences")
    if eval_sequences is None:
        train_fx = common.fixture("TRAIN")
        eval_sequences = list(train_fx.get("held_out_sequences") or [[1, 3, 7, 3, 7]])
    if not isinstance(eval_sequences, list) or not eval_sequences:
        raise ValueError("eval_sequences must be a non-empty list of token ID sequences.")

    variants_input = params.get("variants")
    if variants_input is None:
        variants_input = [
            {
                "id": "identity_control",
                "kind": "identity",
                "is_control": True,
                "budget": {
                    "training_steps": 8,
                    "data_exposure_tokens": 160,
                    "compute_flops": 250000,
                    "precision": "float32",
                },
            },
            {
                "id": "removed_block",
                "kind": "removed_block",
                "remove_blocks": 1,
                "budget": {
                    "training_steps": 8,
                    "data_exposure_tokens": 160,
                    "compute_flops": 140000,
                    "precision": "float32",
                },
            },
            {
                "id": "alternative_memory",
                "kind": "alternative_memory",
                "memory_window": 2,
                "budget": {
                    "training_steps": 8,
                    "data_exposure_tokens": 320,
                    "compute_flops": 260000,
                    "precision": "float32",
                },
            },
        ]

    if not isinstance(variants_input, list) or len(variants_input) < 2:
        raise ValueError("alternative_design_study requires at least 2 variants (including an identity control).")

    control_idx = 0
    for idx, v in enumerate(variants_input):
        if isinstance(v, dict) and (v.get("is_control") or str(v.get("kind", "")).lower() == "identity"):
            control_idx = idx
            break

    budget_fields = list(
        params.get("budget_fields")
        or ["training_steps", "data_exposure_tokens", "compute_flops", "precision"]
    )
    budget_tolerance = float(params.get("budget_tolerance", 0.0))

    evaluated_variants: list[dict[str, Any]] = []
    for idx, spec in enumerate(variants_input):
        _check(ctx)
        if not isinstance(spec, dict) or not spec.get("id"):
            raise ValueError("Each variant must be a dict with an 'id'.")
        vid = str(spec["id"])
        v_budget = dict(spec.get("budget") or {})
        supplied = spec.get("metrics")

        if isinstance(supplied, dict):
            acc_val = supplied.get("accuracy")
            if isinstance(acc_val, dict):
                acc_obj = acc_val
            else:
                denom = int(supplied.get("eval_denominator", 100))
                correct = int(round(float(acc_val or 0.0) * denom))
                acc_obj = _wilson_ci(correct, denom)
            measured = {
                "layers": int(supplied.get("layers", 2)),
                "retained_kv_positions": int(supplied.get("retained_kv_positions", 0)),
                "parameters": int(supplied.get("parameters", 0)),
                "parameter_bytes": int(supplied.get("parameter_bytes", int(supplied.get("parameters", 0)) * 4)),
                "kv_cache_bytes": int(supplied.get("kv_cache_bytes", 0)),
                "peak_memory_bytes": int(supplied.get("peak_memory_bytes", 0)),
                "latency_ms": float(supplied.get("latency_ms", 0.0)),
                "accuracy": acc_obj,
                "mean_nll": supplied.get("mean_nll"),
                "measurement_mode": "supplied_metrics",
            }
        else:
            measured = _evaluate_tiny_design_variant(spec, eval_sequences, model_path)
            common.guard(measured["peak_memory_bytes"], _memory_limit(ctx))

        evaluated_variants.append(
            {
                "id": vid,
                "kind": str(spec.get("kind", "custom")),
                "is_control": idx == control_idx,
                "budget": v_budget,
                "data_exposure": v_budget.get("data_exposure_tokens"),
                "parameters": measured["parameters"],
                "accuracy": measured["accuracy"],
                "latency_ms": measured["latency_ms"],
                "peak_memory_bytes": measured["peak_memory_bytes"],
                "kv_cache_bytes": measured["kv_cache_bytes"],
                "parameter_bytes": measured["parameter_bytes"],
                "layers": measured["layers"],
                "retained_kv_positions": measured["retained_kv_positions"],
                "mean_nll": measured["mean_nll"],
                "measurement_mode": measured["measurement_mode"],
            }
        )
        _progress(ctx, 0.1 + 0.7 * ((idx + 1) / len(variants_input)), f"Evaluated variant {vid}")

    control = evaluated_variants[control_idx]

    # S20-T04: Audit and flag unmatched budgets BEFORE presenting differences.
    unmatched_budgets: list[dict[str, Any]] = []
    variant_budget_flags: dict[str, list[dict[str, Any]]] = {v["id"]: [] for v in evaluated_variants}
    for v in evaluated_variants:
        if v["id"] == control["id"]:
            continue
        for field in budget_fields:
            c_val = control["budget"].get(field)
            v_val = v["budget"].get(field)
            mismatch = False
            if c_val is None and v_val is None:
                continue
            if isinstance(c_val, (int, float)) and isinstance(v_val, (int, float)):
                denom = max(abs(float(c_val)), 1e-12)
                if abs(float(v_val) - float(c_val)) > budget_tolerance * denom:
                    mismatch = True
            elif c_val != v_val:
                mismatch = True
            if mismatch:
                entry = {
                    "variant_id": v["id"],
                    "control_id": control["id"],
                    "field": field,
                    "control_value": c_val,
                    "variant_value": v_val,
                    "warning": (
                        f"Unmatched budget on '{field}': control={c_val!r} vs {v['id']}={v_val!r}. "
                        "Interpret quality/efficiency differences with budget confound noted."
                    ),
                }
                unmatched_budgets.append(entry)
                variant_budget_flags[v["id"]].append(entry)

    budget_audit = {
        "control_id": control["id"],
        "checked_fields": budget_fields,
        "budgets_matched": len(unmatched_budgets) == 0,
        "unmatched_count": len(unmatched_budgets),
        "unmatched_budgets": unmatched_budgets,
        "flagged_before_differences": True,
    }

    differences: list[dict[str, Any]] = []
    c_acc = control["accuracy"].get("rate")
    for v in evaluated_variants:
        if v["id"] == control["id"]:
            continue
        v_acc = v["accuracy"].get("rate")
        flags = variant_budget_flags[v["id"]]
        differences.append(
            {
                "variant_id": v["id"],
                "control_id": control["id"],
                "budget_matched": len(flags) == 0,
                "budget_warnings": [f["warning"] for f in flags],
                "delta_parameters": int(v["parameters"]) - int(control["parameters"]),
                "delta_data_exposure": (
                    (v["data_exposure"] - control["data_exposure"])
                    if isinstance(v["data_exposure"], (int, float))
                    and isinstance(control["data_exposure"], (int, float))
                    else None
                ),
                "delta_accuracy": (
                    round(float(v_acc) - float(c_acc), 6)
                    if isinstance(v_acc, (int, float)) and isinstance(c_acc, (int, float))
                    else None
                ),
                "accuracy_denominator": v["accuracy"].get("denominator"),
                "delta_latency_ms": round(float(v["latency_ms"]) - float(control["latency_ms"]), 6),
                "delta_peak_memory_bytes": int(v["peak_memory_bytes"]) - int(control["peak_memory_bytes"]),
                "delta_kv_cache_bytes": int(v["kv_cache_bytes"]) - int(control["kv_cache_bytes"]),
            }
        )

    plan_digest = common.digest(
        _json_safe(
            {
                "operation": "alternative_design_study",
                "model_revision": model_identity["revision"],
                "variants": variants_input,
                "eval_sequences": eval_sequences,
                "budget_fields": budget_fields,
            }
        )
    )

    result = {
        "schema": "DEEPTRAINER.alternative_design_study/1.0",
        "study_id": f"design_{plan_digest[:12]}",
        "plan_digest": plan_digest,
        "model_identity": model_identity,
        "presentation_order": ["budget_audit", "variants", "differences"],
        "budget_audit": budget_audit,
        "variants": evaluated_variants,
        "differences": differences,
    }
    budget = {"bytes": 0}
    result["artifact"] = _write_json(ctx, f"studies/{result['study_id']}.json", result, budget)
    result["evidence_digest"] = common.digest(_json_safe({k: v for k, v in result.items() if k != "artifact"}))
    _progress(ctx, 1.0, "Alternative design study complete")
    return _json_safe(result)


# ---------------------------------------------------------------------------
# S20-R05 / S20-T05: Knowledge timeline
# ---------------------------------------------------------------------------

def knowledge_timeline_study(params: dict[str, Any], ctx: Any) -> dict[str, Any]:
    """S20-R05 / S20-T05: Link checkpoint skill changes, missing steps, uncertainty, drops, features, circuits, and counterexamples."""
    _check(ctx)
    _progress(ctx, 0.05, "Preparing knowledge timeline study")
    params = dict(params or {})

    raw_series = params.get("series")
    if raw_series is None:
        raw_series = common.fixture("SERIES")
    if not isinstance(raw_series, list) or not raw_series:
        raise ValueError("knowledge_timeline_study requires a non-empty 'series' list.")

    threshold = float(params.get("threshold", 0.75))
    schedule_interval = params.get("schedule_interval", 10)
    expected_steps = params.get("expected_steps")
    default_denominator = params.get("denominator")
    counterexamples_in = list(params.get("counterexamples") or [])
    feature_links = dict(params.get("feature_links") or {})
    circuit_links = dict(params.get("circuit_links") or {})
    withheld_prompts = list(params.get("withheld_prompts") or [])

    observed_by_step: dict[int, dict[str, Any]] = {}
    input_steps_order: list[int] = []
    for entry in raw_series:
        if not isinstance(entry, dict) or "step" not in entry:
            raise ValueError("Each series entry must be a dict containing 'step'.")
        step = int(entry["step"])
        input_steps_order.append(step)
        if step in observed_by_step:
            raise ValueError(f"Duplicate step in timeline series: {step}")
        observed_by_step[step] = copy.deepcopy(entry)

    sorted_obs_steps = sorted(observed_by_step.keys())
    was_shuffled = input_steps_order != sorted_obs_steps

    if expected_steps is not None:
        all_steps = sorted({int(s) for s in expected_steps} | set(sorted_obs_steps))
    elif schedule_interval is not None and int(schedule_interval) > 0:
        interval_i = int(schedule_interval)
        min_s, max_s = sorted_obs_steps[0], sorted_obs_steps[-1]
        grid = list(range(min_s, max_s + 1, interval_i))
        all_steps = sorted(set(grid) | set(sorted_obs_steps))
    else:
        all_steps = list(sorted_obs_steps)

    # Index counterexamples by step.
    counterexamples_by_step: dict[int, list[dict[str, Any]]] = {}
    normalized_counterexamples: list[dict[str, Any]] = []
    for idx, ce in enumerate(counterexamples_in):
        if not isinstance(ce, dict):
            raise ValueError("Each counterexample must be a dict.")
        ce_step = int(ce.get("step", sorted_obs_steps[-1]))
        ce_rec = {
            "id": str(ce.get("id") or f"ce_{idx}"),
            "step": ce_step,
            "prompt": str(ce.get("prompt", "")),
            "expected": ce.get("expected"),
            "observed": ce.get("observed"),
            "status": str(ce.get("status", "contradicted")),
            "reason": str(ce.get("reason", "contradicted_example")),
            "feature_ids": list(ce.get("feature_ids") or []),
            "circuit_ids": list(ce.get("circuit_ids") or []),
        }
        counterexamples_by_step.setdefault(ce_step, []).append(ce_rec)
        normalized_counterexamples.append(ce_rec)

    plot_points: list[dict[str, Any]] = []
    missing_checkpoints: list[int] = []
    regressions: list[dict[str, Any]] = []
    first_crossing_interval: list[int] | None = None
    first_crossing_label: str | None = None
    confirmed_at: int | None = None

    prev_obs_step: int | None = None
    prev_obs_score: float | None = None
    missing_since_prev: list[int] = []

    for idx, step in enumerate(all_steps):
        _check(ctx)
        raw_entry = observed_by_step.get(step)
        step_key = str(step)
        point_features = list(feature_links.get(step_key) or feature_links.get(step) or [])
        point_circuits = list(circuit_links.get(step_key) or circuit_links.get(step) or [])

        if raw_entry is None or raw_entry.get("score") is None:
            missing_checkpoints.append(step)
            missing_since_prev.append(step)
            step_ces = counterexamples_by_step.get(step, [])
            plot_points.append(
                {
                    "step": step,
                    "checkpoint_id": f"ckpt_{step}",
                    "score": None,
                    "missing": True,
                    "status": "missing",
                    "interval": [prev_obs_step, step] if prev_obs_step is not None else None,
                    "interval_label": f"({prev_obs_step}, {step}]" if prev_obs_step is not None else None,
                    "uncertainty": {
                        "status": "unavailable",
                        "reason": "missing_checkpoint",
                        "denominator": None,
                        "ci_low": None,
                        "ci_high": None,
                    },
                    "delta_from_previous": None,
                    "drop": None,
                    "regression_detected": False,
                    "event": "missing_checkpoint",
                    "feature_ids": point_features,
                    "circuit_ids": point_circuits,
                    "example_ids": [c["id"] for c in step_ces],
                    "counterexample_ids": [c["id"] for c in step_ces if c["status"] == "contradicted"],
                    "examples": step_ces,
                }
            )
            continue

        score = float(raw_entry["score"])
        if not math.isfinite(score):
            raise ValueError(f"Non-finite score at step {step}: {score!r}")

        point_examples: list[dict[str, Any]] = []
        for ex in list(raw_entry.get("examples") or []):
            if isinstance(ex, dict):
                point_examples.append(
                    {
                        "id": str(ex.get("id") or f"ex_{step}_{len(point_examples)}"),
                        "step": step,
                        "prompt": str(ex.get("prompt", "")),
                        "expected": ex.get("expected"),
                        "observed": ex.get("observed"),
                        "status": str(ex.get("status", "supported")),
                    }
                )
        for ce in counterexamples_by_step.get(step, []):
            if not any(e["id"] == ce["id"] for e in point_examples):
                point_examples.append(ce)

        if raw_entry.get("feature_ids"):
            point_features = sorted(set(point_features) | {str(f) for f in raw_entry["feature_ids"]})
        if raw_entry.get("circuit_ids"):
            point_circuits = sorted(set(point_circuits) | {str(c) for c in raw_entry["circuit_ids"]})

        # Compute uncertainty transparently.
        if isinstance(raw_entry.get("uncertainty"), dict):
            uncertainty = dict(raw_entry["uncertainty"])
        else:
            denom = raw_entry.get("denominator", raw_entry.get("n", default_denominator))
            if denom is None and withheld_prompts:
                denom = len(withheld_prompts)
            if denom is not None and int(denom) > 0:
                n_int = int(denom)
                k_est = int(round(max(0.0, min(1.0, score)) * n_int))
                uncertainty = _wilson_ci(k_est, n_int)
            else:
                uncertainty = {
                    "status": "unavailable",
                    "reason": "no_sample_denominator_supplied",
                    "denominator": None,
                    "ci_low": None,
                    "ci_high": None,
                }

        interval = [prev_obs_step, step] if prev_obs_step is not None else None
        interval_label = f"({prev_obs_step}, {step}]" if prev_obs_step is not None else None
        delta = round(score - prev_obs_score, 6) if prev_obs_score is not None else None
        drop = round(prev_obs_score - score, 6) if (prev_obs_score is not None and score < prev_obs_score) else 0.0

        event = "observation"
        regression_detected = False
        if prev_obs_score is not None:
            if first_crossing_interval is None and prev_obs_score < threshold <= score:
                first_crossing_interval = [prev_obs_step, step]
                first_crossing_label = f"({prev_obs_step}, {step}]"
                event = "threshold_crossing"
            elif first_crossing_interval is not None and confirmed_at is None and score >= threshold:
                confirmed_at = step
                event = "confirmed"
            elif prev_obs_score >= threshold > score:
                regression_detected = True
                event = "regression_below_threshold"
                regressions.append(
                    {
                        "from_step": prev_obs_step,
                        "to_step": step,
                        "interval": [prev_obs_step, step],
                        "missing_intermediate_steps": list(missing_since_prev),
                        "from_score": prev_obs_score,
                        "to_score": score,
                        "delta": delta,
                        "drop": drop,
                        "fell_below_threshold": True,
                    }
                )
            elif score < prev_obs_score:
                regression_detected = True
                event = "score_drop"
                regressions.append(
                    {
                        "from_step": prev_obs_step,
                        "to_step": step,
                        "interval": [prev_obs_step, step],
                        "missing_intermediate_steps": list(missing_since_prev),
                        "from_score": prev_obs_score,
                        "to_score": score,
                        "delta": delta,
                        "drop": drop,
                        "fell_below_threshold": score < threshold,
                    }
                )

        example_ids = [e["id"] for e in point_examples]
        contra_ids = [e["id"] for e in point_examples if e.get("status") == "contradicted"]

        plot_points.append(
            {
                "step": step,
                "checkpoint_id": str(raw_entry.get("checkpoint_id") or f"ckpt_{step}"),
                "score": score,
                "missing": False,
                "status": "observed",
                "above_threshold": score >= threshold,
                "interval": interval,
                "interval_label": interval_label,
                "missing_intermediate_steps": list(missing_since_prev),
                "uncertainty": uncertainty,
                "delta_from_previous": delta,
                "drop": drop,
                "regression_detected": regression_detected,
                "event": event,
                "feature_ids": point_features,
                "circuit_ids": point_circuits,
                "example_ids": example_ids,
                "counterexample_ids": contra_ids,
                "examples": point_examples,
            }
        )
        prev_obs_step = step
        prev_obs_score = score
        missing_since_prev = []
        _progress(ctx, 0.1 + 0.8 * ((idx + 1) / len(all_steps)), f"Processed step {step}")

    plan_digest = common.digest(
        _json_safe(
            {
                "operation": "knowledge_timeline_study",
                "series": sorted(raw_series, key=lambda x: int(x["step"])),
                "threshold": threshold,
                "schedule_interval": schedule_interval,
                "counterexamples": normalized_counterexamples,
            }
        )
    )

    result = {
        "schema": "DEEPTRAINER.knowledge_timeline/1.0",
        "study_id": f"timeline_{plan_digest[:12]}",
        "plan_digest": plan_digest,
        "threshold": threshold,
        "input_was_shuffled": was_shuffled,
        "first_crossing_interval": first_crossing_interval,
        "first_crossing_label": first_crossing_label,
        "confirmed_at": confirmed_at,
        "missing_checkpoints": missing_checkpoints,
        "regressions": regressions,
        "counterexamples": normalized_counterexamples,
        "withheld_prompt_count": len(withheld_prompts),
        "observed_count": len(sorted_obs_steps),
        "scheduled_count": len(all_steps),
        "plot_points": plot_points,
    }
    budget = {"bytes": 0}
    result["artifact"] = _write_json(ctx, f"studies/{result['study_id']}.json", result, budget)
    result["evidence_digest"] = common.digest(_json_safe({k: v for k, v in result.items() if k != "artifact"}))
    _progress(ctx, 1.0, "Knowledge timeline study complete")
    return _json_safe(result)


# ---------------------------------------------------------------------------
# S20-R06 / S20-T06: Assisted enquiry with grant & budget governance
# ---------------------------------------------------------------------------

def _execute_bounded_route_trial(trial_spec: dict[str, Any], seed: int) -> dict[str, Any]:
    route = common.fixture("ROUTE")
    head_a = list(route["head_A"])
    head_b = list(route["head_B"])
    proj = route["output_projection"]
    intervention = str(trial_spec.get("intervention", "A_head0_into_B"))

    vec = list(head_b)
    if intervention == "A_head0_into_B":
        vec[0] = head_a[0]
    elif intervention == "A_head1_into_B":
        vec[1] = head_a[1]
    elif intervention == "B_baseline" or intervention == "identity":
        vec = list(head_b)
    elif intervention == "A_baseline":
        vec = list(head_a)
    elif intervention == "zero_head0":
        vec[0] = 0
    elif intervention == "reverse_B_head0_into_A":
        vec = list(head_a)
        vec[0] = head_b[0]
    else:
        vec = list(head_b)

    logit_0 = sum(vec[i] * proj[i][0] for i in range(len(vec)))
    logit_1 = sum(vec[i] * proj[i][1] for i in range(len(vec)))
    margin = float(logit_0 - logit_1)
    return {
        "intervention": intervention,
        "ordered_candidates": list(route["ordered_candidates"]),
        "logits": [float(logit_0), float(logit_1)],
        "margin": margin,
        "seed": int(seed),
    }


def _evaluate_proposal(
    proposal: dict[str, Any],
    pinned_model_revision: str,
    grant: dict[str, Any] | None,
    ctx: Any,
) -> tuple[bool, str | None, str]:
    hypothesis = str(proposal.get("hypothesis", "")).strip()
    falsification = str(proposal.get("falsification_criterion", "")).strip()
    controls = list(proposal.get("controls") or [])
    prop_model = str(proposal.get("model_revision") or "")
    plan = dict(proposal.get("plan") or {})
    trials = list(plan.get("trials") or [])
    trial_count = int(plan.get("trial_count", len(trials)))
    est_cost = float(plan.get("estimated_cost", 0.0))
    est_mem = int(plan.get("estimated_memory_bytes", 0))
    est_disk = int(plan.get("estimated_disk_bytes", 0))

    if not hypothesis or not falsification:
        return False, "not_falsifiable", "Proposal must state a falsifiable hypothesis and falsification_criterion."
    if not controls:
        return False, "missing_controls", "Proposal must include at least one explicit control."
    if prop_model != pinned_model_revision:
        return (
            False,
            "model_identity_mismatch",
            f"Proposal model_revision {prop_model!r} does not match pinned {pinned_model_revision!r}.",
        )
    if not isinstance(grant, dict) or not grant.get("approved", False):
        return False, "permission_denied", "Matching approved user grant is required before dispatch."
    grant_rev = grant.get("model_revision")
    if grant_rev is not None and str(grant_rev) != pinned_model_revision:
        return False, "grant_model_mismatch", "User grant model_revision does not match pinned model."

    allowed_ops = grant.get("allowed_operations")
    if allowed_ops is not None:
        allowed_set = {str(op) for op in allowed_ops}
        for op in list(plan.get("operations") or []):
            if str(op) not in allowed_set:
                return False, "operation_not_granted", f"Operation {op!r} is outside user grant scope."

    max_trials = grant.get("max_trials")
    if max_trials is not None and trial_count > int(max_trials):
        return (
            False,
            "over_budget",
            f"Proposal requests {trial_count} trials, exceeding granted budget of {int(max_trials)} trials.",
        )
    max_cost = grant.get("max_cost")
    if max_cost is not None and est_cost > float(max_cost):
        return (
            False,
            "over_budget",
            f"Proposal estimated_cost={est_cost} exceeds grant max_cost={float(max_cost)}.",
        )
    if est_mem > _memory_limit(ctx):
        return False, "over_memory_budget", f"Proposal memory {est_mem} exceeds ctx.memory {_memory_limit(ctx)}."
    if est_disk > _disk_limit(ctx):
        return False, "over_disk_budget", f"Proposal disk {est_disk} exceeds ctx.disk {_disk_limit(ctx)}."

    return True, None, "Approved within grant and budget limits."


def assisted_enquiry(params: dict[str, Any], ctx: Any) -> dict[str, Any]:
    """S20-R06 / S20-T06: Manual or optional-assistant hypothesis proposal, grant/budget gating, and immutable notebook audit."""
    _check(ctx)
    _progress(ctx, 0.05, "Preparing assisted enquiry")
    params = dict(params or {})

    mode = str(params.get("mode", "manual")).lower()
    if mode not in {"manual", "mock_assistant", "proposal"}:
        raise ValueError(f"Unsupported assisted_enquiry mode: {mode!r}")

    if "notebook" in params or "notebook_path" in params:
        nb = _ensure_notebook_structure(_load_notebook_input(params, ctx))
    else:
        model_id = _resolve_model_identity(params.get("model"))
        nb = _ensure_notebook_structure(
            {
                "title": str(params.get("title", "Guided Enquiry Notebook")),
                "question": str(params.get("question", "Which head causally mediates ROUTE channel output?")),
                "model_identity": model_id,
            }
        )

    pinned_rev = str(
        params.get("model_revision")
        or nb.get("model_identity", {}).get("revision")
        or _resolve_model_identity(params.get("model"))["revision"]
    )
    if not nb.get("model_identity"):
        nb["model_identity"] = _resolve_model_identity(params.get("model"))
        nb["model_identity"]["revision"] = pinned_rev

    seed = int(params.get("seed", 7))
    grant = params.get("grant")
    budget = {"bytes": 0}

    if mode == "manual":
        # Complete the study manually with no assistant involvement.
        manual_trials = list(
            params.get("trials")
            or [
                {"id": "manual_t1", "intervention": "A_head0_into_B"},
                {"id": "manual_t2", "intervention": "A_head1_into_B"},
            ]
        )
        controls = list(params.get("controls") or ["identity", "other_head"])
        hypothesis = str(params.get("hypothesis", "Head 0 mediates channel selection while Head 1 does not."))
        plan_obj = {
            "plan_id": f"plan_manual_{uuid.uuid4().hex[:8]}",
            "origin": "manual",
            "assistant_used": False,
            "model_revision": pinned_rev,
            "hypothesis": hypothesis,
            "controls": controls,
            "trials": manual_trials,
            "seed": seed,
        }
        plan_obj["plan_digest"] = common.digest(_json_safe(plan_obj))
        nb["plans"].append(plan_obj)

        run_records: list[dict[str, Any]] = []
        for idx, tspec in enumerate(manual_trials):
            _check(ctx)
            tid = str(tspec.get("id") or f"manual_trial_{idx + 1}")
            outcome = _execute_bounded_route_trial(tspec, seed + idx)
            run_id = f"run_{_sanitize_slug(tid)}_{common.digest(_json_safe(outcome))[:8]}"
            run_rec = {
                "run_id": run_id,
                "plan_digest": plan_obj["plan_digest"],
                "model_revision": pinned_rev,
                "origin": "manual",
                "assistant_used": False,
                "status": "succeeded",
                "timestamp_utc": _utc_now(),
                "metrics": outcome,
            }
            run_rec["artifact"] = _write_json(ctx, f"runs/{run_id}.json", run_rec, budget)
            nb["runs"].append(run_rec)
            run_records.append(run_rec)
            _progress(ctx, 0.2 + 0.7 * ((idx + 1) / max(1, len(manual_trials))), f"Executed manual trial {tid}")

        nb["updated_utc"] = _utc_now()
        nb["notebook_digest"] = _compute_notebook_digest(nb)
        saved_nb = _write_json(ctx, f"notebooks/{nb['notebook_id']}.json", nb, budget)
        _progress(ctx, 1.0, "Manual enquiry complete")
        return _json_safe(
            {
                "mode": "manual",
                "assistant_used": False,
                "model_revision": pinned_rev,
                "plan_digest": plan_obj["plan_digest"],
                "executed_runs": run_records,
                "proposal_results": [],
                "notebook": nb,
                "notebook_artifact": saved_nb,
            }
        )

    # Assisted mode ("mock_assistant" or explicit "proposal" list).
    proposals_in = params.get("proposals")
    if proposals_in is None:
        if mode == "mock_assistant":
            proposals_in = [
                {
                    "proposal_id": "prop_over_budget_1",
                    "proposer": "mock_assistant",
                    "hypothesis": "All 12 head combinations must be swept exhaustively to identify channel routing.",
                    "falsification_criterion": "Null margin change (<= 0.01) across all head interventions.",
                    "controls": ["identity", "other_head", "reverse"],
                    "model_revision": pinned_rev,
                    "plan": {
                        "trial_count": 12,
                        "estimated_cost": 12.0,
                        "operations": ["route_intervention"],
                        "trials": [{"id": f"sweep_{i}", "intervention": "A_head0_into_B"} for i in range(12)],
                    },
                },
                {
                    "proposal_id": "prop_revised_2trials",
                    "proposer": "mock_assistant",
                    "supersedes": "prop_over_budget_1",
                    "hypothesis": "Replacing Head 0 from A into B recovers channel 3 margin while Head 1 does not.",
                    "falsification_criterion": "A_head0_into_B fails to exceed B_baseline margin by > 1.0.",
                    "controls": ["identity", "other_head"],
                    "model_revision": pinned_rev,
                    "plan": {
                        "trial_count": 2,
                        "estimated_cost": 0.2,
                        "operations": ["route_intervention"],
                        "trials": [
                            {"id": "rev_t1", "intervention": "A_head0_into_B"},
                            {"id": "rev_t2", "intervention": "A_head1_into_B"},
                        ],
                    },
                },
            ]
        else:
            raise ValueError("mode='proposal' requires a non-empty 'proposals' list.")

    if not isinstance(proposals_in, list) or not proposals_in:
        raise ValueError("'proposals' must be a non-empty list.")

    if grant is None:
        grant = {
            "grant_id": f"grant_{uuid.uuid4().hex[:8]}",
            "approved": True,
            "granted_by": "researcher",
            "max_trials": 2,
            "max_cost": 1.0,
            "model_revision": pinned_rev,
            "allowed_operations": ["route_intervention"],
        }

    proposal_results: list[dict[str, Any]] = []
    all_executed_runs: list[dict[str, Any]] = []

    for p_idx, raw_prop in enumerate(proposals_in):
        _check(ctx)
        if not isinstance(raw_prop, dict):
            raise ValueError("Each proposal must be a dict.")
        prop = copy.deepcopy(raw_prop)
        prop_id = str(prop.get("proposal_id") or f"prop_{p_idx + 1}")
        prop["proposal_id"] = prop_id
        prop.setdefault("proposer", "mock_assistant" if mode == "mock_assistant" else "assistant")
        prop.setdefault("submitted_utc", _utc_now())

        allowed, reject_code, reason = _evaluate_proposal(prop, pinned_rev, grant, ctx)
        plan_digest = common.digest(_json_safe(prop.get("plan") or {}))

        record: dict[str, Any] = {
            "proposal_id": prop_id,
            "proposer": prop["proposer"],
            "supersedes": prop.get("supersedes"),
            "hypothesis": prop.get("hypothesis"),
            "falsification_criterion": prop.get("falsification_criterion"),
            "controls": list(prop.get("controls") or []),
            "model_revision": prop.get("model_revision"),
            "plan_digest": plan_digest,
            "plan": prop.get("plan") or {},
            "grant_id": grant.get("grant_id") if isinstance(grant, dict) else None,
            "submitted_utc": prop["submitted_utc"],
            "decided_utc": _utc_now(),
            "status": "executed" if allowed else "rejected",
            "rejection_code": reject_code,
            "decision_reason": reason,
            "executed": bool(allowed),
            "run_ids": [],
        }

        if allowed:
            plan_trials = list(prop.get("plan", {}).get("trials") or [])
            if not plan_trials:
                count = int(prop.get("plan", {}).get("trial_count", 0))
                plan_trials = [{"id": f"{prop_id}_t{i + 1}", "intervention": "A_head0_into_B"} for i in range(count)]

            nb["plans"].append(
                {
                    "plan_id": f"plan_{_sanitize_slug(prop_id)}",
                    "plan_digest": plan_digest,
                    "origin": prop["proposer"],
                    "proposal_id": prop_id,
                    "grant_id": record["grant_id"],
                    "model_revision": pinned_rev,
                    "controls": record["controls"],
                    "trial_count": len(plan_trials),
                }
            )
            for t_idx, tspec in enumerate(plan_trials):
                _check(ctx)
                outcome = _execute_bounded_route_trial(tspec, seed + t_idx)
                tid = str(tspec.get("id") or f"{prop_id}_t{t_idx + 1}")
                run_id = f"run_{_sanitize_slug(tid)}_{common.digest(_json_safe(outcome))[:8]}"
                run_rec = {
                    "run_id": run_id,
                    "proposal_id": prop_id,
                    "plan_digest": plan_digest,
                    "grant_id": record["grant_id"],
                    "model_revision": pinned_rev,
                    "origin": prop["proposer"],
                    "status": "succeeded",
                    "timestamp_utc": _utc_now(),
                    "metrics": outcome,
                }
                run_rec["artifact"] = _write_json(ctx, f"runs/{run_id}.json", run_rec, budget)
                nb["runs"].append(run_rec)
                record["run_ids"].append(run_id)
                all_executed_runs.append(run_rec)

        # Always retain BOTH rejected and approved proposals in the notebook.
        nb["proposals"].append(record)
        proposal_results.append(record)
        _progress(ctx, 0.1 + 0.8 * ((p_idx + 1) / len(proposals_in)), f"Processed proposal {prop_id}")

    nb["updated_utc"] = _utc_now()
    nb["notebook_digest"] = _compute_notebook_digest(nb)
    saved_nb = _write_json(ctx, f"notebooks/{nb['notebook_id']}.json", nb, budget)
    _progress(ctx, 1.0, "Assisted enquiry complete")

    return _json_safe(
        {
            "mode": mode,
            "assistant_used": True,
            "model_revision": pinned_rev,
            "grant_id": grant.get("grant_id") if isinstance(grant, dict) else None,
            "proposal_results": proposal_results,
            "rejected_count": sum(1 for p in proposal_results if p["status"] == "rejected"),
            "executed_count": sum(1 for p in proposal_results if p["status"] == "executed"),
            "executed_runs": all_executed_runs,
            "notebook": nb,
            "notebook_artifact": saved_nb,
        }
    )


# ---------------------------------------------------------------------------
# Interactive ResearchNotebook lifecycle (create / update)
# ---------------------------------------------------------------------------

def create_notebook(params: dict[str, Any], ctx: Any) -> dict[str, Any]:
    """Create a portable ResearchNotebook with question, hypotheses, controls, stop conditions, and provenance."""
    _check(ctx)
    _progress(ctx, 0.1, "Creating research notebook")
    params = dict(params or {})

    question = str(params.get("question", "")).strip()
    if not question:
        raise ValueError("create_notebook requires a non-empty 'question'.")

    model_identity = params.get("model_identity")
    if not isinstance(model_identity, dict) or not model_identity.get("revision"):
        model_identity = _resolve_model_identity(params.get("model"))

    nb = _ensure_notebook_structure(
        {
            "notebook_id": str(params.get("notebook_id") or f"nb_{uuid.uuid4().hex[:12]}"),
            "title": str(params.get("title") or "DeepTrainer Research Notebook"),
            "question": question,
            "model_identity": model_identity,
            "competing_hypotheses": list(params.get("competing_hypotheses") or []),
            "controls": list(params.get("controls") or []),
            "stop_conditions": dict(params.get("stop_conditions") or {}),
            "budgets": dict(params.get("budgets") or {}),
            "plans": list(params.get("plans") or []),
            "runs": list(params.get("runs") or []),
            "evidence": list(params.get("evidence") or []),
            "transformations": list(params.get("transformations") or []),
            "interventions": list(params.get("interventions") or []),
            "quantitative_claims": list(params.get("quantitative_claims") or []),
            "competing_explanations": list(params.get("competing_explanations") or []),
            "counterexamples": list(params.get("counterexamples") or []),
            "analyst_notes": list(params.get("analyst_notes") or []),
            "proposals": list(params.get("proposals") or []),
            "limitations": list(params.get("limitations") or []),
            "timeline_points": list(params.get("timeline_points") or []),
            "provenance": {
                "created_utc": _utc_now(),
                "canonical_version": CANONICAL_VERSION,
                "split_hashes": dict(params.get("split_hashes") or {}),
                "external_dependencies": list(params.get("external_dependencies") or []),
            },
        }
    )

    budget = {"bytes": 0}
    saved = _write_json(ctx, f"notebooks/{nb['notebook_id']}.json", nb, budget)
    _progress(ctx, 1.0, "Research notebook created")
    return _json_safe({"notebook": nb, "artifact": saved})


def update_notebook(params: dict[str, Any], ctx: Any) -> dict[str, Any]:
    """Append immutable plans, runs, evidence, claims, notes, counterexamples, or amendments to a notebook."""
    _check(ctx)
    _progress(ctx, 0.1, "Updating research notebook")
    params = dict(params or {})

    nb = _ensure_notebook_structure(_load_notebook_input(params, ctx))
    prior_digest = nb["notebook_digest"]

    append_fields = [
        ("plans", "add_plans"),
        ("runs", "add_runs"),
        ("evidence", "add_evidence"),
        ("transformations", "add_transformations"),
        ("interventions", "add_interventions"),
        ("competing_hypotheses", "add_hypotheses"),
        ("competing_explanations", "add_competing_explanations"),
        ("counterexamples", "add_counterexamples"),
        ("proposals", "add_proposals"),
        ("limitations", "add_limitations"),
        ("timeline_points", "add_timeline_points"),
    ]
    changes: dict[str, int] = {}
    for target_key, param_key in append_fields:
        items = params.get(param_key)
        if items:
            if not isinstance(items, list):
                raise ValueError(f"{param_key} must be a list.")
            nb[target_key].extend(copy.deepcopy(items))
            changes[target_key] = len(items)

    # Analyst notes are strictly append-only and never overwrite existing notes or measurements.
    if params.get("add_analyst_notes"):
        notes_in = params["add_analyst_notes"]
        if not isinstance(notes_in, list):
            raise ValueError("add_analyst_notes must be a list.")
        for note in notes_in:
            if isinstance(note, str):
                note_obj = {
                    "note_id": f"note_{uuid.uuid4().hex[:8]}",
                    "author": "analyst",
                    "created_utc": _utc_now(),
                    "text": note,
                    "linked_claim_ids": [],
                }
            elif isinstance(note, dict):
                note_obj = dict(note)
                note_obj.setdefault("note_id", f"note_{uuid.uuid4().hex[:8]}")
                note_obj.setdefault("author", "analyst")
                note_obj.setdefault("created_utc", _utc_now())
                note_obj.setdefault("linked_claim_ids", [])
            else:
                raise ValueError("Each analyst note must be a string or dict.")
            nb["analyst_notes"].append(note_obj)
        changes["analyst_notes"] = len(notes_in)

    # Validate quantitative claims link to a frozen measurement and denominator.
    if params.get("add_claims"):
        claims_in = params["add_claims"]
        if not isinstance(claims_in, list):
            raise ValueError("add_claims must be a list.")
        for raw_claim in claims_in:
            if not isinstance(raw_claim, dict):
                raise ValueError("Each quantitative claim must be a dict.")
            denom = raw_claim.get("denominator")
            if not isinstance(denom, int) or isinstance(denom, bool) or denom <= 0:
                raise ValueError(
                    f"Quantitative claim {raw_claim.get('claim_id')!r} must include a positive integer 'denominator'."
                )
            run_ids = list(raw_claim.get("run_ids") or [])
            if not run_ids and not raw_claim.get("evidence_id"):
                raise ValueError(
                    f"Quantitative claim {raw_claim.get('claim_id')!r} must link to at least one 'run_ids' entry or 'evidence_id'."
                )
            claim = copy.deepcopy(raw_claim)
            claim.setdefault("claim_id", f"claim_{uuid.uuid4().hex[:8]}")
            claim["run_ids"] = [str(r) for r in run_ids]
            nb["quantitative_claims"].append(claim)
        changes["quantitative_claims"] = len(claims_in)

    amendment_reason = str(params.get("amendment_reason", "append_records"))
    nb["amendments"].append(
        {
            "amendment_id": f"amd_{len(nb['amendments']) + 1}",
            "timestamp_utc": _utc_now(),
            "prior_notebook_digest": prior_digest,
            "reason": amendment_reason,
            "added_counts": changes,
        }
    )
    nb["updated_utc"] = _utc_now()
    nb["notebook_digest"] = _compute_notebook_digest(nb)

    budget = {"bytes": 0}
    saved = _write_json(ctx, f"notebooks/{nb['notebook_id']}.json", nb, budget)
    _progress(ctx, 1.0, "Research notebook updated")
    return _json_safe({"notebook": nb, "artifact": saved, "prior_notebook_digest": prior_digest})


# ---------------------------------------------------------------------------
# S20-R07 / S20-T07: Scientific reporting, JSON/HTML export & offline replay
# ---------------------------------------------------------------------------

def _render_timeline_svg(points: list[dict[str, Any]]) -> str:
    if not points:
        return ""
    width, height = 640, 220
    pad_l, pad_r, pad_t, pad_b = 50, 24, 20, 36
    plot_w = width - pad_l - pad_r
    plot_h = height - pad_t - pad_b

    steps = [int(p.get("step", i)) for i, p in enumerate(points)]
    min_s, max_s = min(steps), max(steps)
    span_s = max(1, max_s - min_s)

    def sx(step: int) -> float:
        return pad_l + ((step - min_s) / span_s) * plot_w

    def sy(val: float) -> float:
        clamped = max(0.0, min(1.0, float(val)))
        return pad_t + (1.0 - clamped) * plot_h

    svg_parts = [
        f'<svg viewBox="0 0 {width} {height}" width="100%" role="img" aria-label="Knowledge timeline chart" '
        'style="background:#ffffff;border:1px solid #d0d7de;border-radius:6px;">',
        f'<line x1="{pad_l}" y1="{pad_t}" x2="{pad_l}" y2="{height - pad_b}" stroke="#57606a" stroke-width="1"/>',
        f'<line x1="{pad_l}" y1="{height - pad_b}" x2="{width - pad_r}" y2="{height - pad_b}" stroke="#57606a" stroke-width="1"/>',
    ]

    poly_pts: list[str] = []
    for p in points:
        step = int(p.get("step", 0))
        x = sx(step)
        svg_parts.append(
            f'<text x="{x:.1f}" y="{height - 12}" text-anchor="middle" font-size="11" fill="#57606a">{step}</text>'
        )
        if p.get("missing") or p.get("score") is None:
            svg_parts.append(
                f'<line x1="{x:.1f}" y1="{pad_t}" x2="{x:.1f}" y2="{height - pad_b}" '
                'stroke="#cf222e" stroke-dasharray="4 3" stroke-width="1.5"/>'
            )
            svg_parts.append(
                f'<text x="{x:.1f}" y="{pad_t + 12}" text-anchor="middle" font-size="10" fill="#cf222e">missing</text>'
            )
            continue
        y = sy(float(p["score"]))
        poly_pts.append(f"{x:.1f},{y:.1f}")
        has_ce = bool(p.get("counterexample_ids"))
        fill = "#bf3989" if has_ce else "#0969da"
        title_txt = html.escape(
            f"step={step}, score={p['score']}, event={p.get('event')}, counterexamples={p.get('counterexample_ids')}"
        )
        svg_parts.append(
            f'<circle cx="{x:.1f}" cy="{y:.1f}" r="5" fill="{fill}"><title>{title_txt}</title></circle>'
        )

    if len(poly_pts) >= 2:
        svg_parts.insert(
            3,
            f'<polyline fill="none" stroke="#0969da" stroke-width="2" points="{" ".join(poly_pts)}"/>',
        )

    svg_parts.append("</svg>")
    return "\n".join(svg_parts)


def _render_report_html(report: dict[str, Any]) -> str:
    meta = report.get("metadata", {})
    title = html.escape(str(meta.get("title", "DeepTrainer Scientific Report")))
    question = html.escape(str(meta.get("question", "")))
    outcome = html.escape(str(meta.get("outcome", "inconclusive")))
    nb_id = html.escape(str(meta.get("notebook_id", "")))
    exported_utc = html.escape(str(meta.get("exported_utc", "")))

    def _badge(status: str) -> str:
        s = html.escape(str(status))
        cls = "badge-ok"
        if str(status).lower() in {"incomplete", "rejected", "missing", "refuted", "corrupted"}:
            cls = "badge-warn"
        elif str(status).lower() in {"null", "inconclusive", "insufficient_evidence"}:
            cls = "badge-neutral"
        return f'<span class="badge {cls}">{s}</span>'

    # Quantitative claims table
    claim_rows = []
    for c in report.get("quantitative_claims", []):
        runs_str = html.escape(", ".join(str(r) for r in c.get("run_ids", [])))
        claim_rows.append(
            "<tr class=\"claim-row\" data-status=\""
            + html.escape(str(c.get("status", "complete")))
            + "\">"
            + f"<td>{html.escape(str(c.get('claim_id', '')))}</td>"
            + f"<td>{html.escape(str(c.get('statement', '')))}</td>"
            + f"<td>{html.escape(str(c.get('value', '')))} {html.escape(str(c.get('units', '')))}</td>"
            + f"<td>{html.escape(str(c.get('denominator', '')))}</td>"
            + f"<td><code>{runs_str}</code></td>"
            + f"<td>{_badge(str(c.get('status', 'complete')))}</td>"
            + "</tr>"
        )

    obs_rows = []
    for o in report.get("observations", []):
        obs_rows.append(
            "<tr>"
            + f"<td><code>{html.escape(str(o.get('run_id', '')))}</code></td>"
            + f"<td>{_badge(str(o.get('status', 'succeeded')))}</td>"
            + f"<td><code>{html.escape(str(o.get('artifact_path', '')))}</code></td>"
            + f"<td><code>{html.escape(str(o.get('artifact_sha256', ''))[:16])}</code></td>"
            + f"<td><pre>{html.escape(json.dumps(o.get('metrics', {}), sort_keys=True))}</pre></td>"
            + "</tr>"
        )

    hyp_items = []
    for h in report.get("hypotheses", []):
        hyp_items.append(
            "<li>"
            + f"<strong>{html.escape(str(h.get('id', 'H')))}</strong> "
            + f"({html.escape(str(h.get('role', 'primary')))}) "
            + f"{_badge(str(h.get('outcome', 'inconclusive')))}: "
            + f"{html.escape(str(h.get('statement', '')))}"
            + "</li>"
        )

    comp_items = [
        f"<li>{html.escape(str(x.get('explanation', x) if isinstance(x, dict) else x))}</li>"
        for x in report.get("competing_explanations", [])
    ]
    trans_items = [
        f"<li><strong>{html.escape(str(t.get('id', 'T')))}</strong>: "
        f"{html.escape(str(t.get('method', '')))} — {html.escape(str(t.get('formula', '')))}</li>"
        for t in report.get("transformations", [])
    ]
    interv_items = [
        f"<li><strong>{html.escape(str(iv.get('id', 'I')))}</strong>: "
        f"controls={html.escape(json.dumps(iv.get('controls', [])))} "
        f"runs={html.escape(json.dumps(iv.get('run_ids', [])))}</li>"
        for iv in report.get("tested_interventions", [])
    ]
    ce_items = [
        f"<li><strong>{html.escape(str(ce.get('id', 'CE')))}</strong>: "
        f"{html.escape(json.dumps(ce, sort_keys=True))}</li>"
        for ce in report.get("counterexamples", [])
    ]
    note_items = [
        f"<li class=\"note-item\"><strong>{html.escape(str(n.get('author', 'analyst')))}</strong> "
        f"({html.escape(str(n.get('note_id', '')))}): {html.escape(str(n.get('text', '')))}</li>"
        for n in report.get("analyst_notes", [])
    ]
    lim_items = [
        f"<li>{html.escape(str(lim))}</li>" for lim in report.get("limitations", [])
    ]
    prop_rows = []
    for p in report.get("proposals", []):
        prop_rows.append(
            "<tr>"
            + f"<td>{html.escape(str(p.get('proposal_id', '')))}</td>"
            + f"<td>{html.escape(str(p.get('proposer', '')))}</td>"
            + f"<td>{_badge(str(p.get('status', '')))}</td>"
            + f"<td>{html.escape(str(p.get('decision_reason', '')))}</td>"
            + f"<td><code>{html.escape(', '.join(str(r) for r in p.get('run_ids', [])))}</code></td>"
            + "</tr>"
        )

    timeline_svg = _render_timeline_svg(list(report.get("timeline_points") or []))
    provenance_json = html.escape(json.dumps(report.get("provenance", {}), indent=2, sort_keys=True))

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>{title}</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; margin: 24px auto; max-width: 1080px; color: #1f2328; background: #f6f8fa; line-height: 1.5; }}
  header, section {{ background: #ffffff; border: 1px solid #d0d7de; border-radius: 8px; padding: 18px 22px; margin-bottom: 16px; }}
  h1 {{ margin: 0 0 8px 0; font-size: 1.6rem; }}
  h2 {{ margin: 0 0 10px 0; font-size: 1.15rem; border-bottom: 1px solid #eaeef2; padding-bottom: 6px; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 0.92rem; }}
  th, td {{ border: 1px solid #d0d7de; padding: 8px; text-align: left; vertical-align: top; }}
  th {{ background: #f6f8fa; }}
  pre {{ margin: 0; white-space: pre-wrap; word-break: break-word; font-size: 0.82rem; }}
  code {{ background: #eff1f3; padding: 1px 4px; border-radius: 4px; font-size: 0.88em; }}
  .badge {{ display: inline-block; padding: 2px 8px; border-radius: 12px; font-size: 0.8rem; font-weight: 600; }}
  .badge-ok {{ background: #dafbe1; color: #116329; }}
  .badge-warn {{ background: #ffebe9; color: #cf222e; }}
  .badge-neutral {{ background: #fff8c5; color: #9a6700; }}
  .controls {{ margin-bottom: 10px; display: flex; gap: 8px; align-items: center; }}
  button {{ padding: 4px 10px; border: 1px solid #d0d7de; border-radius: 6px; background: #f6f8fa; cursor: pointer; }}
</style>
</head>
<body>
<header>
  <h1>{title}</h1>
  <p><strong>Question:</strong> {question}</p>
  <p><strong>Notebook ID:</strong> <code>{nb_id}</code> &middot; <strong>Outcome:</strong> {_badge(outcome)} &middot; <strong>Exported:</strong> {exported_utc}</p>
</header>

<section id="sec-hypotheses">
  <h2>Hypotheses &amp; Competing Explanations</h2>
  <ul>{"".join(hyp_items) or "<li>None recorded.</li>"}</ul>
  <h3>Competing Explanations</h3>
  <ul>{"".join(comp_items) or "<li>None recorded.</li>"}</ul>
</section>

<section id="sec-claims">
  <h2>Quantitative Claims (Frozen Measurements &amp; Denominators)</h2>
  <div class="controls">
    <span>Filter claims:</span>
    <button type="button" onclick="filterClaims('all')">All</button>
    <button type="button" onclick="filterClaims('complete')">Complete</button>
    <button type="button" onclick="filterClaims('incomplete')">Incomplete</button>
  </div>
  <table>
    <thead><tr><th>Claim ID</th><th>Statement</th><th>Measurement</th><th>Denominator</th><th>Supporting Runs</th><th>Status</th></tr></thead>
    <tbody>{"".join(claim_rows) or '<tr><td colspan="6">No quantitative claims recorded.</td></tr>'}</tbody>
  </table>
</section>

<section id="sec-observations">
  <h2>Observations (Frozen Runs)</h2>
  <table>
    <thead><tr><th>Run ID</th><th>Status</th><th>Artifact</th><th>SHA-256</th><th>Metrics</th></tr></thead>
    <tbody>{"".join(obs_rows) or '<tr><td colspan="5">No observations recorded.</td></tr>'}</tbody>
  </table>
</section>

<section id="sec-transformations">
  <h2>Transformations</h2>
  <ul>{"".join(trans_items) or "<li>None recorded.</li>"}</ul>
</section>

<section id="sec-interventions">
  <h2>Tested Interventions</h2>
  <ul>{"".join(interv_items) or "<li>None recorded.</li>"}</ul>
</section>

{f'<section id="sec-timeline"><h2>Knowledge Timeline</h2>{timeline_svg}</section>' if timeline_svg else ''}

<section id="sec-counterexamples">
  <h2>Counterexamples</h2>
  <ul>{"".join(ce_items) or "<li>None recorded.</li>"}</ul>
</section>

<section id="sec-notes">
  <h2>Analyst Notes</h2>
  <ul>{"".join(note_items) or "<li>None recorded.</li>"}</ul>
</section>

<section id="sec-limitations">
  <h2>Limitations</h2>
  <ul>{"".join(lim_items) or "<li>None recorded.</li>"}</ul>
</section>

<section id="sec-proposals">
  <h2>Proposal Audit Log</h2>
  <table>
    <thead><tr><th>Proposal ID</th><th>Proposer</th><th>Status</th><th>Decision Reason</th><th>Runs</th></tr></thead>
    <tbody>{"".join(prop_rows) or '<tr><td colspan="5">No assistant proposals recorded.</td></tr>'}</tbody>
  </table>
</section>

<section id="sec-provenance">
  <h2>Provenance</h2>
  <pre>{provenance_json}</pre>
</section>

<script>
function filterClaims(status) {{
  var rows = document.querySelectorAll('.claim-row');
  for (var i = 0; i < rows.length; i++) {{
    var st = rows[i].getAttribute('data-status');
    rows[i].style.display = (status === 'all' || st === status) ? '' : 'none';
  }}
}}
</script>
</body>
</html>
"""


def export_report(params: dict[str, Any], ctx: Any) -> dict[str, Any]:
    """S20-R07 / S20-T07: Export portable JSON + offline HTML scientific report and evidence package."""
    _check(ctx)
    _progress(ctx, 0.05, "Preparing scientific report export")
    params = dict(params or {})

    nb = _ensure_notebook_structure(_load_notebook_input(params, ctx))
    output_dir = str(params.get("output_dir") or f"report_{_sanitize_slug(nb['notebook_id'])}")
    include_html = bool(params.get("include_html", True))
    strict_claims = bool(params.get("strict_claims", True))
    outcome = str(params.get("outcome") or nb.get("outcome") or "inconclusive").lower()
    if outcome not in {"positive", "negative", "null", "inconclusive"}:
        raise ValueError(f"Unsupported report outcome: {outcome!r}")

    work = _work_dir(ctx)
    pkg_dir = _safe_rel_path(work, output_dir)
    pkg_dir.mkdir(parents=True, exist_ok=True)

    budget = {"bytes": 0}
    manifest_files: list[dict[str, Any]] = []

    # 1. Freeze runs into package/runs/<run_id>.json
    observations: list[dict[str, Any]] = []
    run_digests: dict[str, str] = {}
    run_paths: dict[str, str] = {}

    for idx, run in enumerate(nb.get("runs", [])):
        _check(ctx)
        run_copy = copy.deepcopy(run) if isinstance(run, dict) else {"run_id": f"run_{idx}", "value": run}
        run_id = str(run_copy.get("run_id") or f"run_{idx}")
        run_copy["run_id"] = run_id
        rel_in_pkg = f"runs/{_sanitize_slug(run_id)}.json"
        saved = _write_json(ctx, f"{output_dir}/{rel_in_pkg}", run_copy, budget)
        manifest_files.append(
            {
                "path": rel_in_pkg,
                "role": "run",
                "id": run_id,
                "bytes": saved["bytes"],
                "sha256": saved["sha256"],
            }
        )
        run_digests[run_id] = saved["sha256"]
        run_paths[run_id] = rel_in_pkg
        observations.append(
            {
                "run_id": run_id,
                "plan_digest": run_copy.get("plan_digest"),
                "model_revision": run_copy.get("model_revision") or nb.get("model_identity", {}).get("revision"),
                "status": run_copy.get("status", "succeeded"),
                "timestamp_utc": run_copy.get("timestamp_utc"),
                "metrics": run_copy.get("metrics", {}),
                "artifact_path": rel_in_pkg,
                "artifact_sha256": saved["sha256"],
            }
        )

    # 2. Freeze evidence records into package/evidence/<evidence_id>.json
    evidence_digests: dict[str, str] = {}
    evidence_paths: dict[str, str] = {}
    for idx, ev in enumerate(nb.get("evidence", [])):
        _check(ctx)
        ev_copy = copy.deepcopy(ev) if isinstance(ev, dict) else {"evidence_id": f"ev_{idx}", "value": ev}
        ev_id = str(ev_copy.get("evidence_id") or ev_copy.get("id") or f"ev_{idx}")
        ev_copy["evidence_id"] = ev_id
        rel_in_pkg = f"evidence/{_sanitize_slug(ev_id)}.json"
        saved = _write_json(ctx, f"{output_dir}/{rel_in_pkg}", ev_copy, budget)
        manifest_files.append(
            {
                "path": rel_in_pkg,
                "role": "evidence",
                "id": ev_id,
                "bytes": saved["bytes"],
                "sha256": saved["sha256"],
            }
        )
        evidence_digests[ev_id] = saved["sha256"]
        evidence_paths[ev_id] = rel_in_pkg

    _progress(ctx, 0.45, "Validating quantitative claims and denominators")

    # 3. Validate and link quantitative claims to frozen measurements & denominators.
    validated_claims: list[dict[str, Any]] = []
    for idx, raw_claim in enumerate(nb.get("quantitative_claims", [])):
        _check(ctx)
        if not isinstance(raw_claim, dict):
            raise ValueError("Each quantitative claim must be a dict.")
        claim = copy.deepcopy(raw_claim)
        claim_id = str(claim.get("claim_id") or f"claim_{idx}")
        denom = claim.get("denominator")
        if strict_claims and (not isinstance(denom, int) or isinstance(denom, bool) or denom <= 0):
            raise ValueError(f"Quantitative claim {claim_id!r} requires a positive integer 'denominator'.")

        linked_runs = [str(r) for r in (claim.get("run_ids") or [])]
        linked_ev = str(claim["evidence_id"]) if claim.get("evidence_id") else None
        if strict_claims and not linked_runs and not linked_ev:
            raise ValueError(
                f"Quantitative claim {claim_id!r} must link to at least one frozen run_id or evidence_id."
            )

        missing_deps: list[str] = []
        linked_digests: dict[str, str] = {}
        for rid in linked_runs:
            if rid in run_digests:
                linked_digests[f"run:{rid}"] = run_digests[rid]
            else:
                missing_deps.append(f"run:{rid}")
        if linked_ev is not None:
            if linked_ev in evidence_digests:
                linked_digests[f"evidence:{linked_ev}"] = evidence_digests[linked_ev]
            else:
                missing_deps.append(f"evidence:{linked_ev}")

        claim_status = "complete" if not missing_deps else "incomplete"
        validated_claims.append(
            {
                "claim_id": claim_id,
                "statement": str(claim.get("statement", "")),
                "value": claim.get("value"),
                "units": str(claim.get("units", "")),
                "denominator": denom,
                "uncertainty": claim.get("uncertainty"),
                "evidence_id": linked_ev,
                "run_ids": linked_runs,
                "measurement_digest": common.digest(_json_safe(linked_digests)) if linked_digests else None,
                "linked_digests": linked_digests,
                "status": claim_status,
                "missing_dependencies": missing_deps,
            }
        )

    hypotheses = copy.deepcopy(nb.get("competing_hypotheses", []))
    competing_explanations = copy.deepcopy(nb.get("competing_explanations", []))
    # If hypotheses contain role='competing', mirror into competing_explanations if not already listed.
    existing_comp_texts = {
        str(x.get("explanation", x) if isinstance(x, dict) else x) for x in competing_explanations
    }
    for h in hypotheses:
        if isinstance(h, dict) and str(h.get("role", "")).lower() == "competing":
            stmt = str(h.get("statement", ""))
            if stmt and stmt not in existing_comp_texts:
                competing_explanations.append({"hypothesis_id": h.get("id"), "explanation": stmt})
                existing_comp_texts.add(stmt)

    exported_utc = _utc_now()
    plan_digests = [
        str(p.get("plan_digest")) for p in nb.get("plans", []) if isinstance(p, dict) and p.get("plan_digest")
    ]

    report = {
        "schema": REPORT_SCHEMA,
        "canonical_version": CANONICAL_VERSION,
        "metadata": {
            "notebook_id": nb["notebook_id"],
            "title": str(params.get("title") or nb.get("title", "DeepTrainer Scientific Report")),
            "question": nb.get("question", ""),
            "outcome": outcome,
            "is_null_result": outcome in {"null", "inconclusive"},
            "exported_utc": exported_utc,
            "notebook_digest": nb["notebook_digest"],
            "model_identity": nb.get("model_identity", {}),
        },
        "observations": observations,
        "transformations": copy.deepcopy(nb.get("transformations", [])),
        "hypotheses": hypotheses,
        "tested_interventions": copy.deepcopy(nb.get("interventions", [])),
        "competing_explanations": competing_explanations,
        "quantitative_claims": validated_claims,
        "counterexamples": copy.deepcopy(nb.get("counterexamples", [])),
        "analyst_notes": copy.deepcopy(nb.get("analyst_notes", [])),
        "limitations": copy.deepcopy(nb.get("limitations", [])),
        "proposals": copy.deepcopy(nb.get("proposals", [])),
        "timeline_points": copy.deepcopy(nb.get("timeline_points", [])),
        "provenance": {
            "notebook_id": nb["notebook_id"],
            "notebook_digest": nb["notebook_digest"],
            "model_identity": nb.get("model_identity", {}),
            "plan_digests": plan_digests,
            "run_digests": run_digests,
            "run_paths": run_paths,
            "evidence_digests": evidence_digests,
            "evidence_paths": evidence_paths,
            "split_hashes": nb.get("provenance", {}).get("split_hashes", {}),
            "external_dependencies": nb.get("provenance", {}).get("external_dependencies", []),
            "amendments": copy.deepcopy(nb.get("amendments", [])),
        },
    }

    report_saved = _write_json(ctx, f"{output_dir}/report.json", report, budget)
    manifest_files.append(
        {
            "path": "report.json",
            "role": "report_json",
            "id": "report",
            "bytes": report_saved["bytes"],
            "sha256": report_saved["sha256"],
        }
    )

    html_saved: dict[str, Any] | None = None
    if include_html:
        _progress(ctx, 0.7, "Rendering offline HTML report")
        html_doc = _render_report_html(report)
        html_saved = _write_text(ctx, f"{output_dir}/report.html", html_doc, budget)
        manifest_files.append(
            {
                "path": "report.html",
                "role": "report_html",
                "id": "report_html",
                "bytes": html_saved["bytes"],
                "sha256": html_saved["sha256"],
            }
        )

    replay_plan = {
        "schema": REPLAY_SCHEMA,
        "notebook_id": nb["notebook_id"],
        "notebook_digest": nb["notebook_digest"],
        "model_identity": nb.get("model_identity", {}),
        "plan_digests": plan_digests,
        "required_runs": sorted(run_paths.items()),
        "required_evidence": sorted(evidence_paths.items()),
        "external_dependencies": nb.get("provenance", {}).get("external_dependencies", []),
        "offline_capable": True,
        "network_required": False,
    }
    replay_saved = _write_json(ctx, f"{output_dir}/replay_plan.json", replay_plan, budget)
    manifest_files.append(
        {
            "path": "replay_plan.json",
            "role": "replay_plan",
            "id": "replay_plan",
            "bytes": replay_saved["bytes"],
            "sha256": replay_saved["sha256"],
        }
    )

    package_digest = common.digest(_json_safe(manifest_files))
    manifest = {
        "schema": MANIFEST_SCHEMA,
        "canonical_version": CANONICAL_VERSION,
        "notebook_id": nb["notebook_id"],
        "exported_utc": exported_utc,
        "package_digest": package_digest,
        "files": manifest_files,
    }
    manifest_saved = _write_json(ctx, f"{output_dir}/manifest.json", manifest, budget)
    _progress(ctx, 1.0, "Evidence package export complete")

    return _json_safe(
        {
            "package_dir": str(pkg_dir),
            "relative_package_dir": str(Path(output_dir).as_posix()),
            "package_digest": package_digest,
            "report_json": report_saved,
            "report_html": html_saved,
            "replay_plan": replay_saved,
            "manifest": manifest_saved,
            "outcome": outcome,
            "claim_count": len(validated_claims),
            "run_count": len(observations),
            "analyst_note_count": len(report["analyst_notes"]),
            "report": report,
        }
    )


def replay_report(params: dict[str, Any], ctx: Any) -> dict[str, Any]:
    """S20-T07: Reopen an exported evidence package offline, verify hashes, and mark missing-run claims incomplete without deleting notes."""
    _check(ctx)
    _progress(ctx, 0.05, "Opening evidence package offline")
    params = dict(params or {})

    raw_pkg = params.get("package_path")
    if not raw_pkg:
        raise ValueError("replay_report requires 'package_path'.")
    pkg_path = Path(str(raw_pkg))
    if not pkg_path.is_absolute():
        pkg_path = _safe_rel_path(_work_dir(ctx), str(raw_pkg))
    if not pkg_path.exists() or not pkg_path.is_dir():
        raise ValueError(f"Evidence package directory does not exist: {pkg_path}")

    manifest_path = _safe_read_under_root(pkg_path, "manifest.json")
    if not manifest_path.exists():
        raise ValueError(f"Evidence package is missing manifest.json: {pkg_path}")
    with open(manifest_path, "r", encoding="utf-8") as fh:
        manifest = json.load(fh)
    if not isinstance(manifest, dict) or not isinstance(manifest.get("files"), list):
        raise ValueError("Invalid manifest.json structure.")

    verified_files: list[str] = []
    missing_files: list[dict[str, Any]] = []
    checksum_mismatches: list[dict[str, Any]] = []
    verified_runs: set[str] = set()
    missing_runs: dict[str, str] = {}
    verified_evidence: set[str] = set()
    missing_evidence: dict[str, str] = {}

    files_list = manifest["files"]
    for idx, entry in enumerate(files_list):
        _check(ctx)
        rel = str(entry.get("path", ""))
        role = str(entry.get("role", "file"))
        item_id = str(entry.get("id", rel))
        expected_sha = str(entry.get("sha256", ""))

        target = _safe_read_under_root(pkg_path, rel)
        if not target.exists():
            missing_files.append({"path": rel, "role": role, "id": item_id, "reason": "missing_file"})
            if role == "run":
                missing_runs[item_id] = "missing_supporting_run"
            elif role == "evidence":
                missing_evidence[item_id] = "missing_supporting_evidence"
            continue

        actual_sha = common.file_sha(target)
        if expected_sha and actual_sha != expected_sha:
            checksum_mismatches.append(
                {
                    "path": rel,
                    "role": role,
                    "id": item_id,
                    "expected_sha256": expected_sha,
                    "actual_sha256": actual_sha,
                }
            )
            if role == "run":
                missing_runs[item_id] = "supporting_run_checksum_mismatch"
            elif role == "evidence":
                missing_evidence[item_id] = "supporting_evidence_checksum_mismatch"
            continue

        verified_files.append(rel)
        if role == "run":
            verified_runs.add(item_id)
        elif role == "evidence":
            verified_evidence.add(item_id)
        _progress(ctx, 0.1 + 0.5 * ((idx + 1) / max(1, len(files_list))), f"Verified {rel}")

    report_path = _safe_read_under_root(pkg_path, "report.json")
    if not report_path.exists():
        raise ValueError(f"Evidence package is missing report.json: {pkg_path}")
    with open(report_path, "r", encoding="utf-8") as fh:
        report = json.load(fh)
    if not isinstance(report, dict):
        raise ValueError("report.json must be a JSON object.")

    # Check external dependencies (non-fatal, explicitly surfaced).
    missing_external: list[dict[str, Any]] = []
    for dep in list(report.get("provenance", {}).get("external_dependencies") or []):
        dep_path_str = dep.get("path") if isinstance(dep, dict) else str(dep)
        if dep_path_str and not Path(dep_path_str).exists():
            missing_external.append(
                {
                    "dependency": dep,
                    "reason": "missing_external_dependency",
                }
            )

    # Re-evaluate observations and quantitative claims against verified files.
    reopened_report = copy.deepcopy(report)
    for obs in reopened_report.get("observations", []):
        rid = str(obs.get("run_id", ""))
        if rid in verified_runs:
            obs["replay_verification"] = "verified"
        else:
            obs["replay_verification"] = missing_runs.get(rid, "missing_supporting_run")

    incomplete_claims: list[dict[str, Any]] = []
    complete_claims: list[dict[str, Any]] = []
    for claim in reopened_report.get("quantitative_claims", []):
        _check(ctx)
        c_missing: list[str] = []
        reasons: list[str] = []

        for rid in list(claim.get("run_ids") or []):
            rid_s = str(rid)
            if rid_s not in verified_runs:
                c_missing.append(f"run:{rid_s}")
                reasons.append(missing_runs.get(rid_s, "missing_supporting_run"))

        ev_id = claim.get("evidence_id")
        if ev_id is not None:
            ev_s = str(ev_id)
            if ev_s not in verified_evidence:
                c_missing.append(f"evidence:{ev_s}")
                reasons.append(missing_evidence.get(ev_s, "missing_supporting_evidence"))

        if c_missing:
            claim["status"] = "incomplete"
            claim["missing_dependencies"] = sorted(set(c_missing))
            claim["completeness_reason"] = reasons[0] if reasons else "missing_supporting_dependency"
            incomplete_claims.append(claim)
        else:
            claim["status"] = "complete"
            claim["missing_dependencies"] = []
            claim["completeness_reason"] = "verified"
            complete_claims.append(claim)

    # Explicitly preserve analyst notes, competing explanations, counterexamples, and null results.
    preserved_notes = copy.deepcopy(reopened_report.get("analyst_notes", []))
    competing = copy.deepcopy(reopened_report.get("competing_explanations", []))
    null_hypotheses = [
        h
        for h in reopened_report.get("hypotheses", [])
        if isinstance(h, dict) and str(h.get("outcome", "")).lower() in {"null", "inconclusive"}
    ]
    is_null_report = bool(reopened_report.get("metadata", {}).get("is_null_result")) or bool(null_hypotheses)

    if checksum_mismatches or missing_files or incomplete_claims or missing_external:
        replay_status = "incomplete"
    else:
        replay_status = "verified"

    summary = {
        "schema": "DEEPTRAINER.replay_verification/1.0",
        "replayed_utc": _utc_now(),
        "offline": True,
        "package_path": str(pkg_path),
        "package_digest": manifest.get("package_digest"),
        "replay_status": replay_status,
        "verified_file_count": len(verified_files),
        "verified_files": verified_files,
        "missing_files": missing_files,
        "checksum_mismatches": checksum_mismatches,
        "missing_external_dependencies": missing_external,
        "complete_claim_count": len(complete_claims),
        "incomplete_claim_count": len(incomplete_claims),
        "complete_claims": complete_claims,
        "incomplete_claims": incomplete_claims,
        "analyst_notes_preserved": True,
        "analyst_notes": preserved_notes,
        "competing_explanations": competing,
        "null_result_preserved": is_null_report,
        "null_hypotheses": null_hypotheses,
        "report": reopened_report,
    }

    budget = {"bytes": 0}
    saved = _write_json(ctx, "replay/replay_verification.json", summary, budget)
    summary["verification_artifact"] = saved
    _progress(ctx, 1.0, "Offline replay verification complete")
    return _json_safe(summary)


# ---------------------------------------------------------------------------
# DeepTrainer Module Registry
# ---------------------------------------------------------------------------

OPERATIONS = {
    "create_notebook": create_notebook,
    "update_notebook": update_notebook,
    "context_retention_study": context_retention_study,
    "grounded_answer_study": grounded_answer_study,
    "reasoning_error_study": reasoning_error_study,
    "alternative_design_study": alternative_design_study,
    "knowledge_timeline_study": knowledge_timeline_study,
    "assisted_enquiry": assisted_enquiry,
    "export_report": export_report,
    "replay_report": replay_report,
}

EXAMPLES = {
    "create_notebook": {
        "title": "Channel Routing Investigation",
        "question": "Does Head 0 mediate channel selection in ROUTE, or is attention weight alone responsible?",
        "model": "",
        "competing_hypotheses": [
            {
                "id": "H1",
                "role": "primary",
                "statement": "Head 0 output causally drives the channel margin.",
                "falsification_criterion": "Patching Head 0 changes margin by <= 0.01.",
                "outcome": "inconclusive",
            },
            {
                "id": "H2",
                "role": "competing",
                "statement": "High distractor attention in Head 1 determines output logits.",
                "falsification_criterion": "Patching Head 1 yields zero margin change.",
                "outcome": "refuted",
            },
        ],
        "controls": ["identity", "other_head", "reverse"],
        "stop_conditions": {"max_trials": 4, "min_margin_delta": 1.0},
        "budgets": {"max_trials": 4, "max_cost": 1.0},
    },
    "update_notebook": {
        "notebook": {
            "notebook_id": "nb_example",
            "title": "Example Notebook",
            "question": "Does Head 1 affect ROUTE logits?",
        },
        "add_analyst_notes": [
            {"note_id": "note_1", "author": "researcher", "text": "Null result observed for Head 1 patching."}
        ],
        "add_runs": [
            {
                "run_id": "run_h1_null",
                "status": "succeeded",
                "metrics": {"margin_delta": 0.0, "recovery": 0.0},
            }
        ],
        "add_claims": [
            {
                "claim_id": "claim_h1_null",
                "statement": "Patching Head 1 produced zero margin change.",
                "value": 0.0,
                "units": "logit_margin",
                "denominator": 1,
                "run_ids": ["run_h1_null"],
            }
        ],
        "amendment_reason": "record_head1_null_observation",
    },
    "context_retention_study": {
        "fixture": "CHANNEL",
        "ordered_candidates": [" 3", " 7"],
        "conditions": [
            {"name": "intact", "remove_fact": False, "fact_position": "start", "distractor_count": 0},
            {"name": "removed", "remove_fact": True, "fact_position": "start", "distractor_count": 0},
            {
                "name": "distractor",
                "remove_fact": False,
                "fact_position": "start",
                "distractor_count": 2,
                "distractor_strength": 1.6,
                "delay_tokens": 6,
            },
        ],
        "seed": 7,
    },
    "grounded_answer_study": {
        "evidence_set": [
            {"id": "ev_1", "text": "The transmitter operates on channel 3 in studio mode."},
            {"id": "ev_2", "text": "The backup receiver does not support 96 kHz sampling."},
        ],
        "expected_answer": "Studio mode uses channel 3.",
        "abstention_option": {
            "allowed": True,
            "label": "insufficient_evidence",
            "phrases": ["insufficient evidence", "unknown", "abstain"],
        },
        "statements": [
            {
                "id": "s_supported",
                "text": "The transmitter operates on channel 3 in studio mode.",
                "label": "supported",
                "supporting_evidence_ids": ["ev_1"],
            },
            {
                "id": "s_contradicted",
                "text": "The backup receiver supports 96 kHz sampling.",
                "label": "contradicted",
                "contradicting_evidence_ids": ["ev_2"],
            },
            {
                "id": "s_insufficient",
                "text": "The studio mixer firmware was compiled in March.",
                "label": "insufficient_evidence",
                "explicit_empty_evidence": True,
                "reviewer_labels": ["insufficient_evidence", "unknown"],
            },
        ],
    },
    "reasoning_error_study": {
        "task_type": "arithmetic",
        "cases": [
            {"id": "no_carry_1", "a": 12, "b": 25, "expected": "37"},
            {"id": "carry_1", "a": 18, "b": 27, "expected": "45"},
        ],
        "variants": [
            {"id": "direct", "template": "{a} + {b} ="},
            {"id": "worded", "template": "Compute the sum of {a} and {b}:"},
        ],
        "outputs": {
            "carry_1::direct": {
                "output": "35",
                "captured_step": {
                    "step_index": 1,
                    "hook": "carry_propagation",
                    "detail": "Dropped carry from 8 + 7 = 15 into tens column.",
                },
            }
        },
        "seed": 7,
    },
    "alternative_design_study": {
        "model": "",
        "variants": [
            {
                "id": "identity_control",
                "kind": "identity",
                "is_control": True,
                "budget": {
                    "training_steps": 8,
                    "data_exposure_tokens": 160,
                    "compute_flops": 250000,
                    "precision": "float32",
                },
            },
            {
                "id": "removed_block",
                "kind": "removed_block",
                "remove_blocks": 1,
                "budget": {
                    "training_steps": 8,
                    "data_exposure_tokens": 160,
                    "compute_flops": 140000,
                    "precision": "float32",
                },
            },
            {
                "id": "alternative_memory",
                "kind": "alternative_memory",
                "memory_window": 2,
                "budget": {
                    "training_steps": 8,
                    "data_exposure_tokens": 320,
                    "compute_flops": 260000,
                    "precision": "float32",
                },
            },
        ],
    },
    "knowledge_timeline_study": {
        "threshold": 0.75,
        "schedule_interval": 10,
        "denominator": 20,
        "counterexamples": [
            {
                "id": "ce_step20_1",
                "step": 20,
                "prompt": "Withheld channel swap prompt #4",
                "expected": " 7",
                "observed": " 3",
                "status": "contradicted",
                "feature_ids": ["feat_0"],
                "circuit_ids": ["circ_route_h0"],
            }
        ],
        "feature_links": {"10": ["feat_0"], "20": ["feat_0", "feat_1"], "40": ["feat_0"]},
        "circuit_links": {"20": ["circ_route_h0"], "40": ["circ_route_h0"]},
    },
    "assisted_enquiry": {
        "mode": "mock_assistant",
        "question": "Which ROUTE head causally changes channel logits?",
        "seed": 7,
    },
    "export_report": {
        "notebook": {
            "notebook_id": "nb_null_export",
            "title": "Head 1 Null Result Report",
            "question": "Does Head 1 attention to distractor causally shift channel logits?",
            "competing_hypotheses": [
                {
                    "id": "H1",
                    "role": "primary",
                    "statement": "Head 1 shifts channel logits.",
                    "outcome": "null",
                },
                {
                    "id": "H2",
                    "role": "competing",
                    "statement": "Head 1 has zero output projection weight; Head 0 carries the causal signal.",
                    "outcome": "supported",
                },
            ],
            "competing_explanations": [
                {"explanation": "Output projection zeroes Head 1 despite 0.99 attention weight."}
            ],
            "runs": [
                {
                    "run_id": "run_route_h1",
                    "status": "succeeded",
                    "metrics": {"margin_delta": 0.0, "recovery": 0.0},
                }
            ],
            "quantitative_claims": [
                {
                    "claim_id": "claim_null_h1",
                    "statement": "Head 1 patching changes margin by 0.0 logits.",
                    "value": 0.0,
                    "units": "logits",
                    "denominator": 2,
                    "run_ids": ["run_route_h1"],
                }
            ],
            "analyst_notes": [
                {
                    "note_id": "note_null_1",
                    "author": "researcher",
                    "text": "Attention magnitude is not causal effect; preserve this null finding.",
                }
            ],
            "limitations": ["Evaluated on the synthetic ROUTE double only."],
        },
        "outcome": "null",
        "output_dir": "null_report_pkg",
        "include_html": True,
    },
    "replay_report": {
        "package_path": "null_report_pkg",
    },
}
