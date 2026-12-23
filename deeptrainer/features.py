from __future__ import annotations

import datetime
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from deeptrainer.common import atomic_json, digest, file_sha, fixture, guard

NONFINITE_STRINGS = {
    "nan": "NaN",
    "+nan": "NaN",
    "-nan": "NaN",
    "inf": "+Inf",
    "+inf": "+Inf",
    "infinity": "+Inf",
    "+infinity": "+Inf",
    "-inf": "-Inf",
    "-infinity": "-Inf",
}

DISCLOSURE_POLICIES = {"full", "redacted", "token_only"}
NORMALISATION_MODES = {"unit_l2", "none", "max_abs"}
LEAKAGE_POLICIES = {"report", "error", "repair"}
DIRECTION_OPERATIONS = {"add", "remove_projection", "scale", "zero", "strength_sweep"}
AUTHOR_TYPES = {"human", "assistant"}


def _utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def _ctx_check(ctx: Any) -> None:
    if ctx is not None and hasattr(ctx, "check"):
        ctx.check()


def _ctx_progress(ctx: Any, fraction: float, message: str) -> None:
    if ctx is not None and hasattr(ctx, "progress"):
        bounded = max(0.0, min(1.0, float(fraction)))
        ctx.progress(bounded, str(message))


def _guard_memory(ctx: Any, size_bytes: int) -> None:
    limit = getattr(ctx, "memory", None)
    if limit is not None:
        guard(int(size_bytes), int(limit))


def _guard_disk(ctx: Any, size_bytes: int) -> None:
    limit = getattr(ctx, "disk", None)
    if limit is not None:
        guard(int(size_bytes), int(limit))


def _to_json_safe(obj: Any) -> Any:
    if obj is None or isinstance(obj, (bool, str)):
        return obj
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        val = float(obj)
        if math.isnan(val):
            return "NaN"
        if math.isinf(val):
            return "+Inf" if val > 0 else "-Inf"
        if val == 0.0:
            return 0.0
        return val
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return [_to_json_safe(v) for v in obj.tolist()]
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, dict):
        return {str(k): _to_json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_json_safe(v) for v in obj]
    raise TypeError(f"Value of type {type(obj).__name__} is not JSON-safe")


def _resolve_work_path(ctx: Any, rel_handle: str) -> Path:
    if not isinstance(rel_handle, str) or not rel_handle.strip():
        raise ValueError("Artifact handle must be a non-empty relative path string")
    if Path(rel_handle).is_absolute():
        raise ValueError(f"Artifact handle must be relative to ctx.work, got absolute path: {rel_handle}")
    work_root = Path(ctx.work).resolve()
    target = (work_root / rel_handle).resolve()
    if not target.is_relative_to(work_root):
        raise ValueError(f"Artifact handle escapes ctx.work: {rel_handle}")
    return target


def _write_work_json(ctx: Any, rel_handle: str, payload: Any) -> tuple[str, str, int]:
    work_root = Path(ctx.work)
    work_root.mkdir(parents=True, exist_ok=True)
    target = _resolve_work_path(ctx, rel_handle)
    target.parent.mkdir(parents=True, exist_ok=True)
    safe_payload = _to_json_safe(payload)
    encoded = json.dumps(safe_payload, sort_keys=True, allow_nan=False).encode("utf-8")
    _guard_disk(ctx, len(encoded))
    atomic_json(target, safe_payload)
    sha = file_sha(target)
    return rel_handle, sha, len(encoded)


def reopen_artifact(handle: str, ctx: Any, expected_sha256: str | None = None) -> dict[str, Any]:
    """Reopen a saved JSON artifact under ctx.work and verify its SHA-256 digest."""
    _ctx_check(ctx)
    target = Path(handle) if Path(handle).is_absolute() else _resolve_work_path(ctx, handle)
    if target.is_file() and target.stat().st_size > ctx.memory:
        raise ValueError("Feature record exceeds project memory budget")
    if not target.is_file():
        raise ValueError(f"Artifact not found under ctx.work: {handle}")
    actual_sha = file_sha(target)
    if expected_sha256 is not None and actual_sha != expected_sha256:
        raise ValueError(
            f"ARTIFACT_INTEGRITY_ERROR: digest mismatch for {handle}: "
            f"expected {expected_sha256}, observed {actual_sha}"
        )
    data = json.loads(target.read_text(encoding="utf-8"))
    return {
        "handle": handle,
        "sha256": actual_sha,
        "verified": True,
        "payload": data,
    }


def _stable_id_key(item_id: Any) -> tuple[int, int, str]:
    if isinstance(item_id, bool):
        return (1, 0, str(item_id))
    if isinstance(item_id, int):
        return (0, item_id, "")
    if isinstance(item_id, str):
        if item_id.isdigit():
            return (0, int(item_id), item_id)
        return (1, 0, item_id)
    return (1, 0, str(item_id))


def _parse_activation_vector(raw: Any) -> tuple[list[float] | None, str | None]:
    if raw is None:
        return None, "missing_activation"
    if isinstance(raw, np.ndarray):
        raw = raw.tolist()
    if not isinstance(raw, (list, tuple)) or len(raw) == 0:
        return None, "invalid_activation"
    out: list[float] = []
    for elem in raw:
        if elem is None:
            return None, "missing_activation"
        if isinstance(elem, bool):
            return None, "invalid_activation"
        if isinstance(elem, str):
            low = elem.strip().lower()
            if low in NONFINITE_STRINGS:
                return None, "nonfinite_activation"
            try:
                val = float(elem)
            except ValueError:
                return None, "invalid_activation"
        elif isinstance(elem, (int, float, np.integer, np.floating)):
            val = float(elem)
        else:
            return None, "invalid_activation"
        if not math.isfinite(val):
            return None, "nonfinite_activation"
        out.append(val)
    return out, None


def _get_fixture_data(name: str) -> Any:
    try:
        return fixture(name)
    except KeyError as exc:
        raise ValueError(f"Unknown fixture: {name}") from exc


def _features_fixture_to_records(
    include_held_out: bool = True,
    held_out_labels: list[Any] | None = None,
    revision: str = "fixture:FEATURES",
    hook: str = "features.residual",
    dataset: str = "FEATURES",
) -> list[dict[str, Any]]:
    data = _get_fixture_data("FEATURES")
    points = data.get("points", [])
    labels = data.get("labels", [])
    held_out = data.get("held_out", [])
    records: list[dict[str, Any]] = []
    for idx, vec in enumerate(points):
        lbl = labels[idx] if idx < len(labels) else None
        records.append(
            {
                "id": idx,
                "source_id": f"src_{idx}",
                "split": "discovery",
                "revision": revision,
                "hook": hook,
                "position": idx,
                "dataset": dataset,
                "token": f"tok_{idx}",
                "context": f"FEATURES discovery row {idx}",
                "label": lbl,
                "activation": list(vec) if vec is not None else None,
            }
        )
    if include_held_out:
        offset = len(points)
        for j, vec in enumerate(held_out):
            row_id = offset + j
            lbl = None
            if held_out_labels is not None and j < len(held_out_labels):
                lbl = held_out_labels[j]
            records.append(
                {
                    "id": row_id,
                    "source_id": f"src_{row_id}",
                    "split": "held_out",
                    "revision": revision,
                    "hook": hook,
                    "position": j,
                    "dataset": dataset,
                    "token": f"tok_{row_id}",
                    "context": f"FEATURES held_out row {j}",
                    "label": lbl,
                    "activation": list(vec) if vec is not None else None,
                }
            )
    return records


def _extract_model_activations(params: dict[str, Any], ctx: Any) -> list[dict[str, Any]]:
    import torch
    from deeptrainer.inference import forward
    from deeptrainer.models import inspect_model, load_model

    model_path = params.get("model", "")
    hook_name = str(params.get("hook", "blocks.0.output"))
    dataset = str(params.get("dataset", "model_capture"))
    sequences = params.get("sequences")
    if not sequences:
        tiny_fix = _get_fixture_data("TINY")
        default_ids = tiny_fix.get("input_ids", [1, 3, 7]) if isinstance(tiny_fix, dict) else [1, 3, 7]
        sequences = [
            {
                "source_id": "seq_0",
                "split": "discovery",
                "token_ids": list(default_ids),
                "context": f"ids={list(default_ids)}",
            }
        ]

    config, weights = load_model(model_path)
    info = inspect_model(model_path)
    revision = str(params.get("revision") or info.get("revision") or "model:unknown")

    records: list[dict[str, Any]] = []
    global_idx = 0
    for seq_idx, seq in enumerate(sequences):
        _ctx_check(ctx)
        token_ids = seq.get("token_ids")
        if not isinstance(token_ids, list) or len(token_ids) == 0:
            raise ValueError(f"Sequence at index {seq_idx} must contain a non-empty 'token_ids' list")
        ids_tensor = torch.tensor([token_ids], dtype=torch.long)
        captured: dict[str, np.ndarray] = {}

        def _capture_hook(name: str, tensor: Any) -> None:
            if name == hook_name:
                captured[name] = tensor.detach().cpu().to(torch.float64).numpy()
            return None

        with torch.no_grad():
            forward(weights, ids_tensor, config, hook=_capture_hook)

        if hook_name not in captured:
            raise ValueError(f"Hook '{hook_name}' did not fire during forward pass")
        arr = captured[hook_name]
        if arr.ndim == 3:
            seq_acts = arr[0]
        elif arr.ndim == 4:
            # [B, H, T, D] -> flatten heads per token [T, H*D]
            seq_acts = np.transpose(arr[0], (1, 0, 2)).reshape(arr.shape[2], -1)
        elif arr.ndim == 2:
            seq_acts = arr
        else:
            raise ValueError(f"Unsupported activation rank {arr.ndim} at hook '{hook_name}'")

        source_id = str(seq.get("source_id", f"seq_{seq_idx}"))
        split = str(seq.get("split", "discovery"))
        context = str(seq.get("context", f"sequence {source_id}"))
        seq_labels = seq.get("labels")
        seq_label = seq.get("label")

        for pos in range(seq_acts.shape[0]):
            tok_id = int(token_ids[pos]) if pos < len(token_ids) else -1
            lbl = seq_labels[pos] if isinstance(seq_labels, list) and pos < len(seq_labels) else seq_label
            records.append(
                {
                    "id": global_idx,
                    "source_id": source_id,
                    "split": split,
                    "revision": revision,
                    "hook": hook_name,
                    "position": pos,
                    "dataset": dataset,
                    "token": str(tok_id),
                    "token_id": tok_id,
                    "context": context,
                    "label": lbl,
                    "activation": seq_acts[pos].tolist(),
                }
            )
            global_idx += 1
    return records


def _apply_disclosure(row: dict[str, Any], policy: str) -> dict[str, Any]:
    out = {
        "id": row["id"],
        "source_id": row.get("source_id"),
        "split": row.get("split"),
        "revision": row.get("revision"),
        "hook": row.get("hook"),
        "position": row.get("position"),
        "dataset": row.get("dataset"),
        "label": row.get("label"),
        "disclosure_policy": policy,
    }
    if policy == "full":
        out["token"] = row.get("token")
        out["context"] = row.get("context")
        out["context_disclosed"] = True
    elif policy == "token_only":
        out["token"] = row.get("token")
        out["context"] = "[REDACTED]"
        out["context_disclosed"] = False
    else:
        out["token"] = "[REDACTED]"
        out["context"] = "[REDACTED]"
        out["context_disclosed"] = False
    return out


def _resolve_direction_vector(direction_spec: Any, width: int, normalize: bool = False) -> np.ndarray:
    if isinstance(direction_spec, int) and not isinstance(direction_spec, bool):
        if direction_spec < 0 or direction_spec >= width:
            raise ValueError(f"Direction axis index {direction_spec} out of range for width {width}")
        vec = np.zeros(width, dtype=np.float64)
        vec[direction_spec] = 1.0
    elif isinstance(direction_spec, str):
        if direction_spec.startswith("axis:"):
            try:
                axis_idx = int(direction_spec.split(":", 1)[1])
            except ValueError as exc:
                raise ValueError(f"Invalid axis specification: {direction_spec}") from exc
            return _resolve_direction_vector(axis_idx, width, normalize=normalize)
        raise ValueError(f"Unsupported direction string specification: {direction_spec}")
    else:
        parsed, err = _parse_activation_vector(direction_spec)
        if err is not None or parsed is None:
            raise ValueError(f"Invalid direction vector ({err})")
        if len(parsed) != width:
            raise ValueError(
                f"INCOMPATIBLE_DIRECTION_WIDTH: direction width {len(parsed)} does not match activation width {width}"
            )
        vec = np.asarray(parsed, dtype=np.float64)

    norm = float(np.linalg.norm(vec))
    if normalize:
        if norm <= 0.0:
            raise ValueError("Cannot normalize a zero-norm direction vector")
        vec = vec / norm
    return vec


def _normalize_vector(vec: np.ndarray, mode: str) -> tuple[np.ndarray, float]:
    if mode not in NORMALISATION_MODES:
        raise ValueError(f"Unsupported normalisation '{mode}'; expected one of {sorted(NORMALISATION_MODES)}")
    norm = float(np.linalg.norm(vec))
    if mode == "none":
        return vec.copy(), norm
    if mode == "unit_l2":
        if norm <= 0.0:
            raise ValueError("Cannot unit_l2-normalize a zero-norm vector")
        return vec / norm, norm
    max_abs = float(np.max(np.abs(vec)))
    if max_abs <= 0.0:
        raise ValueError("Cannot max_abs-normalize a zero vector")
    return vec / max_abs, norm


def _rank_scored_examples(
    rows: list[dict[str, Any]],
    scores: list[float],
    k: int,
    descending: bool,
    disclosure_policy: str,
    tie_tol: float = 1e-12,
) -> list[dict[str, Any]]:
    indexed = list(zip(rows, scores))
    if descending:
        indexed.sort(key=lambda pair: (-pair[1], _stable_id_key(pair[0]["id"])))
    else:
        indexed.sort(key=lambda pair: (pair[1], _stable_id_key(pair[0]["id"])))

    # Group ties across the full sorted list before slicing so tie status is exact.
    groups: list[list[tuple[dict[str, Any], float]]] = []
    for item in indexed:
        if not groups or abs(item[1] - groups[-1][0][1]) > tie_tol:
            groups.append([item])
        else:
            groups[-1].append(item)

    ranked: list[dict[str, Any]] = []
    current_rank = 1
    for group_idx, grp in enumerate(groups):
        grp.sort(key=lambda pair: _stable_id_key(pair[0]["id"]))
        is_tied = len(grp) > 1
        for row, score in grp:
            entry = _apply_disclosure(row, disclosure_policy)
            entry["score"] = float(score)
            entry["rank"] = current_rank
            entry["tied"] = is_tied
            entry["tie_group"] = group_idx
            ranked.append(entry)
        current_rank += len(grp)

    return ranked[:k]


def _query_rows(
    valid_rows: list[dict[str, Any]],
    width: int,
    direction_spec: Any,
    *,
    top_k: int = 5,
    bottom_k: int = 5,
    random_k: int = 4,
    seed: int = 0,
    split_filter: str | None = None,
    revision_filter: str | None = None,
    hook_filter: str | None = None,
    dataset_filter: str | None = None,
    normalize_direction: bool = False,
    disclosure_policy: str = "full",
    tie_tol: float = 1e-12,
) -> dict[str, Any]:
    if disclosure_policy not in DISCLOSURE_POLICIES:
        raise ValueError(f"Unsupported disclosure_policy '{disclosure_policy}'")
    if top_k < 0 or bottom_k < 0 or random_k < 0:
        raise ValueError("top_k, bottom_k, and random_k must be non-negative integers")

    filtered = [
        r
        for r in valid_rows
        if (split_filter is None or r.get("split") == split_filter)
        and (revision_filter is None or r.get("revision") == revision_filter)
        and (hook_filter is None or r.get("hook") == hook_filter)
        and (dataset_filter is None or r.get("dataset") == dataset_filter)
    ]

    if width == 0 or len(filtered) == 0:
        return {
            "matched_count": 0,
            "direction": None,
            "normalized": bool(normalize_direction),
            "measurement_type": "correlation",
            "top": [],
            "bottom": [],
            "random": [],
        }

    d_vec = _resolve_direction_vector(direction_spec, width, normalize=normalize_direction)
    mat = np.asarray([r["activation"] for r in filtered], dtype=np.float64)
    scores_arr = mat @ d_vec
    scores = [float(s) for s in scores_arr.tolist()]

    top = _rank_scored_examples(filtered, scores, top_k, descending=True, disclosure_policy=disclosure_policy, tie_tol=tie_tol)
    bottom = _rank_scored_examples(filtered, scores, bottom_k, descending=False, disclosure_policy=disclosure_policy, tie_tol=tie_tol)

    rng = np.random.default_rng(int(seed))
    rand_n = min(int(random_k), len(filtered))
    rand_indices = rng.choice(len(filtered), size=rand_n, replace=False).tolist() if rand_n > 0 else []
    random_examples: list[dict[str, Any]] = []
    for idx in rand_indices:
        entry = _apply_disclosure(filtered[idx], disclosure_policy)
        entry["score"] = scores[idx]
        random_examples.append(entry)

    return {
        "matched_count": len(filtered),
        "direction": d_vec.tolist(),
        "normalized": bool(normalize_direction),
        "measurement_type": "correlation",
        "score_stats": {
            "min": float(np.min(scores_arr)),
            "max": float(np.max(scores_arr)),
            "mean": float(np.mean(scores_arr)),
            "std": float(np.std(scores_arr)),
        },
        "top": top,
        "bottom": bottom,
        "random": random_examples,
    }


def _load_or_build_corpus_rows(params: dict[str, Any], ctx: Any) -> tuple[list[dict[str, Any]], str]:
    if params.get("corpus_handle"):
        reopened = reopen_artifact(
            str(params["corpus_handle"]),
            ctx,
            expected_sha256=params.get("corpus_sha256"),
        )
        payload = reopened["payload"]
        rows = payload.get("valid_rows", [])
        return list(rows), str(payload.get("corpus_digest") or digest(rows))

    if params.get("extract_from_model") or ("model" in params and params.get("records") is None and params.get("fixture") is None):
        rows = _extract_model_activations(params, ctx)
        return rows, digest(rows)

    if params.get("records") is not None:
        raw_records = params["records"]
        if not isinstance(raw_records, list):
            raise ValueError("'records' must be a list of activation records")
        return list(raw_records), digest(raw_records)

    fix_name = str(params.get("fixture", "FEATURES"))
    if fix_name == "FEATURES":
        rows = _features_fixture_to_records(
            include_held_out=bool(params.get("include_held_out", True)),
            held_out_labels=params.get("held_out_labels"),
            revision=str(params.get("revision", "fixture:FEATURES")),
            hook=str(params.get("hook", "features.residual")),
            dataset=str(params.get("dataset", "FEATURES")),
        )
        extra = params.get("extra_records")
        if isinstance(extra, list):
            rows.extend(extra)
        return rows, digest(rows)

    raise ValueError(f"Unsupported activation source fixture '{fix_name}'; provide 'records' or fixture='FEATURES'")


def _validate_and_index_rows(
    raw_rows: list[dict[str, Any]],
    ctx: Any,
    *,
    expected_width: int | None = None,
    default_revision: str = "unknown",
    default_hook: str = "residual",
    default_dataset: str = "default",
    default_split: str = "discovery",
) -> dict[str, Any]:
    valid_rows: list[dict[str, Any]] = []
    excluded_rows: list[dict[str, Any]] = []
    excluded_counts: dict[str, int] = {}
    inferred_width: int | None = int(expected_width) if expected_width is not None else None

    for idx, item in enumerate(raw_rows):
        if idx % 256 == 0:
            _ctx_check(ctx)
        if not isinstance(item, dict):
            raise ValueError(f"Record at index {idx} must be a dict, got {type(item).__name__}")
        row_id = item.get("id", idx)
        split = str(item.get("split", default_split))
        source_id = item.get("source_id", f"src_{row_id}")
        revision = str(item.get("revision", default_revision))
        hook = str(item.get("hook", default_hook))
        position = int(item.get("position", idx))
        dataset = str(item.get("dataset", default_dataset))

        vec, err = _parse_activation_vector(item.get("activation"))
        if err is not None or vec is None:
            excluded_counts[err or "invalid_activation"] = excluded_counts.get(err or "invalid_activation", 0) + 1
            excluded_rows.append(
                {
                    "id": row_id,
                    "source_id": source_id,
                    "split": split,
                    "revision": revision,
                    "hook": hook,
                    "position": position,
                    "dataset": dataset,
                    "reason": err or "invalid_activation",
                }
            )
            continue

        if inferred_width is None:
            inferred_width = len(vec)
        elif len(vec) != inferred_width:
            excluded_counts["width_mismatch"] = excluded_counts.get("width_mismatch", 0) + 1
            excluded_rows.append(
                {
                    "id": row_id,
                    "source_id": source_id,
                    "split": split,
                    "revision": revision,
                    "hook": hook,
                    "position": position,
                    "dataset": dataset,
                    "reason": "width_mismatch",
                    "expected_width": inferred_width,
                    "observed_width": len(vec),
                }
            )
            continue

        valid_rows.append(
            {
                "id": row_id,
                "source_id": source_id,
                "split": split,
                "revision": revision,
                "hook": hook,
                "position": position,
                "dataset": dataset,
                "token": item.get("token"),
                "context": item.get("context"),
                "label": item.get("label"),
                "activation": vec,
            }
        )

    width = inferred_width or 0
    _guard_memory(ctx, len(valid_rows) * max(width, 1) * 8)

    index_summary: dict[str, dict[str, int]] = {
        "by_revision": {},
        "by_hook": {},
        "by_dataset": {},
        "by_split": {},
        "by_source": {},
    }
    for r in valid_rows:
        index_summary["by_revision"][str(r["revision"])] = index_summary["by_revision"].get(str(r["revision"]), 0) + 1
        index_summary["by_hook"][str(r["hook"])] = index_summary["by_hook"].get(str(r["hook"]), 0) + 1
        index_summary["by_dataset"][str(r["dataset"])] = index_summary["by_dataset"].get(str(r["dataset"]), 0) + 1
        index_summary["by_split"][str(r["split"])] = index_summary["by_split"].get(str(r["split"]), 0) + 1
        src_key = str(r["source_id"])
        index_summary["by_source"][src_key] = index_summary["by_source"].get(src_key, 0) + 1

    return {
        "width": width,
        "total_input_rows": len(raw_rows),
        "valid_count": len(valid_rows),
        "excluded_count": len(excluded_rows),
        "excluded_counts": excluded_counts,
        "excluded_rows": excluded_rows,
        "valid_rows": valid_rows,
        "index": index_summary,
    }


def index_activations(params: dict[str, Any], ctx: Any) -> dict[str, Any]:
    """Index per-token activations by revision, hook, position, dataset, and split (S18-R01)."""
    _ctx_check(ctx)
    _ctx_progress(ctx, 0.05, "Loading activation rows")

    disclosure_policy = str(params.get("disclosure_policy", "full"))
    if disclosure_policy not in DISCLOSURE_POLICIES:
        raise ValueError(f"Unsupported disclosure_policy '{disclosure_policy}'; expected one of {sorted(DISCLOSURE_POLICIES)}")

    raw_rows, _ = _load_or_build_corpus_rows(params, ctx)
    _ctx_progress(ctx, 0.4, "Validating and indexing activations")

    indexed = _validate_and_index_rows(
        raw_rows,
        ctx,
        expected_width=params.get("expected_width"),
        default_revision=str(params.get("revision", "fixture:FEATURES")),
        default_hook=str(params.get("hook", "features.residual")),
        default_dataset=str(params.get("dataset", "FEATURES")),
        default_split=str(params.get("default_split", "discovery")),
    )

    corpus_digest = digest(
        {
            "width": indexed["width"],
            "valid_rows": indexed["valid_rows"],
            "excluded_rows": indexed["excluded_rows"],
        }
    )

    corpus_payload = {
        "schema": "DEEPTRAINER.activation_corpus/1.0",
        "corpus_digest": corpus_digest,
        "width": indexed["width"],
        "total_input_rows": indexed["total_input_rows"],
        "valid_count": indexed["valid_count"],
        "excluded_count": indexed["excluded_count"],
        "excluded_counts": indexed["excluded_counts"],
        "excluded_rows": indexed["excluded_rows"],
        "index": indexed["index"],
        "valid_rows": indexed["valid_rows"],
    }
    rel_handle = f"features/corpus_{corpus_digest[:12]}.json"
    handle, sha, nbytes = _write_work_json(ctx, rel_handle, corpus_payload)

    query_result = None
    if params.get("direction") is not None:
        _ctx_progress(ctx, 0.75, "Querying activation corpus along direction")
        query_result = _query_rows(
            indexed["valid_rows"],
            indexed["width"],
            params["direction"],
            top_k=int(params.get("top_k", 5)),
            bottom_k=int(params.get("bottom_k", 5)),
            random_k=int(params.get("random_k", 4)),
            seed=int(params.get("seed", 0)),
            split_filter=params.get("query_split"),
            revision_filter=params.get("query_revision"),
            hook_filter=params.get("query_hook"),
            dataset_filter=params.get("query_dataset"),
            normalize_direction=bool(params.get("normalize_direction", False)),
            disclosure_policy=disclosure_policy,
            tie_tol=float(params.get("tie_tol", 1e-12)),
        )

    _ctx_progress(ctx, 1.0, "Activation corpus indexed")
    return _to_json_safe(
        {
            "corpus_digest": corpus_digest,
            "corpus_handle": handle,
            "corpus_sha256": sha,
            "corpus_bytes": nbytes,
            "width": indexed["width"],
            "total_input_rows": indexed["total_input_rows"],
            "valid_count": indexed["valid_count"],
            "excluded_count": indexed["excluded_count"],
            "excluded_counts": indexed["excluded_counts"],
            "excluded_rows": indexed["excluded_rows"],
            "index": indexed["index"],
            "disclosure_policy": disclosure_policy,
            "query": query_result,
        }
    )


def query_activations(params: dict[str, Any], ctx: Any) -> dict[str, Any]:
    """Query an indexed activation corpus along a direction for top, bottom, and random examples (S18-R01)."""
    _ctx_check(ctx)
    _ctx_progress(ctx, 0.1, "Loading corpus for direction query")

    if "direction" not in params or params["direction"] is None:
        raise ValueError("'direction' is required for query_activations")

    disclosure_policy = str(params.get("disclosure_policy", "full"))
    if disclosure_policy not in DISCLOSURE_POLICIES:
        raise ValueError(f"Unsupported disclosure_policy '{disclosure_policy}'")

    if params.get("corpus_handle"):
        reopened = reopen_artifact(
            str(params["corpus_handle"]),
            ctx,
            expected_sha256=params.get("corpus_sha256"),
        )
        payload = reopened["payload"]
        valid_rows = payload.get("valid_rows", [])
        width = int(payload.get("width", 0))
        excluded_count = int(payload.get("excluded_count", 0))
        excluded_counts = dict(payload.get("excluded_counts", {}))
        excluded_rows = list(payload.get("excluded_rows", []))
        corpus_digest = str(payload.get("corpus_digest", ""))
    else:
        raw_rows, _ = _load_or_build_corpus_rows(params, ctx)
        indexed = _validate_and_index_rows(raw_rows, ctx, expected_width=params.get("expected_width"))
        valid_rows = indexed["valid_rows"]
        width = indexed["width"]
        excluded_count = indexed["excluded_count"]
        excluded_counts = indexed["excluded_counts"]
        excluded_rows = indexed["excluded_rows"]
        corpus_digest = digest({"width": width, "valid_rows": valid_rows})

    _ctx_progress(ctx, 0.6, "Scoring examples along direction")
    query = _query_rows(
        valid_rows,
        width,
        params["direction"],
        top_k=int(params.get("top_k", 5)),
        bottom_k=int(params.get("bottom_k", 5)),
        random_k=int(params.get("random_k", 4)),
        seed=int(params.get("seed", 0)),
        split_filter=params.get("split"),
        revision_filter=params.get("revision"),
        hook_filter=params.get("hook"),
        dataset_filter=params.get("dataset"),
        normalize_direction=bool(params.get("normalize_direction", False)),
        disclosure_policy=disclosure_policy,
        tie_tol=float(params.get("tie_tol", 1e-12)),
    )

    _ctx_progress(ctx, 1.0, "Direction query complete")
    return _to_json_safe(
        {
            "corpus_digest": corpus_digest,
            "width": width,
            "valid_count": len(valid_rows),
            "excluded_count": excluded_count,
            "excluded_counts": excluded_counts,
            "excluded_rows": excluded_rows,
            "disclosure_policy": disclosure_policy,
            **query,
        }
    )


def _partition_rows_by_source(
    rows: list[dict[str, Any]],
    held_out_fraction: float,
    seed: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    if not (0.0 < held_out_fraction < 1.0):
        raise ValueError(f"held_out_fraction must be in (0, 1), got {held_out_fraction}")
    by_source: dict[str, list[dict[str, Any]]] = {}
    for idx, row in enumerate(rows):
        src = str(row.get("source_id", f"src_{row.get('id', idx)}"))
        by_source.setdefault(src, []).append(row)

    sources = sorted(by_source.keys())
    if len(sources) < 2:
        raise ValueError("At least 2 distinct sources are required to partition by source")

    rng = np.random.default_rng(int(seed))
    # Attempt stratified source split when rows have labels.
    label_groups: dict[str, list[str]] = {}
    all_labelled = True
    for src in sources:
        lbl = by_source[src][0].get("label")
        if lbl is None:
            all_labelled = False
            break
        label_groups.setdefault(str(lbl), []).append(src)

    held_out_sources: set[str] = set()
    if all_labelled and len(label_groups) >= 2 and all(len(v) >= 2 for v in label_groups.values()):
        for lbl_key in sorted(label_groups.keys()):
            grp = list(label_groups[lbl_key])
            perm = rng.permutation(len(grp)).tolist()
            n_ho = max(1, min(len(grp) - 1, int(round(len(grp) * held_out_fraction))))
            for p_idx in perm[:n_ho]:
                held_out_sources.add(grp[p_idx])
    else:
        perm = rng.permutation(len(sources)).tolist()
        n_ho = max(1, min(len(sources) - 1, int(round(len(sources) * held_out_fraction))))
        for p_idx in perm[:n_ho]:
            held_out_sources.add(sources[p_idx])

    discovery: list[dict[str, Any]] = []
    held_out: list[dict[str, Any]] = []
    for src in sources:
        target = held_out if src in held_out_sources else discovery
        for r in by_source[src]:
            copied = dict(r)
            copied["split"] = "held_out" if src in held_out_sources else "discovery"
            target.append(copied)
    return discovery, held_out


def _extract_split_rows(
    params: dict[str, Any],
    ctx: Any,
    *,
    discovery_split: str = "discovery",
    held_out_split: str = "held_out",
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    if params.get("discovery") is not None or params.get("held_out") is not None:
        raw_disc = list(params.get("discovery") or [])
        raw_ho = list(params.get("held_out") or [])
        for idx, r in enumerate(raw_disc):
            if not isinstance(r, dict):
                raw_disc[idx] = {"id": idx, "source_id": f"disc_{idx}", "split": discovery_split, "activation": r}
            elif "split" not in r:
                raw_disc[idx] = {**r, "split": discovery_split}
        for idx, r in enumerate(raw_ho):
            if not isinstance(r, dict):
                raw_ho[idx] = {"id": len(raw_disc) + idx, "source_id": f"ho_{idx}", "split": held_out_split, "activation": r}
            elif "split" not in r:
                raw_ho[idx] = {**r, "split": held_out_split}
        combined_raw = raw_disc + raw_ho
        indexed = _validate_and_index_rows(combined_raw, ctx, expected_width=params.get("expected_width"))
        disc_rows = [r for r in indexed["valid_rows"] if r["split"] == discovery_split]
        ho_rows = [r for r in indexed["valid_rows"] if r["split"] == held_out_split]
        return disc_rows, ho_rows, indexed

    raw_rows, _ = _load_or_build_corpus_rows(params, ctx)
    indexed = _validate_and_index_rows(raw_rows, ctx, expected_width=params.get("expected_width"))
    if params.get("partition_by_source"):
        disc_rows, ho_rows = _partition_rows_by_source(
            indexed["valid_rows"],
            held_out_fraction=float(params.get("held_out_fraction", 0.3)),
            seed=int(params.get("seed", 0)),
        )
        return disc_rows, ho_rows, indexed

    disc_rows = [r for r in indexed["valid_rows"] if r["split"] == discovery_split]
    ho_rows = [r for r in indexed["valid_rows"] if r["split"] == held_out_split]
    return disc_rows, ho_rows, indexed


def _detect_split_overlap(
    discovery_rows: list[dict[str, Any]],
    held_out_rows: list[dict[str, Any]],
    vector_round_decimals: int = 10,
) -> dict[str, Any]:
    disc_sources = {str(r["source_id"]) for r in discovery_rows if r.get("source_id") is not None}
    disc_ids = {str(r["id"]) for r in discovery_rows if r.get("id") is not None}
    disc_vectors: dict[tuple[float, ...], list[Any]] = {}
    for r in discovery_rows:
        key = tuple(round(float(v), vector_round_decimals) for v in r["activation"])
        disc_vectors.setdefault(key, []).append(r["id"])

    source_overlaps: list[dict[str, Any]] = []
    id_overlaps: list[dict[str, Any]] = []
    duplicate_vectors: list[dict[str, Any]] = []
    leaked_indices: set[int] = set()

    for idx, r in enumerate(held_out_rows):
        src = str(r["source_id"]) if r.get("source_id") is not None else None
        rid = str(r["id"]) if r.get("id") is not None else None
        vkey = tuple(round(float(v), vector_round_decimals) for v in r["activation"])

        if src is not None and src in disc_sources:
            source_overlaps.append({"held_out_index": idx, "held_out_id": r["id"], "source_id": src})
            leaked_indices.add(idx)
        if rid is not None and rid in disc_ids:
            id_overlaps.append({"held_out_index": idx, "held_out_id": r["id"]})
            leaked_indices.add(idx)
        if vkey in disc_vectors:
            duplicate_vectors.append(
                {
                    "held_out_index": idx,
                    "held_out_id": r["id"],
                    "matching_discovery_ids": list(disc_vectors[vkey]),
                }
            )
            leaked_indices.add(idx)

    return {
        "detected": len(leaked_indices) > 0,
        "count": len(leaked_indices),
        "leaked_held_out_indices": sorted(leaked_indices),
        "source_overlaps": source_overlaps,
        "id_overlaps": id_overlaps,
        "duplicate_vectors": duplicate_vectors,
    }


def _canonicalize_components(vt: np.ndarray) -> np.ndarray:
    out = vt.copy()
    for i in range(out.shape[0]):
        row = out[i]
        idx = int(np.argmax(np.abs(row)))
        if row[idx] < 0.0:
            out[i] = -row
    return out


def _projection_metrics(x: np.ndarray, mean: np.ndarray, components: np.ndarray) -> dict[str, Any]:
    if x.shape[0] == 0:
        return {
            "sample_count": 0,
            "projections": [],
            "mse": None,
            "rmse": None,
            "mean_l2_error": None,
            "max_l2_error": None,
            "residual_variance": None,
        }
    xc = x - mean
    z = xc @ components.T
    x_hat = z @ components + mean
    err = x - x_hat
    sq_err = err ** 2
    l2_per_row = np.linalg.norm(err, axis=1)
    return {
        "sample_count": int(x.shape[0]),
        "projections": z.tolist(),
        "mse": float(np.mean(sq_err)),
        "rmse": float(math.sqrt(float(np.mean(sq_err)))),
        "mean_l2_error": float(np.mean(l2_per_row)),
        "max_l2_error": float(np.max(l2_per_row)),
        "residual_variance": float(np.mean(np.sum(sq_err, axis=1))),
    }


def fit_pca(params: dict[str, Any], ctx: Any) -> dict[str, Any]:
    """Fit PCA or SVD on discovery activations and project held-out with the saved basis (S18-R02)."""
    _ctx_check(ctx)
    _ctx_progress(ctx, 0.1, "Preparing discovery and held-out activations for PCA/SVD")

    method = str(params.get("method", "pca")).lower()
    if method not in {"pca", "svd"}:
        raise ValueError(f"Unsupported method '{method}'; expected 'pca' or 'svd'")
    center = bool(params.get("center", method == "pca"))

    disc_rows, ho_rows, indexed = _extract_split_rows(
        params,
        ctx,
        discovery_split=str(params.get("discovery_split", "discovery")),
        held_out_split=str(params.get("held_out_split", "held_out")),
    )
    width = indexed["width"]

    overlap = _detect_split_overlap(disc_rows, ho_rows)

    if params.get("basis_handle"):
        reopened = reopen_artifact(
            str(params["basis_handle"]),
            ctx,
            expected_sha256=params.get("basis_sha256"),
        )
        saved = reopened["payload"]
        mean = np.asarray(saved["mean"], dtype=np.float64)
        components = np.asarray(saved["components"], dtype=np.float64)
        if width > 0 and mean.shape[0] != width:
            raise ValueError(
                f"INCOMPATIBLE_BASIS_WIDTH: saved basis width {mean.shape[0]} != activation width {width}"
            )
        width = int(mean.shape[0])
        eigenvalues = list(saved["eigenvalues"])
        singular_values = list(saved["singular_values"])
        total_variance = float(saved["total_variance"])
        explained_variance_ratio = list(saved["explained_variance_ratio"])
        cumulative_variance_ratio = list(saved["cumulative_variance_ratio"])
        covariance = saved.get("covariance")
        fit_revision = str(saved.get("fit_revision", "saved_basis"))
        fit_sample_count = int(saved.get("discovery_sample_count", 0))
    else:
        if len(disc_rows) < 1:
            raise ValueError("At least 1 valid discovery row is required to fit PCA/SVD")
        x_disc_mat = np.asarray([r["activation"] for r in disc_rows], dtype=np.float64)
        _guard_memory(ctx, x_disc_mat.nbytes * 4)

        mean = np.mean(x_disc_mat, axis=0) if center else np.zeros(width, dtype=np.float64)
        x_centred = x_disc_mat - mean
        cov_mat = (x_centred.T @ x_centred) / float(x_disc_mat.shape[0])

        _ctx_progress(ctx, 0.5, "Computing SVD on discovery activations")
        _, s_vals, vt = np.linalg.svd(x_centred, full_matrices=False)
        vt = _canonicalize_components(vt)

        max_rank = int(vt.shape[0])
        req_k = params.get("n_components")
        if req_k is None:
            k = max_rank
        else:
            k = int(req_k)
            if k < 1 or k > max_rank:
                raise ValueError(f"n_components must be between 1 and {max_rank}, got {k}")

        eig_all = (s_vals ** 2) / float(x_disc_mat.shape[0])
        total_variance = float(np.sum(eig_all))
        if total_variance > 0.0:
            evr_all = eig_all / total_variance
        else:
            evr_all = np.zeros_like(eig_all)

        components = vt[:k]
        singular_values = [float(v) for v in s_vals[:k].tolist()]
        eigenvalues = [float(v) for v in eig_all[:k].tolist()]
        explained_variance_ratio = [float(v) for v in evr_all[:k].tolist()]
        cumulative_variance_ratio = [float(v) for v in np.cumsum(evr_all[:k]).tolist()]
        covariance = cov_mat.tolist()
        fit_revision = str(disc_rows[0].get("revision", "unknown"))
        fit_sample_count = len(disc_rows)

    x_disc = np.asarray([r["activation"] for r in disc_rows], dtype=np.float64) if disc_rows else np.empty((0, width), dtype=np.float64)
    x_ho = np.asarray([r["activation"] for r in ho_rows], dtype=np.float64) if ho_rows else np.empty((0, width), dtype=np.float64)

    _ctx_progress(ctx, 0.8, "Projecting discovery and held-out splits with saved basis")
    disc_proj = _projection_metrics(x_disc, mean, components)
    ho_proj = _projection_metrics(x_ho, mean, components)

    basis_spec = {
        "method": method,
        "center": center,
        "width": width,
        "n_components": int(components.shape[0]),
        "mean": mean.tolist(),
        "components": components.tolist(),
    }
    basis_digest = digest(basis_spec)

    hook = str(disc_rows[0].get("hook", "residual")) if disc_rows else str(params.get("hook", "residual"))
    feature_record = {
        "schema": "DEEPTRAINER.FeatureRecord/1.0",
        "feature_id": f"pca:{basis_digest[:12]}",
        "method": method,
        "measurement_type": "dimensional_analysis",
        "fit_revision": fit_revision,
        "basis_digest": basis_digest,
        "reference_space": {"revision": fit_revision, "hook": hook, "width": width},
        "preprocessing": {"center": center, "mean": mean.tolist()},
        "fit_split": str(params.get("discovery_split", "discovery")),
        "held_out_split": str(params.get("held_out_split", "held_out")),
        "score_definition": "projection_onto_saved_orthonormal_components",
        "confidence": {"explained_variance_ratio": explained_variance_ratio, "sample_count": fit_sample_count},
        "controls": {"split_overlap": overlap},
        "examples": {"discovery_ids": [r["id"] for r in disc_rows], "held_out_ids": [r["id"] for r in ho_rows]},
        "held_out_tests": {"residual_variance": ho_proj["residual_variance"], "mse": ho_proj["mse"], "sample_count": ho_proj["sample_count"]},
        "annotation_author": None,
    }

    artifact_payload = {
        "schema": "DEEPTRAINER.pca_basis/1.0",
        "basis_digest": basis_digest,
        "method": method,
        "center": center,
        "width": width,
        "n_components": int(components.shape[0]),
        "fit_revision": fit_revision,
        "discovery_sample_count": fit_sample_count,
        "mean": mean.tolist(),
        "components": components.tolist(),
        "singular_values": singular_values,
        "eigenvalues": eigenvalues,
        "total_variance": total_variance,
        "explained_variance_ratio": explained_variance_ratio,
        "cumulative_variance_ratio": cumulative_variance_ratio,
        "covariance": covariance,
        "feature_record": feature_record,
    }
    rel_handle = f"features/pca_{basis_digest[:12]}.json"
    handle, sha, nbytes = _write_work_json(ctx, rel_handle, artifact_payload)

    _ctx_progress(ctx, 1.0, "PCA/SVD complete")
    return _to_json_safe(
        {
            "basis_digest": basis_digest,
            "basis_handle": handle,
            "basis_sha256": sha,
            "basis_bytes": nbytes,
            "method": method,
            "center": center,
            "width": width,
            "n_components": int(components.shape[0]),
            "mean": mean.tolist(),
            "components": components.tolist(),
            "singular_values": singular_values,
            "eigenvalues": eigenvalues,
            "total_variance": total_variance,
            "explained_variance_ratio": explained_variance_ratio,
            "cumulative_variance_ratio": cumulative_variance_ratio,
            "covariance": covariance,
            "discovery": disc_proj,
            "held_out": ho_proj,
            "split_overlap": overlap,
            "excluded_counts": indexed["excluded_counts"],
            "feature_record": feature_record,
        }
    )


def _sigmoid(z: np.ndarray) -> np.ndarray:
    zc = np.clip(z, -500.0, 500.0)
    return np.where(zc >= 0.0, 1.0 / (1.0 + np.exp(-zc)), np.exp(zc) / (1.0 + np.exp(zc)))


def _wilson_ci(successes: int, total: int, z: float = 1.959963984540054) -> dict[str, Any]:
    if total <= 0:
        return {"low": None, "high": None, "numerator": 0, "denominator": 0, "confidence": 0.95}
    p = successes / total
    denom = 1.0 + (z * z) / total
    center = (p + (z * z) / (2.0 * total)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * total)) / total)) / denom
    return {
        "low": max(0.0, center - half),
        "high": min(1.0, center + half),
        "numerator": int(successes),
        "denominator": int(total),
        "confidence": 0.95,
    }


def _binary_roc_auc(y_true: np.ndarray, scores: np.ndarray) -> float | None:
    pos = scores[y_true == 1]
    neg = scores[y_true == 0]
    if pos.size == 0 or neg.size == 0:
        return None
    diff = pos[:, None] - neg[None, :]
    wins = np.sum(diff > 0.0) + 0.5 * np.sum(diff == 0.0)
    return float(wins / (pos.size * neg.size))


def _fit_binary_logistic(
    x: np.ndarray,
    y: np.ndarray,
    l2: float,
    max_iter: int = 100,
    tol: float = 1e-9,
    ctx: Any = None,
) -> tuple[np.ndarray, float, int]:
    n, d = x.shape
    eff_l2 = max(float(l2), 1e-8)
    w = np.zeros(d, dtype=np.float64)
    b = 0.0

    def _loss(wv: np.ndarray, bv: float) -> float:
        z = x @ wv + bv
        return float(np.mean(np.logaddexp(0.0, z) - y * z) + 0.5 * eff_l2 * np.dot(wv, wv))

    if d <= 512:
        x_aug = np.hstack([x, np.ones((n, 1), dtype=np.float64)])
        theta = np.zeros(d + 1, dtype=np.float64)
        reg_diag = np.full(d + 1, eff_l2, dtype=np.float64)
        reg_diag[-1] = 1e-10
        iters = 0
        for it in range(1, max_iter + 1):
            if it % 10 == 0:
                _ctx_check(ctx)
            iters = it
            z = x_aug @ theta
            p = _sigmoid(z)
            g = (x_aug.T @ (p - y)) / float(n)
            g[:-1] += eff_l2 * theta[:-1]
            if float(np.max(np.abs(g))) < tol:
                break
            weights_diag = np.maximum(p * (1.0 - p), 1e-12) / float(n)
            hess = x_aug.T @ (weights_diag[:, None] * x_aug)
            hess[np.diag_indices_from(hess)] += reg_diag
            try:
                step = -np.linalg.solve(hess, g)
            except np.linalg.LinAlgError:
                step = -np.linalg.lstsq(hess, g, rcond=None)[0]
            cur_loss = _loss(theta[:-1], float(theta[-1]))
            directional = float(np.dot(g, step))
            alpha = 1.0
            while alpha > 1e-8:
                cand = theta + alpha * step
                if _loss(cand[:-1], float(cand[-1])) <= cur_loss + 1e-4 * alpha * directional:
                    break
                alpha *= 0.5
            theta = theta + alpha * step
        return theta[:-1], float(theta[-1]), iters

    # Fallback accelerated gradient descent for high-dimensional inputs
    x_norm_sq = float(np.sum(x * x)) / float(n)
    lr = 1.0 / (0.25 * max(x_norm_sq, 1.0) + eff_l2)
    iters = 0
    for it in range(1, max_iter * 5 + 1):
        if it % 25 == 0:
            _ctx_check(ctx)
        iters = it
        z = x @ w + b
        p = _sigmoid(z)
        gw = (x.T @ (p - y)) / float(n) + eff_l2 * w
        gb = float(np.mean(p - y))
        if max(float(np.max(np.abs(gw))), abs(gb)) < tol:
            break
        w -= lr * gw
        b -= lr * gb
    return w, b, iters


def _fit_multiclass_softmax(
    x: np.ndarray,
    y: np.ndarray,
    n_classes: int,
    l2: float,
    max_iter: int = 300,
    tol: float = 1e-7,
    ctx: Any = None,
) -> tuple[np.ndarray, np.ndarray, int]:
    n, d = x.shape
    eff_l2 = max(float(l2), 1e-8)
    W = np.zeros((d, n_classes), dtype=np.float64)
    b = np.zeros(n_classes, dtype=np.float64)
    y_oh = np.eye(n_classes, dtype=np.float64)[y]

    x_norm_sq = float(np.sum(x * x)) / float(n)
    lr = 1.0 / (0.5 * max(x_norm_sq, 1.0) + eff_l2)
    mW = np.zeros_like(W)
    mb = np.zeros_like(b)
    beta = 0.9
    iters = 0
    for it in range(1, max_iter + 1):
        if it % 20 == 0:
            _ctx_check(ctx)
        iters = it
        logits = x @ W + b
        logits -= np.max(logits, axis=1, keepdims=True)
        exp_l = np.exp(logits)
        probs = exp_l / np.sum(exp_l, axis=1, keepdims=True)
        diff = (probs - y_oh) / float(n)
        gW = x.T @ diff + eff_l2 * W
        gb = np.sum(diff, axis=0)
        if max(float(np.max(np.abs(gW))), float(np.max(np.abs(gb)))) < tol:
            break
        mW = beta * mW + gW
        mb = beta * mb + gb
        W -= lr * mW
        b -= lr * mb
    return W, b, iters


def _evaluate_linear_probe(
    x: np.ndarray,
    y: np.ndarray,
    W: np.ndarray,
    b: np.ndarray,
    classes: list[Any],
    is_binary: bool,
) -> dict[str, Any]:
    n = int(x.shape[0])
    n_classes = len(classes)
    if n == 0:
        return {
            "sample_count": 0,
            "accuracy": None,
            "balanced_accuracy": None,
            "log_loss": None,
            "roc_auc": None,
            "accuracy_ci_95": _wilson_ci(0, 0),
            "confusion_matrix": [[0] * n_classes for _ in range(n_classes)],
            "predictions": [],
            "scores": [],
        }

    if is_binary:
        z = x @ W + float(b)
        probs_pos = _sigmoid(z)
        preds = (probs_pos >= 0.5).astype(np.int64)
        log_loss = float(np.mean(np.logaddexp(0.0, z) - y * z))
        roc_auc = _binary_roc_auc(y, probs_pos)
        score_list = probs_pos.tolist()
    else:
        logits = x @ W + b
        shifted = logits - np.max(logits, axis=1, keepdims=True)
        exp_l = np.exp(shifted)
        probs = exp_l / np.sum(exp_l, axis=1, keepdims=True)
        preds = np.argmax(probs, axis=1)
        chosen = np.clip(probs[np.arange(n), y], 1e-15, 1.0)
        log_loss = float(-np.mean(np.log(chosen)))
        roc_auc = None
        score_list = probs.tolist()

    correct = int(np.sum(preds == y))
    acc = float(correct / n)
    cm = np.zeros((n_classes, n_classes), dtype=np.int64)
    for yt, yp in zip(y.tolist(), preds.tolist()):
        cm[int(yt), int(yp)] += 1

    recalls: list[float] = []
    for c in range(n_classes):
        row_sum = int(np.sum(cm[c]))
        if row_sum > 0:
            recalls.append(float(cm[c, c] / row_sum))
    bal_acc = float(np.mean(recalls)) if recalls else None

    return {
        "sample_count": n,
        "correct": correct,
        "accuracy": acc,
        "balanced_accuracy": bal_acc,
        "log_loss": log_loss,
        "roc_auc": roc_auc,
        "accuracy_ci_95": _wilson_ci(correct, n),
        "confusion_matrix": cm.tolist(),
        "predictions": [classes[int(p)] for p in preds.tolist()],
        "scores": score_list,
    }


def _sort_labels(labels: list[Any]) -> list[Any]:
    unique: list[Any] = []
    seen_keys: set[tuple[str, str]] = set()
    for lbl in labels:
        key = (type(lbl).__name__, str(lbl))
        if key not in seen_keys:
            seen_keys.add(key)
            unique.append(lbl)
    if all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in unique):
        unique.sort(key=lambda v: float(v))
    else:
        unique.sort(key=lambda v: str(v))
    return unique


def fit_probe(params: dict[str, Any], ctx: Any) -> dict[str, Any]:
    """Fit a regularized linear probe with overlap detection and baseline controls (S18-R03)."""
    _ctx_check(ctx)
    _ctx_progress(ctx, 0.05, "Loading and validating probe splits")

    l2 = float(params.get("l2", 1.0))
    if l2 < 0.0 or not math.isfinite(l2):
        raise ValueError(f"l2 must be a finite non-negative float, got {l2}")
    standardize = bool(params.get("standardize", False))
    on_leakage = str(params.get("on_leakage", "report"))
    if on_leakage not in LEAKAGE_POLICIES:
        raise ValueError(f"Unsupported on_leakage '{on_leakage}'; expected one of {sorted(LEAKAGE_POLICIES)}")
    seed = int(params.get("seed", 0))
    n_permutations = int(params.get("n_permutations", 10))
    if n_permutations < 1:
        raise ValueError("n_permutations must be >= 1")

    disc_rows, ho_rows, indexed = _extract_split_rows(
        params,
        ctx,
        discovery_split=str(params.get("discovery_split", "discovery")),
        held_out_split=str(params.get("held_out_split", "held_out")),
    )
    width = indexed["width"]

    disc_labelled = [r for r in disc_rows if r.get("label") is not None]
    ho_labelled = [r for r in ho_rows if r.get("label") is not None]
    unlabelled_counts = {
        "discovery": len(disc_rows) - len(disc_labelled),
        "held_out": len(ho_rows) - len(ho_labelled),
    }
    if len(disc_labelled) < 2:
        raise ValueError("At least 2 labelled discovery rows are required to fit a probe")
    if len(ho_labelled) < 1:
        raise ValueError("At least 1 labelled held-out row is required to evaluate a probe")

    leakage = _detect_split_overlap(disc_labelled, ho_labelled)
    leakage["policy"] = on_leakage
    leakage["repaired"] = False
    leakage["repaired_removed_ids"] = []

    if leakage["detected"]:
        if on_leakage == "error":
            raise ValueError(
                f"SPLIT_LEAKAGE: detected {leakage['count']} overlapping held-out row(s) "
                f"(sources={len(leakage['source_overlaps'])}, ids={len(leakage['id_overlaps'])}, "
                f"vectors={len(leakage['duplicate_vectors'])})"
            )
        if on_leakage == "repair":
            leaked_set = set(leakage["leaked_held_out_indices"])
            removed_ids = [ho_labelled[i]["id"] for i in sorted(leaked_set)]
            ho_labelled = [r for i, r in enumerate(ho_labelled) if i not in leaked_set]
            if len(ho_labelled) < 1:
                raise ValueError("Repairing split leakage removed all held-out rows")
            post_overlap = _detect_split_overlap(disc_labelled, ho_labelled)
            leakage["repaired"] = True
            leakage["repaired_removed_ids"] = removed_ids
            leakage["overlap_after_repair"] = post_overlap["count"]

    evaluation_valid = (not leakage["detected"]) or (leakage["repaired"] and leakage.get("overlap_after_repair", 1) == 0)

    classes = _sort_labels([r["label"] for r in disc_labelled])
    if len(classes) < 2:
        raise ValueError(f"Discovery split must contain at least 2 distinct label classes, got {classes}")

    label_to_idx = {str(lbl): idx for idx, lbl in enumerate(classes)}
    idx_to_label = {str(idx): lbl for idx, lbl in enumerate(classes)}
    for r in ho_labelled:
        if str(r["label"]) not in label_to_idx:
            raise ValueError(f"Held-out label '{r['label']}' not present in discovery label mapping {label_to_idx}")

    x_disc_raw = np.asarray([r["activation"] for r in disc_labelled], dtype=np.float64)
    y_disc = np.asarray([label_to_idx[str(r["label"])] for r in disc_labelled], dtype=np.int64)
    x_ho_raw = np.asarray([r["activation"] for r in ho_labelled], dtype=np.float64)
    y_ho = np.asarray([label_to_idx[str(r["label"])] for r in ho_labelled], dtype=np.int64)

    _guard_memory(ctx, (x_disc_raw.nbytes + x_ho_raw.nbytes) * 4)

    if standardize:
        feat_mean = np.mean(x_disc_raw, axis=0)
        feat_std = np.std(x_disc_raw, axis=0)
        feat_std = np.where(feat_std > 1e-12, feat_std, 1.0)
        x_disc = (x_disc_raw - feat_mean) / feat_std
        x_ho = (x_ho_raw - feat_mean) / feat_std
    else:
        feat_mean = np.zeros(width, dtype=np.float64)
        feat_std = np.ones(width, dtype=np.float64)
        x_disc = x_disc_raw
        x_ho = x_ho_raw

    _ctx_progress(ctx, 0.35, "Fitting regularized linear probe")
    is_binary = len(classes) == 2
    if is_binary:
        W, b_scalar, iters = _fit_binary_logistic(x_disc, y_disc, l2=l2, ctx=ctx)
        b_arr: Any = b_scalar
        raw_w = W / feat_std
        raw_norm = float(np.linalg.norm(raw_w))
        probe_direction = (raw_w / raw_norm).tolist() if raw_norm > 0.0 else None
    else:
        W, b_arr, iters = _fit_multiclass_softmax(x_disc, y_disc, n_classes=len(classes), l2=l2, ctx=ctx)
        probe_direction = None

    disc_eval = _evaluate_linear_probe(x_disc, y_disc, W, b_arr, classes, is_binary=is_binary)
    ho_eval = _evaluate_linear_probe(x_ho, y_ho, W, b_arr, classes, is_binary=is_binary)

    # Majority baseline (fitted on discovery class counts)
    disc_counts = [int(np.sum(y_disc == c)) for c in range(len(classes))]
    ho_counts = [int(np.sum(y_ho == c)) for c in range(len(classes))]
    maj_idx = int(np.argmax(disc_counts))
    maj_correct = int(np.sum(y_ho == maj_idx))
    majority_baseline = {
        "majority_class": classes[maj_idx],
        "majority_class_index": maj_idx,
        "accuracy": float(maj_correct / len(y_ho)),
        "correct": maj_correct,
        "sample_count": int(len(y_ho)),
        "accuracy_ci_95": _wilson_ci(maj_correct, int(len(y_ho))),
    }

    # Shuffled-label control baseline
    _ctx_progress(ctx, 0.65, "Evaluating shuffled-label baseline controls")
    rng = np.random.default_rng(seed)
    perm_accuracies: list[float] = []
    for p_i in range(n_permutations):
        _ctx_check(ctx)
        y_shuf = rng.permutation(y_disc)
        if is_binary:
            Ws, bs, _ = _fit_binary_logistic(x_disc, y_shuf, l2=l2, ctx=ctx)
            ev_s = _evaluate_linear_probe(x_ho, y_ho, Ws, bs, classes, is_binary=True)
        else:
            Ws, bs, _ = _fit_multiclass_softmax(x_disc, y_shuf, n_classes=len(classes), l2=l2, ctx=ctx)
            ev_s = _evaluate_linear_probe(x_ho, y_ho, Ws, bs, classes, is_binary=False)
        perm_accuracies.append(float(ev_s["accuracy"]))

    shuffled_baseline = {
        "n_permutations": n_permutations,
        "seed": seed,
        "sample_count": int(len(y_ho)),
        "mean_accuracy": float(np.mean(perm_accuracies)),
        "std_accuracy": float(np.std(perm_accuracies)),
        "min_accuracy": float(np.min(perm_accuracies)),
        "max_accuracy": float(np.max(perm_accuracies)),
        "accuracies": perm_accuracies,
    }

    fit_revision = str(disc_labelled[0].get("revision", "unknown"))
    hook = str(disc_labelled[0].get("hook", "residual"))
    probe_digest = digest(
        {
            "l2": l2,
            "standardize": standardize,
            "label_mapping": label_to_idx,
            "weights": W.tolist(),
            "bias": b_arr.tolist() if isinstance(b_arr, np.ndarray) else float(b_arr),
        }
    )

    feature_record = {
        "schema": "DEEPTRAINER.FeatureRecord/1.0",
        "feature_id": f"probe:{probe_digest[:12]}",
        "method": "regularized_linear_probe",
        "measurement_type": "linear_decodability",
        "fit_revision": fit_revision,
        "reference_space": {"revision": fit_revision, "hook": hook, "width": width},
        "preprocessing": {"standardize": standardize, "mean": feat_mean.tolist(), "std": feat_std.tolist()},
        "fit_split": str(params.get("discovery_split", "discovery")),
        "held_out_split": str(params.get("held_out_split", "held_out")),
        "score_definition": "l2_regularized_logistic_probability",
        "confidence": {"held_out_accuracy": ho_eval["accuracy"], "accuracy_ci_95": ho_eval["accuracy_ci_95"]},
        "controls": {
            "majority_baseline": majority_baseline,
            "shuffled_label_baseline": shuffled_baseline,
            "leakage": leakage,
        },
        "examples": {
            "discovery_count": len(disc_labelled),
            "held_out_count": len(ho_labelled),
        },
        "held_out_tests": {
            "accuracy": ho_eval["accuracy"],
            "balanced_accuracy": ho_eval["balanced_accuracy"],
            "log_loss": ho_eval["log_loss"],
            "roc_auc": ho_eval["roc_auc"],
            "sample_count": ho_eval["sample_count"],
        },
        "annotation_author": None,
    }

    artifact_payload = {
        "schema": "DEEPTRAINER.linear_probe/1.0",
        "probe_digest": probe_digest,
        "width": width,
        "l2": l2,
        "standardize": standardize,
        "label_mapping": label_to_idx,
        "index_to_label": idx_to_label,
        "weights": W.tolist(),
        "bias": b_arr.tolist() if isinstance(b_arr, np.ndarray) else float(b_arr),
        "direction": probe_direction,
        "feature_record": feature_record,
    }
    rel_handle = f"features/probe_{probe_digest[:12]}.json"
    handle, sha, nbytes = _write_work_json(ctx, rel_handle, artifact_payload)

    _ctx_progress(ctx, 1.0, "Regularized linear probe complete")
    return _to_json_safe(
        {
            "probe_digest": probe_digest,
            "probe_handle": handle,
            "probe_sha256": sha,
            "probe_bytes": nbytes,
            "measurement_type": "linear_decodability",
            "evaluation_valid": evaluation_valid,
            "width": width,
            "l2": l2,
            "standardize": standardize,
            "iterations": iters,
            "label_mapping": label_to_idx,
            "index_to_label": idx_to_label,
            "sample_counts": {
                "discovery": len(disc_labelled),
                "held_out": len(ho_labelled),
                "discovery_by_class": {str(classes[i]): disc_counts[i] for i in range(len(classes))},
                "held_out_by_class": {str(classes[i]): ho_counts[i] for i in range(len(classes))},
                "unlabelled_skipped": unlabelled_counts,
            },
            "weights": W.tolist(),
            "bias": b_arr.tolist() if isinstance(b_arr, np.ndarray) else float(b_arr),
            "direction": probe_direction,
            "discovery": disc_eval,
            "held_out": ho_eval,
            "controls": {
                "majority_baseline": majority_baseline,
                "shuffled_label_baseline": shuffled_baseline,
            },
            "leakage": leakage,
            "excluded_counts": indexed["excluded_counts"],
            "feature_record": feature_record,
        }
    )


def _validate_sae_weights(weights: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, bool]:
    required = ("W_enc", "b_enc", "W_dec", "b_dec")
    for key in required:
        if key not in weights:
            raise ValueError(f"SAE weights missing required key '{key}'")

    W_enc = np.asarray(weights["W_enc"], dtype=np.float64)
    b_enc = np.asarray(weights["b_enc"], dtype=np.float64)
    W_dec = np.asarray(weights["W_dec"], dtype=np.float64)
    b_dec = np.asarray(weights["b_dec"], dtype=np.float64)

    if W_enc.ndim != 2 or W_dec.ndim != 2:
        raise ValueError(f"W_enc and W_dec must be 2D matrices, got shapes {W_enc.shape} and {W_dec.shape}")
    if b_enc.ndim != 1 or b_dec.ndim != 1:
        raise ValueError(f"b_enc and b_dec must be 1D vectors, got shapes {b_enc.shape} and {b_dec.shape}")

    d_in, d_hidden = W_enc.shape
    if W_dec.shape != (d_hidden, d_in):
        raise ValueError(f"W_dec shape {W_dec.shape} incompatible with W_enc shape {W_enc.shape}")
    if b_enc.shape[0] != d_hidden:
        raise ValueError(f"b_enc length {b_enc.shape[0]} != hidden_width {d_hidden}")
    if b_dec.shape[0] != d_in:
        raise ValueError(f"b_dec length {b_dec.shape[0]} != input_width {d_in}")

    declared_in = weights.get("input_width")
    if declared_in is not None and int(declared_in) != d_in:
        raise ValueError(f"INCOMPATIBLE_INPUT_WIDTH: declared input_width {declared_in} != W_enc width {d_in}")

    for name, arr in (("W_enc", W_enc), ("b_enc", b_enc), ("W_dec", W_dec), ("b_dec", b_dec)):
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"Non-finite values in SAE parameter '{name}'")

    center_pre = bool(weights.get("center_pre", False))
    return W_enc, b_enc, W_dec, b_dec, center_pre


def _run_sae_metrics(
    x: np.ndarray,
    W_enc: np.ndarray,
    b_enc: np.ndarray,
    W_dec: np.ndarray,
    b_dec: np.ndarray,
    center_pre: bool,
    active_threshold: float = 0.0,
    include_activations: bool = True,
) -> dict[str, Any]:
    d_in, d_hidden = W_enc.shape
    if x.ndim != 2:
        raise ValueError(f"SAE input activations must be 2D [N, width], got shape {x.shape}")
    if x.shape[1] != d_in:
        raise ValueError(
            f"INCOMPATIBLE_INPUT_WIDTH: SAE expects input width {d_in}, got {x.shape[1]}; attachment blocked"
        )
    n = int(x.shape[0])
    if n == 0:
        raise ValueError("SAE evaluation requires at least 1 valid activation row")

    x_in = (x - b_dec) if center_pre else x
    pre_act = x_in @ W_enc + b_enc
    h = np.maximum(0.0, pre_act)
    x_hat = h @ W_dec + b_dec

    err = x - x_hat
    sq_err = err ** 2
    mse = float(np.mean(sq_err))
    rmse = float(math.sqrt(mse))
    max_abs_err = float(np.max(np.abs(err)))

    x_centered = x - np.mean(x, axis=0)
    total_var = float(np.mean(np.sum(x_centered ** 2, axis=1)))
    res_var = float(np.mean(np.sum(sq_err, axis=1)))
    explained_var = float(1.0 - res_var / total_var) if total_var > 0.0 else (1.0 if res_var == 0.0 else 0.0)

    x_norms = np.linalg.norm(x, axis=1)
    xh_norms = np.linalg.norm(x_hat, axis=1)
    denom = x_norms * xh_norms
    cos_vals = np.where(denom > 0.0, np.sum(x * x_hat, axis=1) / np.where(denom > 0.0, denom, 1.0), 1.0)
    mean_cos = float(np.mean(cos_vals))

    active_mask = h > float(active_threshold)
    firing_rates = np.mean(active_mask, axis=0)
    inactive_features = [int(j) for j in range(d_hidden) if float(firing_rates[j]) == 0.0]

    mean_active_mag: list[float] = []
    per_feature_contrib: list[dict[str, Any]] = []
    recon_signal = x_hat - b_dec
    total_recon_energy = float(np.sum(recon_signal ** 2))
    dec_norms = np.linalg.norm(W_dec, axis=1)

    for j in range(d_hidden):
        active_vals = h[active_mask[:, j], j]
        mag = float(np.mean(active_vals)) if active_vals.size > 0 else 0.0
        mean_active_mag.append(mag)
        contrib_j = h[:, j : j + 1] * W_dec[j : j + 1, :]
        l2_j = np.linalg.norm(contrib_j, axis=1)
        energy_j = float(np.sum(contrib_j ** 2))
        per_feature_contrib.append(
            {
                "feature": int(j),
                "firing_rate": float(firing_rates[j]),
                "mean_activation": float(np.mean(h[:, j])),
                "mean_active_magnitude": mag,
                "decoder_norm": float(dec_norms[j]),
                "mean_l2_contribution": float(np.mean(l2_j)),
                "energy_fraction": float(energy_j / total_recon_energy) if total_recon_energy > 0.0 else 0.0,
            }
        )

    l0_per_row = np.sum(active_mask, axis=1)
    sparsity = {
        "mean_l0": float(np.mean(l0_per_row)),
        "max_l0": int(np.max(l0_per_row)),
        "fraction_zero": float(np.mean(~active_mask)),
        "l1_mean": float(np.mean(np.sum(np.abs(h), axis=1))),
        "active_features_count": int(d_hidden - len(inactive_features)),
        "inactive_features_count": int(len(inactive_features)),
    }

    residual_l2 = np.linalg.norm(err, axis=1)
    residual_contribution = {
        "per_feature": per_feature_contrib,
        "unexplained_residual_mean_l2": float(np.mean(residual_l2)),
        "unexplained_residual_max_l2": float(np.max(residual_l2)),
        "unexplained_variance_fraction": float(res_var / total_var) if total_var > 0.0 else (0.0 if res_var == 0.0 else 1.0),
    }

    out: dict[str, Any] = {
        "sample_count": n,
        "input_width": int(d_in),
        "hidden_width": int(d_hidden),
        "firing_rates": [float(v) for v in firing_rates.tolist()],
        "mean_active_magnitude": mean_active_mag,
        "inactive_features": inactive_features,
        "sparsity": sparsity,
        "reconstruction": {
            "mse": mse,
            "rmse": rmse,
            "max_abs_error": max_abs_err,
            "explained_variance": explained_var,
            "mean_cosine_similarity": mean_cos,
            "exact_match": bool(max_abs_err <= 1e-12),
        },
        "residual_contribution": residual_contribution,
    }
    if include_activations and n * d_hidden <= 4096:
        out["feature_activations"] = h.tolist()
        out["reconstructed"] = x_hat.tolist()
    return out


def _train_sae_numpy(
    x: np.ndarray,
    hidden_width: int,
    *,
    l1_coeff: float,
    lr: float,
    steps: int,
    seed: int,
    center_pre: bool,
    normalize_decoder: bool,
    ctx: Any,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[float]]:
    n, d_in = x.shape
    _guard_memory(ctx, (n * hidden_width + d_in * hidden_width) * 8 * 8)

    rng = np.random.default_rng(int(seed))
    W_dec = rng.normal(0.0, 1.0 / math.sqrt(max(d_in, 1)), size=(hidden_width, d_in)).astype(np.float64)
    if normalize_decoder:
        norms = np.maximum(np.linalg.norm(W_dec, axis=1, keepdims=True), 1e-8)
        W_dec = W_dec / norms
    W_enc = W_dec.T.copy()
    b_enc = np.zeros(hidden_width, dtype=np.float64)
    b_dec = np.mean(x, axis=0).astype(np.float64) if center_pre else np.zeros(d_in, dtype=np.float64)

    params_list = [W_enc, b_enc, W_dec, b_dec]
    m_list = [np.zeros_like(p) for p in params_list]
    v_list = [np.zeros_like(p) for p in params_list]
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    loss_history: list[float] = []
    for step in range(1, steps + 1):
        if step % 10 == 0:
            _ctx_check(ctx)
        x_in = (x - b_dec) if center_pre else x
        pre_act = x_in @ W_enc + b_enc
        h = np.maximum(0.0, pre_act)
        x_hat = h @ W_dec + b_dec
        diff = x_hat - x

        recon_loss = float(np.mean(diff ** 2))
        l1_loss = float(np.mean(np.sum(np.abs(h), axis=1)))
        total_loss = recon_loss + l1_coeff * l1_loss
        if not math.isfinite(total_loss):
            raise ValueError(f"Non-finite SAE training loss at step {step}")
        if step == 1 or step == steps or step % max(1, steps // 10) == 0:
            loss_history.append(total_loss)

        dx_hat = (2.0 / float(n * d_in)) * diff
        gW_dec = h.T @ dx_hat
        gb_dec = np.sum(dx_hat, axis=0)

        dh = dx_hat @ W_dec.T + (l1_coeff / float(n)) * (pre_act > 0.0)
        dz = dh * (pre_act > 0.0)
        gW_enc = x_in.T @ dz
        gb_enc = np.sum(dz, axis=0)
        if center_pre:
            gb_dec = gb_dec - np.sum(dz @ W_enc.T, axis=0)

        grads = [gW_enc, gb_enc, gW_dec, gb_dec]
        bc1 = 1.0 - (beta1 ** step)
        bc2 = 1.0 - (beta2 ** step)
        for i, (p, g) in enumerate(zip(params_list, grads)):
            m_list[i] = beta1 * m_list[i] + (1.0 - beta1) * g
            v_list[i] = beta2 * v_list[i] + (1.0 - beta2) * (g * g)
            m_hat = m_list[i] / bc1
            v_hat = v_list[i] / bc2
            p -= lr * m_hat / (np.sqrt(v_hat) + eps)

        if normalize_decoder:
            norms = np.maximum(np.linalg.norm(W_dec, axis=1, keepdims=True), 1e-8)
            W_dec /= norms

    return W_enc, b_enc, W_dec, b_dec, loss_history


def fit_sae(params: dict[str, Any], ctx: Any) -> dict[str, Any]:
    """Fit or load a small sparse autoencoder and inspect sparsity, dead units, and reconstruction (S18-R04)."""
    _ctx_check(ctx)
    _ctx_progress(ctx, 0.05, "Preparing activations for sparse autoencoder")

    disc_rows, ho_rows, indexed = _extract_split_rows(
        params,
        ctx,
        discovery_split=str(params.get("discovery_split", "discovery")),
        held_out_split=str(params.get("held_out_split", "held_out")),
    )
    if len(disc_rows) < 1:
        raise ValueError("At least 1 valid discovery row is required for fit_sae")

    x_disc = np.asarray([r["activation"] for r in disc_rows], dtype=np.float64)
    width = int(x_disc.shape[1])
    active_threshold = float(params.get("active_threshold", 0.0))

    loss_history: list[float] = []
    if params.get("weights") is not None:
        W_enc, b_enc, W_dec, b_dec, center_pre = _validate_sae_weights(params["weights"])
        mode = "loaded"
        l1_coeff = float(params.get("l1_coeff", 0.0))
        steps = 0
        lr = 0.0
        seed = int(params.get("seed", 0))
    else:
        mode = "fitted"
        hidden_width = int(params.get("hidden_width", max(2 * width, 4)))
        if hidden_width < 1:
            raise ValueError(f"hidden_width must be >= 1, got {hidden_width}")
        l1_coeff = float(params.get("l1_coeff", 0.05))
        if l1_coeff < 0.0 or not math.isfinite(l1_coeff):
            raise ValueError(f"l1_coeff must be finite and >= 0, got {l1_coeff}")
        lr = float(params.get("lr", 0.05))
        if lr <= 0.0 or not math.isfinite(lr):
            raise ValueError(f"lr must be finite and > 0, got {lr}")
        steps = int(params.get("steps", 150))
        if steps < 1:
            raise ValueError(f"steps must be >= 1, got {steps}")
        seed = int(params.get("seed", 0))
        center_pre = bool(params.get("center_pre", False))
        normalize_decoder = bool(params.get("normalize_decoder", True))

        _ctx_progress(ctx, 0.3, "Training sparse autoencoder on discovery split")
        W_enc, b_enc, W_dec, b_dec, loss_history = _train_sae_numpy(
            x_disc,
            hidden_width,
            l1_coeff=l1_coeff,
            lr=lr,
            steps=steps,
            seed=seed,
            center_pre=center_pre,
            normalize_decoder=normalize_decoder,
            ctx=ctx,
        )

    _ctx_progress(ctx, 0.75, "Evaluating sparse autoencoder metrics")
    disc_metrics = _run_sae_metrics(
        x_disc, W_enc, b_enc, W_dec, b_dec, center_pre=center_pre, active_threshold=active_threshold
    )
    ho_metrics = None
    if len(ho_rows) > 0:
        x_ho = np.asarray([r["activation"] for r in ho_rows], dtype=np.float64)
        ho_metrics = _run_sae_metrics(
            x_ho, W_enc, b_enc, W_dec, b_dec, center_pre=center_pre, active_threshold=active_threshold
        )

    weights_dict = {
        "input_width": int(W_enc.shape[0]),
        "hidden_width": int(W_enc.shape[1]),
        "center_pre": center_pre,
        "W_enc": W_enc.tolist(),
        "b_enc": b_enc.tolist(),
        "W_dec": W_dec.tolist(),
        "b_dec": b_dec.tolist(),
    }
    sae_digest = digest(weights_dict)
    fit_revision = str(disc_rows[0].get("revision", "unknown"))
    hook = str(disc_rows[0].get("hook", "residual"))

    feature_record = {
        "schema": "DEEPTRAINER.FeatureRecord/1.0",
        "feature_id": f"sae:{sae_digest[:12]}",
        "method": "sparse_autoencoder",
        "measurement_type": "sparse_reconstruction",
        "fit_revision": fit_revision,
        "sae_digest": sae_digest,
        "reference_space": {"revision": fit_revision, "hook": hook, "width": int(W_enc.shape[0])},
        "preprocessing": {"center_pre": center_pre},
        "fit_split": str(params.get("discovery_split", "discovery")),
        "held_out_split": str(params.get("held_out_split", "held_out")),
        "score_definition": "relu_encoder_activation",
        "confidence": {
            "reconstruction_mse": disc_metrics["reconstruction"]["mse"],
            "mean_l0": disc_metrics["sparsity"]["mean_l0"],
        },
        "controls": {"inactive_features": disc_metrics["inactive_features"]},
        "examples": {"discovery_count": len(disc_rows), "held_out_count": len(ho_rows)},
        "held_out_tests": ho_metrics["reconstruction"] if ho_metrics is not None else None,
        "annotation_author": None,
    }

    sae_payload = {
        "schema": "DEEPTRAINER.sae/1.0",
        "sae_digest": sae_digest,
        "mode": mode,
        "input_width": int(W_enc.shape[0]),
        "hidden_width": int(W_enc.shape[1]),
        "center_pre": center_pre,
        "l1_coeff": l1_coeff,
        "steps": steps,
        "lr": lr,
        "seed": seed,
        "weights": weights_dict,
        "feature_record": feature_record,
    }
    rel_handle = f"features/sae_{sae_digest[:12]}.json"
    handle, sha, nbytes = _write_work_json(ctx, rel_handle, sae_payload)

    _ctx_progress(ctx, 1.0, "Sparse autoencoder complete")
    return _to_json_safe(
        {
            "sae_digest": sae_digest,
            "sae_handle": handle,
            "sae_sha256": sha,
            "sae_bytes": nbytes,
            "mode": mode,
            "input_width": int(W_enc.shape[0]),
            "hidden_width": int(W_enc.shape[1]),
            "loss_history": loss_history,
            "discovery": disc_metrics,
            "held_out": ho_metrics,
            "excluded_counts": indexed["excluded_counts"],
            "feature_record": feature_record,
        }
    )


def evaluate_sae(params: dict[str, Any], ctx: Any) -> dict[str, Any]:
    """Attach a loaded or saved SAE to activations with strict input-width validation (S18-R04)."""
    _ctx_check(ctx)
    _ctx_progress(ctx, 0.1, "Loading SAE weights")

    if params.get("sae_handle"):
        reopened = reopen_artifact(
            str(params["sae_handle"]),
            ctx,
            expected_sha256=params.get("sae_sha256"),
        )
        sae_payload = reopened["payload"]
        weights = sae_payload.get("weights", sae_payload)
        sae_digest = str(sae_payload.get("sae_digest") or digest(weights))
    elif params.get("weights") is not None:
        weights = params["weights"]
        sae_digest = digest(weights)
    else:
        raise ValueError("Provide either 'sae_handle' or 'weights' to evaluate_sae")

    W_enc, b_enc, W_dec, b_dec, center_pre = _validate_sae_weights(weights)
    expected_in = int(W_enc.shape[0])

    if params.get("activations") is not None:
        raw_acts = params["activations"]
        if not isinstance(raw_acts, list) or len(raw_acts) == 0:
            raise ValueError("'activations' must be a non-empty list of activation vectors")
        parsed_rows: list[list[float]] = []
        for idx, row in enumerate(raw_acts):
            vec, err = _parse_activation_vector(row)
            if err is not None or vec is None:
                raise ValueError(f"Invalid activation at row {idx}: {err}")
            if len(vec) != expected_in:
                raise ValueError(
                    f"INCOMPATIBLE_INPUT_WIDTH: SAE expects input width {expected_in}, "
                    f"got {len(vec)} at row {idx}; attachment blocked"
                )
            parsed_rows.append(vec)
        x = np.asarray(parsed_rows, dtype=np.float64)
        excluded_counts: dict[str, int] = {}
    else:
        raw_rows, _ = _load_or_build_corpus_rows(params, ctx)
        indexed = _validate_and_index_rows(raw_rows, ctx)
        if indexed["valid_count"] == 0:
            raise ValueError("No valid activation rows available for SAE evaluation")
        if indexed["width"] != expected_in:
            raise ValueError(
                f"INCOMPATIBLE_INPUT_WIDTH: SAE expects input width {expected_in}, "
                f"got {indexed['width']}; attachment blocked"
            )
        x = np.asarray([r["activation"] for r in indexed["valid_rows"]], dtype=np.float64)
        excluded_counts = indexed["excluded_counts"]

    _ctx_progress(ctx, 0.7, "Computing sparse codes and reconstruction metrics")
    metrics = _run_sae_metrics(
        x,
        W_enc,
        b_enc,
        W_dec,
        b_dec,
        center_pre=center_pre,
        active_threshold=float(params.get("active_threshold", 0.0)),
    )

    _ctx_progress(ctx, 1.0, "SAE evaluation complete")
    return _to_json_safe(
        {
            "sae_digest": sae_digest,
            "attached": True,
            "excluded_counts": excluded_counts,
            **metrics,
        }
    )


def _build_direction_record(params: dict[str, Any]) -> dict[str, Any]:
    raw_vec = params.get("vector")
    parsed, err = _parse_activation_vector(raw_vec)
    if err is not None or parsed is None:
        raise ValueError(f"Invalid direction vector ({err})")
    arr = np.asarray(parsed, dtype=np.float64)
    norm_mode = str(params.get("normalisation", "unit_l2"))
    normed, orig_norm = _normalize_vector(arr, norm_mode)

    alignment_in = dict(params.get("alignment") or {})
    width = int(arr.shape[0])
    if alignment_in.get("width") is not None and int(alignment_in["width"]) != width:
        raise ValueError(
            f"Alignment width {alignment_in['width']} does not match direction vector width {width}"
        )
    alignment = {
        "revision": alignment_in.get("revision"),
        "hook": alignment_in.get("hook"),
        "layer": alignment_in.get("layer"),
        "axis": alignment_in.get("axis", "channel"),
        "space_id": alignment_in.get("space_id"),
        "width": width,
    }
    source = dict(params.get("source") or {})
    source.setdefault("method", "manual")
    source.setdefault("origin", "user")

    record_core = {
        "vector": normed.tolist(),
        "raw_vector": arr.tolist(),
        "normalisation": norm_mode,
        "original_norm": orig_norm,
        "width": width,
        "source": source,
        "alignment": alignment,
    }
    dir_id = f"dir:{digest(record_core)[:12]}"
    return {
        "schema": "DEEPTRAINER.direction/1.0",
        "direction_id": dir_id,
        "direction_digest": digest(record_core),
        **record_core,
    }


def save_direction(params: dict[str, Any], ctx: Any) -> dict[str, Any]:
    """Save a feature direction with source, normalisation, and alignment metadata (S18-R05)."""
    _ctx_check(ctx)
    _ctx_progress(ctx, 0.2, "Validating and normalising direction")
    record = _build_direction_record(params)
    rel_handle = f"features/direction_{record['direction_digest'][:12]}.json"
    handle, sha, nbytes = _write_work_json(ctx, rel_handle, record)
    _ctx_progress(ctx, 1.0, "Direction saved")
    return _to_json_safe(
        {
            "direction_id": record["direction_id"],
            "direction_digest": record["direction_digest"],
            "direction_handle": handle,
            "direction_sha256": sha,
            "direction_bytes": nbytes,
            "direction": record,
        }
    )


def _check_direction_compatibility(
    direction_record: dict[str, Any],
    target_alignment: dict[str, Any] | None,
    target_width: int,
    mapping: dict[str, Any] | None,
) -> tuple[np.ndarray, dict[str, Any]]:
    src_align = dict(direction_record.get("alignment") or {})
    dst_align = dict(target_alignment or {})
    src_width = int(direction_record["width"])
    d_vec = np.asarray(direction_record["vector"], dtype=np.float64)

    mismatches: list[str] = []
    if src_width != target_width:
        mismatches.append(f"width ({src_width} != {target_width})")
    for field in ("revision", "hook", "layer", "space_id"):
        sv = src_align.get(field)
        dv = dst_align.get(field)
        if sv is not None and dv is not None and sv != dv:
            mismatches.append(f"{field} ({sv!r} != {dv!r})")

    if not mismatches:
        return d_vec, {"compatible": True, "mapping_applied": False, "mismatches": []}

    if mapping is None:
        raise ValueError(
            "INCOMPATIBLE_DIRECTION_SPACE: cannot apply direction to target without explicit mapping; "
            f"mismatches: {', '.join(mismatches)}"
        )

    if not isinstance(mapping, dict) or "matrix" not in mapping:
        raise ValueError("mapping must be a dict containing a 2D 'matrix' of shape [src_width, target_width]")

    mat = np.asarray(mapping["matrix"], dtype=np.float64)
    if mat.ndim != 2 or mat.shape != (src_width, target_width):
        raise ValueError(
            f"INCOMPATIBLE_MAPPING_SHAPE: expected mapping matrix shape ({src_width}, {target_width}), got {mat.shape}"
        )
    if not np.all(np.isfinite(mat)):
        raise ValueError("Mapping matrix contains non-finite values")

    mapped = d_vec @ mat
    norm_mode = str(direction_record.get("normalisation", "unit_l2"))
    if norm_mode != "none":
        mapped, _ = _normalize_vector(mapped, norm_mode)

    return mapped, {
        "compatible": True,
        "mapping_applied": True,
        "resolved_mismatches": mismatches,
        "mapping_digest": digest(mapping),
    }


def _apply_vector_intervention(
    x: np.ndarray,
    d_vec: np.ndarray,
    operation: str,
    strength: float,
) -> np.ndarray:
    x_fresh = x.copy()
    if operation == "add":
        return x_fresh + float(strength) * d_vec
    if operation == "remove_projection":
        d_norm = float(np.linalg.norm(d_vec))
        if d_norm <= 0.0:
            raise ValueError("Cannot remove projection along a zero-norm direction")
        u = d_vec / d_norm
        proj = x_fresh @ u
        if x_fresh.ndim == 1:
            return x_fresh - float(strength) * proj * u
        return x_fresh - float(strength) * proj[:, None] * u[None, :]
    if operation == "scale":
        return float(strength) * x_fresh
    if operation == "zero":
        return np.zeros_like(x_fresh)
    raise ValueError(f"Unsupported direction operation '{operation}'")


def _run_model_direction_intervention(
    params: dict[str, Any],
    d_vec: np.ndarray,
    operation: str,
    strengths: list[float],
    hook_name: str,
    ctx: Any,
) -> dict[str, Any]:
    import torch
    from deeptrainer.inference import forward
    from deeptrainer.models import inspect_model, load_model

    model_path = params.get("model", "")
    token_ids = params.get("token_ids")
    if not token_ids:
        tiny_fix = _get_fixture_data("TINY")
        token_ids = list(tiny_fix.get("input_ids", [1, 3, 7])) if isinstance(tiny_fix, dict) else [1, 3, 7]
    ids_tensor = torch.tensor([list(token_ids)], dtype=torch.long)

    config, weights = load_model(model_path)
    info = inspect_model(model_path)
    candidate_ids = params.get("candidate_ids")

    with torch.no_grad():
        base_logits = forward(weights, ids_tensor, config).detach().cpu().to(torch.float64).numpy()
    base_last = base_logits[0, -1, :]
    base_margin = None
    if isinstance(candidate_ids, list) and len(candidate_ids) == 2:
        base_margin = float(base_last[int(candidate_ids[0])] - base_last[int(candidate_ids[1])])

    runs: list[dict[str, Any]] = []
    for s in strengths:
        _ctx_check(ctx)
        d_torch_base = torch.tensor(d_vec, dtype=torch.float32)

        def _hook_fn(name: str, tensor: Any, _s: float = float(s)) -> Any:
            if name != hook_name:
                return None
            if tensor.shape[-1] != d_torch_base.shape[0]:
                raise ValueError(
                    f"INCOMPATIBLE_DIRECTION_SPACE: hook '{hook_name}' last dimension "
                    f"{tensor.shape[-1]} != direction width {d_torch_base.shape[0]}"
                )
            d_t = d_torch_base.to(device=tensor.device, dtype=tensor.dtype)
            fresh = tensor.clone()
            if operation == "add":
                return fresh + _s * d_t
            if operation == "remove_projection":
                u = d_t / torch.linalg.norm(d_t)
                proj = torch.sum(fresh * u, dim=-1, keepdim=True)
                return fresh - _s * proj * u
            if operation == "scale":
                return _s * fresh
            if operation == "zero":
                return torch.zeros_like(fresh)
            raise ValueError(f"Unsupported model hook operation '{operation}'")

        with torch.no_grad():
            int_logits = forward(weights, ids_tensor, config, hook=_hook_fn).detach().cpu().to(torch.float64).numpy()
        int_last = int_logits[0, -1, :]
        delta = int_last - base_last
        margin = None
        if isinstance(candidate_ids, list) and len(candidate_ids) == 2:
            margin = float(int_last[int(candidate_ids[0])] - int_last[int(candidate_ids[1])])
        runs.append(
            {
                "strength": float(s),
                "top_token": int(np.argmax(int_last)),
                "logit_l2_delta": float(np.linalg.norm(delta)),
                "logit_max_abs_delta": float(np.max(np.abs(delta))),
                "candidate_margin": margin,
                "margin_delta": float(margin - base_margin) if (margin is not None and base_margin is not None) else None,
            }
        )

    return {
        "model_revision": info.get("revision"),
        "hook": hook_name,
        "token_ids": list(token_ids),
        "baseline_top_token": int(np.argmax(base_last)),
        "baseline_margin": base_margin,
        "runs": runs,
    }


def direction_experiment(params: dict[str, Any], ctx: Any) -> dict[str, Any]:
    """Run reversible addition, projection removal, scaling, zeroing, or strength sweeps (S18-R05)."""
    _ctx_check(ctx)
    _ctx_progress(ctx, 0.1, "Loading direction and validating target space compatibility")

    operation = str(params.get("operation", "remove_projection"))
    if operation not in DIRECTION_OPERATIONS:
        raise ValueError(f"Unsupported operation '{operation}'; expected one of {sorted(DIRECTION_OPERATIONS)}")

    if params.get("direction_handle"):
        reopened = reopen_artifact(
            str(params["direction_handle"]),
            ctx,
            expected_sha256=params.get("direction_sha256"),
        )
        direction_record = reopened["payload"]
    elif params.get("direction") is not None:
        d_in = params["direction"]
        if isinstance(d_in, dict) and "vector" in d_in:
            direction_record = _build_direction_record(d_in)
        else:
            direction_record = _build_direction_record(
                {
                    "vector": d_in,
                    "normalisation": params.get("normalisation", "unit_l2"),
                    "alignment": params.get("source_alignment") or {},
                    "source": params.get("source") or {"method": "inline"},
                }
            )
    else:
        raise ValueError("Provide either 'direction_handle' or 'direction' for direction_experiment")

    # Save direction record if not already backed by a handle
    if params.get("direction_handle"):
        dir_handle = str(params["direction_handle"])
        dir_sha = file_sha(_resolve_work_path(ctx, dir_handle))
    else:
        dir_handle, dir_sha, _ = _write_work_json(
            ctx,
            f"features/direction_{direction_record['direction_digest'][:12]}.json",
            direction_record,
        )

    target_alignment = params.get("target_alignment")
    mapping = params.get("mapping")

    # Model-only intervention path when vector/vectors omitted
    if params.get("vector") is None and params.get("vectors") is None:
        if "model" not in params:
            raise ValueError("Provide 'vector', 'vectors', or 'model' for direction_experiment")
        target_width = int((target_alignment or {}).get("width") or direction_record["width"])
        eff_dir, compat = _check_direction_compatibility(direction_record, target_alignment, target_width, mapping)
        hook_name = str((target_alignment or {}).get("hook") or direction_record["alignment"].get("hook") or "blocks.0.output")
        sweep_op = str(params.get("sweep_operation", "add")) if operation == "strength_sweep" else operation
        strengths = [float(s) for s in params.get("strengths", [0.0, 1.0])] if operation == "strength_sweep" else [float(params.get("strength", 1.0))]
        model_out = _run_model_direction_intervention(params, eff_dir, sweep_op, strengths, hook_name, ctx)
        _ctx_progress(ctx, 1.0, "Model direction experiment complete")
        return _to_json_safe(
            {
                "direction_id": direction_record["direction_id"],
                "direction_handle": dir_handle,
                "direction_sha256": dir_sha,
                "operation": operation,
                "measurement_type": "intervention_effect",
                "compatibility": compat,
                "reversible": True,
                "model_intervention": model_out,
            }
        )

    is_single = params.get("vector") is not None
    if is_single:
        parsed, err = _parse_activation_vector(params["vector"])
        if err is not None or parsed is None:
            raise ValueError(f"Invalid target 'vector' ({err})")
        x_orig = np.asarray(parsed, dtype=np.float64)
        target_width = int(x_orig.shape[0])
    else:
        raw_vecs = params["vectors"]
        if not isinstance(raw_vecs, list) or len(raw_vecs) == 0:
            raise ValueError("'vectors' must be a non-empty list of activation vectors")
        parsed_list: list[list[float]] = []
        for idx, rv in enumerate(raw_vecs):
            vec, err = _parse_activation_vector(rv)
            if err is not None or vec is None:
                raise ValueError(f"Invalid target vector at index {idx} ({err})")
            if parsed_list and len(vec) != len(parsed_list[0]):
                raise ValueError(f"Inconsistent target vector width at index {idx}")
            parsed_list.append(vec)
        x_orig = np.asarray(parsed_list, dtype=np.float64)
        target_width = int(x_orig.shape[1])

    eff_dir, compat = _check_direction_compatibility(direction_record, target_alignment, target_width, mapping)

    # Persist unmutated original snapshot BEFORE intervention so reopen restores exact original
    orig_payload = {
        "schema": "DEEPTRAINER.direction_original_state/1.0",
        "direction_id": direction_record["direction_id"],
        "is_single": is_single,
        "original": x_orig.tolist(),
        "alignment": target_alignment or direction_record.get("alignment"),
    }
    orig_digest = digest(orig_payload)
    orig_handle, orig_sha, _ = _write_work_json(
        ctx, f"features/original_{orig_digest[:12]}.json", orig_payload
    )

    _ctx_progress(ctx, 0.55, "Applying reversible direction intervention")
    sweep_results = None
    if operation == "strength_sweep":
        sweep_op = str(params.get("sweep_operation", "add"))
        if sweep_op not in {"add", "remove_projection", "scale"}:
            raise ValueError(f"Unsupported sweep_operation '{sweep_op}'")
        strengths = [float(s) for s in params.get("strengths", [-1.0, 0.0, 1.0, 2.0])]
        if len(strengths) == 0:
            raise ValueError("'strengths' must be non-empty for strength_sweep")
        u_dir = eff_dir / float(np.linalg.norm(eff_dir)) if float(np.linalg.norm(eff_dir)) > 0.0 else eff_dir
        sweep_results = []
        for s in strengths:
            _ctx_check(ctx)
            y = _apply_vector_intervention(x_orig, eff_dir, sweep_op, s)
            diff = y - x_orig
            sweep_results.append(
                {
                    "strength": s,
                    "output": y.tolist(),
                    "delta_l2": float(np.linalg.norm(diff)),
                    "projection_before": (x_orig @ u_dir).tolist() if not is_single else float(x_orig @ u_dir),
                    "projection_after": (y @ u_dir).tolist() if not is_single else float(y @ u_dir),
                }
            )
        output_arr = np.asarray(sweep_results[-1]["output"], dtype=np.float64)
        strength_val = strengths[-1]
    else:
        strength_val = float(params.get("strength", 1.0))
        if not math.isfinite(strength_val):
            raise ValueError(f"strength must be finite, got {strength_val}")
        output_arr = _apply_vector_intervention(x_orig, eff_dir, operation, strength_val)

    model_out = None
    if params.get("model") is not None:
        hook_name = str((target_alignment or {}).get("hook") or direction_record["alignment"].get("hook") or "blocks.0.output")
        sweep_op_m = str(params.get("sweep_operation", "add")) if operation == "strength_sweep" else operation
        strengths_m = [float(s) for s in params.get("strengths", [-1.0, 0.0, 1.0])] if operation == "strength_sweep" else [strength_val]
        model_out = _run_model_direction_intervention(params, eff_dir, sweep_op_m, strengths_m, hook_name, ctx)

    delta_arr = output_arr - x_orig
    result_payload = {
        "schema": "DEEPTRAINER.direction_intervention_result/1.0",
        "direction_id": direction_record["direction_id"],
        "direction_handle": dir_handle,
        "direction_sha256": dir_sha,
        "original_handle": orig_handle,
        "original_sha256": orig_sha,
        "operation": operation,
        "strength": strength_val,
        "original": x_orig.tolist(),
        "output": output_arr.tolist(),
        "delta": delta_arr.tolist(),
        "sweep": sweep_results,
        "compatibility": compat,
    }
    res_digest = digest(result_payload)
    res_handle, res_sha, _ = _write_work_json(
        ctx, f"features/intervention_{res_digest[:12]}.json", result_payload
    )

    _ctx_progress(ctx, 1.0, "Direction experiment complete")
    return _to_json_safe(
        {
            "direction_id": direction_record["direction_id"],
            "direction_handle": dir_handle,
            "direction_sha256": dir_sha,
            "original_handle": orig_handle,
            "original_sha256": orig_sha,
            "result_handle": res_handle,
            "result_sha256": res_sha,
            "operation": operation,
            "strength": strength_val,
            "measurement_type": "intervention_effect",
            "reversible": True,
            "compatibility": compat,
            "original": x_orig.tolist(),
            "output": output_arr.tolist(),
            "delta": delta_arr.tolist(),
            "delta_l2": float(np.linalg.norm(delta_arr)),
            "sweep": sweep_results,
            "model_intervention": model_out,
        }
    )


def annotate_feature(params: dict[str, Any], ctx: Any) -> dict[str, Any]:
    """Attach semantic hypotheses, authorship, counterexamples, and evidence links without overwriting history (S18-R06)."""
    _ctx_check(ctx)
    _ctx_progress(ctx, 0.1, "Loading or initialising feature annotation record")

    previous_handle: str | None = None
    previous_sha: str | None = None

    if params.get("record_handle"):
        reopened = reopen_artifact(
            str(params["record_handle"]),
            ctx,
            expected_sha256=params.get("record_sha256"),
        )
        previous_handle = str(params["record_handle"])
        previous_sha = reopened["sha256"]
        existing = reopened["payload"]
        feature_id = str(params.get("feature_id") or existing["feature_id"])
        annotations = list(existing.get("annotations", []))
        alternative_labels = list(existing.get("alternative_labels", []))
        counterexamples = list(existing.get("counterexamples", []))
        held_out_results = list(existing.get("held_out_results", []))
        evidence_links = list(existing.get("evidence_links", []))
        reference_space = dict(existing.get("reference_space") or params.get("reference_space") or {})
        fit_revision = str(existing.get("fit_revision") or params.get("fit_revision") or "unknown")
    else:
        feature_id = str(params.get("feature_id", "")).strip()
        if not feature_id:
            raise ValueError("'feature_id' is required when creating a new annotation record")
        annotations = []
        alternative_labels = []
        counterexamples = []
        held_out_results = []
        evidence_links = []
        reference_space = dict(params.get("reference_space") or {})
        fit_revision = str(params.get("fit_revision", "unknown"))

    author = params.get("author")
    author_type = str(params.get("author_type", "human"))
    if author_type not in AUTHOR_TYPES:
        raise ValueError(f"Unsupported author_type '{author_type}'; expected one of {sorted(AUTHOR_TYPES)}")

    # Append new annotation if label provided (never overwriting earlier annotations)
    if params.get("label") is not None:
        label_str = str(params["label"]).strip()
        if not label_str:
            raise ValueError("'label' must be a non-empty string when provided")
        if not isinstance(author, str) or not author.strip():
            raise ValueError("'author' is required when adding a semantic annotation")
        entry_links = list(params.get("evidence_links") or [])
        ann_core = {
            "feature_id": feature_id,
            "label": label_str,
            "author": author.strip(),
            "author_type": author_type,
            "basis_split": str(params.get("basis_split", "discovery")),
            "rationale": str(params.get("rationale", "")),
            "evidence_links": entry_links,
            "index": len(annotations),
        }
        annotations.append(
            {
                "annotation_id": f"ann:{digest(ann_core)[:12]}",
                "created_utc": _utc_now(),
                **ann_core,
            }
        )

    # Merge alternative labels preserving order and earlier labels
    for alt in list(params.get("alternative_labels") or []):
        alt_str = str(alt).strip()
        if alt_str and alt_str not in alternative_labels:
            alternative_labels.append(alt_str)

    # Append counterexamples (contradictory evidence always retained and visible)
    for cx in list(params.get("counterexamples") or []):
        if not isinstance(cx, dict):
            raise ValueError("Each counterexample must be a dict")
        cx_author = str(cx.get("author") or author or "").strip()
        if not cx_author:
            raise ValueError("Counterexample requires 'author' (or top-level 'author')")
        cx_record = {
            "counterexample_id": f"cx:{digest({'cx': cx, 'idx': len(counterexamples)})[:12]}",
            "id": cx.get("id", f"cx_{len(counterexamples)}"),
            "split": str(cx.get("split", "held_out")),
            "score": cx.get("score"),
            "expected_pattern": cx.get("expected_pattern"),
            "observed_pattern": cx.get("observed_pattern"),
            "context": cx.get("context"),
            "evidence_link": cx.get("evidence_link"),
            "author": cx_author,
            "added_utc": _utc_now(),
        }
        counterexamples.append(cx_record)
        if cx_record["evidence_link"] is not None:
            evidence_links.append(cx_record["evidence_link"])

    # Append held-out results
    for hr in list(params.get("held_out_results") or []):
        if not isinstance(hr, dict):
            raise ValueError("Each held_out_results entry must be a dict")
        hr_record = {
            "result_id": f"ho:{digest({'hr': hr, 'idx': len(held_out_results)})[:12]}",
            "metric": hr.get("metric"),
            "measurement_type": str(hr.get("measurement_type", "correlation")),
            "value": hr.get("value"),
            "sample_count": hr.get("sample_count"),
            "controls": hr.get("controls"),
            "supports_label": hr.get("supports_label"),
            "evidence_link": hr.get("evidence_link"),
            "added_utc": _utc_now(),
        }
        held_out_results.append(hr_record)
        if hr_record["evidence_link"] is not None:
            evidence_links.append(hr_record["evidence_link"])

    # Append top-level evidence links (deduplicated by digest)
    seen_link_digests = {digest(lk) for lk in evidence_links}
    for lk in list(params.get("evidence_links") or []):
        d_lk = digest(lk)
        if d_lk not in seen_link_digests:
            seen_link_digests.add(d_lk)
            evidence_links.append(lk)

    contradicting_held_out = [r for r in held_out_results if r.get("supports_label") is False]
    contradictions_present = len(counterexamples) > 0 or len(contradicting_held_out) > 0

    if contradictions_present:
        status = "contested"
    elif len(held_out_results) > 0 and all(r.get("supports_label") is True for r in held_out_results):
        status = "supported_with_caveats"
    elif len(held_out_results) > 0:
        status = "inconclusive"
    else:
        status = "unverified_discovery_only"

    evidence_by_type: dict[str, list[dict[str, Any]]] = {
        "correlation": [],
        "linear_decodability": [],
        "intervention_effect": [],
        "sparse_reconstruction": [],
        "other": [],
    }
    for lk in evidence_links:
        if isinstance(lk, dict):
            mt = str(lk.get("measurement_type", "other"))
            bucket = mt if mt in evidence_by_type else "other"
            evidence_by_type[bucket].append(lk)

    report = {
        "feature_id": feature_id,
        "status": status,
        "contradictions_present": contradictions_present,
        "universal_meaning_claimed": False,
        "annotations_count": len(annotations),
        "counterexamples_count": len(counterexamples),
        "contradicting_held_out_count": len(contradicting_held_out),
        "alternative_labels": alternative_labels,
        "annotations": annotations,
        "counterexamples": counterexamples,
        "held_out_results": held_out_results,
        "evidence_links": evidence_links,
        "evidence_by_type": evidence_by_type,
        "epistemic_notice": (
            "Annotations describe scoped empirical hypotheses on tested splits and make no automatic claim "
            "of universal meaning. Correlation, linear decodability, and intervention effects are distinct "
            "measurements; contradictory evidence and earlier annotations are retained visibly."
        ),
    }

    feature_record = {
        "schema": "DEEPTRAINER.FeatureRecord/1.0",
        "feature_id": feature_id,
        "method": "semantic_annotation",
        "fit_revision": fit_revision,
        "reference_space": reference_space,
        "normalisation": None,
        "preprocessing": None,
        "score_definition": "human_or_assistant_hypothesis_record",
        "confidence": {"status": status, "contradictions_present": contradictions_present},
        "controls": {"counterexamples_count": len(counterexamples)},
        "examples": {"counterexamples": counterexamples},
        "held_out_tests": held_out_results,
        "annotation_author": annotations[-1]["author"] if annotations else None,
        "annotation_authors": [a["author"] for a in annotations],
    }

    record_payload = {
        "schema": "DEEPTRAINER.feature_annotations/1.0",
        "feature_id": feature_id,
        "fit_revision": fit_revision,
        "reference_space": reference_space,
        "previous_record_handle": previous_handle,
        "previous_record_sha256": previous_sha,
        "annotations": annotations,
        "alternative_labels": alternative_labels,
        "counterexamples": counterexamples,
        "held_out_results": held_out_results,
        "evidence_links": evidence_links,
        "report": report,
        "feature_record": feature_record,
    }
    rec_digest = digest(
        {
            "feature_id": feature_id,
            "annotations": annotations,
            "alternative_labels": alternative_labels,
            "counterexamples": counterexamples,
            "held_out_results": held_out_results,
            "evidence_links": evidence_links,
        }
    )
    rel_handle = f"features/annotations_{rec_digest[:12]}.json"
    handle, sha, nbytes = _write_work_json(ctx, rel_handle, record_payload)

    _ctx_progress(ctx, 1.0, "Feature annotation record updated")
    return _to_json_safe(
        {
            "record_digest": rec_digest,
            "record_handle": handle,
            "record_sha256": sha,
            "record_bytes": nbytes,
            "previous_record_handle": previous_handle,
            "previous_record_sha256": previous_sha,
            "feature_id": feature_id,
            "annotations": annotations,
            "alternative_labels": alternative_labels,
            "counterexamples": counterexamples,
            "held_out_results": held_out_results,
            "evidence_links": evidence_links,
            "report": report,
            "feature_record": feature_record,
        }
    )


OPERATIONS: dict[str, Any] = {
    "index_activations": index_activations,
    "query_activations": query_activations,
    "fit_pca": fit_pca,
    "fit_probe": fit_probe,
    "fit_sae": fit_sae,
    "evaluate_sae": evaluate_sae,
    "save_direction": save_direction,
    "direction_experiment": direction_experiment,
    "annotate_feature": annotate_feature,
}

EXAMPLES: dict[str, dict[str, Any]] = {
    "index_activations": {
        "fixture": "FEATURES",
        "include_held_out": False,
        "direction": [1.0, 0.0],
        "query_split": "discovery",
        "top_k": 4,
        "bottom_k": 4,
        "random_k": 2,
        "seed": 7,
        "disclosure_policy": "full",
    },
    "query_activations": {
        "fixture": "FEATURES",
        "include_held_out": False,
        "direction": [1.0, 0.0],
        "split": "discovery",
        "top_k": 4,
        "bottom_k": 4,
        "random_k": 2,
        "seed": 7,
        "disclosure_policy": "full",
    },
    "fit_pca": {
        "fixture": "FEATURES",
        "include_held_out": True,
        "method": "pca",
        "center": True,
        "n_components": 2,
    },
    "fit_probe": {
        "discovery": [
            {"id": 0, "source_id": "disc_0", "activation": [2.0, 1.0], "label": 1},
            {"id": 1, "source_id": "disc_1", "activation": [-2.0, 1.0], "label": 0},
            {"id": 2, "source_id": "disc_2", "activation": [2.0, -1.0], "label": 1},
            {"id": 3, "source_id": "disc_3", "activation": [-2.0, -1.0], "label": 0},
            {"id": 4, "source_id": "disc_4", "activation": [2.5, 0.5], "label": 1},
            {"id": 5, "source_id": "disc_5", "activation": [-2.5, 0.5], "label": 0},
            {"id": 6, "source_id": "disc_6", "activation": [2.5, -0.5], "label": 1},
            {"id": 7, "source_id": "disc_7", "activation": [-2.5, -0.5], "label": 0},
        ],
        "held_out": [
            {"id": 100, "source_id": "ho_0", "activation": [3.0, -1.0], "label": 1},
            {"id": 101, "source_id": "ho_1", "activation": [-3.0, -1.0], "label": 0},
            {"id": 102, "source_id": "ho_2", "activation": [3.0, 1.0], "label": 1},
            {"id": 103, "source_id": "ho_3", "activation": [-3.0, 1.0], "label": 0},
        ],
        "l2": 1.0,
        "standardize": False,
        "on_leakage": "report",
        "n_permutations": 8,
        "seed": 7,
    },
    "fit_sae": {
        "fixture": "FEATURES",
        "include_held_out": True,
        "hidden_width": 4,
        "l1_coeff": 0.05,
        "lr": 0.05,
        "steps": 120,
        "seed": 7,
        "center_pre": False,
        "normalize_decoder": True,
    },
    "evaluate_sae": {
        "weights": {
            "input_width": 2,
            "hidden_width": 3,
            "center_pre": False,
            "W_enc": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            "b_enc": [0.0, 0.0, 0.0],
            "W_dec": [[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]],
            "b_dec": [0.0, 0.0],
        },
        "activations": [[1.0, 2.0], [3.0, 4.0], [0.5, 1.5]],
    },
    "save_direction": {
        "vector": [1.0, 0.0],
        "normalisation": "unit_l2",
        "source": {"method": "pca", "origin": "FEATURES.pc0"},
        "alignment": {"revision": "fixture:FEATURES", "hook": "blocks.0.output", "layer": 0, "axis": "channel"},
    },
    "direction_experiment": {
        "direction": {
            "vector": [1.0, 0.0],
            "normalisation": "unit_l2",
            "source": {"method": "pca", "origin": "FEATURES.pc0"},
            "alignment": {"revision": "fixture:FEATURES", "hook": "blocks.0.output", "layer": 0},
        },
        "target_alignment": {"revision": "fixture:FEATURES", "hook": "blocks.0.output", "layer": 0},
        "vector": [3.0, 4.0],
        "operation": "remove_projection",
        "strength": 1.0,
    },
    "annotate_feature": {
        "feature_id": "pca:features_axis0",
        "fit_revision": "fixture:FEATURES",
        "label": "positive_first_coordinate",
        "author": "researcher",
        "author_type": "human",
        "basis_split": "discovery",
        "rationale": "Top discovery activations tie with positive first coordinate.",
        "alternative_labels": ["axis_0_sign"],
        "evidence_links": [
            {"kind": "pca", "ref_id": "FEATURES.pc0", "split": "discovery", "measurement_type": "correlation"}
        ],
        "counterexamples": [
            {
                "id": "ho_conflict_1",
                "split": "held_out",
                "score": 3.0,
                "expected_pattern": "positive_first_coordinate",
                "observed_pattern": "unrelated_held_out_context",
                "context": "Held-out example contradicting simple discovery label",
                "author": "researcher",
                "evidence_link": {
                    "kind": "activation",
                    "ref_id": "ho_conflict_1",
                    "split": "held_out",
                    "measurement_type": "correlation",
                },
            }
        ],
    },
}
