from __future__ import annotations

from difflib import SequenceMatcher
import json
import math
from pathlib import Path
import random
import re
import statistics
from typing import Any

from deeptrainer import common

_Z_95 = 1.959963984540054


def _load_model_lazy(model_path: str, ctx: Any) -> tuple[dict[str, Any], dict[str, Any]]:
    from deeptrainer import models

    return models.load_model(model_path or "", ctx=ctx)


def _forward_lazy(
    weights: dict[str, Any],
    ids: list[int],
    config: dict[str, Any],
    hook: Any = None,
) -> list[list[float]]:
    import torch
    from deeptrainer import inference

    if not ids:
        raise ValueError("Input token IDs must be non-empty.")
    tensor_ids = torch.tensor([ids], dtype=torch.long)
    with torch.no_grad():
        logits = inference.forward(weights, tensor_ids, config, hook=hook)
    return [[float(v) for v in row] for row in logits[0].detach().cpu().tolist()]


def _infer_model_dims(config: dict[str, Any], weights: dict[str, Any]) -> dict[str, int]:
    tokens = weights.get("tokens")
    vocab_size = int(
        config.get("vocab_size")
        or (int(tokens.shape[0]) if tokens is not None else 16)
    )
    width = int(
        config.get("d_model")
        or config.get("width")
        or config.get("hidden_size")
        or (int(tokens.shape[1]) if tokens is not None else 8)
    )
    layers = config.get("layers") or config.get("n_layers") or config.get("num_layers")
    if layers is None:
        layer_indices = []
        for name in weights:
            m = re.match(r"^blocks\.(\d+)\.", name)
            if m:
                layer_indices.append(int(m.group(1)))
        layers = (max(layer_indices) + 1) if layer_indices else 2
    layers = int(layers)
    n_heads = int(
        config.get("n_heads")
        or config.get("heads")
        or config.get("num_heads")
        or 2
    )
    n_kv_heads = int(
        config.get("n_kv_heads")
        or config.get("kv_heads")
        or config.get("num_key_value_heads")
        or n_heads
    )
    if n_heads <= 0 or width % n_heads != 0:
        raise ValueError(f"Invalid head configuration: width={width}, n_heads={n_heads}")
    head_dim = int(config.get("head_dim") or (width // n_heads))
    positions = weights.get("positions")
    max_seq = int(
        config.get("max_positions") or config.get("max_seq_len")
        or config.get("context_length")
        or (int(positions.shape[0]) if positions is not None else 32)
    )
    return {
        "vocab_size": vocab_size,
        "width": width,
        "layers": layers,
        "num_query_heads": n_heads,
        "num_kv_heads": n_kv_heads,
        "head_dim": head_dim,
        "max_seq_len": max_seq,
    }


def _log_softmax(values: list[float]) -> list[float]:
    if not values:
        raise ValueError("Cannot compute log_softmax over empty vector.")
    max_v = max(values)
    lse = max_v + math.log(sum(math.exp(v - max_v) for v in values))
    return [v - lse for v in values]


def _rank_1based(values: list[float], index: int) -> int:
    target = values[index]
    return 1 + sum(
        1
        for i, v in enumerate(values)
        if (v > target) or (v == target and i < index)
    )


def _wilson_ci95(successes: int, trials: int) -> list[float] | None:
    if trials <= 0:
        return None
    p = successes / trials
    z2 = _Z_95 * _Z_95
    denom = 1.0 + z2 / trials
    center = (p + z2 / (2.0 * trials)) / denom
    half = (_Z_95 / denom) * math.sqrt((p * (1.0 - p) + z2 / (4.0 * trials)) / trials)
    return [max(0.0, center - half), min(1.0, center + half)]


def _write_work_json(ctx: Any, filename: str, payload: dict[str, Any]) -> dict[str, Any]:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    common.guard(len(encoded), ctx.disk)
    target = Path(ctx.work) / filename
    target.parent.mkdir(parents=True, exist_ok=True)
    common.atomic_json(target, payload)
    return {
        "path": target.relative_to(Path(ctx.work)).as_posix(),
        "sha256": common.file_sha(target),
        "bytes": len(encoded),
    }


# This is an explicitly coded toy substitution, not a TINY text tokenizer.
# IDs encode the two contrastive positions and a fixed final query.
_SYNTHETIC_CHANNEL = ([1, 3, 2, 7, 1], [1, 7, 2, 3, 1])


def _encode_text(text, codec):
    if codec is None:
        raise ValueError("Text variants require a local tokenizer. Use explicit token IDs for TINY.")
    encoded = codec.encode(text)
    if not encoded.ids:
        raise ValueError("Text produced no token IDs.")
    return encoded.tokens, encoded.ids


def _encode_candidate(
    candidate: str | int | list[int],
    vocab_size: int,
    explicit_vocab: dict[str, int | list[int]] | None = None,
) -> list[int]:
    if isinstance(candidate, int):
        if candidate < 0 or candidate >= vocab_size:
            raise ValueError(f"Candidate ID {candidate} out of bounds [0, {vocab_size})")
        return [candidate]
    if isinstance(candidate, list):
        if not candidate:
            raise ValueError("Candidate token ID list must be non-empty.")
        ids = [int(x) for x in candidate]
        for tid in ids:
            if tid < 0 or tid >= vocab_size:
                raise ValueError(f"Candidate ID {tid} out of bounds [0, {vocab_size})")
        return ids
    if not isinstance(candidate, str) or not candidate:
        raise ValueError("Candidate must be a non-empty string, int ID, or list of int IDs.")
    if explicit_vocab and candidate in explicit_vocab:
        return _encode_candidate(explicit_vocab[candidate], vocab_size)
    raise ValueError("String candidates require a tokenizer or an explicit ID mapping.")


def _score_candidates_with_model(
    weights: dict[str, Any],
    config: dict[str, Any],
    prompt_ids: list[int],
    candidates: list[str | int | list[int]],
    vocab_size: int,
    explicit_vocab: dict[str, int | list[int]] | None = None,
) -> dict[str, Any]:
    base_logits_seq = _forward_lazy(weights, prompt_ids, config)
    last_logits = base_logits_seq[-1]
    last_log_probs = _log_softmax(last_logits)
    encoded_cands = [_encode_candidate(c, vocab_size, explicit_vocab) for c in candidates]
    any_multi_token = any(len(ids) > 1 for ids in encoded_cands)

    candidate_records: list[dict[str, Any]] = []
    for cand, c_ids in zip(candidates, encoded_cands):
        is_multi = len(c_ids) > 1
        first_id = c_ids[0]
        first_logit = float(last_logits[first_id])
        first_rank = _rank_1based(last_logits, first_id)
        if not is_multi:
            cont_log_prob = float(last_log_probs[first_id])
            token_log_probs = [cont_log_prob]
            raw_logit_score: float | None = first_logit
        else:
            cont_log_prob = float(last_log_probs[first_id])
            token_log_probs = [cont_log_prob]
            running = list(prompt_ids) + [first_id]
            for nxt in c_ids[1:]:
                nxt_logits = _forward_lazy(weights, running, config)[-1]
                nxt_lp = float(_log_softmax(nxt_logits)[nxt])
                token_log_probs.append(nxt_lp)
                cont_log_prob += nxt_lp
                running.append(nxt)
            raw_logit_score = None

        candidate_records.append(
            {
                "candidate": cand,
                "token_ids": c_ids,
                "is_multi_token": is_multi,
                "first_token_logit": first_logit,
                "first_token_rank": first_rank,
                "log_prob": cont_log_prob,
                "prob": math.exp(cont_log_prob),
                "token_log_probs": token_log_probs,
                "raw_logit": raw_logit_score,
            }
        )

    metric = "continuation_log_prob" if any_multi_token else "single_token_logit_margin"
    log_prob_margin: float | None = None
    logit_margin: float | None = None
    if len(candidate_records) >= 2:
        log_prob_margin = candidate_records[0]["log_prob"] - candidate_records[1]["log_prob"]
        if (
            candidate_records[0]["raw_logit"] is not None
            and candidate_records[1]["raw_logit"] is not None
        ):
            logit_margin = (
                candidate_records[0]["raw_logit"] - candidate_records[1]["raw_logit"]
            )
    primary_margin = log_prob_margin if any_multi_token else logit_margin

    return {
        "metric": metric,
        "any_multi_token": any_multi_token,
        "ordered_candidates": list(candidates),
        "candidates": candidate_records,
        "logit_margin": logit_margin,
        "log_prob_margin": log_prob_margin,
        "primary_margin": primary_margin,
        "sign_convention": "candidate[0] - candidate[1]",
        "conditioning_prefix_ids": list(prompt_ids),
    }


def _aggregate_heads(
    head_matrices: list[list[list[float] | None]],
    method: str,
    head_index: int | None = None,
) -> tuple[list[list[float] | None], dict[str, Any]]:
    num_heads = len(head_matrices)
    if num_heads == 0:
        raise ValueError("Cannot aggregate empty head list.")
    num_q = len(head_matrices[0])
    num_k = 0
    for hm in head_matrices:
        if len(hm) != num_q:
            raise ValueError("All heads must have the same number of query rows.")
        for row in hm:
            if row is not None:
                if num_k == 0:
                    num_k = len(row)
                elif len(row) != num_k:
                    raise ValueError("Inconsistent key length across attention rows.")

    if method == "none":
        return head_matrices[0], {
            "method": "none",
            "rule": "No cross-head aggregation; showing individual head matrices.",
            "heads_included": list(range(num_heads)),
            "missing_handling": "preserve_missing_rows_as_null",
        }
    if method == "head_select":
        idx = 0 if head_index is None else int(head_index)
        if idx < 0 or idx >= num_heads:
            raise ValueError(f"head_index {idx} out of range for {num_heads} heads.")
        return head_matrices[idx], {
            "method": "head_select",
            "rule": f"Selected single head index {idx} without aggregation.",
            "heads_included": [idx],
            "missing_handling": "preserve_missing_rows_as_null",
        }
    if method not in ("mean", "max"):
        raise ValueError(f"Unsupported aggregation method: {method!r}")

    out: list[list[float] | None] = []
    for q in range(num_q):
        present_rows = [hm[q] for hm in head_matrices if hm[q] is not None]
        if not present_rows:
            out.append(None)
            continue
        if method == "mean":
            out.append(
                [
                    sum(r[k] for r in present_rows) / len(present_rows)
                    for k in range(num_k)
                ]
            )
        else:
            out.append([max(r[k] for r in present_rows) for k in range(num_k)])

    rule = (
        "Arithmetic mean across included heads per (query, key) cell over present rows."
        if method == "mean"
        else "Elementwise maximum across included heads per (query, key) cell over present rows."
    )
    return out, {
        "method": method,
        "rule": rule,
        "heads_included": list(range(num_heads)),
        "missing_handling": "exclude_missing_rows_never_zero_fill",
    }


def _analyze_attention_2d(
    matrix: list[list[float] | None],
    scores: list[list[float] | None] | None,
    mask: list[list[bool]] | None,
    query_labels: list[str] | None,
    key_labels: list[str] | None,
    causal: bool = True,
) -> dict[str, Any]:
    if not matrix:
        raise ValueError("Attention matrix must have at least one query row.")
    num_q = len(matrix)
    present_lengths = {len(r) for r in matrix if r is not None}
    if len(present_lengths) > 1:
        raise ValueError("Present attention rows must have identical key lengths.")
    if present_lengths:
        num_k = next(iter(present_lengths))
    elif key_labels:
        num_k = len(key_labels)
    elif mask:
        num_k = len(mask[0])
    else:
        raise ValueError("Cannot determine key length when all rows are missing without labels/mask.")

    if mask is None:
        resolved_mask = [
            [(k <= q) if causal else True for k in range(num_k)]
            for q in range(num_q)
        ]
    else:
        if len(mask) != num_q or any(len(r) != num_k for r in mask):
            raise ValueError(f"Mask shape must match ({num_q}, {num_k}).")
        resolved_mask = [[bool(c) for c in r] for r in mask]

    q_labels = list(query_labels) if query_labels is not None else [f"q{i}" for i in range(num_q)]
    k_labels = list(key_labels) if key_labels is not None else [f"k{i}" for i in range(num_k)]
    if len(q_labels) != num_q:
        raise ValueError(f"Expected {num_q} query_labels, got {len(q_labels)}.")
    if len(k_labels) != num_k:
        raise ValueError(f"Expected {num_k} key_labels, got {len(k_labels)}.")

    probabilities: list[list[float | None] | None] = []
    cell_states: list[list[str]] = []
    row_states: list[str] = []
    row_sums: list[float | None] = []
    missing_rows: list[int] = []
    masked_cells: list[list[int]] = []
    max_row_sum_error = 0.0

    for q in range(num_q):
        row = matrix[q]
        for k in range(num_k):
            if not resolved_mask[q][k]:
                masked_cells.append([q, k])
        if row is None:
            row_states.append("missing")
            missing_rows.append(q)
            probabilities.append(None)
            cell_states.append(["missing" for _ in range(num_k)])
            row_sums.append(None)
            continue

        row_states.append("present")
        cleaned_row: list[float | None] = []
        c_states: list[str] = []
        r_sum = 0.0
        for k in range(num_k):
            val = row[k]
            if not resolved_mask[q][k]:
                c_states.append("masked")
                cleaned_row.append(None)
            elif val is None:
                c_states.append("missing")
                cleaned_row.append(None)
            else:
                fval = float(val)
                if not math.isfinite(fval):
                    raise ValueError(f"Non-finite attention probability at ({q}, {k}): {val}")
                c_states.append("value")
                cleaned_row.append(fval)
                r_sum += fval
        probabilities.append(cleaned_row)
        cell_states.append(c_states)
        row_sums.append(r_sum)
        max_row_sum_error = max(max_row_sum_error, abs(r_sum - 1.0))

    pre_scores: list[list[float | None] | None] | None = None
    if scores is not None:
        if len(scores) != num_q:
            raise ValueError(f"pre_softmax_scores row count {len(scores)} != {num_q}.")
        pre_scores = []
        for q in range(num_q):
            srow = scores[q]
            if srow is None or matrix[q] is None:
                pre_scores.append(None)
            else:
                if len(srow) != num_k:
                    raise ValueError(f"pre_softmax_scores row {q} length {len(srow)} != {num_k}.")
                pre_scores.append(
                    [
                        None if (not resolved_mask[q][k] or srow[k] is None or not math.isfinite(float(srow[k]))) else float(srow[k])
                        for k in range(num_k)
                    ]
                )

    return {
        "shape": [num_q, num_k],
        "axes": ["query", "key"],
        "direction": "query_to_key",
        "key_order": "left_to_right",
        "query_labels": q_labels,
        "key_labels": k_labels,
        "mask": resolved_mask,
        "masked_cells": masked_cells,
        "probabilities": probabilities,
        "pre_softmax_scores": pre_scores,
        "pre_softmax_available": pre_scores is not None,
        "cell_states": cell_states,
        "row_states": row_states,
        "missing_rows": missing_rows,
        "row_sums": row_sums,
        "max_row_sum_error": max_row_sum_error,
    }


def inspect_attention(params: dict[str, Any], ctx: Any) -> dict[str, Any]:
    """S08-R01: Inspect attention matrices, pre-softmax scores, masks, missing rows, and aggregation."""
    ctx.check()
    ctx.progress(0.1, "Loading attention source")

    source = params.get("source", "fixture")
    aggregation_method = str(params.get("aggregation", "none"))
    head_index = params.get("head_index")
    causal = bool(params.get("causal", True))
    missing_row_indices = set(int(i) for i in params.get("missing_rows", []))
    query_labels = params.get("query_labels")
    key_labels = params.get("key_labels")
    explicit_mask = params.get("mask")
    layer = int(params.get("layer", 0))

    raw_heads: list[list[list[float] | None]]
    raw_scores_heads: list[list[list[float] | None]] | None = None
    source_meta: dict[str, Any]

    if source == "model":
        model_path = str(params.get("model", ""))
        config, weights = _load_model_lazy(model_path, ctx)
        dims = _infer_model_dims(config, weights)
        if layer < 0 or layer >= dims["layers"]:
            raise ValueError(f"Layer {layer} out of bounds for {dims['layers']} layers.")
        input_ids = [int(x) for x in params.get("input_ids", [1, 3, 7])]
        captured: dict[str, Any] = {}

        def _cap_hook(name: str, tensor: Any) -> None:
            if name in (f"blocks.{layer}.scores", f"blocks.{layer}.attention"):
                captured[name] = tensor[0].detach().cpu().tolist()
            return None

        _forward_lazy(weights, input_ids, config, hook=_cap_hook)
        attn_key = f"blocks.{layer}.attention"
        score_key = f"blocks.{layer}.scores"
        if attn_key not in captured:
            raise ValueError(f"Model did not emit attention hook {attn_key!r}.")
        raw_heads = [
            [[float(v) for v in row] for row in head_mat]
            for head_mat in captured[attn_key]
        ]
        if score_key in captured:
            raw_scores_heads = [
                [[float(v) for v in row] for row in head_mat]
                for head_mat in captured[score_key]
            ]
        if query_labels is None:
            query_labels = [f"pos{i}:id{tid}" for i, tid in enumerate(input_ids)]
        if key_labels is None:
            key_labels = [f"pos{i}:id{tid}" for i, tid in enumerate(input_ids)]
        source_meta = {
            "source": "model",
            "model": model_path or "TINY",
            "layer": layer,
            "num_layers": dims["layers"],
            "num_heads": len(raw_heads),
            "input_ids": input_ids,
        }
    elif source == "matrix":
        mat = params.get("matrix")
        if not isinstance(mat, list) or not mat:
            raise ValueError("source='matrix' requires a non-empty 2D or 3D 'matrix'.")
        first_present = next((x for x in mat if x is not None), None)
        is_3d = isinstance(first_present, list) and any(
            isinstance(r, list) or r is None for r in first_present
        ) and isinstance(first_present[0], (list, type(None)))
        if is_3d:
            raw_heads = mat
        else:
            raw_heads = [mat]
        scores_param = params.get("pre_softmax_scores")
        if scores_param is not None:
            raw_scores_heads = scores_param if is_3d else [scores_param]
        source_meta = {
            "source": "matrix",
            "layer": layer,
            "num_heads": len(raw_heads),
        }
    elif source == "fixture":
        fixture_name = str(params.get("fixture", "ATTENTION"))
        attn_data = common.fixture(fixture_name)
        raw_heads = [attn_data]
        scores_param = params.get("pre_softmax_scores")
        if scores_param is not None:
            raw_scores_heads = [scores_param]
        source_meta = {
            "source": "fixture",
            "fixture": fixture_name,
            "layer": layer,
            "num_heads": 1,
        }
    else:
        raise ValueError(f"Unsupported attention source: {source!r}")

    ctx.check()
    # Apply explicit missing rows without ever filling them with zeros
    for h_idx, h_mat in enumerate(raw_heads):
        for r_idx in missing_row_indices:
            if r_idx < 0 or r_idx >= len(h_mat):
                raise ValueError(f"missing_rows index {r_idx} out of bounds [0, {len(h_mat)}).")
            h_mat[r_idx] = None
        if raw_scores_heads is not None and h_idx < len(raw_scores_heads):
            for r_idx in missing_row_indices:
                raw_scores_heads[h_idx][r_idx] = None

    agg_matrix, agg_info = _aggregate_heads(raw_heads, aggregation_method, head_index)
    agg_scores: list[list[float] | None] | None = None
    if raw_scores_heads is not None:
        agg_scores, _ = _aggregate_heads(raw_scores_heads, aggregation_method, head_index)

    analyzed = _analyze_attention_2d(
        agg_matrix,
        agg_scores,
        explicit_mask,
        query_labels,
        key_labels,
        causal=causal,
    )

    per_head: list[dict[str, Any]] = []
    for h_idx, h_mat in enumerate(raw_heads):
        h_scores = raw_scores_heads[h_idx] if raw_scores_heads is not None else None
        h_report = _analyze_attention_2d(
            h_mat,
            h_scores,
            explicit_mask,
            query_labels,
            key_labels,
            causal=causal,
        )
        h_report["head"] = h_idx
        per_head.append(h_report)

    ctx.progress(1.0, "Attention inspection complete")
    return {
        "schema": "DEEPTRAINER.attention_view/1.0",
        "meta": source_meta,
        "aggregation": agg_info,
        "view": analyzed,
        "heads": per_head,
    }


def align_prediction(params: dict[str, Any], ctx: Any) -> dict[str, Any]:
    """S08-R02: Align output token j to its predicting query index, source spans, and pre/post-crop coordinates."""
    ctx.check()
    ctx.progress(0.1, "Building prediction coordinate alignment")

    input_ids = [int(x) for x in params.get("input_ids", [1, 3, 7])]
    if not input_ids:
        raise ValueError("input_ids must be non-empty.")
    generated_ids = [int(x) for x in params.get("generated_ids", [])]
    left_crop = int(params.get("left_crop", 0))
    if left_crop < 0 or left_crop >= len(input_ids):
        raise ValueError(
            f"left_crop={left_crop} must satisfy 0 <= left_crop < len(input_ids) ({len(input_ids)})."
        )

    original_positions = params.get("original_positions")
    if original_positions is None:
        orig_pos_list = list(range(len(input_ids)))
    else:
        orig_pos_list = [int(p) for p in original_positions]
        if len(orig_pos_list) != len(input_ids):
            raise ValueError("original_positions length must match input_ids length.")

    token_spans = params.get("token_spans")
    if token_spans is not None and len(token_spans) != len(input_ids):
        raise ValueError("token_spans length must match input_ids length.")

    retained_ids = input_ids[left_crop:]
    retained_abs_positions = orig_pos_list[left_crop:]
    retained_local_positions = list(range(len(retained_ids)))
    cropped_ids = input_ids[:left_crop]
    cropped_abs_positions = orig_pos_list[:left_crop]

    run_model = bool(params.get("run_model", False))
    predicted_next_token: dict[str, Any] | None = None
    if run_model:
        model_path = str(params.get("model", ""))
        config, weights = _load_model_lazy(model_path, ctx)
        logits = _forward_lazy(weights, retained_ids, config)[-1]
        log_probs = _log_softmax(logits)
        best_id = max(range(len(logits)), key=lambda i: logits[i])
        predicted_next_token = {
            "token_id": best_id,
            "logit": float(logits[best_id]),
            "log_prob": float(log_probs[best_id]),
            "prob": math.exp(log_probs[best_id]),
        }
        if not generated_ids:
            generated_ids = [best_id]

    target_output_index = int(params.get("output_index", 0))
    if target_output_index < 0:
        raise ValueError("output_index must be >= 0.")

    # Decoder rule: logit row at position i predicts token at position i + 1.
    # For retained prompt length R, the first generated token (output_index=0) is predicted
    # by local query index R - 1, which corresponds to absolute position retained_abs_positions[-1].
    local_query_index = (len(retained_ids) - 1) + target_output_index
    absolute_query_position = retained_abs_positions[-1] + target_output_index
    predicted_local_position = local_query_index + 1
    predicted_absolute_position = absolute_query_position + 1

    input_token_map = []
    for loc_idx, (tid, abs_pos) in enumerate(zip(retained_ids, retained_abs_positions)):
        orig_idx = left_crop + loc_idx
        span = token_spans[orig_idx] if token_spans is not None else None
        input_token_map.append(
            {
                "local_position": loc_idx,
                "absolute_position": abs_pos,
                "token_id": tid,
                "span": span,
                "retained": True,
            }
        )

    cropped_prefix = [
        {
            "absolute_position": abs_pos,
            "token_id": tid,
            "span": token_spans[i] if token_spans is not None else None,
            "retained": False,
        }
        for i, (tid, abs_pos) in enumerate(zip(cropped_ids, cropped_abs_positions))
    ]

    generated_alignments = []
    for gen_j, gid in enumerate(generated_ids):
        loc_q = (len(retained_ids) - 1) + gen_j
        abs_q = retained_abs_positions[-1] + gen_j
        generated_alignments.append(
            {
                "output_index": gen_j,
                "token_id": gid,
                "predicted_by_local_query": loc_q,
                "predicted_by_absolute_position": abs_q,
                "token_local_position": loc_q + 1,
                "token_absolute_position": abs_q + 1,
            }
        )

    ctx.progress(1.0, "Prediction alignment complete")
    return {
        "schema": "DEEPTRAINER.prediction_alignment/1.0",
        "left_crop": left_crop,
        "original_input_length": len(input_ids),
        "retained_input_length": len(retained_ids),
        "selected_output": {
            "output_index": target_output_index,
            "token_id": (
                generated_ids[target_output_index]
                if target_output_index < len(generated_ids)
                else None
            ),
            "predicted_by_local_query": local_query_index,
            "predicted_by_absolute_position": absolute_query_position,
            "output_local_position": predicted_local_position,
            "output_absolute_position": predicted_absolute_position,
            "source_token_ids": list(retained_ids),
            "source_local_positions": retained_local_positions,
            "source_absolute_positions": retained_abs_positions,
        },
        "input_tokens": input_token_map,
        "cropped_prefix": cropped_prefix,
        "generated_alignments": generated_alignments,
        "model_prediction": predicted_next_token,
    }


def search_context(params: dict[str, Any], ctx: Any) -> dict[str, Any]:
    """S08-R03: Search text, token subsequences, and repeated mentions across context segments."""
    ctx.check()
    ctx.progress(0.1, "Indexing context segments")

    raw_segments = params.get("segments")
    if raw_segments is None:
        if "text" in params:
            raw_segments = [{"text": str(params["text"])}]
        elif "turns" in params:
            raw_segments = [
                t if isinstance(t, dict) else {"text": str(t)}
                for t in params["turns"]
            ]
        else:
            raise ValueError("Provide 'segments', 'turns', or 'text' to search.")

    if not isinstance(raw_segments, list) or not raw_segments:
        raise ValueError("'segments' must be a non-empty list.")

    query_text = params.get("query_text")
    query_token_ids = params.get("query_token_ids")
    if not query_text and not query_token_ids:
        raise ValueError("Provide at least one of 'query_text' or 'query_token_ids'.")

    case_sensitive = bool(params.get("case_sensitive", False))
    use_regex = bool(params.get("regex", False))

    normalized_segments: list[dict[str, Any]] = []
    global_char_offset = 0
    global_byte_offset = 0
    global_token_offset = 0
    provenance_counts: dict[str, int] = {}

    for idx, seg in enumerate(raw_segments):
        if isinstance(seg, str):
            seg_dict: dict[str, Any] = {"text": seg}
        elif isinstance(seg, dict):
            seg_dict = dict(seg)
        else:
            raise ValueError(f"Segment {idx} must be a dict or str.")
        text = str(seg_dict.get("text", ""))
        provenance = seg_dict.get("source_type") or seg_dict.get("provenance")
        classification = str(provenance) if provenance else "unclassified"
        provenance_counts[classification] = provenance_counts.get(classification, 0) + 1
        token_ids = (
            [int(t) for t in seg_dict["token_ids"]]
            if seg_dict.get("token_ids") is not None
            else None
        )
        byte_len = len(text.encode("utf-8"))
        tok_len = len(token_ids) if token_ids is not None else 0
        normalized_segments.append(
            {
                "segment_index": idx,
                "text": text,
                "classification": classification,
                "source_id": seg_dict.get("source_id"),
                "turn_index": seg_dict.get("turn_index"),
                "role": seg_dict.get("role"),
                "token_ids": token_ids,
                "global_char_start": global_char_offset,
                "global_byte_start": global_byte_offset,
                "global_token_start": global_token_offset,
            }
        )
        global_char_offset += len(text)
        global_byte_offset += byte_len
        global_token_offset += tok_len

    text_matches: list[dict[str, Any]] = []
    if query_text:
        q_str = str(query_text)
        flags = 0 if case_sensitive else re.IGNORECASE
        pattern = re.compile(q_str if use_regex else re.escape(q_str), flags)
        occ_id = 0
        for seg in normalized_segments:
            ctx.check()
            seg_text = seg["text"]
            for m in pattern.finditer(seg_text):
                l_start, l_end = m.start(), m.end()
                b_local_start = len(seg_text[:l_start].encode("utf-8"))
                b_local_end = len(seg_text[:l_end].encode("utf-8"))
                text_matches.append(
                    {
                        "occurrence_id": occ_id,
                        "matched_text": m.group(0),
                        "segment_index": seg["segment_index"],
                        "turn_index": seg["turn_index"],
                        "source_id": seg["source_id"],
                        "classification": seg["classification"],
                        "local_char_span": [l_start, l_end],
                        "global_char_span": [
                            seg["global_char_start"] + l_start,
                            seg["global_char_start"] + l_end,
                        ],
                        "utf8_byte_span": [
                            seg["global_byte_start"] + b_local_start,
                            seg["global_byte_start"] + b_local_end,
                        ],
                        "jump_target": {
                            "occurrence_id": occ_id,
                            "segment_index": seg["segment_index"],
                            "turn_index": seg["turn_index"],
                            "local_char_start": l_start,
                            "global_char_start": seg["global_char_start"] + l_start,
                            "utf8_byte_start": seg["global_byte_start"] + b_local_start,
                        },
                    }
                )
                occ_id += 1

    token_matches: list[dict[str, Any]] = []
    if query_token_ids is not None:
        q_toks = [int(t) for t in query_token_ids]
        if not q_toks:
            raise ValueError("query_token_ids must be non-empty when provided.")
        q_len = len(q_toks)
        tok_occ_id = 0
        # Search within each segment AND note provenance
        for seg in normalized_segments:
            ctx.check()
            s_toks = seg["token_ids"]
            if not s_toks or len(s_toks) < q_len:
                continue
            for pos in range(0, len(s_toks) - q_len + 1):
                if s_toks[pos : pos + q_len] == q_toks:
                    token_matches.append(
                        {
                            "occurrence_id": tok_occ_id,
                            "matched_token_ids": list(q_toks),
                            "segment_index": seg["segment_index"],
                            "turn_index": seg["turn_index"],
                            "source_id": seg["source_id"],
                            "classification": seg["classification"],
                            "local_token_span": [pos, pos + q_len],
                            "global_token_span": [
                                seg["global_token_start"] + pos,
                                seg["global_token_start"] + pos + q_len,
                            ],
                            "jump_target": {
                                "occurrence_id": tok_occ_id,
                                "segment_index": seg["segment_index"],
                                "turn_index": seg["turn_index"],
                                "local_token_start": pos,
                                "global_token_start": seg["global_token_start"] + pos,
                            },
                        }
                    )
                    tok_occ_id += 1

    ctx.progress(1.0, "Context search complete")
    return {
        "schema": "DEEPTRAINER.context_search/1.0",
        "query_text": query_text,
        "query_token_ids": query_token_ids,
        "segment_count": len(normalized_segments),
        "provenance_counts": provenance_counts,
        "segments": [
            {
                "segment_index": s["segment_index"],
                "classification": s["classification"],
                "source_id": s["source_id"],
                "turn_index": s["turn_index"],
                "role": s["role"],
                "char_length": len(s["text"]),
                "utf8_byte_length": len(s["text"].encode("utf-8")),
            }
            for s in normalized_segments
        ],
        "text_matches": text_matches,
        "token_matches": token_matches,
        "repeated_mention": len(text_matches) > 1 or len(token_matches) > 1,
    }


def trace_cache(params: dict[str, Any], ctx: Any) -> dict[str, Any]:
    """S08-R04: Trace KV cache lifecycle (cached/recomputed/evicted/masked/omitted), shapes, and GQA mapping."""
    ctx.check()
    ctx.progress(0.1, "Validating cache geometry")

    total_positions = int(params.get("total_positions", 6))
    if total_positions <= 0:
        raise ValueError("total_positions must be > 0.")

    window_size = params.get("window_size", 4)
    if window_size is not None:
        window_size = int(window_size)
        if window_size <= 0:
            raise ValueError("window_size must be > 0 when specified.")

    use_model = bool(params.get("use_model", False))
    if use_model:
        config, weights = _load_model_lazy(str(params.get("model", "")), ctx)
        dims = _infer_model_dims(config, weights)
        layers = int(params.get("layers", dims["layers"]))
        num_query_heads = int(params.get("num_query_heads", dims["num_query_heads"]))
        num_kv_heads = int(params.get("num_kv_heads", dims["num_kv_heads"]))
        head_dim = int(params.get("head_dim", dims["head_dim"]))
    else:
        layers = int(params.get("layers", 2))
        num_query_heads = int(params.get("num_query_heads", 4))
        num_kv_heads = int(params.get("num_kv_heads", 2))
        head_dim = int(params.get("head_dim", 4))

    batch_size = int(params.get("batch_size", 1))
    dtype_bytes = int(params.get("dtype_bytes", 4))
    supports_eviction_events = not use_model and bool(params.get("supports_eviction_events", True))
    masked_positions = set(int(p) for p in params.get("masked_positions", []))
    omitted_positions = set(int(p) for p in params.get("omitted_positions", []))
    recomputed_positions = set(int(p) for p in params.get("recomputed_positions", []))

    if layers <= 0 or batch_size <= 0 or head_dim <= 0 or dtype_bytes <= 0:
        raise ValueError("layers, batch_size, head_dim, and dtype_bytes must be positive.")
    if num_query_heads <= 0 or num_kv_heads <= 0 or num_query_heads % num_kv_heads != 0:
        raise ValueError(
            f"num_query_heads ({num_query_heads}) must be a positive multiple of num_kv_heads ({num_kv_heads})."
        )

    common.guard(256 * (num_query_heads + layers * total_positions * total_positions), ctx.memory)
    group_size = num_query_heads // num_kv_heads
    query_to_kv_head = {str(q): q // group_size for q in range(num_query_heads)}
    kv_to_query_heads = {
        str(kv): [q for q in range(num_query_heads) if q // group_size == kv]
        for kv in range(num_kv_heads)
    }

    steps: list[dict[str, Any]] = []
    for step in range(total_positions):
        ctx.check()
        if not supports_eviction_events:
            per_layer = [
                {
                    "layer": layer_idx,
                    "lifecycle_status": "unknown",
                    "position_states": {str(p): "unknown_lifecycle" for p in range(step + 1)},
                    "visible_positions": None,
                    "visible_range": None,
                    "key_shape": None,
                    "value_shape": None,
                }
                for layer_idx in range(layers)
            ]
            steps.append(
                {
                    "step": step,
                    "absolute_position": step,
                    "lifecycle_status": "unknown",
                    "visible_positions": None,
                    "visible_range": None,
                    "retained_count": None,
                    "kv_bytes": None,
                    "layers": per_layer,
                }
            )
            continue

        win_start = 0 if window_size is None else max(0, step - window_size + 1)
        pos_states: dict[str, str] = {}
        visible_positions: list[int] = []
        evicted_positions: list[int] = []
        cached_positions: list[int] = []
        step_recomputed: list[int] = []

        for p in range(step + 1):
            if p in omitted_positions:
                pos_states[str(p)] = "omitted"
            elif p in masked_positions:
                pos_states[str(p)] = "masked"
            elif p < win_start:
                pos_states[str(p)] = "evicted"
                evicted_positions.append(p)
            elif p == step or p in recomputed_positions:
                pos_states[str(p)] = "recomputed"
                visible_positions.append(p)
                step_recomputed.append(p)
            else:
                pos_states[str(p)] = "cached"
                visible_positions.append(p)
                cached_positions.append(p)

        retained_len = len(visible_positions)
        visible_range = (
            [visible_positions[0], visible_positions[-1]]
            if visible_positions
            else None
        )
        key_shape = [batch_size, num_kv_heads, retained_len, head_dim]
        value_shape = [batch_size, num_kv_heads, retained_len, head_dim]
        kv_bytes = (
            2 * layers * batch_size * retained_len * num_kv_heads * head_dim * dtype_bytes
        )
        per_layer = [
            {
                "layer": layer_idx,
                "lifecycle_status": "tracked",
                "position_states": dict(pos_states),
                "visible_positions": list(visible_positions),
                "visible_range": visible_range,
                "evicted_positions": list(evicted_positions),
                "cached_positions": list(cached_positions),
                "recomputed_positions": list(step_recomputed),
                "key_shape": list(key_shape),
                "value_shape": list(value_shape),
            }
            for layer_idx in range(layers)
        ]
        steps.append(
            {
                "step": step,
                "absolute_position": step,
                "lifecycle_status": "tracked",
                "visible_positions": visible_positions,
                "visible_range": visible_range,
                "evicted_positions": evicted_positions,
                "cached_positions": cached_positions,
                "recomputed_positions": step_recomputed,
                "retained_count": retained_len,
                "kv_bytes": kv_bytes,
                "layers": per_layer,
            }
        )

    final_step = steps[-1]
    ctx.progress(1.0, "Cache lifecycle trace complete")
    return {
        "schema": "DEEPTRAINER.cache_lifecycle/1.0",
        "evidence": "Computed window simulation" if not use_model else "Model geometry only, no eviction telemetry",
        "supports_eviction_events": supports_eviction_events,
        "lifecycle_status": "tracked" if supports_eviction_events else "unknown",
        "diagnostic": (
            None
            if supports_eviction_events
            else "Adapter lacks eviction events; cache lifecycle is reported as unknown."
        ),
        "geometry": {
            "layers": layers,
            "batch_size": batch_size,
            "num_query_heads": num_query_heads,
            "num_kv_heads": num_kv_heads,
            "head_dim": head_dim,
            "group_size": group_size,
            "dtype_bytes": dtype_bytes,
            "window_size": window_size,
            "query_to_kv_head": query_to_kv_head,
            "kv_to_query_heads": kv_to_query_heads,
        },
        "total_positions": total_positions,
        "final_step": final_step,
        "steps": steps,
    }


def _diff_token_sequences(
    orig_tokens: list[Any],
    var_tokens: list[Any],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    matcher = SequenceMatcher(a=orig_tokens, b=var_tokens, autojunk=False)
    changed_tokens: list[dict[str, Any]] = []
    position_shifts: list[dict[str, Any]] = []

    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            for offset in range(i2 - i1):
                o_pos = i1 + offset
                v_pos = j1 + offset
                if o_pos != v_pos:
                    position_shifts.append(
                        {
                            "original_index": o_pos,
                            "variant_index": v_pos,
                            "shift": v_pos - o_pos,
                            "token": orig_tokens[o_pos],
                            "status": "shifted",
                        }
                    )
        elif tag == "replace":
            span = max(i2 - i1, j2 - j1)
            for k in range(span):
                o_pos = i1 + k if (i1 + k) < i2 else None
                v_pos = j1 + k if (j1 + k) < j2 else None
                changed_tokens.append(
                    {
                        "change": "substitution",
                        "original_index": o_pos,
                        "variant_index": v_pos,
                        "original_token": orig_tokens[o_pos] if o_pos is not None else None,
                        "variant_token": var_tokens[v_pos] if v_pos is not None else None,
                    }
                )
        elif tag == "delete":
            for o_pos in range(i1, i2):
                changed_tokens.append(
                    {
                        "change": "deletion",
                        "original_index": o_pos,
                        "variant_index": None,
                        "original_token": orig_tokens[o_pos],
                        "variant_token": None,
                    }
                )
                position_shifts.append(
                    {
                        "original_index": o_pos,
                        "variant_index": None,
                        "shift": None,
                        "token": orig_tokens[o_pos],
                        "status": "deleted",
                    }
                )
        elif tag == "insert":
            for v_pos in range(j1, j2):
                changed_tokens.append(
                    {
                        "change": "insertion",
                        "original_index": None,
                        "variant_index": v_pos,
                        "original_token": None,
                        "variant_token": var_tokens[v_pos],
                    }
                )
                position_shifts.append(
                    {
                        "original_index": None,
                        "variant_index": v_pos,
                        "shift": None,
                        "token": var_tokens[v_pos],
                        "status": "inserted",
                    }
                )

    return changed_tokens, position_shifts


def _validate_position_alignment(
    alignment: Any,
    orig_len: int,
    var_len: int,
) -> list[list[int]]:
    if not isinstance(alignment, list) or not alignment:
        raise ValueError(
            "position_alignment must be a non-empty list of [original_pos, variant_pos] pairs."
        )
    validated: list[list[int]] = []
    for pair in alignment:
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            raise ValueError(f"Invalid alignment entry {pair!r}; expected [orig_pos, var_pos].")
        o_pos, v_pos = int(pair[0]), int(pair[1])
        if o_pos < 0 or o_pos >= orig_len:
            raise ValueError(f"Alignment original_pos {o_pos} out of bounds [0, {orig_len}).")
        if v_pos < 0 or v_pos >= var_len:
            raise ValueError(f"Alignment variant_pos {v_pos} out of bounds [0, {var_len}).")
        validated.append([o_pos, v_pos])
    return validated


def compare_variants(params: dict[str, Any], ctx: Any) -> dict[str, Any]:
    """S08-R05: Compare deletion, substitution, and insertion prompt variants on a fixed candidate order."""
    ctx.check()
    ctx.progress(0.1, "Preparing prompt variants and candidate order")

    model_path = str(params.get("model", ""))
    config, weights = _load_model_lazy(model_path, ctx)
    dims = _infer_model_dims(config, weights)
    vocab_size = dims["vocab_size"]
    from .real import tokenizer
    codec = tokenizer(model_path) if config.get("family") == "pythia" else None
    explicit_vocab = params.get("vocab")

    use_channel = bool(params.get("use_channel_fixture", "original_text" not in params and "original_ids" not in params))
    if use_channel:
        channel = common.fixture("CHANNEL")
        orig_text = channel[0]["text"]
        variants_spec = params.get("variants") or [
            {
                "name": "channel_swap_B",
                "edit_type": "substitution",
                "text": channel[1]["text"],
            }
        ]
        candidate_order = params.get("candidate_order", [" 3", " 7"])
    else:
        orig_text = params.get("original_text")
        variants_spec = params.get("variants")
        if not isinstance(variants_spec, list) or not variants_spec:
            raise ValueError("'variants' must be a non-empty list.")
        candidate_order = params.get("candidate_order", [" 3", " 7"])

    if not isinstance(candidate_order, list) or len(candidate_order) < 2:
        raise ValueError("'candidate_order' must contain at least two candidates in fixed order.")

    synthetic = use_channel and codec is None
    if synthetic:
        if params.get("variants") or params.get("original_ids"):
            raise ValueError("Synthetic CHANNEL uses fixed inputs. Use explicit ID mode for custom edits.")
        explicit_vocab = {" 3": 3, " 7": 7}
        orig_ids = list(_SYNTHETIC_CHANNEL[0])
        orig_tokens = [str(x) for x in orig_ids]
        variants_spec[0]["token_ids"] = list(_SYNTHETIC_CHANNEL[1])
        tokenizer_mode = "synthetic_id_fixture"
    elif "original_ids" in params and params["original_ids"] is not None:
        orig_ids = [int(x) for x in params["original_ids"]]
        orig_tokens: list[Any] = [str(x) for x in orig_ids]
        tokenizer_mode = "explicit_ids"
    else:
        if not isinstance(orig_text, str) or not orig_text:
            raise ValueError("Provide 'original_text' or 'original_ids'.")
        orig_tokens, orig_ids = _encode_text(orig_text, codec)
        tokenizer_mode = "model_tokenizer"

    if codec is not None:
        explicit_vocab = {c: codec.encode(c, add_special_tokens=False).ids
                          for c in candidate_order if isinstance(c, str)}
    elif not synthetic and "candidate_order" not in params:
        candidate_order = [3, 7]

    def check_inputs(ids):
        if not ids or len(ids) > dims["max_seq_len"] or any(i < 0 or i >= vocab_size for i in ids):
            raise ValueError("Variant token IDs or sequence length outside model limits.")
        common.guard(128 * vocab_size * len(ids) + 16 * dims["num_query_heads"] * len(ids)**2, ctx.memory)

    check_inputs(orig_ids)
    orig_scores = _score_candidates_with_model(
        weights, config, orig_ids, candidate_order, vocab_size, explicit_vocab
    )
    compare_positions = bool(params.get("compare_positions", False))
    orig_full_logits = _forward_lazy(weights, orig_ids, config) if compare_positions else None

    variant_results: list[dict[str, Any]] = []
    for idx, var in enumerate(variants_spec):
        ctx.check()
        ctx.progress(0.2 + 0.7 * (idx / max(1, len(variants_spec))), f"Evaluating variant {idx}")
        if not isinstance(var, dict):
            raise ValueError(f"Variant {idx} must be a dict.")
        v_name = str(var.get("name", f"variant_{idx}"))
        edit_type = str(var.get("edit_type", "substitution"))
        if edit_type not in ("substitution", "deletion", "insertion", "swap", "custom"):
            raise ValueError(f"Unsupported variant edit_type: {edit_type!r}")

        if var.get("token_ids") is not None:
            var_ids = [int(x) for x in var["token_ids"]]
            var_tokens: list[Any] = [str(x) for x in var_ids]
            var_text = var.get("text")
        else:
            var_text = var.get("text")
            if not isinstance(var_text, str) or not var_text:
                raise ValueError(f"Variant {v_name!r} requires 'text' or 'token_ids'.")
            var_tokens, var_ids = _encode_text(var_text, codec)

        check_inputs(var_ids)
        changed_tokens, position_shifts = _diff_token_sequences(orig_tokens, var_tokens)
        token_count_delta = len(var_ids) - len(orig_ids)
        position_shifted = token_count_delta != 0

        var_compare_positions = bool(var.get("compare_positions", compare_positions))
        raw_alignment = var.get("position_alignment", params.get("position_alignment"))
        aligned_position_deltas: list[dict[str, Any]] | None = None
        position_comparison_status = "not_requested"

        if position_shifted:
            if raw_alignment is not None:
                valid_pairs = _validate_position_alignment(raw_alignment, len(orig_ids), len(var_ids))
                position_comparison_status = "aligned"
                if var_compare_positions:
                    o_logits = orig_full_logits or _forward_lazy(weights, orig_ids, config)
                    v_logits = _forward_lazy(weights, var_ids, config)
                    aligned_position_deltas = []
                    for o_pos, v_pos in valid_pairs:
                        diff_l2 = math.sqrt(
                            sum((a - b) ** 2 for a, b in zip(v_logits[v_pos], o_logits[o_pos]))
                        )
                        aligned_position_deltas.append(
                            {
                                "original_position": o_pos,
                                "variant_position": v_pos,
                                "logit_l2_delta": diff_l2,
                            }
                        )
            else:
                position_comparison_status = "alignment_required"
                if var_compare_positions:
                    raise ValueError(
                        f"Variant {v_name!r} changed token count by {token_count_delta} "
                        f"({len(orig_ids)} -> {len(var_ids)}); a valid position_alignment is required "
                        f"for position comparisons."
                    )
        elif var_compare_positions:
            o_logits = orig_full_logits or _forward_lazy(weights, orig_ids, config)
            v_logits = _forward_lazy(weights, var_ids, config)
            position_comparison_status = "exact_index_aligned"
            aligned_position_deltas = [
                {
                    "original_position": pos,
                    "variant_position": pos,
                    "logit_l2_delta": math.sqrt(
                        sum((a - b) ** 2 for a, b in zip(v_logits[pos], o_logits[pos]))
                    ),
                }
                for pos in range(len(orig_ids))
            ]

        var_scores = _score_candidates_with_model(
            weights, config, var_ids, candidate_order, vocab_size, explicit_vocab
        )
        candidate_deltas = []
        for o_c, v_c in zip(orig_scores["candidates"], var_scores["candidates"]):
            candidate_deltas.append(
                {
                    "candidate": o_c["candidate"],
                    "delta_log_prob": v_c["log_prob"] - o_c["log_prob"],
                    "delta_rank": v_c["first_token_rank"] - o_c["first_token_rank"],
                    "delta_first_token_logit": v_c["first_token_logit"] - o_c["first_token_logit"],
                }
            )

        delta_log_prob_margin = (
            var_scores["log_prob_margin"] - orig_scores["log_prob_margin"]
            if var_scores["log_prob_margin"] is not None and orig_scores["log_prob_margin"] is not None
            else None
        )
        delta_logit_margin = (
            var_scores["logit_margin"] - orig_scores["logit_margin"]
            if var_scores["logit_margin"] is not None and orig_scores["logit_margin"] is not None
            else None
        )

        variant_results.append(
            {
                "name": v_name,
                "edit_type": edit_type,
                "text": var_text,
                "token_ids": var_ids,
                "token_count": len(var_ids),
                "token_count_delta": token_count_delta,
                "position_shifted": position_shifted,
                "position_shifts": position_shifts,
                "position_comparison_status": position_comparison_status,
                "aligned_position_deltas": aligned_position_deltas,
                "changed_tokens": changed_tokens,
                "scores": var_scores,
                "candidate_deltas": candidate_deltas,
                "delta_log_prob_margin": delta_log_prob_margin,
                "delta_logit_margin": delta_logit_margin,
            }
        )

    result = {
        "schema": "DEEPTRAINER.behavioural_comparison/1.0",
        "model": model_path or "TINY",
        "tokenizer_mode": tokenizer_mode,
        "evidence": ("Synthetic ID substitution only. CHANNEL text is an annotation. "
                     "TINY has no text tokenizer or language evidence." if synthetic else
                     "Measured using model tokenization" if codec is not None and tokenizer_mode == "model_tokenizer"
                     else "Measured using supplied IDs"),
        "candidate_order": list(candidate_order),
        "original": {
            "text": orig_text,
            "token_ids": orig_ids,
            "token_count": len(orig_ids),
            "scores": orig_scores,
        },
        "variants": variant_results,
    }
    artifact = _write_work_json(ctx, "behavioural_variants.json", result)
    result["artifact"] = artifact
    ctx.progress(1.0, "Behavioural variant comparison complete")
    return result


def study_distance(params: dict[str, Any], ctx: Any) -> dict[str, Any]:
    """S08-R06: Vary distance, distractors, and retrieval position on a fixed target with uncertainty and window accounting."""
    ctx.check()
    ctx.progress(0.05, "Validating distance study plan")

    distances = [int(d) for d in params.get("distances", [4, 12, 24])]
    positions = list(params.get("positions", ["early", "late"]))
    distractors = [int(d) for d in params.get("distractors", [1])]
    repeats = int(params.get("repeats", 2))
    window_size = int(params.get("window_size", 16))
    target = params.get("target", " 3")
    alternative = params.get("alternative", " 7")
    seed = int(params.get("seed", 7))
    model_path = str(params.get("model", ""))

    if not distances or any(d <= 0 for d in distances):
        raise ValueError("distances must be a non-empty list of positive integers.")
    if not positions:
        raise ValueError("positions must be a non-empty list.")
    if not distractors or any(d < 0 for d in distractors):
        raise ValueError("distractors must be a non-empty list of non-negative integers.")
    if repeats <= 0:
        raise ValueError("repeats must be > 0.")
    if window_size <= 0:
        raise ValueError("window_size must be > 0.")

    config, weights = _load_model_lazy(model_path, ctx)
    dims = _infer_model_dims(config, weights)
    vocab_size = dims["vocab_size"]
    max_model_len = dims["max_seq_len"]
    effective_window = min(window_size, max_model_len)
    rng = random.Random(seed)

    total_planned = len(distances) * len(positions) * len(distractors) * repeats
    trials: list[dict[str, Any]] = []
    by_condition_buckets: dict[str, list[dict[str, Any]]] = {}

    if config.get("family") == "pythia":
        from .real import tokenizer
        codec = tokenizer(model_path)
        token_map = {v: codec.encode(v, add_special_tokens=False).ids for v in [target, alternative]
                     if isinstance(v, str)}
    else:
        token_map = {" 3": 3, " 7": 7}
    target_ids = _encode_candidate(target, vocab_size, token_map)
    alternative_ids = _encode_candidate(alternative, vocab_size, token_map)
    if len(target_ids) != 1 or len(alternative_ids) != 1 or target_ids == alternative_ids:
        raise ValueError("Distance trials require two distinct single-token targets.")
    target_id, alt_id = target_ids[0], alternative_ids[0]
    common.guard(4096 * total_planned, ctx.memory)
    candidate_order = [target, alternative]

    trial_idx = 0
    for dist in distances:
        for pos in positions:
            for distractor_count in distractors:
                cond_key = f"distance={dist}|position={pos}|distractors={distractor_count}"
                by_condition_buckets.setdefault(cond_key, [])
                for rep in range(repeats):
                    ctx.check()
                    ctx.progress(
                        0.1 + 0.8 * (trial_idx / max(1, total_planned)),
                        f"Running distance trial {trial_idx + 1}/{total_planned}",
                    )
                    # Determine required context span for this condition
                    pos_overhead = 2 if str(pos) == "late" else (int(pos) if isinstance(pos, int) else 0)
                    required_span = dist + distractor_count + pos_overhead + 2

                    if required_span > effective_window:
                        trial = {
                            "trial_id": trial_idx,
                            "condition_key": cond_key,
                            "distance": dist,
                            "position": pos,
                            "distractors": distractor_count,
                            "repeat": rep,
                            "required_span": required_span,
                            "window_size": effective_window,
                            "target": target,
                            "alternative": alternative,
                            "outcome": "out_of_window",
                            "correct": None,
                            "margin": None,
                            "reason": (
                                f"required_span ({required_span}) exceeds effective_window ({effective_window})"
                            ),
                        }
                    else:
                        # Construct deterministic token sequence of length required_span
                        filler_pool = [
                            t for t in range(1, vocab_size) if t not in (target_id, alt_id)
                        ] or [1]
                        seq = [rng.choice(filler_pool) for _ in range(required_span)]
                        if str(pos) == "early":
                            target_loc = 0
                        elif str(pos) == "late":
                            target_loc = max(0, required_span - dist - 1)
                        elif isinstance(pos, int):
                            target_loc = min(max(0, pos), required_span - 1)
                        else:
                            target_loc = max(0, (required_span - dist) // 2)
                        seq[target_loc] = target_id
                        for d_i in range(distractor_count):
                            d_loc = (target_loc + 1 + d_i) % required_span
                            if d_loc != target_loc:
                                seq[d_loc] = alt_id
                        try:
                            scored = _score_candidates_with_model(
                                weights, config, seq, candidate_order, vocab_size, token_map
                            )
                            margin = scored["primary_margin"]
                            is_correct = bool(margin is not None and margin > 0.0)
                            outcome = "correct" if is_correct else "wrong_answer"
                            trial = {
                                "trial_id": trial_idx,
                                "condition_key": cond_key,
                                "distance": dist,
                                "position": pos,
                                "distractors": distractor_count,
                                "repeat": rep,
                                "required_span": required_span,
                                "window_size": effective_window,
                                "target": target,
                                "alternative": alternative,
                                "outcome": outcome,
                                "correct": is_correct,
                                "margin": margin,
                                "reason": None,
                            }
                        except Exception as exc:  # noqa: BLE001
                            trial = {
                                "trial_id": trial_idx,
                                "condition_key": cond_key,
                                "distance": dist,
                                "position": pos,
                                "distractors": distractor_count,
                                "repeat": rep,
                                "required_span": required_span,
                                "window_size": effective_window,
                                "target": target,
                                "alternative": alternative,
                                "outcome": "error",
                                "correct": None,
                                "margin": None,
                                "reason": str(exc),
                            }

                    trials.append(trial)
                    by_condition_buckets[cond_key].append(trial)
                    trial_idx += 1

    by_condition: list[dict[str, Any]] = []
    category_counts = {"correct": 0, "wrong_answer": 0, "out_of_window": 0, "error": 0}
    for cond_key, items in by_condition_buckets.items():
        c_correct = sum(1 for t in items if t["outcome"] == "correct")
        c_wrong = sum(1 for t in items if t["outcome"] == "wrong_answer")
        c_oow = sum(1 for t in items if t["outcome"] == "out_of_window")
        c_err = sum(1 for t in items if t["outcome"] == "error")
        category_counts["correct"] += c_correct
        category_counts["wrong_answer"] += c_wrong
        category_counts["out_of_window"] += c_oow
        category_counts["error"] += c_err

        in_window = c_correct + c_wrong
        margins = [t["margin"] for t in items if t["margin"] is not None]
        mean_margin = statistics.fmean(margins) if margins else None
        sd_margin = statistics.stdev(margins) if len(margins) >= 2 else (0.0 if len(margins) == 1 else None)
        se_margin = (sd_margin / math.sqrt(len(margins))) if (sd_margin is not None and len(margins) >= 2) else None
        margin_ci95 = (
            [mean_margin - _Z_95 * se_margin, mean_margin + _Z_95 * se_margin]
            if (mean_margin is not None and se_margin is not None)
            else None
        )

        by_condition.append(
            {
                "condition_key": cond_key,
                "distance": items[0]["distance"],
                "position": items[0]["position"],
                "distractors": items[0]["distractors"],
                "denominator_total": len(items),
                "denominator_in_window": in_window,
                "counts": {
                    "correct": c_correct,
                    "wrong_answer": c_wrong,
                    "out_of_window": c_oow,
                    "error": c_err,
                },
                "accuracy_in_window": (c_correct / in_window) if in_window > 0 else None,
                "accuracy_ci95": _wilson_ci95(c_correct, in_window),
                "margin_mean": mean_margin,
                "margin_sd": sd_margin,
                "margin_se": se_margin,
                "margin_ci95": margin_ci95,
            }
        )

    result = {
        "schema": "DEEPTRAINER.distance_study/1.0",
        "model": model_path or "TINY",
        "evidence": "Synthetic token sequence with random filler. This does not measure text retrieval.",
        "candidate_ids": [target_id, alt_id],
        "fixed_target": target,
        "fixed_alternative": alternative,
        "window_size": effective_window,
        "seed": seed,
        "total_planned": total_planned,
        "total_accounted": len(trials),
        "category_counts": category_counts,
        "by_condition": by_condition,
        "trials": trials,
    }
    artifact = _write_work_json(ctx, "distance_study.json", result)
    result["artifact"] = artifact
    ctx.progress(1.0, "Distance and distractor study complete")
    return result


def context_study_report(params: dict[str, Any], ctx: Any) -> dict[str, Any]:
    """S08-R07: Produce and export a ContextStudy distinguishing attention, behavioural sensitivity, and causal dependence."""
    ctx.check()
    ctx.progress(0.1, "Assembling ContextStudy evidence layers")

    fixture_name = str(params.get("fixture", "ROUTE"))
    include_experimental = bool(params.get("include_experimental", True))
    behavioural_evidence = params.get("behavioural_evidence")
    export_filename = str(params.get("export_filename", "context_study.json"))
    if "/" in export_filename or "\\" in export_filename or export_filename.startswith("."):
        raise ValueError("export_filename must be a simple filename under ctx.work.")

    if fixture_name == "ROUTE":
        route = common.fixture("ROUTE")
        head_a = [float(x) for x in route["head_A"]]
        head_b = [float(x) for x in route["head_B"]]
        proj = route["output_projection"]
        attn = [float(x) for x in route["distractor_attention"]]
        cands = list(route["ordered_candidates"])

        def _margin(vec: list[float]) -> float:
            l0 = sum(vec[i] * float(proj[i][0]) for i in range(len(vec)))
            l1 = sum(vec[i] * float(proj[i][1]) for i in range(len(vec)))
            return l0 - l1

        m_a = _margin(head_a)
        m_b = _margin(head_b)
        denom = m_a - m_b

        components: list[dict[str, Any]] = []
        controls = {
            "identity": {
                "description": "Patch recipient B head into B",
                "margin": m_b,
                "raw_change": 0.0,
                "recovery": 0.0,
            },
            "reverse": {
                "description": "Patch B head 0 into A",
                "margin": _margin([head_b[0], head_a[1]]),
                "raw_change": _margin([head_b[0], head_a[1]]) - m_a,
                "recovery": (_margin([head_b[0], head_a[1]]) - m_a) / (m_b - m_a),
            },
        }

        for h_idx in range(len(head_a)):
            patched = list(head_b)
            patched[h_idx] = head_a[h_idx]
            m_patch = _margin(patched)
            raw_change = m_patch - m_b
            recovery = (raw_change / denom) if abs(denom) > 1e-6 else None

            if not include_experimental:
                exp_dep = None
                causal_label = "attention_only_not_causal"
                is_causal = False
                rationale = (
                    "Only observational attention weight is available; "
                    "a heatmap alone cannot establish causal dependence."
                )
            elif abs(raw_change) > 1e-6:
                exp_dep = {
                    "measured": True,
                    "intervention": f"patch_A_head_{h_idx}_into_B",
                    "recipient_margin": m_b,
                    "donor_margin": m_a,
                    "patched_margin": m_patch,
                    "raw_change": raw_change,
                    "recovery": recovery,
                    "controls_checked": ["identity", "reverse"],
                }
                causal_label = "experimentally_supported_causal_source"
                is_causal = True
                rationale = (
                    f"Patching head {h_idx} shifts margin by {raw_change} "
                    f"(recovery {recovery}) relative to identity control (0.0)."
                )
            else:
                exp_dep = {
                    "measured": True,
                    "intervention": f"patch_A_head_{h_idx}_into_B",
                    "recipient_margin": m_b,
                    "donor_margin": m_a,
                    "patched_margin": m_patch,
                    "raw_change": raw_change,
                    "recovery": recovery,
                    "controls_checked": ["identity", "reverse"],
                }
                causal_label = (
                    "high_attention_non_causal_distractor"
                    if attn[h_idx] >= 0.5
                    else "non_causal_zero_effect"
                )
                is_causal = False
                rationale = (
                    f"Head {h_idx} carries attention weight {attn[h_idx]} "
                    f"but produces zero experimental output effect (raw_change=0.0)."
                )

            components.append(
                {
                    "component_id": f"head_{h_idx}",
                    "attention_weight": {
                        "value": attn[h_idx],
                        "evidence_type": "observational_attention",
                        "establishes_causality": False,
                    },
                    "behavioural_sensitivity": behavioural_evidence,
                    "experimental_dependence": exp_dep,
                    "classification": causal_label,
                    "is_causal_source": is_causal,
                    "rationale": rationale,
                    "evidence_links": [f"route.head_{h_idx}", "controls.identity", "controls.reverse"],
                }
            )

        conclusions = [
            {
                "component_id": c["component_id"],
                "claim": c["classification"],
                "is_causal_source": c["is_causal_source"],
                "attention_weight": c["attention_weight"]["value"],
                "experimental_effect": (
                    c["experimental_dependence"]["raw_change"]
                    if c["experimental_dependence"] is not None
                    else None
                ),
                "controls": ["identity", "reverse"],
                "evidence_links": c["evidence_links"],
            }
            for c in components
        ]

        study_payload = {
            "schema": "DEEPTRAINER.context_study/1.0",
            "source_identities": {"fixture": "ROUTE", "ordered_candidates": cands},
            "epistemic_separation": {
                "attention_weight": "Observational probability mass; never sufficient alone to claim causality.",
                "behavioural_sensitivity": "Input-perturbation response on fixed target.",
                "experimental_dependence": "Internal causal intervention effect verified against controls.",
                "heatmap_alone_establishes_causality": False,
            },
            "include_experimental": include_experimental,
            "controls": controls,
            "components": components,
            "conclusions": conclusions,
            "missing_observations": (
                ["behavioural_sensitivity"]
                if behavioural_evidence is None
                else []
            )
            + ([] if include_experimental else ["experimental_dependence"]),
        }
    else:
        custom_components = params.get("components")
        if not isinstance(custom_components, list) or not custom_components:
            raise ValueError("Provide fixture='ROUTE' or a non-empty 'components' list.")
        components = []
        for idx, item in enumerate(custom_components):
            attn_val = item.get("attention_weight")
            beh_val = item.get("behavioural_sensitivity")
            exp_val = item.get("experimental_dependence")
            has_exp = isinstance(exp_val, dict) and exp_val.get("raw_change") is not None
            is_causal = bool(has_exp and abs(float(exp_val["raw_change"])) > 1e-6)
            if not has_exp:
                label = "attention_only_not_causal"
            elif is_causal:
                label = "experimentally_supported_causal_source"
            else:
                label = "non_causal_zero_effect"
            components.append(
                {
                    "component_id": str(item.get("component_id", f"comp_{idx}")),
                    "attention_weight": {
                        "value": attn_val,
                        "evidence_type": "observational_attention",
                        "establishes_causality": False,
                    },
                    "behavioural_sensitivity": beh_val,
                    "experimental_dependence": exp_val,
                    "classification": label,
                    "is_causal_source": is_causal,
                    "evidence_links": list(item.get("evidence_links", [])),
                }
            )
        study_payload = {
            "schema": "DEEPTRAINER.context_study/1.0",
            "source_identities": {"fixture": fixture_name},
            "epistemic_separation": {
                "attention_weight": "Observational probability mass; never sufficient alone to claim causality.",
                "behavioural_sensitivity": "Input-perturbation response on fixed target.",
                "experimental_dependence": "Internal causal intervention effect verified against controls.",
                "heatmap_alone_establishes_causality": False,
            },
            "include_experimental": include_experimental,
            "controls": params.get("controls", {}),
            "components": components,
            "conclusions": [
                {
                    "component_id": c["component_id"],
                    "claim": c["classification"],
                    "is_causal_source": c["is_causal_source"],
                    "evidence_links": c["evidence_links"],
                }
                for c in components
            ],
            "missing_observations": [],
        }

    study_payload["report_digest"] = common.digest(study_payload)
    artifact = _write_work_json(ctx, export_filename, study_payload)
    study_payload["artifact"] = artifact
    ctx.progress(1.0, "ContextStudy report exported")
    return study_payload


OPERATIONS: dict[str, Any] = {
    "inspect_attention": inspect_attention,
    "align_prediction": align_prediction,
    "search_context": search_context,
    "trace_cache": trace_cache,
    "compare_variants": compare_variants,
    "study_distance": study_distance,
    "context_study_report": context_study_report,
}

EXAMPLES: dict[str, dict[str, Any]] = {
    "inspect_attention": {
        "source": "fixture",
        "fixture": "ATTENTION",
        "aggregation": "none",
        "causal": True,
        "missing_rows": [],
    },
    "align_prediction": {
        "input_ids": [1, 3, 7],
        "left_crop": 0,
        "output_index": 0,
        "run_model": True,
        "model": "",
    },
    "search_context": {
        "segments": [
            {"text": "Guitar: channel 3.", "source_type": "prompt_turn", "turn_index": 0},
            {"text": "Microphone: channel 7.", "source_type": "prompt_turn", "turn_index": 1},
            {"text": "Guitar: channel"},
        ],
        "query_text": "Guitar",
        "case_sensitive": False,
    },
    "trace_cache": {
        "total_positions": 6,
        "window_size": 4,
        "layers": 2,
        "num_query_heads": 4,
        "num_kv_heads": 2,
        "head_dim": 4,
        "dtype_bytes": 4,
        "supports_eviction_events": True,
    },
    "compare_variants": {
        "use_channel_fixture": True,
        "candidate_order": [" 3", " 7"],
        "model": "",
    },
    "study_distance": {
        "distances": [2, 4, 8],
        "positions": ["early", "late"],
        "distractors": [1],
        "repeats": 2,
        "window_size": 8,
        "target": " 3",
        "alternative": " 7",
        "seed": 7,
        "model": "",
    },
    "context_study_report": {
        "fixture": "ROUTE",
        "include_experimental": True,
        "export_filename": "context_study.json",
    },
}
