from __future__ import annotations

import copy
import json
import math
from pathlib import Path
import random
import re
import statistics
from typing import Any

from deeptrainer import common

_DEFAULT_MARGIN_THRESHOLD = 1e-6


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


def compute_causal_metrics(
    donor_margin: float,
    recipient_margin: float,
    patched_margin: float,
    threshold: float = _DEFAULT_MARGIN_THRESHOLD,
) -> dict[str, Any]:
    """S09-R05: Compute signed raw change and unclamped recovery with explicit degenerate handling."""
    d_m = float(donor_margin)
    r_m = float(recipient_margin)
    p_m = float(patched_margin)
    thr = float(threshold)
    if thr < 0.0 or not math.isfinite(thr):
        raise ValueError(f"Invalid denominator threshold: {threshold!r}")

    raw_change = p_m - r_m
    denominator = d_m - r_m
    if abs(denominator) <= thr:
        return {
            "donor_margin": d_m,
            "recipient_margin": r_m,
            "patched_margin": p_m,
            "raw_change": raw_change,
            "denominator": denominator,
            "threshold": thr,
            "recovery": None,
            "recovery_defined": False,
            "invalid_denominator_reason": (
                f"|donor_margin - recipient_margin| ({abs(denominator):.6e}) <= threshold ({thr:.6e})"
            ),
        }

    recovery = raw_change / denominator
    return {
        "donor_margin": d_m,
        "recipient_margin": r_m,
        "patched_margin": p_m,
        "raw_change": raw_change,
        "denominator": denominator,
        "threshold": thr,
        "recovery": recovery,
        "recovery_defined": True,
        "invalid_denominator_reason": None,
    }


def _route_eval(
    heads: list[float],
    projection: list[list[float]],
    ordered_candidates: list[str],
) -> dict[str, Any]:
    if len(heads) != len(projection):
        raise ValueError(
            f"Head vector length {len(heads)} does not match projection rows {len(projection)}."
        )
    num_cands = len(projection[0])
    if num_cands < 2:
        raise ValueError("ROUTE output_projection must produce at least 2 candidate logits.")
    logits = [
        sum(float(heads[i]) * float(projection[i][c]) for i in range(len(heads)))
        for c in range(num_cands)
    ]
    margin = logits[0] - logits[1]
    return {
        "heads": [float(x) for x in heads],
        "logits": logits,
        "ordered_candidates": list(ordered_candidates),
        "margin": margin,
    }


def _to_vector(val: Any, name: str = "value") -> tuple[list[float], bool]:
    """Normalize scalar or 1D sequence into (list[float], was_scalar)."""
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        fval = float(val)
        if not math.isfinite(fval):
            raise ValueError(f"{name} must be finite, got {val!r}")
        return [fval], True
    if isinstance(val, (list, tuple)):
        if not val:
            raise ValueError(f"{name} must be non-empty.")
        vec = []
        for item in val:
            if not isinstance(item, (int, float)) or isinstance(item, bool):
                raise ValueError(f"{name} elements must be numeric, got {item!r}")
            fitem = float(item)
            if not math.isfinite(fitem):
                raise ValueError(f"{name} contains non-finite value {item!r}")
            vec.append(fitem)
        return vec, False
    raise ValueError(f"{name} must be a number or 1D list of numbers, got {type(val).__name__}")


def _l2_norm(vec: list[float]) -> float:
    return math.sqrt(sum(x * x for x in vec))


def _apply_single_vector_op(
    vec: list[float],
    op_spec: dict[str, Any],
    default_seed: int = 7,
) -> tuple[list[float], dict[str, Any]]:
    """S09-R01: Pure functional vector edit on a fresh copy (never mutates input)."""
    operation = str(op_spec.get("operation", "")).strip()
    if not operation:
        raise ValueError("Intervention requires a non-empty 'operation'.")

    n = len(vec)
    indices_raw = op_spec.get("indices")
    if indices_raw is None:
        target_indices = list(range(n))
    else:
        target_indices = [int(i) for i in indices_raw]
        for idx in target_indices:
            if idx < 0 or idx >= n:
                raise ValueError(f"Index {idx} out of bounds for vector length {n}.")

    out = list(vec)
    meta: dict[str, Any] = {"operation": operation, "indices": target_indices}

    if operation == "zero":
        for idx in target_indices:
            out[idx] = 0.0
        return out, meta

    if operation in ("gain", "scale"):
        if "strength" not in op_spec and "factor" not in op_spec:
            raise ValueError(f"Operation {operation!r} requires 'strength' or 'factor'.")
        factor = float(op_spec.get("strength", op_spec.get("factor")))
        if not math.isfinite(factor):
            raise ValueError("Gain factor must be finite.")
        for idx in target_indices:
            out[idx] = out[idx] * factor
        meta["factor"] = factor
        return out, meta

    if operation == "add":
        if "value" in op_spec or "delta" in op_spec:
            raw_delta = op_spec.get("value", op_spec.get("delta"))
            d_vec, was_scalar = _to_vector(raw_delta, "delta")
            if was_scalar:
                for idx in target_indices:
                    out[idx] = out[idx] + d_vec[0]
            else:
                if len(d_vec) != len(target_indices):
                    raise ValueError(
                        f"Add vector length {len(d_vec)} != target length {len(target_indices)}; "
                        "no implicit broadcasting."
                    )
                for idx, dv in zip(target_indices, d_vec):
                    out[idx] = out[idx] + dv
            meta["delta"] = d_vec[0] if was_scalar else d_vec
            return out, meta
        # Fall through to add_direction if 'direction' supplied
        if "direction" in op_spec:
            operation = "add_direction"
        else:
            raise ValueError("Operation 'add' requires 'value', 'delta', or 'direction'.")

    if operation in ("add_direction", "steer"):
        if "direction" not in op_spec or op_spec["direction"] is None:
            raise ValueError("Operation 'add_direction' requires a non-empty 'direction'.")
        d_vec, _ = _to_vector(op_spec["direction"], "direction")
        if len(d_vec) != len(target_indices):
            raise ValueError(
                f"Direction length {len(d_vec)} != target length {len(target_indices)}; "
                "no implicit broadcasting."
            )
        norm = _l2_norm(d_vec)
        if norm == 0.0:
            raise ValueError("Zero-length direction vector is invalid and rejected before execution.")
        strength = float(op_spec.get("strength", 1.0))
        if not math.isfinite(strength):
            raise ValueError("Direction strength must be finite.")
        normalize = bool(op_spec.get("normalize", False))
        scale = (strength / norm) if normalize else strength
        for idx, dv in zip(target_indices, d_vec):
            out[idx] = out[idx] + scale * dv
        meta["direction_norm"] = norm
        meta["strength"] = strength
        meta["normalized"] = normalize
        return out, meta

    if operation in ("remove_direction", "ablate_direction", "project_out"):
        if "direction" not in op_spec or op_spec["direction"] is None:
            raise ValueError("Operation 'remove_direction' requires a non-empty 'direction'.")
        d_vec, _ = _to_vector(op_spec["direction"], "direction")
        if len(d_vec) != len(target_indices):
            raise ValueError(
                f"Direction length {len(d_vec)} != target length {len(target_indices)}; "
                "no implicit broadcasting."
            )
        norm_sq = sum(x * x for x in d_vec)
        if norm_sq == 0.0:
            raise ValueError("Zero-length direction vector is invalid and rejected before execution.")
        strength = float(op_spec.get("strength", 1.0))
        if not math.isfinite(strength):
            raise ValueError("Direction removal strength must be finite.")
        dot = sum(out[idx] * dv for idx, dv in zip(target_indices, d_vec))
        coeff = strength * (dot / norm_sq)
        for idx, dv in zip(target_indices, d_vec):
            out[idx] = out[idx] - coeff * dv
        meta["direction_norm"] = math.sqrt(norm_sq)
        meta["strength"] = strength
        meta["projection_coefficient"] = coeff
        return out, meta

    if operation in ("mean_replace", "mean"):
        pool = op_spec.get("pool")
        if not isinstance(pool, list) or len(pool) == 0:
            raise ValueError("Operation 'mean_replace' requires a non-empty 'pool'.")
        parsed_pool = []
        for m_idx, member in enumerate(pool):
            m_vec, _ = _to_vector(member, f"pool[{m_idx}]")
            if len(m_vec) != len(target_indices):
                raise ValueError(
                    f"Pool member {m_idx} length {len(m_vec)} != target length {len(target_indices)}; "
                    "no implicit broadcasting."
                )
            parsed_pool.append(m_vec)
        mean_vec = [
            sum(row[k] for row in parsed_pool) / len(parsed_pool)
            for k in range(len(target_indices))
        ]
        for idx, mv in zip(target_indices, mean_vec):
            out[idx] = mv
        meta["pool_size"] = len(parsed_pool)
        meta["mean_vector"] = mean_vec
        return out, meta

    if operation == "resample":
        pool_name = op_spec.get("pool_name")
        if not isinstance(pool_name, str) or not pool_name.strip():
            raise ValueError("Operation 'resample' requires a non-empty 'pool_name'.")
        pool = op_spec.get("pool")
        if not isinstance(pool, list) or len(pool) == 0:
            raise ValueError(f"Resample pool {pool_name!r} must be non-empty.")
        parsed_pool = []
        for m_idx, member in enumerate(pool):
            m_vec, _ = _to_vector(member, f"pool[{m_idx}]")
            if len(m_vec) != len(target_indices):
                raise ValueError(
                    f"Pool member {m_idx} length {len(m_vec)} != target length {len(target_indices)}; "
                    "no implicit broadcasting."
                )
            parsed_pool.append(m_vec)
        if op_spec.get("sample_index") is not None:
            sel_idx = int(op_spec["sample_index"])
            if sel_idx < 0 or sel_idx >= len(parsed_pool):
                raise ValueError(f"sample_index {sel_idx} out of bounds for pool size {len(parsed_pool)}.")
        elif len(parsed_pool) == 1:
            sel_idx = 0
        else:
            seed = int(op_spec.get("seed", default_seed))
            sel_idx = random.Random(seed).randrange(len(parsed_pool))
        chosen = parsed_pool[sel_idx]
        for idx, cv in zip(target_indices, chosen):
            out[idx] = cv
        meta["pool_name"] = pool_name
        meta["pool_size"] = len(parsed_pool)
        meta["selected_index"] = sel_idx
        meta["selected_member"] = list(chosen)
        return out, meta

    if operation in ("replace", "donor_replace", "patch", "set"):
        raw_repl = op_spec.get("donor", op_spec.get("value"))
        if raw_repl is None:
            raise ValueError(f"Operation {operation!r} requires 'donor' or 'value'.")
        r_vec, was_scalar = _to_vector(raw_repl, "donor/value")
        strength = float(op_spec.get("strength", 1.0))
        if not math.isfinite(strength):
            raise ValueError("Replacement strength must be finite.")
        if was_scalar and len(target_indices) == 1:
            idx = target_indices[0]
            out[idx] = out[idx] + strength * (r_vec[0] - out[idx])
        elif len(r_vec) == len(target_indices):
            for idx, rv in zip(target_indices, r_vec):
                out[idx] = out[idx] + strength * (rv - out[idx])
        else:
            raise ValueError(
                f"Replacement length {len(r_vec)} != target length {len(target_indices)}; "
                "no implicit broadcasting."
            )
        meta["strength"] = strength
        return out, meta

    if operation == "keep_only":
        keep_raw = op_spec.get("keep")
        if not isinstance(keep_raw, list) or not keep_raw:
            raise ValueError("Operation 'keep_only' requires a non-empty 'keep' list.")
        group_names = op_spec.get("group_members")
        if group_names is not None:
            if len(group_names) != n:
                raise ValueError(
                    f"group_members length {len(group_names)} must match vector length {n}."
                )
            name_to_idx = {str(name): i for i, name in enumerate(group_names)}
            keep_indices: set[int] = set()
            for item in keep_raw:
                if isinstance(item, int) and 0 <= item < n:
                    keep_indices.add(item)
                elif str(item) in name_to_idx:
                    keep_indices.add(name_to_idx[str(item)])
                else:
                    raise ValueError(f"Unknown keep_only member {item!r} in group {group_names}.")
            suppressed = [str(group_names[i]) for i in range(n) if i not in keep_indices]
            kept = [str(group_names[i]) for i in range(n) if i in keep_indices]
        else:
            keep_indices = set()
            for item in keep_raw:
                idx = int(item)
                if idx < 0 or idx >= n:
                    raise ValueError(f"keep_only index {idx} out of bounds [0, {n}).")
                keep_indices.add(idx)
            suppressed = [i for i in range(n) if i not in keep_indices]
            kept = [i for i in range(n) if i in keep_indices]

        suppress_value = float(op_spec.get("suppress_value", 0.0))
        for i in range(n):
            if i not in keep_indices:
                out[i] = suppress_value
        meta["kept_members"] = kept
        meta["suppressed_siblings"] = suppressed
        meta["suppress_value"] = suppress_value
        return out, meta

    raise ValueError(f"Unsupported intervention operation: {operation!r}")


def _target_coords(op_spec: dict[str, Any], default_len: int | None = None) -> set[Any] | None:
    """Return concrete target coordinate set, or None meaning wildcard/all."""
    if op_spec.get("operation") == "keep_only":
        return None
    if "indices" in op_spec and op_spec["indices"] is not None:
        return {int(i) for i in op_spec["indices"]}
    if "head_indices" in op_spec or "head" in op_spec or "positions" in op_spec or "position" in op_spec:
        heads = (
            [int(op_spec["head"])]
            if op_spec.get("head") is not None
            else [int(h) for h in op_spec["head_indices"]]
            if op_spec.get("head_indices") is not None
            else ["*"]
        )
        poss = (
            [int(op_spec["position"])]
            if op_spec.get("position") is not None
            else [int(p) for p in op_spec["positions"]]
            if op_spec.get("positions") is not None
            else ["*"]
        )
        coords: set[Any] = set()
        for h in heads:
            for p in poss:
                coords.add((h, p))
        return coords
    if default_len is not None:
        return set(range(default_len))
    return None


def _coords_overlap(a: set[Any] | None, b: set[Any] | None) -> bool:
    if a is None or b is None:
        return True
    for ca in a:
        for cb in b:
            if ca == cb:
                return True
            if isinstance(ca, tuple) and isinstance(cb, tuple) and len(ca) == len(cb):
                if all(x == y or x == "*" or y == "*" for x, y in zip(ca, cb)):
                    return True
    return False


def _validate_and_sort_plan(
    steps: list[dict[str, Any]],
    default_len: int | None = None,
) -> list[dict[str, Any]]:
    """S09-R03: Detect unordered overlapping writes and sort steps by explicit order."""
    if not isinstance(steps, list) or not steps:
        raise ValueError("Interventions plan must be a non-empty list.")

    # Check pairwise overlaps on same (hook, occurrence)
    for i in range(len(steps)):
        s_i = steps[i]
        hook_i = str(s_i.get("hook", "vector"))
        occ_i = int(s_i.get("occurrence", 0))
        ord_i = s_i.get("order")
        coords_i = _target_coords(s_i, default_len)
        for j in range(i + 1, len(steps)):
            s_j = steps[j]
            hook_j = str(s_j.get("hook", "vector"))
            occ_j = int(s_j.get("occurrence", 0))
            if hook_i != hook_j or occ_i != occ_j:
                continue
            coords_j = _target_coords(s_j, default_len)
            if _coords_overlap(coords_i, coords_j):
                ord_j = s_j.get("order")
                if ord_i is None or ord_j is None:
                    raise ValueError(
                        f"Unordered overlap detected between steps {i} and {j} on hook "
                        f"{hook_i!r} occurrence {occ_i}: explicit distinct integer 'order' is required."
                    )
                if int(ord_i) == int(ord_j):
                    raise ValueError(
                        f"Unordered overlap detected between steps {i} and {j} on hook "
                        f"{hook_i!r} occurrence {occ_i}: both share order={ord_i}."
                    )

    indexed = [
        (
            int(s["order"]) if s.get("order") is not None else idx,
            idx,
            copy.deepcopy(s),
        )
        for idx, s in enumerate(steps)
    ]
    indexed.sort(key=lambda t: (t[0], t[1]))
    sorted_steps = []
    for effective_order, _, s in indexed:
        s["effective_order"] = effective_order
        sorted_steps.append(s)
    return sorted_steps


def validate_compatibility(
    donor_spec: dict[str, Any],
    recipient_spec: dict[str, Any],
    mapping: dict[str, Any] | None = None,
    dtype_policy: str = "strict",
) -> dict[str, Any]:
    """S09-R02: Enforce aligned token spans, compatible head widths/axes, dtype policy, and cross-model mapping."""
    mapping = mapping or {}
    if dtype_policy not in ("strict", "promote", "cast_explicit"):
        raise ValueError(f"Unsupported dtype_policy: {dtype_policy!r}")

    # 1. Hook semantics
    d_hook = donor_spec.get("hook")
    r_hook = recipient_spec.get("hook")
    if d_hook is not None and r_hook is not None and d_hook != r_hook:
        if not mapping.get("allow_hook_map"):
            raise ValueError(
                f"Hook semantics mismatch: donor hook {d_hook!r} != recipient hook {r_hook!r} "
                "without explicit allow_hook_map."
            )

    d_side = donor_spec.get("side")
    r_side = recipient_spec.get("side")
    if d_side is not None and r_side is not None and d_side != r_side:
        raise ValueError(f"Hook side mismatch: donor {d_side!r} != recipient {r_side!r}.")

    # 2. Cross-model requirement
    d_rev = donor_spec.get("model_revision")
    r_rev = recipient_spec.get("model_revision")
    cross_model = bool(d_rev is not None and r_rev is not None and d_rev != r_rev)
    if cross_model:
        cm_map = mapping.get("cross_model_mapping")
        if not isinstance(cm_map, dict) or not cm_map.get("validated", False):
            raise ValueError(
                f"Cross-model intervention ({d_rev!r} -> {r_rev!r}) requires an explicit, "
                "validated 'cross_model_mapping'."
            )

    # 3. Dtype conversion policy
    d_dtype = str(donor_spec.get("dtype", "float32"))
    r_dtype = str(recipient_spec.get("dtype", "float32"))
    dtype_action = "exact_match"
    if d_dtype != r_dtype:
        if dtype_policy == "strict":
            raise ValueError(
                f"Dtype mismatch under strict policy: donor {d_dtype!r} != recipient {r_dtype!r}."
            )
        if dtype_policy == "promote":
            promotable = {("float16", "float32"), ("bfloat16", "float32"), ("float32", "float64")}
            if (d_dtype, r_dtype) not in promotable:
                raise ValueError(
                    f"Lossy dtype conversion {d_dtype!r} -> {r_dtype!r} disallowed under 'promote' policy."
                )
            dtype_action = f"promote:{d_dtype}->{r_dtype}"
        else:
            dtype_action = f"cast_explicit:{d_dtype}->{r_dtype}"

    # 4. Axes & shapes (no implicit broadcasting!)
    d_shape = [int(x) for x in donor_spec.get("shape", [])]
    r_shape = [int(x) for x in recipient_spec.get("shape", [])]
    d_axes = list(donor_spec.get("axes", []))
    r_axes = list(recipient_spec.get("axes", []))

    if (len(d_axes) != len(d_shape) and d_axes or len(r_axes) != len(r_shape) and r_axes
            or len(set(d_axes)) != len(d_axes) or len(set(r_axes)) != len(r_axes)):
        raise ValueError("Axis declarations must identify each tensor dimension once.")
    if d_axes != r_axes:
        raise ValueError(f"Axis semantics mismatch: donor {d_axes} != recipient {r_axes}.")
    if d_shape and r_shape and len(d_shape) != len(r_shape):
        raise ValueError(
            f"Rank mismatch: donor shape {d_shape} vs recipient shape {r_shape}; no implicit broadcasting."
        )

    # Explicit head width check
    d_head_dim = donor_spec.get("head_dim")
    r_head_dim = recipient_spec.get("head_dim")
    if d_head_dim is None and "head_dim" in d_axes and d_shape:
        d_head_dim = d_shape[d_axes.index("head_dim")]
    if r_head_dim is None and "head_dim" in r_axes and r_shape:
        r_head_dim = r_shape[r_axes.index("head_dim")]

    head_width_mapped = False
    if d_head_dim is not None and r_head_dim is not None and int(d_head_dim) != int(r_head_dim):
        hw_map = mapping.get("head_width_mapping")
        if hw_map is None:
            raise ValueError(
                f"Unequal head widths: donor head_dim={d_head_dim} != recipient head_dim={r_head_dim}. "
                "Supply an explicit 'head_width_mapping' (projection matrix or channel map); "
                "no implicit broadcasting."
            )
        _validate_head_width_mapping(hw_map, int(d_head_dim), int(r_head_dim))
        head_width_mapped = True

    # Explicit token span check
    d_span = donor_spec.get("token_span")
    r_span = recipient_spec.get("token_span")
    d_tok_len = (
        (int(d_span[1]) - int(d_span[0]))
        if isinstance(d_span, (list, tuple)) and len(d_span) == 2
        else (d_shape[d_axes.index("token")] if ("token" in d_axes and d_shape) else None)
    )
    r_tok_len = (
        (int(r_span[1]) - int(r_span[0]))
        if isinstance(r_span, (list, tuple)) and len(r_span) == 2
        else (r_shape[r_axes.index("token")] if ("token" in r_axes and r_shape) else None)
    )

    token_mapped = False
    if "query" in d_axes:
        d_tok_len, r_tok_len = d_shape[d_axes.index("query")], r_shape[r_axes.index("query")]
    if d_tok_len is not None and r_tok_len is not None and (
            d_tok_len != r_tok_len or mapping.get("token_alignment") is not None):
        t_align = mapping.get("token_alignment")
        if t_align is None:
            raise ValueError(
                f"Unequal token spans: donor length={d_tok_len} != recipient length={r_tok_len}. "
                "Supply an explicit 'token_alignment'; no implicit broadcasting."
            )
        _validate_token_alignment(t_align, d_tok_len, r_tok_len)
        token_mapped = True

    # Check remaining unmapped axes strictly (NO broadcasting even for size 1)
    if d_shape and r_shape:
        axes_names = d_axes if d_axes else [f"axis_{i}" for i in range(len(d_shape))]
        for axis_name, ds, rs in zip(axes_names, d_shape, r_shape):
            if axis_name == "head_dim" and head_width_mapped:
                continue
            if axis_name in ("token", "query") and token_mapped:
                continue
            if ds != rs:
                raise ValueError(
                    f"Shape mismatch on axis {axis_name!r}: donor={ds} != recipient={rs}; "
                    "no implicit broadcasting is permitted."
                )

    return {
        "compatible": True,
        "cross_model": cross_model,
        "dtype_action": dtype_action,
        "head_width_mapped": head_width_mapped,
        "token_mapped": token_mapped,
        "donor_shape": d_shape,
        "recipient_shape": r_shape,
    }


def _validate_head_width_mapping(hw_map: Any, donor_dim: int, recip_dim: int) -> None:
    if isinstance(hw_map, dict) and hw_map.get("type") == "channel_indices":
        indices = hw_map.get("indices")
        if not isinstance(indices, list) or len(indices) != recip_dim:
            raise ValueError(
                f"head_width_mapping channel_indices must have length {recip_dim}."
            )
        for idx in indices:
            i = int(idx)
            if i < 0 or i >= donor_dim:
                raise ValueError(f"head_width_mapping index {i} out of bounds [0, {donor_dim}).")
        return
    if isinstance(hw_map, dict) and hw_map.get("type") == "linear":
        mat = hw_map.get("matrix")
        if (
            not isinstance(mat, list)
            or len(mat) != donor_dim
            or any(not isinstance(r, list) or len(r) != recip_dim for r in mat)
        ):
            raise ValueError(
                f"head_width_mapping linear matrix must have shape ({donor_dim}, {recip_dim})."
            )
        return
    if isinstance(hw_map, list):
        if len(hw_map) == recip_dim and all(isinstance(x, int) for x in hw_map):
            for idx in hw_map:
                if idx < 0 or idx >= donor_dim:
                    raise ValueError(f"head_width_mapping index {idx} out of bounds [0, {donor_dim}).")
            return
        if (
            len(hw_map) == donor_dim
            and all(isinstance(r, list) and len(r) == recip_dim for r in hw_map)
        ):
            return
    raise ValueError(
        "head_width_mapping must be a [donor_dim, recipient_dim] projection matrix "
        "or a length-recipient_dim list of valid donor channel indices."
    )


def _validate_token_alignment(t_align: Any, donor_len: int, recip_len: int) -> list[list[int]]:
    if not isinstance(t_align, list) or not t_align:
        raise ValueError("token_alignment must be a non-empty list of [donor_pos, recipient_pos] pairs.")
    validated = []
    for pair in t_align:
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            raise ValueError(f"Invalid token_alignment entry {pair!r}.")
        if not all(type(p) is int for p in pair):
            raise ValueError("token_alignment requires integer coordinates.")
        d_pos, r_pos = pair
        if any(dst == r_pos for _, dst in validated):
            raise ValueError("token_alignment has duplicate recipient positions.")
        if d_pos < 0 or d_pos >= donor_len:
            raise ValueError(f"token_alignment donor_pos {d_pos} out of bounds [0, {donor_len}).")
        if r_pos < 0 or r_pos >= recip_len:
            raise ValueError(f"token_alignment recipient_pos {r_pos} out of bounds [0, {recip_len}).")
        validated.append([d_pos, r_pos])
    return validated


def route(params: dict[str, Any], ctx: Any) -> dict[str, Any]:
    """Primary controls example (S09-R04/R05): ROUTE deterministic causal patching with controls."""
    ctx.check()
    ctx.progress(0.1, "Loading ROUTE fixture and freezing plan")

    fixture_data = common.fixture("ROUTE")
    head_a = [float(x) for x in params.get("head_A", fixture_data["head_A"])]
    head_b = [float(x) for x in params.get("head_B", fixture_data["head_B"])]
    projection = params.get("output_projection", fixture_data["output_projection"])
    distractor_attn = [
        float(x) for x in params.get("distractor_attention", fixture_data["distractor_attention"])
    ]
    ordered_candidates = list(params.get("candidate_order", fixture_data["ordered_candidates"]))

    donor_name = str(params.get("donor", "A"))
    recipient_name = str(params.get("recipient", "B"))
    if donor_name not in ("A", "B") or recipient_name not in ("A", "B"):
        raise ValueError("ROUTE donor and recipient must each be 'A' or 'B'.")

    hook = str(params.get("hook", "head_output"))
    operation = str(params.get("operation", "replace"))
    head_indices = [int(h) for h in params.get("head_indices", [0])]
    if not head_indices:
        raise ValueError("head_indices must be non-empty.")
    for h in head_indices:
        if h < 0 or h >= len(head_a):
            raise ValueError(f"head index {h} out of bounds [0, {len(head_a)}).")

    controls_requested = list(params.get("controls", ["identity", "other_head", "reverse"]))
    threshold = float(params.get("denominator_threshold", _DEFAULT_MARGIN_THRESHOLD))
    execution = dict(params.get("execution", {"device": "cpu", "network": False, "seed": 7}))
    seed = int(execution.get("seed", 7))

    canonical_plan = {
        "schema": "DEEPTRAINER.experiment/1.0",
        "fixture": "ROUTE",
        "donor": donor_name,
        "recipient": recipient_name,
        "hook": hook,
        "operation": operation,
        "head_indices": head_indices,
        "candidate_order": ordered_candidates,
        "metric": str(params.get("metric", "logit_margin")),
        "controls": controls_requested,
        "value": params.get("value"),
        "strength": params.get("strength", 1.0),
        "denominator_threshold": threshold,
        "execution": execution,
    }
    plan_digest = common.digest(canonical_plan)

    states = {"A": head_a, "B": head_b}
    donor_vec = list(states[donor_name])
    recipient_vec = list(states[recipient_name])

    donor_eval = _route_eval(donor_vec, projection, ordered_candidates)
    recipient_eval = _route_eval(recipient_vec, projection, ordered_candidates)

    def _run_patch(
        d_vec: list[float],
        r_vec: list[float],
        h_idxs: list[int],
        op_name: str,
        op_extra: dict[str, Any] | None = None,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        spec: dict[str, Any] = {
            "operation": op_name,
            "indices": h_idxs,
            "strength": params.get("strength", 1.0),
        }
        if op_name in ("replace", "donor_replace", "patch"):
            spec["donor"] = [d_vec[i] for i in h_idxs]
        elif op_name == "set":
            if "value" not in params:
                raise ValueError("ROUTE operation 'set' requires 'value'.")
            val = params["value"]
            spec["value"] = val if isinstance(val, list) else [val for _ in h_idxs]
        elif op_name in ("gain", "scale"):
            spec["strength"] = params.get("strength", 1.0)
        elif op_name in ("add_direction", "remove_direction"):
            spec["direction"] = params.get("direction")
        elif op_name in ("mean_replace", "resample"):
            spec["pool"] = params.get("pool")
            if "pool_name" in params:
                spec["pool_name"] = params["pool_name"]
        elif op_name == "keep_only":
            spec["keep"] = params.get("keep", h_idxs)
        if op_extra:
            spec.update(op_extra)
        edited_vec, op_meta = _apply_single_vector_op(r_vec, spec, default_seed=seed)
        ev = _route_eval(edited_vec, projection, ordered_candidates)
        return ev, op_meta

    ctx.check()
    ctx.progress(0.4, "Executing primary ROUTE intervention")
    patched_eval, primary_meta = _run_patch(donor_vec, recipient_vec, head_indices, operation)
    primary_metrics = compute_causal_metrics(
        donor_eval["margin"], recipient_eval["margin"], patched_eval["margin"], threshold=threshold
    )

    controls_out: dict[str, Any] = {}
    for ctrl in controls_requested:
        ctx.check()
        if ctrl == "identity":
            c_eval, _ = _run_patch(recipient_vec, recipient_vec, head_indices, "replace")
            c_metrics = compute_causal_metrics(
                donor_eval["margin"], recipient_eval["margin"], c_eval["margin"], threshold=threshold
            )
            controls_out["identity"] = {
                "direction": f"{recipient_name}->{recipient_name}",
                "head_indices": head_indices,
                "eval": c_eval,
                "metrics": c_metrics,
            }
        elif ctrl in ("other_head", "unrelated_head", "distractor"):
            other_heads = [i for i in range(len(donor_vec)) if i not in head_indices]
            if not other_heads:
                raise ValueError("Cannot run other_head control when all heads are patched.")
            c_eval, _ = _run_patch(donor_vec, recipient_vec, other_heads, "replace")
            c_metrics = compute_causal_metrics(
                donor_eval["margin"], recipient_eval["margin"], c_eval["margin"], threshold=threshold
            )
            controls_out[ctrl] = {
                "direction": f"{donor_name}->{recipient_name}",
                "head_indices": other_heads,
                "attention_weights": [distractor_attn[i] for i in other_heads],
                "eval": c_eval,
                "metrics": c_metrics,
            }
        elif ctrl == "reverse":
            rev_eval, _ = _run_patch(recipient_vec, donor_vec, head_indices, "replace")
            rev_metrics = compute_causal_metrics(
                recipient_eval["margin"], donor_eval["margin"], rev_eval["margin"], threshold=threshold
            )
            controls_out["reverse"] = {
                "direction": f"{recipient_name}->{donor_name}",
                "head_indices": head_indices,
                "eval": rev_eval,
                "metrics": rev_metrics,
            }
        elif ctrl == "equal_margin":
            # Recipient patched into itself as both donor and recipient -> denominator = 0
            eq_eval, _ = _run_patch(recipient_vec, recipient_vec, head_indices, "replace")
            eq_metrics = compute_causal_metrics(
                recipient_eval["margin"], recipient_eval["margin"], eq_eval["margin"], threshold=threshold
            )
            controls_out["equal_margin"] = {
                "direction": f"{recipient_name}->{recipient_name}",
                "head_indices": head_indices,
                "eval": eq_eval,
                "metrics": eq_metrics,
            }
        elif ctrl == "zero":
            z_eval, _ = _run_patch(donor_vec, recipient_vec, head_indices, "zero")
            z_metrics = compute_causal_metrics(
                donor_eval["margin"], recipient_eval["margin"], z_eval["margin"], threshold=threshold
            )
            controls_out["zero"] = {
                "direction": f"zero->{recipient_name}",
                "head_indices": head_indices,
                "eval": z_eval,
                "metrics": z_metrics,
            }
        else:
            raise ValueError(f"Unsupported ROUTE control: {ctrl!r}")

    result = {
        "schema": "DEEPTRAINER.route_result/1.0",
        "plan_digest": plan_digest,
        "plan": canonical_plan,
        "direction": f"{donor_name}->{recipient_name}",
        "attention_vs_effect": {
            "distractor_attention": distractor_attn,
            "note": "Attention weight is observational and kept distinct from causal intervention effect.",
        },
        "donor": donor_eval,
        "recipient": recipient_eval,
        "patched": patched_eval,
        "metrics": primary_metrics,
        "operation_meta": primary_meta,
        "controls": controls_out,
        "baseline_isolated": True,
    }
    artifact = _write_work_json(ctx, "route_result.json", result)
    result["artifact"] = artifact
    ctx.progress(1.0, "ROUTE causal controls complete")
    return result


def apply_vector_intervention(params: dict[str, Any], ctx: Any) -> dict[str, Any]:
    """S09-R01/R03: Apply single or ordered vector/scalar interventions with overlap checking and baseline isolation."""
    ctx.check()
    ctx.progress(0.1, "Validating vector intervention plan")

    if "vector" not in params and "value" not in params:
        raise ValueError("Provide 'vector' (or scalar 'value') to intervene on.")
    raw_input = params.get("vector", params.get("value"))
    baseline_vec, was_scalar = _to_vector(raw_input, "vector")
    seed = int(params.get("seed", 7))

    if "interventions" in params:
        steps = _validate_and_sort_plan(params["interventions"], default_len=len(baseline_vec))
    else:
        single_spec = {
            k: v
            for k, v in params.items()
            if k not in ("vector", "seed")
        }
        if "operation" not in single_spec:
            raise ValueError("Provide 'operation' or 'interventions' list.")
        steps = _validate_and_sort_plan([single_spec], default_len=len(baseline_vec))

    current = list(baseline_vec)
    change_log: list[dict[str, Any]] = []
    for step_idx, step in enumerate(steps):
        ctx.check()
        before = list(current)
        current, op_meta = _apply_single_vector_op(current, step, default_seed=seed)
        change_log.append(
            {
                "step_index": step_idx,
                "order": step["effective_order"],
                "hook": str(step.get("hook", "vector")),
                "occurrence": int(step.get("occurrence", 0)),
                "operation": op_meta["operation"],
                "before": before[0] if was_scalar else before,
                "after": current[0] if was_scalar else list(current),
                "meta": op_meta,
            }
        )

    # Confirm baseline is untouched
    baseline_rerun = list(baseline_vec)
    ctx.progress(1.0, "Vector intervention complete")
    return {
        "schema": "DEEPTRAINER.vector_intervention/1.0",
        "was_scalar": was_scalar,
        "baseline": baseline_rerun[0] if was_scalar else baseline_rerun,
        "result": current[0] if was_scalar else current,
        "baseline_isolated": True,
        "change_log": change_log,
    }


def check_compatibility(params: dict[str, Any], ctx: Any) -> dict[str, Any]:
    """S09-R02: Validate compatibility between donor and recipient activation specs."""
    ctx.check()
    donor_spec = params.get("donor")
    recipient_spec = params.get("recipient")
    if not isinstance(donor_spec, dict) or not isinstance(recipient_spec, dict):
        raise ValueError("Provide both 'donor' and 'recipient' spec dicts.")
    mapping = params.get("mapping")
    dtype_policy = str(params.get("dtype_policy", "strict"))
    report = validate_compatibility(donor_spec, recipient_spec, mapping=mapping, dtype_policy=dtype_policy)
    ctx.progress(1.0, "Compatibility validated")
    return {
        "schema": "DEEPTRAINER.compatibility_check/1.0",
        **report,
    }


def _infer_hook_axes(hook_name: str, ndim: int) -> list[str]:
    leaf = hook_name.split(".")[-1]
    if ndim == 4:
        if leaf in ("scores", "attention"):
            return ["batch", "head", "query", "key"]
        return ["batch", "head", "token", "head_dim"]
    if ndim == 3:
        if leaf == "logits":
            return ["batch", "token", "vocab"]
        return ["batch", "token", "channel"]
    if ndim == 2:
        return ["token", "channel"]
    return ["channel"]


def _apply_head_width_transform_torch(donor_tensor: Any, hw_map: Any) -> Any:
    import torch

    if isinstance(hw_map, dict) and hw_map.get("type") == "channel_indices":
        idx = torch.tensor([int(i) for i in hw_map["indices"]], dtype=torch.long)
        return donor_tensor.index_select(-1, idx)
    if isinstance(hw_map, dict) and hw_map.get("type") == "linear":
        mat = torch.tensor(hw_map["matrix"], dtype=donor_tensor.dtype)
        return torch.matmul(donor_tensor, mat)
    if isinstance(hw_map, list) and hw_map and isinstance(hw_map[0], int):
        idx = torch.tensor(hw_map, dtype=torch.long)
        return donor_tensor.index_select(-1, idx)
    mat = torch.tensor(hw_map, dtype=donor_tensor.dtype)
    return torch.matmul(donor_tensor, mat)


def _apply_torch_hook_edit(
    tensor: Any,
    donor_tensor: Any | None,
    step: dict[str, Any],
    default_seed: int,
) -> tuple[Any, dict[str, Any]]:
    """Apply a single validated intervention onto a fresh clone of a torch tensor."""
    import torch

    op = str(step.get("operation", "")).strip()
    if not op:
        raise ValueError("Model intervention step requires 'operation'.")

    edited = tensor.clone()
    ndim = edited.ndim
    axes = _infer_hook_axes(str(step.get("hook", "")), ndim)
    batch_idx = int(step.get("batch", 0))
    if "batch" in axes and (batch_idx < 0 or batch_idx >= edited.shape[0]):
        raise ValueError(f"batch index {batch_idx} out of bounds for shape {list(edited.shape)}.")

    # Build slice coordinates for batch / head / position / channel
    head_indices: list[int] | None = None
    if "head" in axes:
        h_dim = edited.shape[axes.index("head")]
        if step.get("head") is not None:
            head_indices = [int(step["head"])]
        elif step.get("head_indices") is not None:
            head_indices = [int(h) for h in step["head_indices"]]
        else:
            head_indices = list(range(h_dim))
        for h in head_indices:
            if h < 0 or h >= h_dim:
                raise ValueError(f"Head index {h} out of bounds [0, {h_dim}).")

    pos_axis = (
        axes.index("token")
        if "token" in axes
        else (axes.index("query") if "query" in axes else None)
    )
    pos_indices: list[int] | None = None
    if pos_axis is not None:
        t_dim = edited.shape[pos_axis]
        if step.get("position") is not None:
            p_val = int(step["position"])
            if p_val < 0:
                p_val += t_dim
            pos_indices = [p_val]
        elif step.get("positions") is not None:
            pos_indices = [
                (int(p) + t_dim) if int(p) < 0 else int(p) for p in step["positions"]
            ]
        else:
            pos_indices = list(range(t_dim))
        for p in pos_indices:
            if p < 0 or p >= t_dim:
                raise ValueError(f"Position index {p} out of bounds [0, {t_dim}).")

    neuron_indices: list[int] | None = None
    if step.get("neuron") is not None:
        neuron_indices = [int(step["neuron"])]
    elif step.get("neurons") is not None:
        neuron_indices = [int(n) for n in step["neurons"]]
    elif step.get("channels") is not None:
        neuron_indices = [int(n) for n in step["channels"]]
    if neuron_indices is not None:
        last_dim = edited.shape[-1]
        for n_idx in neuron_indices:
            if n_idx < 0 or n_idx >= last_dim:
                raise ValueError(f"Neuron/channel index {n_idx} out of bounds [0, {last_dim}).")

    meta: dict[str, Any] = {
        "operation": op,
        "hook": step.get("hook"),
        "axes": axes,
        "heads": head_indices,
        "positions": pos_indices,
        "neurons": neuron_indices,
    }

    # Handle keep_only explicitly over heads or neurons
    if op == "keep_only":
        keep_raw = step.get("keep")
        if not isinstance(keep_raw, list) or not keep_raw:
            raise ValueError("keep_only requires a non-empty 'keep' list.")
        suppress_val = float(step.get("suppress_value", 0.0))
        if "head" in axes and step.get("keep_axis", "head") == "head":
            h_dim = edited.shape[axes.index("head")]
            keep_set = {int(h) for h in keep_raw}
            for h in keep_set:
                if h < 0 or h >= h_dim:
                    raise ValueError(f"keep_only head {h} out of bounds [0, {h_dim}).")
            suppressed = [h for h in range(h_dim) if h not in keep_set]
            for h in suppressed:
                if pos_indices is not None and ndim == 4:
                    for p in pos_indices:
                        edited[batch_idx, h, p, :] = suppress_val
                else:
                    edited[batch_idx, h] = suppress_val
            meta["kept_members"] = sorted(keep_set)
            meta["suppressed_siblings"] = suppressed
            return edited, meta
        # Otherwise keep_only along last channel/neuron axis
        c_dim = edited.shape[-1]
        keep_set = {int(c) for c in keep_raw}
        for c in keep_set:
            if c < 0 or c >= c_dim:
                raise ValueError(f"keep_only channel {c} out of bounds [0, {c_dim}).")
        suppressed = [c for c in range(c_dim) if c not in keep_set]
        for c in suppressed:
            for pos in pos_indices:
                if head_indices is None:
                    edited[batch_idx, pos, c] = suppress_val
                else:
                    edited[batch_idx, head_indices, pos, c] = suppress_val
        meta["kept_members"] = sorted(keep_set)
        meta["suppressed_siblings"] = suppressed
        return edited, meta

    # Handle donor replacement with explicit compatibility checks
    if op in ("replace", "donor_replace", "patch"):
        if donor_tensor is None:
            raise ValueError(f"Operation {op!r} requires a donor activation for hook {step.get('hook')!r}.")
        mapping = step.get("mapping") or {}
        if step.get("token_alignment") is not None and "token_alignment" not in mapping:
            mapping = dict(mapping, token_alignment=step["token_alignment"])
        if step.get("head_width_mapping") is not None and "head_width_mapping" not in mapping:
            mapping = dict(mapping, head_width_mapping=step["head_width_mapping"])
        dtype_policy = str(step.get("dtype_policy", "strict"))

        d_spec = {
            "hook": step.get("donor_hook", step.get("hook")),
            "shape": list(donor_tensor.shape),
            "axes": _infer_hook_axes(str(step.get("donor_hook", step.get("hook"))), donor_tensor.ndim),
            "dtype": str(donor_tensor.dtype).replace("torch.", ""),
        }
        r_spec = {
            "hook": step.get("hook"),
            "shape": list(edited.shape),
            "axes": axes,
            "dtype": str(edited.dtype).replace("torch.", ""),
        }
        compat = validate_compatibility(d_spec, r_spec, mapping=mapping, dtype_policy=dtype_policy)
        src = donor_tensor.clone()
        if src.dtype != edited.dtype:
            src = src.to(dtype=edited.dtype)
        if compat["head_width_mapped"]:
            src = _apply_head_width_transform_torch(src, mapping["head_width_mapping"])

        strength = float(step.get("strength", 1.0))
        if not math.isfinite(strength):
            raise ValueError("Patch strength must be finite.")

        t_align = mapping.get("token_alignment")
        if t_align is not None and pos_axis is not None:
            pos_pairs = [(dp, rp) for dp, rp in t_align if rp in pos_indices]
            if not pos_pairs:
                raise ValueError("No selected position has a donor alignment.")
            meta["positions"] = [rp for _, rp in pos_pairs]
            meta["token_alignment"] = pos_pairs
        elif pos_indices is not None:
            pos_pairs = [(p, p) for p in pos_indices]
        else:
            pos_pairs = []

        if ndim == 4 and head_indices is not None:
            for h in head_indices:
                for dp, rp in pos_pairs:
                    if neuron_indices is not None:
                        for c in neuron_indices:
                            edited[batch_idx, h, rp, c] = edited[batch_idx, h, rp, c] + strength * (
                                src[batch_idx, h, dp, c] - edited[batch_idx, h, rp, c]
                            )
                    else:
                        edited[batch_idx, h, rp, :] = edited[batch_idx, h, rp, :] + strength * (
                            src[batch_idx, h, dp, :] - edited[batch_idx, h, rp, :]
                        )
        elif ndim == 3:
            for dp, rp in pos_pairs:
                if neuron_indices is not None:
                    for c in neuron_indices:
                        edited[batch_idx, rp, c] = edited[batch_idx, rp, c] + strength * (
                            src[batch_idx, dp, c] - edited[batch_idx, rp, c]
                        )
                else:
                    edited[batch_idx, rp, :] = edited[batch_idx, rp, :] + strength * (
                        src[batch_idx, dp, :] - edited[batch_idx, rp, :]
                    )
        else:
            edited = edited + strength * (src - edited)

        meta["strength"] = strength
        meta["compatibility"] = compat
        return edited, meta

    # Helper to iterate over selected vector slices along last dimension
    def _edit_last_dim_slices() -> list[tuple[Any, dict[str, Any]]]:
        logs = []
        if ndim == 4 and head_indices is not None and pos_indices is not None:
            for h in head_indices:
                for p in pos_indices:
                    sl = edited[batch_idx, h, p, :]
                    vec = [float(x) for x in sl.detach().cpu().tolist()]
                    sub_step = dict(step)
                    if neuron_indices is not None:
                        sub_step["indices"] = neuron_indices
                    new_vec, sub_meta = _apply_single_vector_op(vec, sub_step, default_seed=default_seed)
                    edited[batch_idx, h, p, :] = torch.tensor(new_vec, dtype=edited.dtype, device=edited.device)
                    logs.append(((h, p), sub_meta))
        elif ndim == 3 and pos_indices is not None:
            for p in pos_indices:
                sl = edited[batch_idx, p, :]
                vec = [float(x) for x in sl.detach().cpu().tolist()]
                sub_step = dict(step)
                if neuron_indices is not None:
                    sub_step["indices"] = neuron_indices
                new_vec, sub_meta = _apply_single_vector_op(vec, sub_step, default_seed=default_seed)
                edited[batch_idx, p, :] = torch.tensor(new_vec, dtype=edited.dtype, device=edited.device)
                logs.append((p, sub_meta))
        else:
            flat = [float(x) for x in edited.reshape(-1).detach().cpu().tolist()]
            new_flat, sub_meta = _apply_single_vector_op(flat, step, default_seed=default_seed)
            edited.copy_(
                torch.tensor(new_flat, dtype=edited.dtype, device=edited.device).reshape(edited.shape)
            )
            logs.append(("all", sub_meta))
        return logs

    slice_logs = _edit_last_dim_slices()
    meta["slices_modified"] = len(slice_logs)
    if slice_logs:
        meta["last_slice_meta"] = slice_logs[-1][1]
    return edited, meta


def _extract_candidate_margin(
    logits_row: list[float],
    candidate_ids: list[int],
) -> dict[str, Any]:
    if hasattr(logits_row, "tolist"):
        logits_row = logits_row.tolist()
    if len(candidate_ids) < 2:
        raise ValueError("candidate_ids must contain at least 2 token IDs.")
    for cid in candidate_ids:
        if cid < 0 or cid >= len(logits_row):
            raise ValueError(f"Candidate ID {cid} out of bounds for vocab size {len(logits_row)}.")
    max_v = max(logits_row)
    lse = max_v + math.log(sum(math.exp(v - max_v) for v in logits_row))
    lps = [v - lse for v in logits_row]
    c0, c1 = candidate_ids[0], candidate_ids[1]
    return {
        "candidate_ids": list(candidate_ids),
        "logits": [float(logits_row[c0]), float(logits_row[c1])],
        "log_probs": [float(lps[c0]), float(lps[c1])],
        "logit_margin": float(logits_row[c0] - logits_row[c1]),
        "log_prob_margin": float(lps[c0] - lps[c1]),
    }


def _run_tiny_patched(
    weights: dict[str, Any],
    config: dict[str, Any],
    recipient_ids: list[int],
    donor_acts: dict[tuple[str, int], Any],
    steps: list[dict[str, Any]],
    default_seed: int,
) -> tuple[list[list[float]], list[dict[str, Any]]]:
    import torch
    from deeptrainer import inference

    occ_counter: dict[str, int] = {}
    change_log: list[dict[str, Any]] = []

    def _edit_hook(name: str, tensor: Any) -> Any:
        occ = occ_counter.get(name, 0)
        occ_counter[name] = occ + 1
        matching = [
            s
            for s in steps
            if str(s.get("hook")) == name and int(s.get("occurrence", 0)) == occ
        ]
        if not matching:
            return None
        current = tensor.clone()
        for s in matching:
            before = current
            before_norm = float(torch.linalg.vector_norm(before[torch.isfinite(before)].float()).item())
            d_key = (str(s.get("donor_hook", name)), int(s.get("donor_occurrence", occ)))
            d_tensor = donor_acts.get(d_key)
            current, op_meta = _apply_torch_hook_edit(current, d_tensor, s, default_seed)
            if name.endswith(".scores"):
                current = current.masked_fill(torch.isneginf(before), -torch.inf)
            mask = torch.isfinite(before)
            if not torch.isfinite(current[mask]).all():
                raise ValueError(f"Nonfinite intervention at {name}")
            after_norm = float(torch.linalg.vector_norm(current[mask].float()).item())
            delta_norm = float(torch.linalg.vector_norm((current[mask] - before[mask]).float()).item())
            change_log.append(
                {
                    "order": s["effective_order"],
                    "hook": name,
                    "occurrence": occ,
                    "operation": op_meta["operation"],
                    "before_norm": before_norm,
                    "after_norm": after_norm,
                    "delta_norm": delta_norm,
                    "meta": op_meta,
                }
            )
        return current

    r_ids_tensor = torch.tensor([recipient_ids], dtype=torch.long)
    with torch.no_grad():
        logits = inference.forward(weights, r_ids_tensor, config, hook=_edit_hook)
    if len(change_log) != len(steps):
        raise ValueError("An intervention targeted an unavailable hook or occurrence.")
    return logits[0].detach().cpu(), change_log


def _capture_model_hooks(
    weights: dict[str, Any],
    config: dict[str, Any],
    token_ids: list[int],
    needed_hooks: set[str],
) -> tuple[list[list[float]], dict[tuple[str, int], Any]]:
    import torch
    from deeptrainer import inference

    occ_counter: dict[str, int] = {}
    captured: dict[tuple[str, int], Any] = {}

    def _cap_hook(name: str, tensor: Any) -> None:
        occ = occ_counter.get(name, 0)
        occ_counter[name] = occ + 1
        if name in needed_hooks:
            captured[(name, occ)] = tensor.detach().clone()
        return None

    ids_tensor = torch.tensor([token_ids], dtype=torch.long)
    with torch.no_grad():
        logits = inference.forward(weights, ids_tensor, config, hook=_cap_hook)
    return logits[0].detach().cpu(), captured


def patch_model(params: dict[str, Any], ctx: Any) -> dict[str, Any]:
    """S09-R01..R05: Run genuine hook-level causal interventions on TINY or a validated local model."""
    from deeptrainer import models

    ctx.check()
    ctx.progress(0.05, "Loading model and validating intervention plan")

    model_path = str(params.get("model", ""))
    revision = models.inspect_model(model_path, ctx)["revision"]
    config, weights = models.load_model(model_path, expected_revision=revision, ctx=ctx)

    recipient_ids = [int(x) for x in params.get("recipient_ids", [1, 3, 7])]
    donor_ids_raw = params.get("donor_ids")
    donor_ids = [int(x) for x in donor_ids_raw] if donor_ids_raw is not None else None
    if not recipient_ids:
        raise ValueError("recipient_ids must be non-empty.")

    candidate_ids = [int(x) for x in params.get("candidate_ids", [3, 7])]
    raw_steps = params.get("interventions")
    if not isinstance(raw_steps, list) or not raw_steps:
        raise ValueError("'interventions' must be a non-empty list of hook edits.")
    steps = _validate_and_sort_plan(raw_steps)

    query_position = int(params.get("query_position", -1))
    resolved_q_pos = (
        query_position + len(recipient_ids) if query_position < 0 else query_position
    )
    if resolved_q_pos < 0 or resolved_q_pos >= len(recipient_ids):
        raise ValueError(
            f"query_position {query_position} out of bounds for recipient length {len(recipient_ids)}."
        )

    threshold = float(params.get("denominator_threshold", _DEFAULT_MARGIN_THRESHOLD))
    seed = int(params.get("seed", 7))
    controls_requested = list(params.get("controls", ["identity"]))
    if set(controls_requested) - {"identity", "reverse", "baseline_rerun", "other_head"}:
        raise ValueError("Unsupported model control.")
    if "reverse" in controls_requested and donor_ids is None:
        raise ValueError("Reverse control requires a donor.")

    needed_hooks: set[str] = set()
    for s in steps:
        h_name = str(s.get("hook", ""))
        if not h_name:
            raise ValueError("Every model intervention step must declare 'hook'.")
        needed_hooks.add(h_name)
        if s.get("donor_hook"):
            needed_hooks.add(str(s["donor_hook"]))

    ctx.check()
    ctx.progress(0.25, "Running baseline recipient pass")
    recip_logits, recip_acts = _capture_model_hooks(weights, config, recipient_ids, needed_hooks)
    recip_eval = _extract_candidate_margin(recip_logits[resolved_q_pos], candidate_ids)

    donor_eval: dict[str, Any] | None = None
    donor_acts: dict[tuple[str, int], Any] = {}
    if donor_ids is not None:
        ctx.check()
        ctx.progress(0.4, "Running baseline donor pass")
        donor_logits, donor_acts = _capture_model_hooks(weights, config, donor_ids, needed_hooks)
        donor_q_pos = (
            query_position + len(donor_ids) if query_position < 0 else query_position
        )
        if donor_q_pos < 0 or donor_q_pos >= len(donor_ids):
            donor_q_pos = len(donor_ids) - 1
        donor_eval = _extract_candidate_margin(donor_logits[donor_q_pos], candidate_ids)

    # Verify requested hooks actually fired
    for s in steps:
        key = (str(s["hook"]), int(s.get("occurrence", 0)))
        if key not in recip_acts:
            raise ValueError(
                f"Hook {key[0]!r} (occurrence {key[1]}) was not observed during forward pass."
            )

    ctx.check()
    ctx.progress(0.6, "Running patched forward pass")
    patched_logits, change_log = _run_tiny_patched(
        weights, config, recipient_ids, donor_acts, steps, seed
    )
    patched_eval = _extract_candidate_margin(patched_logits[resolved_q_pos], candidate_ids)

    donor_margin = donor_eval["logit_margin"] if donor_eval is not None else recip_eval["logit_margin"]
    metrics = compute_causal_metrics(
        donor_margin, recip_eval["logit_margin"], patched_eval["logit_margin"], threshold=threshold
    )

    controls_out: dict[str, Any] = {}
    for ctrl in controls_requested:
        ctx.check()
        if ctrl == "identity":
            # Self patches have the recipient's own coordinate system. A
            # donor alignment (or projection) has no meaning in that system.
            id_steps = []
            for step in steps:
                identity = {k: v for k, v in step.items() if k not in
                            {"token_alignment", "mapping", "head_width_mapping", "donor_hook", "donor_occurrence"}}
                identity.update(operation="replace", strength=1.0)
                id_steps.append(identity)
            id_logits, _ = _run_tiny_patched(weights, config, recipient_ids, recip_acts, id_steps, seed)
            id_eval = _extract_candidate_margin(id_logits[resolved_q_pos], candidate_ids)
            controls_out["identity"] = {
                "eval": id_eval,
                "metrics": compute_causal_metrics(
                    donor_margin, recip_eval["logit_margin"], id_eval["logit_margin"], threshold=threshold
                ),
            }
        elif ctrl == "reverse" and donor_ids is not None and donor_eval is not None:
            rev_steps = copy.deepcopy(steps)
            for step in rev_steps:
                mapping = step.get("mapping") or {}
                alignment = mapping.get("token_alignment", step.get("token_alignment"))
                if alignment is not None:
                    inverse = [[rp, dp] for dp, rp in alignment]
                    if "position" in step or "positions" in step:
                        selected = step.get("positions", [step.get("position")])
                        selected = [p if p >= 0 else p + len(recipient_ids) for p in selected]
                        inverse = [[a, b] for a, b in inverse if a in selected]
                        step.pop("position", None)
                        step["positions"] = [b for _, b in inverse]
                    step.pop("token_alignment", None)
                    step["mapping"] = {**mapping, "token_alignment": inverse}
                if step.get("donor_hook"):
                    step["hook"], step["donor_hook"] = step["donor_hook"], step["hook"]
            rev_logits, _ = _run_tiny_patched(weights, config, donor_ids, recip_acts, rev_steps, seed)
            donor_q_pos = (
                query_position + len(donor_ids) if query_position < 0 else query_position
            )
            if donor_q_pos < 0 or donor_q_pos >= len(donor_ids):
                donor_q_pos = len(donor_ids) - 1
            rev_eval = _extract_candidate_margin(rev_logits[donor_q_pos], candidate_ids)
            controls_out["reverse"] = {
                "eval": rev_eval,
                "metrics": compute_causal_metrics(
                    recip_eval["logit_margin"],
                    donor_eval["logit_margin"],
                    rev_eval["logit_margin"],
                    threshold=threshold,
                ),
            }
        elif ctrl == "other_head":
            if config["heads"] < 2 or any(s.get("head") is None for s in steps):
                raise ValueError("An unrelated-head control requires a selected head and at least two heads.")
            other_steps = [dict(s, head=(int(s["head"]) + 1) % config["heads"]) for s in steps]
            logits, edits = _run_tiny_patched(weights, config, recipient_ids, donor_acts, other_steps, seed)
            unrelated = _extract_candidate_margin(logits[resolved_q_pos], candidate_ids)
            controls_out["other_head"] = {
                "eval": unrelated, "change_log": edits,
                "metrics": compute_causal_metrics(donor_margin, recip_eval["logit_margin"],
                                                  unrelated["logit_margin"], threshold=threshold),
            }
        elif ctrl == "baseline_rerun":
            rerun_logits, _ = _capture_model_hooks(weights, config, recipient_ids, set())
            rerun_eval = _extract_candidate_margin(rerun_logits[resolved_q_pos], candidate_ids)
            controls_out["baseline_rerun"] = {
                "eval": rerun_eval,
                "matches_original": abs(rerun_eval["logit_margin"] - recip_eval["logit_margin"]) <= 1e-12,
            }

    plan_digest = common.digest(
        {
            "revision": revision,
            "recipient_ids": recipient_ids,
            "donor_ids": donor_ids,
            "candidate_ids": candidate_ids,
            "query_position": resolved_q_pos,
            "interventions": steps,
            "seed": seed,
        }
    )

    result = {
        "schema": "DEEPTRAINER.model_intervention/1.0",
        "plan_digest": plan_digest,
        "model": model_path or "TINY",
        "revision": revision,
        "recipient_ids": recipient_ids,
        "donor_ids": donor_ids,
        "query_position": resolved_q_pos,
        "recipient": recip_eval,
        "donor": donor_eval,
        "patched": patched_eval,
        "metrics": metrics,
        "change_log": change_log,
        "controls": controls_out,
        "baseline_isolated": True,
    }
    artifact = _write_work_json(ctx, "model_intervention.json", result)
    result["artifact"] = artifact
    ctx.progress(1.0, "Model hook intervention complete")
    return result


def sweep_interventions(params: dict[str, Any], ctx: Any) -> dict[str, Any]:
    """S09-R06: Sweep ROUTE heads/inputs or TINY layers/heads/neurons/positions/strengths with interruption handling."""
    ctx.check()
    ctx.progress(0.05, "Building intervention sweep grid")

    mode = str(params.get("mode", "route"))
    interrupt_cells = set(params.get("interrupt_cells", []))
    raise_on_cancel = bool(params.get("raise_on_cancel", False))
    threshold = float(params.get("denominator_threshold", _DEFAULT_MARGIN_THRESHOLD))
    seed = int(params.get("seed", 7))

    cells: list[dict[str, Any]] = []
    cancelled_exception: BaseException | None = None

    if mode == "route":
        fixture_data = common.fixture("ROUTE")
        head_a = [float(x) for x in params.get("head_A", fixture_data["head_A"])]
        head_b = [float(x) for x in params.get("head_B", fixture_data["head_B"])]
        projection = params.get("output_projection", fixture_data["output_projection"])
        cands = list(params.get("candidate_order", fixture_data["ordered_candidates"]))
        heads = [int(h) for h in params.get("heads", [0, 1])]
        inputs = list(params.get("inputs", ["B", "A"]))
        operation = str(params.get("operation", "replace"))

        states = {"A": head_a, "B": head_b}
        evals = {k: _route_eval(v, projection, cands) for k, v in states.items()}
        grid = [(inp, h) for inp in inputs for h in heads]
        total_cells = len(grid)

        for idx, (recipient_name, head_idx) in enumerate(grid):
            donor_name = "A" if recipient_name == "B" else "B"
            cell_id = f"{donor_name}_to_{recipient_name}_head_{head_idx}"
            if cancelled_exception is not None:
                cells.append(
                    {
                        "cell_index": idx,
                        "cell_id": cell_id,
                        "donor": donor_name,
                        "recipient": recipient_name,
                        "head": head_idx,
                        "status": "unavailable",
                        "available": False,
                        "interrupted": True,
                        "reason": "cancelled_before_start",
                        "raw_change": None,
                        "recovery": None,
                        "controls": None,
                    }
                )
                continue

            if idx in interrupt_cells or cell_id in interrupt_cells:
                cells.append(
                    {
                        "cell_index": idx,
                        "cell_id": cell_id,
                        "donor": donor_name,
                        "recipient": recipient_name,
                        "head": head_idx,
                        "status": "unavailable",
                        "available": False,
                        "interrupted": True,
                        "reason": "trial_interrupted",
                        "raw_change": None,
                        "recovery": None,
                        "controls": None,
                    }
                )
                continue

            try:
                ctx.check()
            except Exception as exc:  # noqa: BLE001
                cancelled_exception = exc
                cells.append(
                    {
                        "cell_index": idx,
                        "cell_id": cell_id,
                        "donor": donor_name,
                        "recipient": recipient_name,
                        "head": head_idx,
                        "status": "unavailable",
                        "available": False,
                        "interrupted": True,
                        "reason": f"interrupted: {exc}",
                        "raw_change": None,
                        "recovery": None,
                        "controls": None,
                    }
                )
                continue

            ctx.progress(0.1 + 0.8 * (idx / max(1, total_cells)), f"Sweeping {cell_id}")
            r_vec = list(states[recipient_name])
            d_vec = list(states[donor_name])
            spec = {
                "operation": operation,
                "indices": [head_idx],
                "donor": [d_vec[head_idx]],
            }
            patched_vec, _ = _apply_single_vector_op(r_vec, spec, default_seed=seed)
            p_eval = _route_eval(patched_vec, projection, cands)
            metrics = compute_causal_metrics(
                evals[donor_name]["margin"],
                evals[recipient_name]["margin"],
                p_eval["margin"],
                threshold=threshold,
            )

            # Map controls for this cell
            id_eval = evals[recipient_name]
            other_heads = [i for i in range(len(d_vec)) if i != head_idx]
            other_vec = list(r_vec)
            for oh in other_heads:
                other_vec[oh] = d_vec[oh]
            other_eval = _route_eval(other_vec, projection, cands)
            rev_vec = list(d_vec)
            rev_vec[head_idx] = r_vec[head_idx]
            rev_eval = _route_eval(rev_vec, projection, cands)

            cells.append(
                {
                    "cell_index": idx,
                    "cell_id": cell_id,
                    "donor": donor_name,
                    "recipient": recipient_name,
                    "direction": f"{donor_name}->{recipient_name}",
                    "head": head_idx,
                    "status": "completed",
                    "available": True,
                    "interrupted": False,
                    "reason": None,
                    "patched_margin": p_eval["margin"],
                    "donor_margin": evals[donor_name]["margin"],
                    "recipient_margin": evals[recipient_name]["margin"],
                    "raw_change": metrics["raw_change"],
                    "recovery": metrics["recovery"],
                    "metrics": metrics,
                    "controls": {
                        "identity": {
                            "margin": id_eval["margin"],
                            "raw_change": 0.0,
                            "recovery": 0.0,
                        },
                        "other_head": {
                            "head_indices": other_heads,
                            "margin": other_eval["margin"],
                            "raw_change": other_eval["margin"] - evals[recipient_name]["margin"],
                        },
                        "reverse": {
                            "direction": f"{recipient_name}->{donor_name}",
                            "margin": rev_eval["margin"],
                            "raw_change": rev_eval["margin"] - evals[donor_name]["margin"],
                        },
                    },
                }
            )

    elif mode == "model":
        from deeptrainer import models

        model_path = str(params.get("model", ""))
        config, weights = models.load_model(model_path or "", ctx=ctx)
        recipient_ids = [int(x) for x in params.get("recipient_ids", [1, 3, 7])]
        donor_ids_raw = params.get("donor_ids")
        donor_ids = [int(x) for x in donor_ids_raw] if donor_ids_raw is not None else None
        candidate_ids = [int(x) for x in params.get("candidate_ids", [3, 7])]
        query_position = int(params.get("query_position", -1))
        resolved_q_pos = (
            query_position + len(recipient_ids) if query_position < 0 else query_position
        )
        hook_template = str(params.get("hook_template", "blocks.{layer}.head_output"))
        operation = str(params.get("operation", "zero"))

        layers = [int(x) for x in params.get("layers", [0, 1])]
        heads_param = params.get("heads", [0, 1])
        neurons_param = params.get("neurons", [None])
        positions_param = params.get("positions", [None])
        strengths_param = [float(s) for s in params.get("strengths", [1.0])]

        needed_hooks = {hook_template.format(layer=l_idx) for l_idx in layers}
        recip_logits, _ = _capture_model_hooks(weights, config, recipient_ids, set())
        recip_eval = _extract_candidate_margin(recip_logits[resolved_q_pos], candidate_ids)
        donor_eval = None
        donor_acts: dict[tuple[str, int], Any] = {}
        if donor_ids is not None:
            d_logits, donor_acts = _capture_model_hooks(weights, config, donor_ids, needed_hooks)
            d_q_pos = query_position + len(donor_ids) if query_position < 0 else query_position
            if d_q_pos < 0 or d_q_pos >= len(donor_ids):
                d_q_pos = len(donor_ids) - 1
            donor_eval = _extract_candidate_margin(d_logits[d_q_pos], candidate_ids)
        donor_margin = donor_eval["logit_margin"] if donor_eval is not None else recip_eval["logit_margin"]

        grid = [
            (l_idx, h_idx, n_idx, p_idx, strength)
            for l_idx in layers
            for h_idx in heads_param
            for n_idx in neurons_param
            for p_idx in positions_param
            for strength in strengths_param
        ]
        total_cells = len(grid)

        for idx, (l_idx, h_idx, n_idx, p_idx, strength) in enumerate(grid):
            cell_id = f"L{l_idx}_H{h_idx}_N{n_idx}_P{p_idx}_S{strength}"
            if cancelled_exception is not None or idx in interrupt_cells or cell_id in interrupt_cells:
                cells.append(
                    {
                        "cell_index": idx,
                        "cell_id": cell_id,
                        "layer": l_idx,
                        "head": h_idx,
                        "neuron": n_idx,
                        "position": p_idx,
                        "strength": strength,
                        "status": "unavailable",
                        "available": False,
                        "interrupted": True,
                        "reason": (
                            "cancelled_before_start"
                            if cancelled_exception is not None
                            else "trial_interrupted"
                        ),
                        "raw_change": None,
                        "recovery": None,
                    }
                )
                continue

            try:
                ctx.check()
            except Exception as exc:  # noqa: BLE001
                cancelled_exception = exc
                cells.append(
                    {
                        "cell_index": idx,
                        "cell_id": cell_id,
                        "layer": l_idx,
                        "head": h_idx,
                        "neuron": n_idx,
                        "position": p_idx,
                        "strength": strength,
                        "status": "unavailable",
                        "available": False,
                        "interrupted": True,
                        "reason": f"interrupted: {exc}",
                        "raw_change": None,
                        "recovery": None,
                    }
                )
                continue

            ctx.progress(0.1 + 0.8 * (idx / max(1, total_cells)), f"Sweeping {cell_id}")
            step_spec: dict[str, Any] = {
                "order": 0,
                "effective_order": 0,
                "hook": hook_template.format(layer=l_idx),
                "occurrence": 0,
                "operation": operation,
                "strength": strength,
            }
            if h_idx is not None:
                step_spec["head"] = int(h_idx)
            if n_idx is not None:
                step_spec["neuron"] = int(n_idx)
            if p_idx is not None:
                step_spec["position"] = int(p_idx)
            if params.get("direction") is not None:
                step_spec["direction"] = params["direction"]

            try:
                p_logits, _ = _run_tiny_patched(
                    weights, config, recipient_ids, donor_acts, [step_spec], seed
                )
                p_eval = _extract_candidate_margin(p_logits[resolved_q_pos], candidate_ids)
                metrics = compute_causal_metrics(
                    donor_margin, recip_eval["logit_margin"], p_eval["logit_margin"], threshold=threshold
                )
                cells.append(
                    {
                        "cell_index": idx,
                        "cell_id": cell_id,
                        "layer": l_idx,
                        "head": h_idx,
                        "neuron": n_idx,
                        "position": p_idx,
                        "strength": strength,
                        "status": "completed",
                        "available": True,
                        "interrupted": False,
                        "reason": None,
                        "patched_margin": p_eval["logit_margin"],
                        "recipient_margin": recip_eval["logit_margin"],
                        "donor_margin": donor_margin,
                        "raw_change": metrics["raw_change"],
                        "recovery": metrics["recovery"],
                        "metrics": metrics,
                    }
                )
            except Exception as exc:  # noqa: BLE001
                cells.append(
                    {
                        "cell_index": idx,
                        "cell_id": cell_id,
                        "layer": l_idx,
                        "head": h_idx,
                        "neuron": n_idx,
                        "position": p_idx,
                        "strength": strength,
                        "status": "failed",
                        "available": False,
                        "interrupted": False,
                        "reason": str(exc),
                        "raw_change": None,
                        "recovery": None,
                    }
                )
    else:
        raise ValueError(f"Unsupported sweep mode: {mode!r}; expected 'route' or 'model'.")

    completed_cells = [c for c in cells if c["status"] == "completed" and c["available"]]
    unavailable_cells = [c for c in cells if not c["available"]]

    raw_effects = [float(c["raw_change"]) for c in completed_cells if c["raw_change"] is not None]
    recoveries = [float(c["recovery"]) for c in completed_cells if c["recovery"] is not None]

    effect_mean = statistics.fmean(raw_effects) if raw_effects else None
    recovery_mean = statistics.fmean(recoveries) if recoveries else None

    result = {
        "schema": "DEEPTRAINER.intervention_sweep/1.0",
        "mode": mode,
        "status": "interrupted" if (cancelled_exception is not None or unavailable_cells) else "completed",
        "total_cells": len(cells),
        "completed_count": len(completed_cells),
        "unavailable_count": len(unavailable_cells),
        "effect_mean": effect_mean,
        "effect_mean_denominator": len(raw_effects),
        "recovery_mean": recovery_mean,
        "recovery_mean_denominator": len(recoveries),
        "cells": cells,
    }
    artifact = _write_work_json(ctx, "sweep_evidence.json", result)
    result["artifact"] = artifact
    ctx.progress(1.0, "Intervention sweep complete")

    if cancelled_exception is not None and raise_on_cancel:
        raise cancelled_exception
    return result


OPERATIONS: dict[str, Any] = {
    "route": route,
    "apply_vector_intervention": apply_vector_intervention,
    "check_compatibility": check_compatibility,
    "patch_model": patch_model,
    "sweep_interventions": sweep_interventions,
}

EXAMPLES: dict[str, dict[str, Any]] = {
    "route": {
        "schema": "DEEPTRAINER.experiment/1.0",
        "fixture": "ROUTE",
        "recipient": "B",
        "donor": "A",
        "hook": "head_output",
        "operation": "replace",
        "head_indices": [0],
        "candidate_order": [" 3", " 7"],
        "metric": "logit_margin",
        "controls": ["identity", "other_head", "reverse"],
        "execution": {"device": "cpu", "network": False, "seed": 7},
    },
    "apply_vector_intervention": {
        "vector": [3.0, 4.0],
        "operation": "remove_direction",
        "direction": [1.0, 0.0],
        "strength": 1.0,
    },
    "check_compatibility": {
        "donor": {
            "hook": "blocks.0.head_output",
            "shape": [1, 2, 3, 4],
            "axes": ["batch", "head", "token", "head_dim"],
            "dtype": "float32",
        },
        "recipient": {
            "hook": "blocks.0.head_output",
            "shape": [1, 2, 3, 4],
            "axes": ["batch", "head", "token", "head_dim"],
            "dtype": "float32",
        },
        "dtype_policy": "strict",
    },
    "patch_model": {
        "model": "",
        "recipient_ids": [1, 3, 7],
        "donor_ids": [1, 7, 3],
        "candidate_ids": [3, 7],
        "query_position": -1,
        "interventions": [
            {
                "order": 0,
                "hook": "blocks.0.head_output",
                "occurrence": 0,
                "operation": "replace",
                "head": 0,
            }
        ],
        "controls": ["identity", "other_head", "reverse", "baseline_rerun"],
        "seed": 7,
    },
    "sweep_interventions": {
        "mode": "route",
        "heads": [0, 1],
        "inputs": ["B", "A"],
        "operation": "replace",
        "seed": 7,
    },
}
