from __future__ import annotations

import csv
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any

import numpy as np
from safetensors import safe_open

from deeptrainer import common, models

_DEFAULT_TILE = 64
_DEFAULT_MEMORY_BUDGET = 128 * 1024 * 1024
_DEFAULT_DISK_BUDGET = 256 * 1024 * 1024
_VALID_MODES = frozenset({"table", "heatmap", "line", "histogram"})
_VALID_EXPORT_FORMATS = frozenset({"npy", "csv", "json"})
_VALID_VALUE_MODES = frozenset({"raw", "converted"})

_ST_DTYPE_INFO: dict[str, tuple[str, int, Any]] = {
    "BOOL": ("bool", 1, np.bool_),
    "U8": ("uint8", 1, np.uint8),
    "I8": ("int8", 1, np.int8),
    "I16": ("int16", 2, np.int16),
    "U16": ("uint16", 2, np.uint16),
    "F16": ("float16", 2, np.float16),
    "BF16": ("bfloat16", 2, None),
    "I32": ("int32", 4, np.int32),
    "U32": ("uint32", 4, np.uint32),
    "F32": ("float32", 4, np.float32),
    "F64": ("float64", 8, np.float64),
    "I64": ("int64", 8, np.int64),
    "U64": ("uint64", 8, np.uint64),
    "F8_E5M2": ("float8_e5m2", 1, None),
    "F8_E4M3": ("float8_e4m3fn", 1, None),
}

_DTYPE_BY_NAME: dict[str, Any] = {
    "bool": np.bool_,
    "uint8": np.uint8,
    "int8": np.int8,
    "int16": np.int16,
    "uint16": np.uint16,
    "float16": np.float16,
    "int32": np.int32,
    "uint32": np.uint32,
    "float32": np.float32,
    "float64": np.float64,
    "int64": np.int64,
    "uint64": np.uint64,
}


def _ctx_check(ctx: Any) -> None:
    if ctx is not None and hasattr(ctx, "check"):
        ctx.check()


def _ctx_progress(ctx: Any, fraction: float, message: str) -> None:
    if ctx is not None and hasattr(ctx, "progress"):
        clamped = max(0.0, min(1.0, float(fraction)))
        ctx.progress(clamped, message)


def _ctx_memory_budget(params: dict[str, Any], ctx: Any) -> int:
    budget = int(ctx.memory) if ctx is not None and getattr(ctx, "memory", None) is not None else _DEFAULT_MEMORY_BUDGET
    if budget <= 0:
        raise ValueError(f"Memory budget must be positive, got {budget}")
    override = params.get("max_bytes")
    if override is not None:
        if isinstance(override, bool) or not isinstance(override, int) or override <= 0:
            raise ValueError(f"max_bytes must be a positive integer, got {override!r}")
        budget = min(budget, override)
    return budget


def _ctx_disk_budget(ctx: Any) -> int:
    budget = int(ctx.disk) if ctx is not None and getattr(ctx, "disk", None) is not None else _DEFAULT_DISK_BUDGET
    if budget <= 0:
        raise ValueError(f"Disk budget must be positive, got {budget}")
    return budget


def _guard_bytes(size: int, limit: int, label: str) -> None:
    if size > limit:
        common.guard(size, limit)
        raise ValueError(f"{label} requires {size} bytes, exceeding limit of {limit} bytes")


def _safe_child_path(root: Path, relative: str | Path, label: str) -> Path:
    rel_path = Path(relative)
    if rel_path.is_absolute():
        raise ValueError(f"{label} must be a relative path: {relative!r}")
    root_resolved = root.resolve()
    candidate = (root_resolved / rel_path).resolve()
    try:
        candidate.relative_to(root_resolved)
    except ValueError as exc:
        raise ValueError(f"{label} escapes root directory: {relative!r}") from exc
    return candidate


def _parse_special_scalar(val: Any) -> tuple[float, bool]:
    if val is None:
        return (math.nan, True)
    if isinstance(val, bool):
        return (1.0 if val else 0.0, False)
    if isinstance(val, (int, float, np.number)):
        return (float(val), False)
    if isinstance(val, str):
        token = val.strip().lower()
        if token == "nan":
            return (math.nan, False)
        if token in ("+inf", "inf", "+infinity", "infinity"):
            return (math.inf, False)
        if token in ("-inf", "-infinity"):
            return (-math.inf, False)
        try:
            return (float(val), False)
        except ValueError as exc:
            raise ValueError(f"Unsupported non-numeric array entry: {val!r}") from exc
    raise ValueError(f"Unsupported array entry type {type(val).__name__}: {val!r}")


def _infer_nested_shape(obj: Any) -> list[int]:
    if isinstance(obj, np.ndarray):
        return list(obj.shape)
    if isinstance(obj, (list, tuple)):
        if len(obj) == 0:
            return [0]
        first = _infer_nested_shape(obj[0])
        for item in obj[1:]:
            if _infer_nested_shape(item) != first:
                raise ValueError("Ragged nested sequence is not a valid tensor")
        return [len(obj)] + first
    return []


def _coerce_input_array(raw: Any) -> tuple[np.ndarray, np.ndarray, str]:
    if isinstance(raw, np.ndarray):
        if raw.dtype != np.dtype("O"):
            missing = np.zeros(raw.shape, dtype=bool)
            return raw, missing, str(raw.dtype)
        nested = raw.tolist()
        raw = nested

    if hasattr(raw, "detach") and hasattr(raw, "cpu") and hasattr(raw, "numpy"):
        arr = raw.detach().cpu().numpy()
        return arr, np.zeros(arr.shape, dtype=bool), str(arr.dtype)

    if not isinstance(raw, (list, tuple)):
        val, is_missing = _parse_special_scalar(raw)
        arr_f64 = np.array(val, dtype=np.float64)
        mask = np.array(is_missing, dtype=bool)
        dtype_name = "int64" if isinstance(raw, int) and not isinstance(raw, bool) else "float64"
        if dtype_name == "int64":
            return np.array(raw, dtype=np.int64), mask, dtype_name
        return arr_f64, mask, dtype_name

    shape = _infer_nested_shape(raw)
    total = int(math.prod(shape)) if shape else 1
    if total == 0:
        empty = np.empty(shape, dtype=np.float64)
        return empty, np.zeros(shape, dtype=bool), "float64"

    flat_vals: list[float] = []
    flat_missing: list[bool] = []
    all_int = True

    def _walk(node: Any) -> None:
        nonlocal all_int
        if isinstance(node, (list, tuple)):
            for item in node:
                _walk(item)
        else:
            if not (isinstance(node, int) and not isinstance(node, bool)):
                all_int = False
            v, m = _parse_special_scalar(node)
            flat_vals.append(v)
            flat_missing.append(m)

    _walk(raw)
    missing = np.asarray(flat_missing, dtype=bool).reshape(shape)
    if all_int and not np.any(missing):
        arr_int = np.asarray(raw, dtype=np.int64)
        return arr_int, missing, "int64"
    arr_f64 = np.asarray(flat_vals, dtype=np.float64).reshape(shape)
    return arr_f64, missing, "float64"


class _TensorSource:
    def __init__(
        self,
        *,
        kind: str,
        name: str,
        model_label: str,
        shape: list[int],
        dtype_name: str,
        itemsize: int,
        revision: str | None = None,
        shard_path: Path | None = None,
        st_dtype_code: str | None = None,
        root: Path | None = None,
        snapshots: dict | None = None,
        source_sha256: str | None = None,
        array: np.ndarray | None = None,
        missing_mask: np.ndarray | None = None,
    ) -> None:
        self.kind = kind
        self.name = name
        self.model_label = model_label
        self.shape = list(shape)
        self.dtype_name = dtype_name
        self.itemsize = itemsize
        self.revision = revision
        self.shard_path = shard_path
        self.st_dtype_code = st_dtype_code
        self.root, self.snapshots = root, snapshots
        self.source_sha256 = source_sha256
        self.array = array
        self.missing_mask = missing_mask

    @property
    def ndim(self) -> int:
        return len(self.shape)

    @property
    def full_bytes(self) -> int:
        elems = int(math.prod(self.shape)) if self.shape else 1
        return elems * self.itemsize

    def read_slice(
        self,
        index_items: list[int | tuple[int, int, int]],
        budget: int,
    ) -> tuple[np.ndarray, np.ndarray, int]:
        out_shape: list[int] = []
        span_shape: list[int] = []
        has_step = False
        for item in index_items:
            if isinstance(item, int):
                continue
            start, stop, step = item
            length = max(0, (stop - start + step - 1) // step)
            out_shape.append(length)
            span_shape.append(max(0, stop - start))
            if step != 1:
                has_step = True

        out_elems = int(math.prod(out_shape)) if out_shape else 1
        span_elems = int(math.prod(span_shape)) if span_shape else 1
        slice_bytes = out_elems * self.itemsize
        read_bytes = span_elems * self.itemsize
        _guard_bytes(max(slice_bytes, read_bytes), budget, f"Tensor slice of {self.name!r}")

        if self.kind == "safetensors":
            assert self.shard_path is not None
            if out_elems == 0:
                np_dt = _DTYPE_BY_NAME.get(self.dtype_name, np.float32)
                arr = np.empty(out_shape, dtype=np_dt)
                return arr, np.zeros(arr.shape, dtype=bool), 0

            needs_torch = self.st_dtype_code in ("BF16", "F8_E5M2", "F8_E4M3")
            framework = "pt" if needs_torch else "numpy"
            if needs_torch:
                import torch  # lazy import only for BF16/FP8 SafeTensors

            # Keep every streamed chunk attached to the verified catalogue snapshot.
            models._verify_paths(self.root, self.snapshots)
            with safe_open(str(self.shard_path), framework=framework) as handle:
                if self.ndim == 0:
                    raw_sub = handle.get_tensor(self.name)
                else:
                    sl = handle.get_slice(self.name)
                    st_idx: list[int | slice] = []
                    for item in index_items:
                        if isinstance(item, int):
                            st_idx.append(item)
                        else:
                            start, stop, _step = item
                            st_idx.append(slice(start, stop))
                    key: Any = st_idx[0] if len(st_idx) == 1 else tuple(st_idx)
                    raw_sub = sl[key]
            models._verify_paths(self.root, self.snapshots)

            if needs_torch:
                arr = raw_sub.to(torch.float32).cpu().numpy()
            else:
                arr = np.asarray(raw_sub)

            if has_step and arr.ndim > 0:
                step_key = tuple(
                    slice(None, None, item[2])
                    for item in index_items
                    if not isinstance(item, int)
                )
                arr = np.ascontiguousarray(arr[step_key])

            return arr, np.zeros(arr.shape, dtype=bool), int(arr.nbytes)

        assert self.array is not None and self.missing_mask is not None
        if self.ndim == 0:
            arr = self.array.copy()
            mask = self.missing_mask.copy()
            return arr, mask, int(arr.nbytes)

        np_idx: list[int | slice] = []
        for item in index_items:
            if isinstance(item, int):
                np_idx.append(item)
            else:
                np_idx.append(slice(item[0], item[1], item[2]))
        key_np: Any = np_idx[0] if len(np_idx) == 1 else tuple(np_idx)
        arr = np.asarray(self.array[key_np])
        mask = np.asarray(self.missing_mask[key_np], dtype=bool)
        return arr, mask, int(arr.nbytes)


def _open_source(params: dict[str, Any], ctx: Any) -> _TensorSource:
    budget = _ctx_memory_budget(params, ctx)
    raw = params.get("array")
    if raw is None:
        raw = params.get("values")
    label = "inline"
    if raw is None and params.get("fixture"):
        label = f"fixture:{params['fixture']}"
        raw = common.fixture(params["fixture"])
    if raw is not None:
        shape = list(raw.shape) if hasattr(raw,"shape") else _infer_nested_shape(raw)
        _guard_bytes(math.prod(shape) * (16 if hasattr(raw, "shape") else 64), budget, "inline input")
        arr, mask, dtype_name = _coerce_input_array(raw)
        name = str(params.get("name") or label.split(":")[-1])
        revision = common.digest({"name": name, "shape": list(arr.shape), "dtype": dtype_name,
                                  "values": hashlib.sha256(np.ascontiguousarray(arr)).hexdigest(),
                                  "missing": hashlib.sha256(np.ascontiguousarray(mask)).hexdigest()})
        source = _TensorSource(kind="memory", name=name, model_label=label,
                               shape=list(arr.shape), dtype_name=dtype_name,
                               itemsize=arr.dtype.itemsize, revision=revision, array=arr, missing_mask=mask)
    else:
        name = params.get("name")
        if not isinstance(name, str) or not name:
            raise ValueError("Parameter 'name' must be a non-empty tensor name string")
        path = params.get("model") or ""
        if path:
            # Use the same bounds, shard containment, duplicate detection and
            # content identity as import. Hash bytes without decoding the weights.
            info, root, snapshots = models._scan(path, ctx)
        else:
            info = models.inspect_model("")
        key = info["aliases"].get(name, name)
        if key not in info["tensors"]:
            raise ValueError(f"Tensor {name!r} not found in model")
        entry = info["tensors"][key]
        if path:
            code = entry["dtype"]
            if code not in _ST_DTYPE_INFO:
                raise ValueError(f"Unsupported SafeTensors dtype {code!r} for tensor {name!r}")
            dtype, itemsize, _ = _ST_DTYPE_INFO[code]
            file = entry["file"]
            source = _TensorSource(kind="safetensors", name=key, model_label=str(path),
                                   shape=list(entry["shape"]), dtype_name=dtype, itemsize=itemsize,
                                   revision=info["revision"], shard_path=snapshots[file][0],
                                   st_dtype_code=code, root=root, snapshots=snapshots,
                                   source_sha256=info["files"][file])
        else:
            _guard_bytes(entry["bytes"], budget, "TINY tensor")
            arr = np.asarray(common.fixture("TINY")["weights"][key], dtype=np.float32)
            source = _TensorSource(kind="memory", name=key, model_label="fixture:tiny",
                                   shape=list(arr.shape), dtype_name=str(arr.dtype),
                                   itemsize=arr.dtype.itemsize, revision=info["revision"],
                                   array=arr, missing_mask=np.zeros(arr.shape, dtype=bool))
    expected = params.get("revision") or params.get("expected_revision")
    if expected and expected != source.revision:
        raise ValueError("changed_source: tensor revision differs, reopen the model")
    return source


def _resolve_axis_labels(ndim: int, axes_param: Any) -> list[str]:
    if axes_param is None:
        return [f"axis_{i}" for i in range(ndim)]
    if not isinstance(axes_param, (list, tuple)) or len(axes_param) != ndim:
        raise ValueError(f"Expected {ndim} axis labels, got {axes_param!r}")
    labels: list[str] = []
    seen: set[str] = set()
    for item in axes_param:
        if not isinstance(item, str) or not item:
            raise ValueError(f"Axis label must be a non-empty string, got {item!r}")
        if item in seen:
            raise ValueError(f"Duplicate axis label: {item!r}")
        seen.add(item)
        labels.append(item)
    return labels


def _resolve_axis_index(axis_ref: Any, labels: list[str]) -> int:
    ndim = len(labels)
    if isinstance(axis_ref, bool):
        raise ValueError(f"Invalid axis reference: {axis_ref!r}")
    if isinstance(axis_ref, int):
        if axis_ref < 0 or axis_ref >= ndim:
            raise ValueError(f"Axis index {axis_ref} out of bounds for rank {ndim}")
        return axis_ref
    if isinstance(axis_ref, str):
        if axis_ref in labels:
            return labels.index(axis_ref)
        if axis_ref.isdigit():
            idx = int(axis_ref)
            if 0 <= idx < ndim:
                return idx
        raise ValueError(f"Unknown axis label {axis_ref!r} (available: {labels})")
    raise ValueError(f"Invalid axis reference: {axis_ref!r}")


def _validate_index(idx: Any, dim: int, label: str, axis_idx: int) -> int:
    if isinstance(idx, bool) or not isinstance(idx, int):
        raise ValueError(f"Fixed index for axis {label!r} (axis {axis_idx}) must be an integer, got {idx!r}")
    if idx < 0 or idx >= dim:
        raise ValueError(f"Index {idx} out of bounds for axis {label!r} (axis {axis_idx}) with size {dim}")
    return idx


def _parse_range(
    spec: Any,
    dim: int,
    label: str,
    *,
    default_span: int = _DEFAULT_TILE,
    explicit_count: int | None = None,
) -> tuple[int, int, int]:
    if spec is None:
        span = explicit_count if explicit_count is not None else default_span
        return (0, min(dim, max(0, span)), 1)

    if isinstance(spec, bool):
        raise ValueError(f"Invalid range for {label}: boolean is not allowed")

    if isinstance(spec, int):
        if spec < 0 or spec >= dim:
            raise ValueError(f"Index {spec} out of bounds for {label} with size {dim}")
        span = explicit_count if explicit_count is not None else default_span
        if isinstance(span, bool) or not isinstance(span, int) or span < 1:
            raise ValueError(f"Tile span must be a positive integer, got {span!r}")
        return (spec, min(dim, spec + span), 1)

    if isinstance(spec, str):
        text = spec.strip()
        if ":" not in text:
            try:
                idx = int(text)
            except ValueError as exc:
                raise ValueError(f"Invalid range string for {label}: {spec!r}") from exc
            return _parse_range(idx, dim, label, default_span=default_span, explicit_count=explicit_count)
        parts = text.split(":")
        if len(parts) not in (2, 3):
            raise ValueError(f"Invalid slice syntax for {label}: {spec!r}")
        start = int(parts[0]) if parts[0] != "" else 0
        stop = int(parts[1]) if parts[1] != "" else dim
        step = int(parts[2]) if len(parts) == 3 and parts[2] != "" else 1
        return _validate_range_tuple(start, stop, step, dim, label)

    if isinstance(spec, dict):
        start = spec.get("start", 0)
        stop = spec.get("stop", dim if "stop" not in spec else spec["stop"])
        step = spec.get("step", 1)
        return _validate_range_tuple(start, stop, step, dim, label)

    if isinstance(spec, (list, tuple)):
        if len(spec) == 2:
            return _validate_range_tuple(spec[0], spec[1], 1, dim, label)
        if len(spec) == 3:
            return _validate_range_tuple(spec[0], spec[1], spec[2], dim, label)
        raise ValueError(f"Range for {label} must have 2 or 3 elements [start, stop[, step]], got {spec!r}")

    raise ValueError(f"Unsupported range specification for {label}: {spec!r}")


def _validate_range_tuple(start: Any, stop: Any, step: Any, dim: int, label: str) -> tuple[int, int, int]:
    for name, val in (("start", start), ("stop", stop), ("step", step)):
        if isinstance(val, bool) or not isinstance(val, int):
            raise ValueError(f"Range {name} for {label} must be an integer, got {val!r}")
    if step < 1:
        raise ValueError(f"Range step for {label} must be >= 1, got {step}")
    if start < 0 or stop < 0 or start > dim or stop > dim:
        raise ValueError(f"Range [{start}, {stop}) out of bounds for {label} with size {dim}")
    if start > stop:
        raise ValueError(f"Range start ({start}) must be <= stop ({stop}) for {label}")
    return (start, stop, step)


def _build_slice_plan(
    source: _TensorSource,
    params: dict[str, Any],
    *,
    default_span: int = _DEFAULT_TILE,
) -> dict[str, Any]:
    reset = bool(params.get("reset", False))
    ndim = source.ndim
    labels = _resolve_axis_labels(ndim, params.get("axes"))
    transpose = False if reset else bool(params.get("transpose", False))

    row_count = params.get("rows") or params.get("height") or params.get("tile_size")
    col_count = params.get("columns") or params.get("width") or params.get("tile_size")
    row_spec = None if reset else params.get("row")
    col_spec = None if reset else params.get("column")
    fixed_param = None if reset else (params.get("fixed") if params.get("fixed") is not None else params.get("indices"))
    slices_param = None if reset else params.get("slices")
    display_axes_param = None if reset else params.get("display_axes")

    if ndim == 0:
        if fixed_param:
            raise ValueError("Cannot specify fixed axis indices for a 0D scalar tensor")
        if slices_param:
            raise ValueError("Cannot specify axis slices for a 0D scalar tensor")
        if row_spec is not None:
            _parse_range(row_spec, 1, "row", default_span=1)
        if col_spec is not None:
            _parse_range(col_spec, 1, "column", default_span=1)
        return {
            "labels": labels,
            "index_items": [],
            "fixed": {},
            "ranges": {},
            "free_axes": [],
            "swap_before_transpose": False,
            "transpose": transpose,
            "row_axis": "scalar_row",
            "column_axis": "scalar_col",
            "row_range": [0, 1, 1],
            "column_range": [0, 1, 1],
            "display_axes": ["scalar_col", "scalar_row"] if transpose else ["scalar_row", "scalar_col"],
        }

    if ndim == 1:
        dim0 = source.shape[0]
        fixed_map: dict[int, int] = {}
        if fixed_param:
            if not isinstance(fixed_param, dict):
                raise ValueError("Parameter 'fixed' must be a mapping of axis -> index")
            for k, v in fixed_param.items():
                ax = _resolve_axis_index(k, labels)
                fixed_map[ax] = _validate_index(v, source.shape[ax], labels[ax], ax)

        if slices_param is not None:
            if not isinstance(slices_param, (list, tuple)) or len(slices_param) != 1:
                raise ValueError(f"Parameter 'slices' must have length 1 for 1D tensor, got {slices_param!r}")
            s0 = slices_param[0]
            if isinstance(s0, int) and not isinstance(s0, bool):
                idx0 = _validate_index(s0, dim0, labels[0], 0)
                rng0 = (idx0, idx0 + 1, 1)
            else:
                rng0 = _parse_range(s0, dim0, labels[0], default_span=default_span)
        elif 0 in fixed_map:
            idx0 = fixed_map[0]
            rng0 = (idx0, idx0 + 1, 1)
        elif col_spec is not None and row_spec is None:
            rng0 = _parse_range(col_spec, dim0, labels[0], default_span=default_span, explicit_count=col_count)
        elif row_spec is not None and col_spec is None:
            rng0 = _parse_range(row_spec, dim0, labels[0], default_span=default_span, explicit_count=row_count)
        elif row_spec is not None and col_spec is not None:
            _parse_range(row_spec, 1, "row", default_span=1)
            rng0 = _parse_range(col_spec, dim0, labels[0], default_span=default_span, explicit_count=col_count)
        else:
            rng0 = _parse_range(None, dim0, labels[0], default_span=default_span, explicit_count=col_count)

        row_ax_lbl = labels[0] if transpose else "singleton"
        col_ax_lbl = "singleton" if transpose else labels[0]
        row_rng = list(rng0) if transpose else [0, 1, 1]
        col_rng = [0, 1, 1] if transpose else list(rng0)
        return {
            "labels": labels,
            "index_items": [rng0],
            "fixed": {labels[k]: v for k, v in fixed_map.items()},
            "ranges": {labels[0]: list(rng0)},
            "free_axes": [0],
            "swap_before_transpose": False,
            "transpose": transpose,
            "row_axis": row_ax_lbl,
            "column_axis": col_ax_lbl,
            "row_range": row_rng,
            "column_range": col_rng,
            "display_axes": [row_ax_lbl, col_ax_lbl],
        }

    # ndim >= 2
    fixed_map = {}
    range_map: dict[int, tuple[int, int, int]] = {}

    if slices_param is not None:
        if not isinstance(slices_param, (list, tuple)) or len(slices_param) != ndim:
            raise ValueError(f"Parameter 'slices' must have length {ndim}, got {slices_param!r}")
        for ax, entry in enumerate(slices_param):
            if isinstance(entry, int) and not isinstance(entry, bool):
                fixed_map[ax] = _validate_index(entry, source.shape[ax], labels[ax], ax)
            elif entry is None:
                range_map[ax] = _parse_range(None, source.shape[ax], labels[ax], default_span=default_span)
            else:
                range_map[ax] = _parse_range(entry, source.shape[ax], labels[ax], default_span=default_span)

    if fixed_param is not None:
        if not isinstance(fixed_param, dict):
            raise ValueError("Parameter 'fixed' must be a mapping of axis -> index")
        for k, v in fixed_param.items():
            ax = _resolve_axis_index(k, labels)
            if isinstance(v, (list, tuple, dict, str)):
                range_map[ax] = _parse_range(v, source.shape[ax], labels[ax], default_span=default_span)
                fixed_map.pop(ax, None)
            else:
                fixed_map[ax] = _validate_index(v, source.shape[ax], labels[ax], ax)
                range_map.pop(ax, None)

    if display_axes_param is not None:
        if not isinstance(display_axes_param, (list, tuple)) or len(display_axes_param) != 2:
            raise ValueError(f"display_axes must specify exactly 2 axes, got {display_axes_param!r}")
        r_ax = _resolve_axis_index(display_axes_param[0], labels)
        c_ax = _resolve_axis_index(display_axes_param[1], labels)
        if r_ax == c_ax:
            raise ValueError(f"display_axes must be two distinct axes, got {display_axes_param!r}")
        if r_ax in fixed_map or c_ax in fixed_map:
            raise ValueError("Cannot fix an axis that is selected in display_axes")
        free_axes = [r_ax, c_ax]
    else:
        unfixed = [ax for ax in range(ndim) if ax not in fixed_map]
        if len(unfixed) < 2:
            raise ValueError(f"At least 2 unfixed axes are required for a 2D slice; fixed={list(fixed_map.keys())}")
        if len(unfixed) > 2:
            for ax in unfixed[:-2]:
                if source.shape[ax] == 0:
                    raise ValueError(f"Cannot auto-fix empty axis {labels[ax]!r} (axis {ax})")
                fixed_map[ax] = 0
            unfixed = unfixed[-2:]
        r_ax, c_ax = unfixed[0], unfixed[1]
        free_axes = [r_ax, c_ax]

    for ax in range(ndim):
        if ax not in fixed_map and ax not in free_axes:
            if source.shape[ax] == 0:
                raise ValueError(f"Cannot auto-fix empty axis {labels[ax]!r} (axis {ax})")
            fixed_map[ax] = 0

    if row_spec is not None or r_ax not in range_map:
        range_map[r_ax] = _parse_range(
            row_spec,
            source.shape[r_ax],
            labels[r_ax],
            default_span=default_span,
            explicit_count=row_count,
        )
    if col_spec is not None or c_ax not in range_map:
        range_map[c_ax] = _parse_range(
            col_spec,
            source.shape[c_ax],
            labels[c_ax],
            default_span=default_span,
            explicit_count=col_count,
        )

    index_items: list[int | tuple[int, int, int]] = []
    for ax in range(ndim):
        if ax in fixed_map:
            index_items.append(fixed_map[ax])
        else:
            index_items.append(range_map[ax])

    swap_before_transpose = r_ax > c_ax
    r_rng = list(range_map[r_ax])
    c_rng = list(range_map[c_ax])

    if transpose:
        disp_row_lbl, disp_col_lbl = labels[c_ax], labels[r_ax]
        disp_row_rng, disp_col_rng = c_rng, r_rng
    else:
        disp_row_lbl, disp_col_lbl = labels[r_ax], labels[c_ax]
        disp_row_rng, disp_col_rng = r_rng, c_rng

    return {
        "labels": labels,
        "index_items": index_items,
        "fixed": {labels[ax]: fixed_map[ax] for ax in sorted(fixed_map)},
        "ranges": {labels[ax]: list(range_map[ax]) for ax in sorted(range_map)},
        "free_axes": free_axes,
        "swap_before_transpose": swap_before_transpose,
        "transpose": transpose,
        "row_axis": disp_row_lbl,
        "column_axis": disp_col_lbl,
        "row_range": disp_row_rng,
        "column_range": disp_col_rng,
        "display_axes": [disp_row_lbl, disp_col_lbl],
    }


def _to_2d_array(
    arr: np.ndarray,
    mask: np.ndarray,
    plan: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray]:
    if arr.ndim == 0:
        arr2 = arr.reshape(1, 1)
        mask2 = mask.reshape(1, 1)
    elif arr.ndim == 1:
        arr2 = arr.reshape(1, arr.shape[0])
        mask2 = mask.reshape(1, mask.shape[0])
    elif arr.ndim == 2:
        arr2 = arr
        mask2 = mask
    else:
        raise ValueError(f"Expected sliced array of rank <= 2, got rank {arr.ndim}")

    if plan["swap_before_transpose"]:
        arr2 = arr2.T
        mask2 = mask2.T
    if plan["transpose"]:
        arr2 = arr2.T
        mask2 = mask2.T
    return np.ascontiguousarray(arr2), np.ascontiguousarray(mask2)


def _scalar_to_json(val: Any, is_missing: bool) -> Any:
    if is_missing:
        return None
    if isinstance(val, (bool, np.bool_)):
        return bool(val)
    if isinstance(val, (int, np.integer)):
        return int(val)
    fval = float(val)
    if math.isnan(fval):
        return "NaN"
    if math.isinf(fval):
        return "+Inf" if fval > 0 else "-Inf"
    return fval


def _array_2d_to_json(arr2: np.ndarray, mask2: np.ndarray) -> list[list[Any]]:
    if not np.any(mask2):
        if np.issubdtype(arr2.dtype, np.integer) or arr2.dtype == np.bool_:
            return arr2.tolist()
        if np.issubdtype(arr2.dtype, np.floating) and bool(np.all(np.isfinite(arr2))):
            return arr2.tolist()

    nrows, ncols = arr2.shape
    rows: list[list[Any]] = []
    for r in range(nrows):
        row_out: list[Any] = []
        for c in range(ncols):
            row_out.append(_scalar_to_json(arr2[r, c], bool(mask2[r, c])))
        rows.append(row_out)
    return rows


def _compute_stats_array(arr: np.ndarray, missing_mask: np.ndarray) -> dict[str, Any]:
    total = int(arr.size)
    missing = int(np.count_nonzero(missing_mask))
    if total == 0 or missing == total:
        return {
            "total": total,
            "finite": 0,
            "missing": missing,
            "nan": 0,
            "pos_inf": 0,
            "neg_inf": 0,
            "nonfinite": 0,
            "min": None,
            "max": None,
            "mean": None,
            "std": None,
            "population_std": None,
            "l2_norm": None,
            "has_finite": False,
            "precision": "float64",
        }

    vals64 = arr.astype(np.float64, copy=False)
    present = vals64[~missing_mask] if missing > 0 else vals64.ravel()
    nan_count = int(np.count_nonzero(np.isnan(present)))
    pos_inf_count = int(np.count_nonzero(np.isposinf(present)))
    neg_inf_count = int(np.count_nonzero(np.isneginf(present)))
    finite_vals = present[np.isfinite(present)]
    finite_count = int(finite_vals.size)

    if finite_count == 0:
        return {
            "total": total,
            "finite": 0,
            "missing": missing,
            "nan": nan_count,
            "pos_inf": pos_inf_count,
            "neg_inf": neg_inf_count,
            "nonfinite": nan_count + pos_inf_count + neg_inf_count,
            "min": None,
            "max": None,
            "mean": None,
            "std": None,
            "population_std": None,
            "l2_norm": None,
            "has_finite": False,
            "precision": "float64",
        }

    vmin = float(np.min(finite_vals))
    vmax = float(np.max(finite_vals))
    mean = float(np.mean(finite_vals, dtype=np.float64))
    pop_std = float(np.std(finite_vals, ddof=0, dtype=np.float64))
    max_abs = float(np.max(np.abs(finite_vals)))
    if max_abs == 0.0:
        l2_norm = 0.0
    else:
        scaled = finite_vals / max_abs
        l2_norm = float(max_abs * math.sqrt(float(np.sum(scaled * scaled, dtype=np.float64))))

    return {
        "total": total,
        "finite": finite_count,
        "missing": missing,
        "nan": nan_count,
        "pos_inf": pos_inf_count,
        "neg_inf": neg_inf_count,
        "nonfinite": nan_count + pos_inf_count + neg_inf_count,
        "min": vmin,
        "max": vmax,
        "mean": mean,
        "std": pop_std,
        "population_std": pop_std,
        "l2_norm": l2_norm,
        "has_finite": True,
        "precision": "float64",
    }


def _compute_visual_scale(
    arr2: np.ndarray,
    mask2: np.ndarray,
    params: dict[str, Any],
    *,
    include_cells_default: bool = False,
) -> dict[str, Any]:
    reset = bool(params.get("reset", False))
    mode = str(params.get("mode", "table")).lower()
    if mode not in _VALID_MODES:
        raise ValueError(f"Unsupported visual mode {mode!r}; expected one of {sorted(_VALID_MODES)}")

    symmetric = False if reset else bool(params.get("symmetric", False))
    vmin_in = None if reset else params.get("vmin")
    vmax_in = None if reset else params.get("vmax")
    bins = int(params.get("bins", 16))
    if bins < 1:
        raise ValueError(f"Histogram bins must be >= 1, got {bins}")

    for bound_name, bound_val in (("vmin", vmin_in), ("vmax", vmax_in)):
        if bound_val is not None:
            if isinstance(bound_val, bool) or not isinstance(bound_val, (int, float)):
                raise ValueError(f"{bound_name} must be a finite number, got {bound_val!r}")
            if not math.isfinite(float(bound_val)):
                raise ValueError(f"{bound_name} must be finite, got {bound_val!r}")

    vals64 = arr2.astype(np.float64, copy=False)
    finite_mask = (~mask2) & np.isfinite(vals64)
    finite_vals = vals64[finite_mask]

    eff_vmin: float | None
    eff_vmax: float | None
    if vmin_in is not None and vmax_in is not None:
        lo, hi = float(vmin_in), float(vmax_in)
        if lo > hi:
            raise ValueError(f"vmin ({lo}) must be <= vmax ({hi})")
        if symmetric:
            lim = max(abs(lo), abs(hi))
            eff_vmin, eff_vmax = -lim, lim
        else:
            eff_vmin, eff_vmax = lo, hi
    elif vmin_in is not None or vmax_in is not None:
        auto_lo = float(np.min(finite_vals)) if finite_vals.size > 0 else 0.0
        auto_hi = float(np.max(finite_vals)) if finite_vals.size > 0 else 0.0
        lo = float(vmin_in) if vmin_in is not None else auto_lo
        hi = float(vmax_in) if vmax_in is not None else auto_hi
        if lo > hi:
            raise ValueError(f"Effective vmin ({lo}) must be <= vmax ({hi})")
        if symmetric:
            lim = max(abs(lo), abs(hi))
            eff_vmin, eff_vmax = -lim, lim
        else:
            eff_vmin, eff_vmax = lo, hi
    elif finite_vals.size > 0:
        if symmetric:
            lim = float(np.max(np.abs(finite_vals)))
            eff_vmin, eff_vmax = -lim, lim
        else:
            eff_vmin = float(np.min(finite_vals))
            eff_vmax = float(np.max(finite_vals))
    else:
        eff_vmin, eff_vmax = None, None

    clipped_low = int(np.count_nonzero(finite_vals < eff_vmin)) if eff_vmin is not None and finite_vals.size > 0 else 0
    clipped_high = int(np.count_nonzero(finite_vals > eff_vmax)) if eff_vmax is not None and finite_vals.size > 0 else 0
    clipped_total = clipped_low + clipped_high

    nonfinite_counts = {
        "nan": int(np.count_nonzero((~mask2) & np.isnan(vals64))),
        "+inf": int(np.count_nonzero((~mask2) & np.isposinf(vals64))),
        "-inf": int(np.count_nonzero((~mask2) & np.isneginf(vals64))),
        "missing": int(np.count_nonzero(mask2)),
    }

    result: dict[str, Any] = {
        "mode": mode,
        "vmin": eff_vmin,
        "vmax": eff_vmax,
        "symmetric": symmetric,
        "clipped_low": clipped_low,
        "clipped_high": clipped_high,
        "clipped_total": clipped_total,
        "nonfinite_counts": nonfinite_counts,
    }

    include_cells_param = params.get("include_cells")
    if include_cells_param is None:
        include_cells = (
            include_cells_default
            or vmin_in is not None
            or vmax_in is not None
            or mode == "heatmap"
            or (arr2.size <= 256)
        )
    else:
        include_cells = bool(include_cells_param)

    if include_cells and arr2.size <= 4096:
        nrows, ncols = arr2.shape
        cells: list[list[dict[str, Any]]] = []
        for r in range(nrows):
            row_cells: list[dict[str, Any]] = []
            for c in range(ncols):
                is_miss = bool(mask2[r, c])
                raw_json = _scalar_to_json(arr2[r, c], is_miss)
                if is_miss:
                    row_cells.append(
                        {
                            "row": r,
                            "col": c,
                            "raw": None,
                            "display": None,
                            "clipped": False,
                            "clip_side": None,
                            "marker": "missing",
                            "tooltip": "missing",
                        }
                    )
                    continue
                fv = float(vals64[r, c])
                if math.isnan(fv):
                    row_cells.append(
                        {
                            "row": r,
                            "col": c,
                            "raw": "NaN",
                            "display": None,
                            "clipped": False,
                            "clip_side": None,
                            "marker": "nan",
                            "tooltip": "NaN",
                        }
                    )
                elif math.isinf(fv):
                    tag = "+inf" if fv > 0 else "-inf"
                    raw_tag = "+Inf" if fv > 0 else "-Inf"
                    row_cells.append(
                        {
                            "row": r,
                            "col": c,
                            "raw": raw_tag,
                            "display": None,
                            "clipped": False,
                            "clip_side": None,
                            "marker": tag,
                            "tooltip": raw_tag,
                        }
                    )
                else:
                    disp = fv
                    clipped = False
                    side: str | None = None
                    marker = "finite"
                    if eff_vmin is not None and fv < eff_vmin:
                        disp = eff_vmin
                        clipped = True
                        side = "low"
                        marker = "clipped_low"
                    elif eff_vmax is not None and fv > eff_vmax:
                        disp = eff_vmax
                        clipped = True
                        side = "high"
                        marker = "clipped_high"
                    row_cells.append(
                        {
                            "row": r,
                            "col": c,
                            "raw": raw_json,
                            "display": disp,
                            "clipped": clipped,
                            "clip_side": side,
                            "marker": marker,
                            "tooltip": repr(raw_json),
                        }
                    )
            cells.append(row_cells)
        result["cells"] = cells

    if mode == "histogram" or bool(params.get("include_histogram", False)):
        if finite_vals.size == 0:
            result["histogram"] = {"bins": bins, "edges": [], "counts": [], "finite_count": 0}
        else:
            if eff_vmin is not None and eff_vmax is not None:
                if eff_vmin < eff_vmax:
                    h_range = (eff_vmin, eff_vmax)
                else:
                    h_range = (eff_vmin - 0.5, eff_vmax + 0.5)
            else:
                h_range = None
            counts, edges = np.histogram(finite_vals, bins=bins, range=h_range)
            result["histogram"] = {
                "bins": bins,
                "edges": [float(e) for e in edges.tolist()],
                "counts": [int(c) for c in counts.tolist()],
                "finite_count": int(finite_vals.size),
            }

    if mode == "line":
        nrows, ncols = arr2.shape
        series = []
        for r in range(nrows):
            series.append(
                {
                    "series_index": r,
                    "x": list(range(ncols)),
                    "values": [_scalar_to_json(arr2[r, c], bool(mask2[r, c])) for c in range(ncols)],
                }
            )
        result["series"] = series

    return result


def transpose_result(result: dict[str, Any]) -> dict[str, Any]:
    """Return a transposed view of a tensor_slice result; applying twice restores exact coordinates."""
    values = result.get("values")
    if not isinstance(values, list):
        raise ValueError("Result does not contain a 2D 'values' list")
    nrows = len(values)
    ncols = len(values[0]) if nrows > 0 else 0
    transposed_values = [[values[r][c] for r in range(nrows)] for c in range(ncols)]

    coords = dict(result.get("coordinates", {}))
    old_row_axis = coords.get("row_axis")
    old_col_axis = coords.get("column_axis")
    old_row_range = coords.get("row_range")
    old_col_range = coords.get("column_range")
    new_transposed = not bool(coords.get("transposed", result.get("transposed", False)))

    coords["row_axis"] = old_col_axis
    coords["column_axis"] = old_row_axis
    coords["row_range"] = old_col_range
    coords["column_range"] = old_row_range
    coords["transposed"] = new_transposed

    display_axes = list(result.get("display_axes", [old_row_axis, old_col_axis]))
    if len(display_axes) == 2:
        display_axes = [display_axes[1], display_axes[0]]

    out = dict(result)
    out["values"] = transposed_values
    out["slice_shape"] = [ncols, nrows]
    out["display_axes"] = display_axes
    out["transposed"] = new_transposed
    out["coordinates"] = coords
    return out


def _coordinates_from_plan(plan: dict[str, Any]) -> dict[str, Any]:
    return {
        "fixed": dict(plan["fixed"]),
        "ranges": {k: list(v) for k, v in plan["ranges"].items()},
        "row_axis": plan["row_axis"],
        "column_axis": plan["column_axis"],
        "row_range": list(plan["row_range"]),
        "column_range": list(plan["column_range"]),
        "transposed": bool(plan["transpose"]),
    }


def _guard_display(source, plan, params, budget, *, values):
    rows, cols = _slice_2d_dims(plan, source)
    count = rows * cols
    cells = params.get("include_cells")
    if cells is None:
        cells = (not values or count <= 256 or params.get("mode") == "heatmap"
                 or params.get("vmin") is not None or params.get("vmax") is not None)
    # Numeric buffers, masks, Python scalar conversion and optional per-cell dictionaries.
    cost = count * (160 if values or params.get("mode") == "line" else 96)
    if cells and count <= 4096:
        cost += count * 448
    if params.get("mode") == "histogram" or params.get("include_histogram"):
        cost += 128 * int(params.get("bins", 16))
    _guard_bytes(cost, budget, "display tile")


def tensor_slice(params: dict[str, Any], ctx: Any) -> dict[str, Any]:
    _ctx_check(ctx)
    _ctx_progress(ctx, 0.0, "Resolving tensor metadata")
    budget = _ctx_memory_budget(params, ctx)
    source = _open_source(params, ctx)
    plan = _build_slice_plan(source, params, default_span=_DEFAULT_TILE)

    _ctx_check(ctx)
    _guard_display(source, plan, params, budget, values=True)
    _ctx_progress(ctx, 0.3, f"Reading bounded slice of {source.name}")
    arr, mask, slice_bytes = source.read_slice(plan["index_items"], budget)
    arr2, mask2 = _to_2d_array(arr, mask, plan)

    _ctx_check(ctx)
    _ctx_progress(ctx, 0.7, "Computing summary statistics")
    stats = _compute_stats_array(arr2, mask2)
    scale = _compute_visual_scale(arr2, mask2, params, include_cells_default=False)
    values = _array_2d_to_json(arr2, mask2)

    _ctx_progress(ctx, 1.0, "Slice ready")
    return {
        "name": source.name,
        "model": source.model_label,
        "revision": source.revision,
        "dtype": source.dtype_name,
        "ndim": source.ndim,
        "shape": list(source.shape),
        "slice_shape": [int(arr2.shape[0]), int(arr2.shape[1])],
        "axes": list(plan["labels"]),
        "display_axes": list(plan["display_axes"]),
        "transposed": bool(plan["transpose"]),
        "coordinates": _coordinates_from_plan(plan),
        "values": values,
        "stats": stats,
        "scale": scale,
        "access": {
            "method": "safetensors_slice" if source.kind == "safetensors" else "memory",
            "bounded": True,
            "full_tensor_loaded": source.kind != "safetensors",
            "slice_bytes": slice_bytes,
            "full_bytes": source.full_bytes,
            "budget_bytes": budget,
        },
        "completeness": "exact",
    }


def _streamed_safetensors_stats(
    source: _TensorSource,
    budget: int,
    ctx: Any,
) -> tuple[dict[str, Any], int]:
    assert source.shard_path is not None
    if source.ndim == 0 or source.shape[0] == 0:
        arr, mask, _ = source.read_slice([], budget)
        return _compute_stats_array(arr, mask), 1

    outer_dim = source.shape[0]
    row_elems = int(math.prod(source.shape[1:])) if source.ndim > 1 else 1
    bytes_per_row = max(1, row_elems * (source.itemsize + 64))
    _guard_bytes(bytes_per_row, budget, "minimum streaming row")
    chunk_budget = budget
    chunk_rows = max(1, min(outer_dim, chunk_budget // bytes_per_row))
    if chunk_rows * row_elems * source.itemsize > budget:
        _guard_bytes(chunk_rows * row_elems * source.itemsize, budget, f"Minimum streaming row of {source.name!r}")

    total = 0
    finite_count = 0
    nan_count = 0
    pos_inf_count = 0
    neg_inf_count = 0
    vmin: float | None = None
    vmax: float | None = None
    mean = 0.0
    m2 = 0.0
    l2_scale = 0.0
    l2_ssq = 0.0

    tail_slices = [(0, d, 1) for d in source.shape[1:]]
    for r0 in range(0, outer_dim, chunk_rows):
        _ctx_check(ctx)
        r1 = min(outer_dim, r0 + chunk_rows)
        _ctx_progress(ctx, r0 / max(1, outer_dim), f"Streaming stats rows {r0}:{r1}")
        chunk, _mask, _ = source.read_slice([(r0, r1, 1)] + tail_slices, budget)
        vals64 = chunk.astype(np.float64, copy=False).ravel()
        total += int(vals64.size)
        nan_count += int(np.count_nonzero(np.isnan(vals64)))
        pos_inf_count += int(np.count_nonzero(np.isposinf(vals64)))
        neg_inf_count += int(np.count_nonzero(np.isneginf(vals64)))
        fin = vals64[np.isfinite(vals64)]
        n_b = int(fin.size)
        if n_b == 0:
            continue

        c_min = float(np.min(fin))
        c_max = float(np.max(fin))
        vmin = c_min if vmin is None else min(vmin, c_min)
        vmax = c_max if vmax is None else max(vmax, c_max)

        m_b = float(np.mean(fin, dtype=np.float64))
        diff_b = fin - m_b
        m2_b = float(np.sum(diff_b * diff_b, dtype=np.float64))
        if finite_count == 0:
            finite_count = n_b
            mean = m_b
            m2 = m2_b
        else:
            delta = m_b - mean
            n_new = finite_count + n_b
            mean = mean + delta * (n_b / n_new)
            m2 = m2 + m2_b + delta * delta * (finite_count * n_b / n_new)
            finite_count = n_new

        c_max_abs = float(np.max(np.abs(fin)))
        if c_max_abs > 0.0:
            if c_max_abs > l2_scale:
                ratio = l2_scale / c_max_abs
                l2_ssq = l2_ssq * (ratio * ratio) + float(np.sum((fin / c_max_abs) ** 2, dtype=np.float64))
                l2_scale = c_max_abs
            else:
                l2_ssq += float(np.sum((fin / l2_scale) ** 2, dtype=np.float64))

    if finite_count == 0:
        stats = {
            "total": total,
            "finite": 0,
            "missing": 0,
            "nan": nan_count,
            "pos_inf": pos_inf_count,
            "neg_inf": neg_inf_count,
            "nonfinite": nan_count + pos_inf_count + neg_inf_count,
            "min": None,
            "max": None,
            "mean": None,
            "std": None,
            "population_std": None,
            "l2_norm": None,
            "has_finite": False,
            "precision": "float64",
        }
    else:
        pop_std = math.sqrt(max(0.0, m2 / finite_count))
        l2_norm = l2_scale * math.sqrt(l2_ssq) if l2_scale > 0.0 else 0.0
        stats = {
            "total": total,
            "finite": finite_count,
            "missing": 0,
            "nan": nan_count,
            "pos_inf": pos_inf_count,
            "neg_inf": neg_inf_count,
            "nonfinite": nan_count + pos_inf_count + neg_inf_count,
            "min": vmin,
            "max": vmax,
            "mean": mean,
            "std": pop_std,
            "population_std": pop_std,
            "l2_norm": l2_norm,
            "has_finite": True,
            "precision": "float64",
        }
    return stats, chunk_rows


def tensor_stats(params: dict[str, Any], ctx: Any) -> dict[str, Any]:
    _ctx_check(ctx)
    budget = _ctx_memory_budget(params, ctx)
    source = _open_source(params, ctx)

    has_explicit_slice = any(
        params.get(k) is not None for k in ("row", "column", "fixed", "indices", "slices", "display_axes")
    )

    if source.kind == "safetensors" and not has_explicit_slice:
        full_work_bytes = source.full_bytes + math.prod(source.shape) * 96
        if full_work_bytes > budget:
            stats, chunk_rows = _streamed_safetensors_stats(source, budget, ctx)
            _ctx_progress(ctx, 1.0, "Streamed statistics complete")
            return {
                "name": source.name,
                "model": source.model_label,
                "revision": source.revision,
                "dtype": source.dtype_name,
                "shape": list(source.shape),
                "stats": stats,
                "scale": None,
                "method": "streamed",
                "chunk_rows": chunk_rows,
                "approximation_status": "exact",
                "budget_bytes": budget,
            }

    default_span = max(source.shape) if (source.shape and not has_explicit_slice) else _DEFAULT_TILE
    plan = _build_slice_plan(source, params, default_span=max(1, default_span))
    _guard_display(source, plan, params, budget, values=False)
    arr, mask, _ = source.read_slice(plan["index_items"], budget)
    arr2, mask2 = _to_2d_array(arr, mask, plan)
    stats = _compute_stats_array(arr2, mask2)
    scale = _compute_visual_scale(arr2, mask2, params, include_cells_default=True)
    _ctx_progress(ctx, 1.0, "Statistics complete")
    return {
        "name": source.name,
        "model": source.model_label,
        "revision": source.revision,
        "dtype": source.dtype_name,
        "shape": list(source.shape),
        "slice_shape": [int(arr2.shape[0]), int(arr2.shape[1])],
        "coordinates": _coordinates_from_plan(plan),
        "stats": stats,
        "scale": scale,
        "method": "exact",
        "approximation_status": "exact",
        "budget_bytes": budget,
    }


def _estimate_full_svd_bytes(m: int, n: int) -> int:
    r = min(m, n)
    # Float64 matrix + U + Vt + S + LAPACK workspace estimate
    return (m * n + m * r + r * n + r + max(m, n) * r) * 8


def _estimate_truncated_svd_bytes(m: int, n: int, rank: int, oversampling: int) -> int:
    l = min(min(m, n), rank + oversampling)
    base = (2 * m + 2 * n) * l * 8
    min_chunk = n * 16
    return base + min_chunk


def _slice_2d_dims(plan: dict[str, Any], source: _TensorSource) -> tuple[int, int]:
    if source.ndim == 0:
        return (1, 1)
    if source.ndim == 1:
        r0 = plan["ranges"][plan["labels"][0]]
        length = max(0, (r0[1] - r0[0] + r0[2] - 1) // r0[2])
        return (length, 1) if plan["transpose"] else (1, length)
    rr = plan["row_range"]
    cr = plan["column_range"]
    nrows = max(0, (rr[1] - rr[0] + rr[2] - 1) // rr[2])
    ncols = max(0, (cr[1] - cr[0] + cr[2] - 1) // cr[2])
    return (nrows, ncols)


def _format_svd_output(
    *,
    source: _TensorSource,
    plan: dict[str, Any],
    shape_2d: tuple[int, int],
    s: np.ndarray,
    total_energy: float,
    threshold: float,
    method: str,
    algorithm: str,
    approximation_status: str,
    budget: int,
    seed: int | None = None,
    requested_rank: int | None = None,
    chunk_rows: int | None = None,
) -> dict[str, Any]:
    m, n = shape_2d
    max_possible = min(m, n)
    if not math.isfinite(total_energy) or not np.isfinite(s).all():
        raise ValueError("nonfinite SVD output")
    s_list = [float(v) for v in s.tolist()]
    s_sq = s * s
    captured_energy = float(np.sum(s_sq, dtype=np.float64))
    if total_energy > 0.0:
        cum_energy = [float(v) for v in (np.cumsum(s_sq, dtype=np.float64) / total_energy).tolist()]
        leading = cum_energy[0] if cum_energy else None
        energy_covered = min(1.0, captured_energy / total_energy)
    else:
        cum_energy = [0.0 for _ in s_list]
        leading = None
        energy_covered = 0.0

    num_rank = int(np.count_nonzero(s > threshold))
    rank_lower_bound = bool(len(s_list) < max_possible and len(s_list) > 0 and s_list[-1] > threshold)

    out: dict[str, Any] = {
        "status": "ok",
        "name": source.name,
        "model": source.model_label,
        "revision": source.revision,
        "dtype": source.dtype_name,
        "shape": [m, n],
        "source_shape": list(source.shape),
        "coordinates": _coordinates_from_plan(plan),
        "method": method,
        "algorithm": algorithm,
        "approximation_status": approximation_status,
        "precision": "float64",
        "threshold": float(threshold),
        "singular_values": s_list,
        "rank": num_rank,
        "rank_is_lower_bound": rank_lower_bound,
        "total_energy": total_energy,
        "cumulative_energy": cum_energy,
        "leading_energy_fraction": leading,
        "coverage": {
            "rank_count": len(s_list),
            "max_possible_rank": max_possible,
            "rank_fraction": (len(s_list) / max_possible) if max_possible > 0 else 1.0,
            "captured_energy": captured_energy,
            "total_energy": total_energy,
            "energy_covered": energy_covered,
        },
        "budget_bytes": budget,
    }
    if seed is not None:
        out["seed"] = int(seed)
    if requested_rank is not None:
        out["requested_rank"] = int(requested_rank)
    if chunk_rows is not None:
        out["chunk_rows"] = int(chunk_rows)
    return out


def _matmul(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    # Some BLAS kernels set floating-point flags even for finite products.
    # Check the actual result before it can enter QR or SVD.
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        result = left @ right
    if not np.isfinite(result).all():
        raise ValueError("nonfinite SVD matrix product")
    return result


def _energy(matrix: np.ndarray) -> float:
    with np.errstate(over="ignore", invalid="ignore"):
        energy = float(np.sum(matrix * matrix, dtype=np.float64))
    if not math.isfinite(energy):
        raise ValueError("nonfinite SVD energy")
    return energy


def _streamed_randomized_svd_safetensors(
    source: _TensorSource,
    plan: dict[str, Any],
    k: int,
    oversampling: int,
    power_iter: int,
    seed: int,
    budget: int,
    ctx: Any,
) -> tuple[np.ndarray, float, int]:
    # Stream along the physical row axis of the selected 2D slice; singular values are transpose-invariant.
    free_axes = plan["free_axes"]
    if len(free_axes) != 2:
        raise ValueError("Streamed SVD requires a 2D slice")
    phys_row_ax = min(free_axes)
    phys_col_ax = max(free_axes)

    row_item = plan["index_items"][phys_row_ax]
    col_item = plan["index_items"][phys_col_ax]
    assert isinstance(row_item, tuple) and isinstance(col_item, tuple)
    r_start, r_stop, r_step = row_item
    c_start, c_stop, c_step = col_item
    m_phys = max(0, (r_stop - r_start + r_step - 1) // r_step)
    n_phys = max(0, (c_stop - c_start + c_step - 1) // c_step)

    min_dim = min(m_phys, n_phys)
    l = min(min_dim, k + oversampling)
    while l > k and (2 * m_phys + 2 * n_phys) * l * 8 + n_phys * 16 > budget:
        l -= 1
    base_bytes = (2 * m_phys + 2 * n_phys) * l * 8
    row_bytes = max(1, n_phys * (source.itemsize + 8))
    avail = budget - base_bytes
    if avail < row_bytes:
        _guard_bytes(base_bytes + row_bytes, budget, f"Streamed truncated SVD rank={k}")

    chunk_rows = max(1, min(m_phys, avail // (2 * row_bytes)))

    def _read_row_chunk(local_r0: int, local_r1: int) -> np.ndarray:
        abs_r0 = r_start + local_r0 * r_step
        abs_r1 = min(r_stop, r_start + (local_r1 - 1) * r_step + 1)
        items = list(plan["index_items"])
        items[phys_row_ax] = (abs_r0, abs_r1, r_step)
        arr_c, _mask_c, _ = source.read_slice(items, budget)
        arr64 = arr_c.astype(np.float64, copy=False)
        if not bool(np.all(np.isfinite(arr64))):
            raise ValueError("SVD requires finite numeric values; nonfinite entry encountered")
        return arr64

    rng = np.random.default_rng(seed)
    omega = rng.standard_normal((n_phys, l))
    y_mat = np.zeros((m_phys, l), dtype=np.float64)
    total_energy = 0.0

    for local_r0 in range(0, m_phys, chunk_rows):
        _ctx_check(ctx)
        local_r1 = min(m_phys, local_r0 + chunk_rows)
        chunk = _read_row_chunk(local_r0, local_r1)
        total_energy += _energy(chunk)
        y_mat[local_r0:local_r1, :] = _matmul(chunk, omega)

    q_mat, _ = np.linalg.qr(y_mat, mode="reduced")

    for it in range(power_iter):
        _ctx_progress(ctx, 0.2 + 0.5 * ((it + 1) / max(1, power_iter)), f"Streamed SVD power iteration {it + 1}")
        z_mat = np.zeros((n_phys, l), dtype=np.float64)
        for local_r0 in range(0, m_phys, chunk_rows):
            _ctx_check(ctx)
            local_r1 = min(m_phys, local_r0 + chunk_rows)
            chunk = _read_row_chunk(local_r0, local_r1)
            z_mat += _matmul(chunk.T, q_mat[local_r0:local_r1, :])
        qz, _ = np.linalg.qr(z_mat, mode="reduced")

        y_mat.fill(0.0)
        for local_r0 in range(0, m_phys, chunk_rows):
            _ctx_check(ctx)
            local_r1 = min(m_phys, local_r0 + chunk_rows)
            chunk = _read_row_chunk(local_r0, local_r1)
            y_mat[local_r0:local_r1, :] = _matmul(chunk, qz)
        q_mat, _ = np.linalg.qr(y_mat, mode="reduced")

    b_mat = np.zeros((l, n_phys), dtype=np.float64)
    for local_r0 in range(0, m_phys, chunk_rows):
        _ctx_check(ctx)
        local_r1 = min(m_phys, local_r0 + chunk_rows)
        chunk = _read_row_chunk(local_r0, local_r1)
        b_mat += _matmul(q_mat[local_r0:local_r1, :].T, chunk)

    s_all = np.linalg.svd(b_mat, compute_uv=False)
    return s_all[:k], total_energy, chunk_rows


def _in_memory_randomized_svd(
    mat64: np.ndarray,
    k: int,
    oversampling: int,
    power_iter: int,
    seed: int,
) -> tuple[np.ndarray, float]:
    m, n = mat64.shape
    l = min(min(m, n), k + oversampling)
    total_energy = _energy(mat64)
    rng = np.random.default_rng(seed)
    omega = rng.standard_normal((n, l))
    y_mat = _matmul(mat64, omega)
    q_mat, _ = np.linalg.qr(y_mat, mode="reduced")
    for _ in range(power_iter):
        qz, _ = np.linalg.qr(_matmul(mat64.T, q_mat), mode="reduced")
        q_mat, _ = np.linalg.qr(_matmul(mat64, qz), mode="reduced")
    b_mat = _matmul(q_mat.T, mat64)
    s_all = np.linalg.svd(b_mat, compute_uv=False)
    return s_all[:k], total_energy


def tensor_svd(params: dict[str, Any], ctx: Any) -> dict[str, Any]:
    _ctx_check(ctx)
    budget = _ctx_memory_budget(params, ctx)
    threshold = float(params.get("threshold", 0.01))
    if not math.isfinite(threshold) or threshold < 0.0:
        raise ValueError(f"SVD rank threshold must be finite and >= 0, got {threshold!r}")

    method = str(params.get("method", "full")).lower()
    if method not in ("full", "truncated"):
        raise ValueError(f"Unsupported SVD method {method!r}; expected 'full' or 'truncated'")

    seed = int(params.get("seed", 0))
    oversampling = int(params.get("oversampling", 8))
    power_iter = int(params.get("power_iter", 2))
    if oversampling < 0 or power_iter < 0:
        raise ValueError("oversampling and power_iter must be >= 0")

    source = _open_source(params, ctx)
    has_explicit_slice = any(params.get(k) is not None for k in ("row", "column", "slices"))
    default_span = max(source.shape) if (source.shape and not has_explicit_slice) else _DEFAULT_TILE
    plan = _build_slice_plan(source, params, default_span=max(1, default_span))
    m, n = _slice_2d_dims(plan, source)
    max_possible = min(m, n)

    if max_possible == 0:
        return _format_svd_output(
            source=source,
            plan=plan,
            shape_2d=(m, n),
            s=np.zeros((0,), dtype=np.float64),
            total_energy=0.0,
            threshold=threshold,
            method=method,
            algorithm="empty",
            approximation_status="exact",
            budget=budget,
            seed=seed if method == "truncated" else None,
        )

    if method == "full":
        est_bytes = _estimate_full_svd_bytes(m, n)
        if est_bytes > budget:
            if bool(params.get("raise_on_budget", False)):
                _guard_bytes(est_bytes, budget, f"Full SVD for shape [{m}, {n}]")

            denom = max(1, (2 * m + 2 * n) * 8)
            safe_k = max(1, min(max_possible, (budget // 2) // denom))
            est_trunc = _estimate_truncated_svd_bytes(m, n, safe_k, min(oversampling, max(0, max_possible - safe_k)))
            safe_chunk_rows = max(1, min(m, (budget // 2) // max(1, n * 16)))
            tile_h, tile_w = min(_DEFAULT_TILE, m), min(_DEFAULT_TILE, n)

            return {
                "status": "budget_exceeded",
                "error_code": "exhausted_resource",
                "name": source.name,
                "model": source.model_label,
                "revision": source.revision,
                "shape": [m, n],
                "source_shape": list(source.shape),
                "method": "full",
                "approximation_status": "not_executed",
                "threshold": threshold,
                "estimated_bytes": est_bytes,
                "budget_bytes": budget,
                "allocated_bytes": 0,
                "singular_values": None,
                "rank": None,
                "cumulative_energy": None,
                "leading_energy_fraction": None,
                "alternatives": [
                    {
                        "method": "truncated",
                        "description": "Streamed randomized reduced-rank SVD within budget",
                        "recommended_rank": safe_k,
                        "estimated_bytes": est_trunc,
                    },
                    {
                        "method": "streamed_stats",
                        "description": "Streamed chunked summary statistics via tensor_stats",
                        "chunk_rows": safe_chunk_rows,
                        "estimated_bytes": safe_chunk_rows * n * 8,
                    },
                    {
                        "method": "tiled_slice",
                        "description": "Bounded tile inspection via tensor_slice",
                        "tile_shape": [tile_h, tile_w],
                        "estimated_bytes": tile_h * tile_w * max(source.itemsize, 8),
                    },
                ],
                "message": (
                    f"Full SVD for shape [{m}, {n}] requires ~{est_bytes} bytes, "
                    f"exceeding budget of {budget} bytes. Use truncated SVD, streamed stats, or a bounded tile."
                ),
            }

        _ctx_progress(ctx, 0.2, "Loading 2D slice for full SVD")
        arr, mask, _ = source.read_slice(plan["index_items"], budget)
        arr2, mask2 = _to_2d_array(arr, mask, plan)
        if bool(np.any(mask2)):
            raise ValueError("SVD requires complete numeric values; missing entries present")
        mat64 = arr2.astype(np.float64, copy=False)
        if not bool(np.all(np.isfinite(mat64))):
            raise ValueError("SVD requires finite numeric values; NaN or Inf present")

        _ctx_check(ctx)
        _ctx_progress(ctx, 0.6, "Computing full SVD in float64")
        s = np.linalg.svd(mat64, compute_uv=False)
        total_energy = _energy(mat64)
        _ctx_progress(ctx, 1.0, "SVD complete")
        return _format_svd_output(
            source=source,
            plan=plan,
            shape_2d=(m, n),
            s=s,
            total_energy=total_energy,
            threshold=threshold,
            method="full",
            algorithm="lapack_svd_float64",
            approximation_status="exact",
            budget=budget,
        )

    # method == "truncated"
    rank_param = params.get("rank", params.get("k", params.get("max_rank")))
    if rank_param is None:
        k = min(max_possible, 8)
    else:
        if isinstance(rank_param, bool) or not isinstance(rank_param, int) or rank_param < 1:
            raise ValueError(f"Truncated SVD rank must be a positive integer, got {rank_param!r}")
        if rank_param > max_possible:
            raise ValueError(f"Requested rank {rank_param} exceeds maximum rank {max_possible} for shape [{m}, {n}]")
        k = rank_param

    full_slice_bytes = m * n * max(source.itemsize, 8)
    if source.kind == "safetensors" and source.ndim >= 2 and full_slice_bytes > budget // 2:
        s, total_energy, chunk_rows = _streamed_randomized_svd_safetensors(
            source, plan, k, oversampling, power_iter, seed, budget, ctx
        )
        _ctx_progress(ctx, 1.0, "Streamed truncated SVD complete")
        return _format_svd_output(
            source=source,
            plan=plan,
            shape_2d=(m, n),
            s=s,
            total_energy=total_energy,
            threshold=threshold,
            method="truncated",
            algorithm="streamed_randomized_svd_float64",
            approximation_status="truncated" if k < max_possible else "approximate",
            budget=budget,
            seed=seed,
            requested_rank=k,
            chunk_rows=chunk_rows,
        )

    _guard_bytes(full_slice_bytes * 3 + _estimate_truncated_svd_bytes(m, n, k, oversampling),
                 budget, "in-memory truncated SVD")
    arr, mask, _ = source.read_slice(plan["index_items"], budget)
    arr2, mask2 = _to_2d_array(arr, mask, plan)
    if bool(np.any(mask2)):
        raise ValueError("SVD requires complete numeric values; missing entries present")
    mat64 = arr2.astype(np.float64, copy=False)
    if not bool(np.all(np.isfinite(mat64))):
        raise ValueError("SVD requires finite numeric values; NaN or Inf present")

    s, total_energy = _in_memory_randomized_svd(mat64, k, oversampling, power_iter, seed)
    _ctx_progress(ctx, 1.0, "Truncated SVD complete")
    return _format_svd_output(
        source=source,
        plan=plan,
        shape_2d=(m, n),
        s=s,
        total_energy=total_energy,
        threshold=threshold,
        method="truncated",
        algorithm="randomized_svd_float64",
        approximation_status="truncated" if k < max_possible else "approximate",
        budget=budget,
        seed=seed,
        requested_rank=k,
    )


def _sanitize_export_stem(raw_name: str) -> str:
    cleaned = "".join(ch if (ch.isalnum() or ch in ("-", "_", ".")) else "_" for ch in raw_name)
    cleaned = cleaned.strip("._")
    return cleaned or "tensor_export"


def _atomic_write_npy(path: Path, arr: np.ndarray) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as handle:
        np.save(handle, arr, allow_pickle=False)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)


def _atomic_write_csv(path: Path, arr2: np.ndarray, mask2: np.ndarray, ctx: Any) -> None:
    tmp = path.with_name(path.name + ".tmp")
    nrows, ncols = arr2.shape
    with open(tmp, "w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        for r in range(nrows):
            if r % 256 == 0:
                _ctx_check(ctx)
            row_strs: list[str] = []
            for c in range(ncols):
                val = _scalar_to_json(arr2[r, c], bool(mask2[r, c]))
                if val is None:
                    row_strs.append("")
                elif isinstance(val, str):
                    row_strs.append(val)
                elif isinstance(val, bool):
                    row_strs.append("1" if val else "0")
                elif isinstance(val, int):
                    row_strs.append(str(val))
                else:
                    row_strs.append(repr(float(val)))
            writer.writerow(row_strs)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)


def tensor_export(params: dict[str, Any], ctx: Any) -> dict[str, Any]:
    _ctx_check(ctx)
    if ctx is None or getattr(ctx, "work", None) is None:
        raise ValueError("tensor_export requires ctx.work directory")
    work_dir = Path(ctx.work)
    work_dir.mkdir(parents=True, exist_ok=True)

    mem_budget = _ctx_memory_budget(params, ctx)
    disk_budget = _ctx_disk_budget(ctx)

    fmt = str(params.get("format", "npy")).lower()
    if fmt not in _VALID_EXPORT_FORMATS:
        raise ValueError(f"Unsupported export format {fmt!r}; expected one of {sorted(_VALID_EXPORT_FORMATS)}")

    value_mode = str(params.get("value_mode", "raw")).lower()
    if value_mode not in _VALID_VALUE_MODES:
        raise ValueError(f"Unsupported value_mode {value_mode!r}; expected 'raw' or 'converted'")

    units = str(params.get("units", "raw"))
    source = _open_source(params, ctx)
    plan = _build_slice_plan(source, params, default_span=_DEFAULT_TILE)

    _guard_bytes(math.prod(_slice_2d_dims(plan, source)) * 96, mem_budget, "export region")
    if value_mode == "raw" and source.st_dtype_code in ("BF16", "F8_E5M2", "F8_E4M3"):
        raise ValueError("raw export unavailable for this dtype, choose converted mode")
    _ctx_progress(ctx, 0.25, f"Reading region of {source.name} for export")
    arr, mask, _ = source.read_slice(plan["index_items"], mem_budget)
    arr2, mask2 = _to_2d_array(arr, mask, plan)

    transforms: list[dict[str, Any]] = [
        {
            "op": "slice",
            "fixed": dict(plan["fixed"]),
            "ranges": {k: list(v) for k, v in plan["ranges"].items()},
        }
    ]
    if plan["swap_before_transpose"]:
        transforms.append({"op": "swap_axes", "axes": [1, 0]})
    if plan["transpose"]:
        transforms.append({"op": "transpose", "axes": [1, 0]})

    export_arr = arr2
    if value_mode == "converted":
        target_dtype_name = str(params.get("target_dtype", "float64")).lower()
        if target_dtype_name not in _DTYPE_BY_NAME:
            raise ValueError(f"Unsupported target_dtype for converted export: {target_dtype_name!r}")
        export_arr = arr2.astype(_DTYPE_BY_NAME[target_dtype_name], copy=True)
        transforms.append({"op": "cast", "from_dtype": source.dtype_name, "to_dtype": target_dtype_name})
        if bool(params.get("apply_clip", False)):
            vmin = params.get("vmin")
            vmax = params.get("vmax")
            if vmin is not None or vmax is not None:
                lo = float(vmin) if vmin is not None else -math.inf
                hi = float(vmax) if vmax is not None else math.inf
                if lo > hi:
                    raise ValueError(f"Clip vmin ({lo}) must be <= vmax ({hi})")
                fin = (~mask2) & np.isfinite(export_arr)
                export_arr = export_arr.copy()
                export_arr[fin] = np.clip(export_arr[fin], lo, hi)
                transforms.append({"op": "clip", "vmin": vmin, "vmax": vmax})

    if fmt == "npy" and bool(np.any(mask2)):
        raise ValueError("Cannot export missing (null) entries in raw NPY format; use 'csv' or 'json'")

    est_disk = int(export_arr.nbytes) * (4 if fmt in ("csv", "json") else 2) + 8192
    _guard_bytes(est_disk, disk_budget, f"Export of {source.name!r}")

    if "filename" in params and params["filename"]:
        rel_stem = str(params["filename"])
        if Path(rel_stem).is_absolute() or ".." in Path(rel_stem).parts:
            raise ValueError(f"Export filename must stay inside ctx.work: {rel_stem!r}")
        stem_path = _safe_child_path(work_dir, rel_stem, "export filename")
        stem_path.parent.mkdir(parents=True, exist_ok=True)
        base_rel = stem_path.relative_to(work_dir.resolve())
        data_rel = base_rel.with_suffix(f".{fmt}")
        meta_rel = base_rel.with_suffix(".meta.json")
    else:
        stem = _sanitize_export_stem(f"{source.name}_export")
        data_rel = Path(f"{stem}.{fmt}")
        meta_rel = Path(f"{stem}.meta.json")

    data_path = _safe_child_path(work_dir, data_rel, "export data file")
    meta_path = _safe_child_path(work_dir, meta_rel, "export metadata file")

    _ctx_check(ctx)
    _ctx_progress(ctx, 0.65, f"Writing {fmt} export under ctx.work")
    if fmt == "npy":
        _atomic_write_npy(data_path, export_arr)
    elif fmt == "csv":
        _atomic_write_csv(data_path, export_arr, mask2, ctx)
    else:
        payload = {
            "shape": [int(export_arr.shape[0]), int(export_arr.shape[1])],
            "dtype": str(export_arr.dtype),
            "values": _array_2d_to_json(export_arr, mask2),
        }
        common.atomic_json(data_path, payload)

    data_bytes = data_path.stat().st_size
    _guard_bytes(data_bytes, disk_budget, "Exported data file")
    data_sha = common.file_sha(data_path)
    stats = _compute_stats_array(export_arr, mask2)

    metadata: dict[str, Any] = {
        "schema": "DEEPTRAINER.tensor_export/1.0",
        "tensor_name": source.name,
        "model": source.model_label,
        "revision": source.revision,
        "source_shape": list(source.shape),
        "source_sha256": source.source_sha256,
        "source_dtype": source.dtype_name,
        "exported_shape": [int(export_arr.shape[0]), int(export_arr.shape[1])],
        "exported_dtype": str(export_arr.dtype),
        "axes": list(plan["labels"]),
        "display_axes": list(plan["display_axes"]),
        "coordinates": _coordinates_from_plan(plan),
        "transforms": transforms,
        "units": units,
        "value_mode": value_mode,
        "format": fmt,
        "data_file": data_rel.name,  # sibling of metadata, even in a nested export
        "data_bytes": data_bytes,
        "data_sha256": data_sha,
        "stats": stats,
    }
    common.atomic_json(meta_path, metadata)
    meta_sha = common.file_sha(meta_path)

    _ctx_progress(ctx, 1.0, "Export complete")
    return {
        "data_file": data_rel.as_posix(),
        "metadata_file": meta_rel.as_posix(),
        "data_sha256": data_sha,
        "metadata_sha256": meta_sha,
        "metadata": metadata,
    }


def reconstruct_export(
    metadata_path: str | Path,
    *,
    inverse_transpose: bool = False,
) -> dict[str, Any]:
    """Verify integrity and reconstruct an exported tensor region from its metadata and numeric file."""
    meta_file = Path(metadata_path).resolve()
    if not meta_file.is_file():
        raise ValueError(f"Export metadata file does not exist: {meta_file}")
    metadata = json.loads(meta_file.read_text(encoding="utf-8"))
    if not isinstance(metadata, dict) or "data_file" not in metadata or "data_sha256" not in metadata:
        raise ValueError(f"Malformed export metadata file: {meta_file}")

    if Path(metadata["data_file"]).name != metadata["data_file"]:
        raise ValueError("Expected a sibling numeric file for this metadata")
    work_root = meta_file.parent
    data_path = _safe_child_path(work_root, metadata["data_file"], "exported data_file")
    if not data_path.is_file():
        raise ValueError(f"Exported data file is missing: {data_path}")

    actual_sha = common.file_sha(data_path)
    if actual_sha != metadata["data_sha256"]:
        raise ValueError(
            f"Export integrity check failed for {data_path.name}: "
            f"expected {metadata['data_sha256']}, observed {actual_sha}"
        )

    fmt = str(metadata["format"]).lower()
    expected_shape = tuple(int(d) for d in metadata["exported_shape"])
    expected_dtype = str(metadata["exported_dtype"])

    if fmt == "npy":
        arr = np.load(data_path, allow_pickle=False)
        mask = np.zeros(arr.shape, dtype=bool)
    elif fmt == "csv":
        rows_raw: list[list[Any]] = []
        with open(data_path, "r", encoding="utf-8", newline="") as handle:
            for row in csv.reader(handle):
                parsed_row: list[Any] = []
                for cell in row:
                    if cell == "":
                        parsed_row.append(None)
                    elif cell in ("NaN", "+Inf", "-Inf"):
                        parsed_row.append(cell)
                    else:
                        parsed_row.append(float(cell))
                rows_raw.append(parsed_row)
        arr_f64, mask, _ = _coerce_input_array(rows_raw)
        if not bool(np.any(mask)) and expected_dtype in _DTYPE_BY_NAME:
            arr = arr_f64.astype(_DTYPE_BY_NAME[expected_dtype])
        else:
            arr = arr_f64
    elif fmt == "json":
        payload = json.loads(data_path.read_text(encoding="utf-8"))
        arr_f64, mask, _ = _coerce_input_array(payload["values"])
        if not bool(np.any(mask)) and expected_dtype in _DTYPE_BY_NAME:
            arr = arr_f64.astype(_DTYPE_BY_NAME[expected_dtype])
        else:
            arr = arr_f64
    else:
        raise ValueError(f"Unsupported export format in metadata: {fmt!r}")

    if tuple(arr.shape) != expected_shape:
        raise ValueError(f"Reconstructed shape {list(arr.shape)} does not match metadata {list(expected_shape)}")

    coords = dict(metadata.get("coordinates", {}))
    restored = False
    if inverse_transpose:
        for step in reversed(metadata.get("transforms", [])):
            if step.get("op") in ("transpose", "swap_axes"):
                arr = np.ascontiguousarray(arr.T)
                mask = np.ascontiguousarray(mask.T)
                restored = not restored
        if restored:
            coords["row_axis"], coords["column_axis"] = coords.get("column_axis"), coords.get("row_axis")
            coords["row_range"], coords["column_range"] = coords.get("column_range"), coords.get("row_range")
            coords["transposed"] = not bool(coords.get("transposed", False))

    return {
        "verified": True,
        "data_sha256": actual_sha,
        "shape": list(arr.shape),
        "dtype": str(arr.dtype),
        "array": arr,
        "values": _array_2d_to_json(arr, mask),
        "coordinates": coords,
        "metadata": metadata,
        "restored_original_order": restored,
    }


OPERATIONS: dict[str, Any] = {
    "tensor_slice": tensor_slice,
    "tensor_stats": tensor_stats,
    "tensor_svd": tensor_svd,
    "tensor_export": tensor_export,
}

EXAMPLES: dict[str, dict[str, Any]] = {
    "tensor_slice": {
        "model": "",
        "name": "tokens",
        "row": [0, 16],
        "column": [0, 8],
    },
    "tensor_stats": {
        "fixture": "STATS",
        "vmin": -1.0,
        "vmax": 1.0,
    },
    "tensor_svd": {
        "model": "",
        "name": "tokens",
        "row": [0, 16],
        "column": [0, 8],
        "threshold": 0.01,
        "method": "full",
    },
    "tensor_export": {
        "model": "",
        "name": "tokens",
        "row": [0, 8],
        "column": [0, 4],
        "transpose": True,
        "format": "npy",
        "value_mode": "raw",
        "units": "weight",
    },
}
