from __future__ import annotations

from datetime import datetime, timezone
import importlib.metadata
import json
import math
from pathlib import Path
import platform
import re
import sys
import time
import tracemalloc
from typing import Any

from deeptrainer import common

SCHEMA_VERSION = "DEEPTRAINER.profiler/1.0"
EXPORT_SCHEMA_VERSION = "DEEPTRAINER.profile_export/1.0"

KIB = 1024
MIB = 1024 * 1024
GIB = 1024 * 1024 * 1024

CANONICAL_STAGES = (
    "load",
    "tokenisation",
    "prefill",
    "first_token_latency",
    "decode",
    "capture_overhead",
)

STAGE_ALIASES = {
    "tokenization": "tokenisation",
    "ttft": "first_token_latency",
    "first_token": "first_token_latency",
    "capture": "capture_overhead",
}

DTYPE_ALIASES = {
    "float64": "float64",
    "fp64": "float64",
    "f64": "float64",
    "double": "float64",
    "float32": "float32",
    "fp32": "float32",
    "f32": "float32",
    "float": "float32",
    "float16": "float16",
    "fp16": "float16",
    "f16": "float16",
    "half": "float16",
    "bfloat16": "bfloat16",
    "bf16": "bfloat16",
    "float8": "float8",
    "fp8": "float8",
    "f8": "float8",
    "float8_e4m3fn": "float8",
    "float8_e5m2": "float8",
    "int64": "int64",
    "i64": "int64",
    "long": "int64",
    "int32": "int32",
    "i32": "int32",
    "int": "int32",
    "int16": "int16",
    "i16": "int16",
    "short": "int16",
    "int8": "int8",
    "i8": "int8",
    "uint8": "uint8",
    "u8": "uint8",
    "bool": "bool",
    "q4_0": "q4_0",
    "q8_0": "q8_0",
}

DTYPE_SPECS: dict[str, dict[str, Any]] = {
    "float64": {"bytes": 8, "bits": 64.0, "quantised": False},
    "float32": {"bytes": 4, "bits": 32.0, "quantised": False},
    "float16": {"bytes": 2, "bits": 16.0, "quantised": False},
    "bfloat16": {"bytes": 2, "bits": 16.0, "quantised": False},
    "float8": {"bytes": 1, "bits": 8.0, "quantised": False},
    "int64": {"bytes": 8, "bits": 64.0, "quantised": False},
    "int32": {"bytes": 4, "bits": 32.0, "quantised": False},
    "int16": {"bytes": 2, "bits": 16.0, "quantised": False},
    "int8": {"bytes": 1, "bits": 8.0, "quantised": False},
    "uint8": {"bytes": 1, "bits": 8.0, "quantised": False},
    "bool": {"bytes": 1, "bits": 8.0, "quantised": False},
    "q4_0": {
        "bytes": None,
        "bits": 4.5,
        "quantised": True,
        "block_elements": 32,
        "block_bytes": 18,
    },
    "q8_0": {
        "bytes": None,
        "bits": 8.5,
        "quantised": True,
        "block_elements": 32,
        "block_bytes": 34,
    },
}

_BLOCK_RE = re.compile(r"(?:^|\.)(?:blocks|layers|h|block|layer)\.(\d+)(?:\.|$)")


def _check(ctx: Any) -> None:
    if ctx is not None and hasattr(ctx, "check"):
        ctx.check()


def _progress(ctx: Any, fraction: float, message: str) -> None:
    if ctx is not None and hasattr(ctx, "progress"):
        clamped = max(0.0, min(1.0, float(fraction)))
        ctx.progress(clamped, message)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def normalize_dtype(dtype: Any) -> str:
    if dtype is None:
        raise ValueError("dtype must not be None")
    raw = str(dtype).strip().lower()
    if raw.startswith("torch."):
        raw = raw[6:]
    if raw.startswith("np.") or raw.startswith("numpy."):
        raw = raw.split(".", 1)[1]
    canonical = DTYPE_ALIASES.get(raw)
    if canonical is None:
        supported = ", ".join(sorted(DTYPE_SPECS))
        raise ValueError(f"Unsupported dtype {dtype!r}; supported dtypes: {supported}")
    return canonical


def dtype_size_bytes(dtype: Any) -> int:
    canonical = normalize_dtype(dtype)
    spec = DTYPE_SPECS[canonical]
    if spec["bytes"] is None:
        raise ValueError(
            f"Quantised dtype {canonical!r} uses block storage ({spec['block_bytes']} B per "
            f"{spec['block_elements']} elements) rather than fixed scalar byte size"
        )
    return int(spec["bytes"])


def tensor_nbytes(numel: int, dtype: Any) -> int:
    if not isinstance(numel, int) or isinstance(numel, bool) or numel < 0:
        raise ValueError(f"numel must be a non-negative integer, got {numel!r}")
    canonical = normalize_dtype(dtype)
    spec = DTYPE_SPECS[canonical]
    if numel == 0:
        return 0
    if spec["bytes"] is not None:
        return int(numel) * int(spec["bytes"])
    blocks = (int(numel) + int(spec["block_elements"]) - 1) // int(spec["block_elements"])
    return blocks * int(spec["block_bytes"])


def format_bytes_binary(num_bytes: int) -> str:
    if num_bytes < 0:
        return f"-{format_bytes_binary(-num_bytes)}"
    for unit, scale in (("TiB", 1024**4), ("GiB", GIB), ("MiB", MIB), ("KiB", KIB)):
        if num_bytes >= scale:
            if num_bytes % scale == 0:
                return f"{num_bytes // scale} {unit}"
            return f"{num_bytes / scale:.2f} {unit}"
    return f"{num_bytes} B"


def _require_int(value: Any, name: str, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer, got {value!r}")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")
    return int(value)


def _require_finite_number(value: Any, name: str, minimum: float | None = None) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    out = float(value)
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite, got {value!r}")
    if minimum is not None and out < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {out}")
    return out


def software_versions() -> dict[str, str | None]:
    pkgs = ("torch", "numpy", "safetensors", "psutil", "transformers", "onnxruntime")
    versions: dict[str, str | None] = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "machine": platform.machine(),
    }
    for pkg in pkgs:
        try:
            versions[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            versions[pkg] = None
    return versions


def _resolve_work_path(ctx: Any, rel_name: str) -> Path:
    if ctx is None or not hasattr(ctx, "work") or ctx.work is None:
        raise ValueError("A context with ctx.work is required to read or write work artefacts")
    if not isinstance(rel_name, str) or not rel_name.strip():
        raise ValueError(f"Artefact path must be a non-empty relative path, got {rel_name!r}")
    candidate = Path(rel_name)
    if candidate.is_absolute():
        raise ValueError(f"Artefact path must be relative to ctx.work, got {rel_name!r}")
    work_root = Path(ctx.work).resolve()
    resolved = (work_root / candidate).resolve()
    try:
        resolved.relative_to(work_root)
    except ValueError as exc:
        raise ValueError(f"Artefact path escapes ctx.work: {rel_name!r}") from exc
    return resolved


def _write_work_json(ctx: Any, rel_name: str, payload: dict[str, Any]) -> dict[str, Any]:
    target = _resolve_work_path(ctx, rel_name)
    encoded = json.dumps(payload, sort_keys=True, allow_nan=False).encode("utf-8")
    disk_limit = getattr(ctx, "disk", None)
    if isinstance(disk_limit, int) and disk_limit > 0:
        common.guard(len(encoded), disk_limit)
    target.parent.mkdir(parents=True, exist_ok=True)
    common.atomic_json(target, payload)
    size_bytes = target.stat().st_size
    return {
        "path": rel_name,
        "bytes": int(size_bytes),
        "sha256": common.file_sha(target),
    }


def _block_group(tensor_name: str) -> str:
    match = _BLOCK_RE.search(tensor_name)
    if match:
        return f"blocks.{int(match.group(1))}"
    lower = tensor_name.lower()
    if lower in {"tokens", "positions"} or "embed_in" in lower or "wte" in lower or "wpe" in lower:
        return "embeddings"
    if lower in {"output", "lm_head", "lm_head.weight", "embed_out", "embed_out.weight"}:
        return "output"
    if "final_norm" in lower or "ln_f" in lower or "final_layer_norm" in lower:
        return "final_norm"
    return "other"


def _is_frozen_name(name: str, frozen_rules: list[str]) -> bool:
    for rule in frozen_rules:
        if not rule:
            continue
        if name == rule or name.startswith(rule + "."):
            return True
    return False


def _inspect_or_load_metadata(
    params: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, dict[str, Any]], str | None]:
    if "weights" in params and params["weights"] is not None:
        raw_weights = params["weights"]
        if not isinstance(raw_weights, dict):
            raise ValueError("weights must be a mapping of tensor name to tensor or metadata dict")
        config = dict(params.get("config") or {})
        tensors: dict[str, dict[str, Any]] = {}
        for name, item in raw_weights.items():
            if hasattr(item, "shape") and hasattr(item, "dtype") and hasattr(item, "numel"):
                shape = [int(d) for d in item.shape]
                numel = int(item.numel())
                dtype = normalize_dtype(str(item.dtype))
                nbytes = int(numel * int(item.element_size()))
                storage_key: tuple[int, int, int, int] | None = None
                if hasattr(item, "untyped_storage"):
                    storage_key = (
                        int(item.untyped_storage().data_ptr()),
                        int(item.storage_offset()),
                        numel,
                        int(item.element_size()),
                    )
                tensors[str(name)] = {
                    "shape": shape,
                    "elements": numel,
                    "dtype": dtype,
                    "bytes": nbytes,
                    "storage_key": storage_key,
                    "requires_grad": bool(getattr(item, "requires_grad", True)),
                }
            elif isinstance(item, dict):
                shape = [int(d) for d in item.get("shape", [])]
                numel = int(item["elements"]) if "elements" in item else (
                    int(item["numel"]) if "numel" in item else (math.prod(shape) if shape else 0)
                )
                dtype = normalize_dtype(item.get("dtype", config.get("weights_dtype", "float32")))
                nbytes = int(item["bytes"]) if "bytes" in item else (
                    int(item["nbytes"]) if "nbytes" in item else tensor_nbytes(numel, dtype)
                )
                tensors[str(name)] = {
                    "shape": shape,
                    "elements": numel,
                    "dtype": dtype,
                    "bytes": nbytes,
                    "storage_key": item.get("storage_id") or item.get("alias_group"),
                    "alias_of": item.get("alias_of"),
                    "quantisation": item.get("quantisation") or item.get("quantization"),
                    "requires_grad": bool(item.get("requires_grad", True)),
                }
            else:
                raise ValueError(f"Unsupported tensor entry for {name!r}: {type(item).__name__}")
        return config, tensors, params.get("revision")

    if "inspect" in params and params["inspect"] is not None:
        info = params["inspect"]
        if not isinstance(info, dict):
            raise ValueError("inspect must be a model inspection dict")
    else:
        from deeptrainer import models

        model_path = params.get("model", "")
        if model_path is None:
            model_path = ""
        info = models.inspect_model(model_path)

    config = dict(info.get("config") or {})
    if params.get("config"):
        config.update(params["config"])
    raw_tensors = info.get("tensors") or {}
    if isinstance(raw_tensors, list):
        raw_tensors = {str(item["name"]): item for item in raw_tensors}
    tensors = {}
    default_dtype = normalize_dtype(config.get("weights_dtype", config.get("dtype", "float32")))
    for name, meta in raw_tensors.items():
        if not isinstance(meta, dict):
            continue
        shape = [int(d) for d in meta.get("shape", [])]
        numel = int(meta["elements"]) if "elements" in meta else (
            int(meta["numel"]) if "numel" in meta else (math.prod(shape) if shape else 0)
        )
        dtype = normalize_dtype(meta.get("dtype", default_dtype))
        nbytes = int(meta["bytes"]) if "bytes" in meta else (
            int(meta["nbytes"]) if "nbytes" in meta else tensor_nbytes(numel, dtype)
        )
        tensors[str(name)] = {
            "shape": shape,
            "elements": numel,
            "dtype": dtype,
            "bytes": nbytes,
            "storage_key": meta.get("storage_id") or meta.get("alias_group"),
            "alias_of": meta.get("alias_of"),
            "quantisation": meta.get("quantisation") or meta.get("quantization"),
            "requires_grad": bool(meta.get("requires_grad", True)),
        }
    return config, tensors, info.get("revision")


def _infer_architecture(
    config: dict[str, Any],
    tensors: dict[str, dict[str, Any]],
) -> dict[str, int]:
    vocab = int(config.get("vocab") or config.get("vocab_size") or 0)
    width = int(config.get("width") or config.get("hidden_size") or config.get("d_model") or 0)
    layers = int(config.get("layers") or config.get("num_hidden_layers") or config.get("n_layer") or 0)
    query_heads = int(
        config.get("query_heads")
        or config.get("heads")
        or config.get("num_attention_heads")
        or config.get("n_head")
        or 0
    )
    kv_heads = int(
        config.get("kv_heads")
        or config.get("num_key_value_heads")
        or config.get("n_kv_head")
        or 0
    )
    head_width = int(config.get("head_width") or config.get("head_dim") or 0)
    ff_width = int(
        config.get("ff_width")
        or config.get("mlp_width")
        or config.get("intermediate_size")
        or config.get("n_inner")
        or 0
    )
    max_seq = int(
        config.get("max_seq")
        or config.get("max_position_embeddings")
        or config.get("context_length")
        or 0
    )

    if "tokens" in tensors and len(tensors["tokens"]["shape"]) == 2:
        t_vocab, t_width = tensors["tokens"]["shape"]
        vocab = vocab or int(t_vocab)
        width = width or int(t_width)
    if "positions" in tensors and len(tensors["positions"]["shape"]) == 2:
        max_seq = max_seq or int(tensors["positions"]["shape"][0])
        width = width or int(tensors["positions"]["shape"][1])

    block_indices: set[int] = set()
    for name, meta in tensors.items():
        match = _BLOCK_RE.search(name)
        if match:
            block_indices.add(int(match.group(1)))
        if name.endswith(".up") and len(meta["shape"]) == 2:
            ff_width = ff_width or int(meta["shape"][1])
            width = width or int(meta["shape"][0])
        elif name.endswith(".q") and len(meta["shape"]) == 2:
            width = width or int(meta["shape"][0])
    if layers == 0 and block_indices:
        layers = max(block_indices) + 1

    if width == 0 and query_heads > 0 and head_width > 0:
        width = query_heads * head_width
    if head_width == 0 and width > 0 and query_heads > 0 and width % query_heads == 0:
        head_width = width // query_heads
    if query_heads == 0 and width > 0 and head_width > 0 and width % head_width == 0:
        query_heads = width // head_width
    if kv_heads == 0 and query_heads > 0:
        kv_heads = query_heads
    if ff_width == 0 and width > 0:
        ff_width = 2 * width

    return {
        "vocab_size": vocab,
        "width": width,
        "layers": layers,
        "query_heads": query_heads,
        "kv_heads": kv_heads,
        "head_width": head_width,
        "ff_width": ff_width,
        "max_seq": max_seq,
    }


def estimate_parameters(params: dict[str, Any], ctx: Any = None) -> dict[str, Any]:
    """S06-R01: Parameter, storage, alias, quantisation and per-block accounting."""
    _check(ctx)
    _progress(ctx, 0.1, "Inspecting model parameters")

    params = dict(params or {})
    config, raw_tensors, revision = _inspect_or_load_metadata(params)
    if not raw_tensors:
        raise ValueError("Model contains no tensors to account for")

    storage_dtype_override = params.get("storage_dtype")
    if storage_dtype_override is not None:
        storage_dtype_override = normalize_dtype(storage_dtype_override)

    first_dtype = next(iter(raw_tensors.values()))["dtype"]
    default_storage_dtype = storage_dtype_override or normalize_dtype(
        config.get("weights_dtype", first_dtype)
    )
    display_precision = normalize_dtype(params.get("display_precision", default_storage_dtype))

    frozen_rules_raw = params.get("frozen", config.get("frozen", []))
    if isinstance(frozen_rules_raw, str):
        frozen_rules = [frozen_rules_raw]
    elif isinstance(frozen_rules_raw, (list, tuple, set)):
        frozen_rules = [str(item) for item in frozen_rules_raw]
    else:
        raise ValueError(f"frozen must be a list of tensor names/prefixes, got {frozen_rules_raw!r}")
    respect_requires_grad = bool(params.get("respect_requires_grad", False))

    quant_override = params.get("quantisation") or params.get("quantization") or config.get("quantisation") or config.get("quantization")

    if params.get("untie_output") is True:
        tied_target: str | None = None
    elif "tied_output" in params:
        val = params["tied_output"]
        tied_target = str(val) if isinstance(val, str) and val else None
    elif "tied_output" in config:
        val = config["tied_output"]
        tied_target = str(val) if isinstance(val, str) and val else None
    elif config.get("tie_word_embeddings") is True and "tokens" in raw_tensors:
        tied_target = "tokens"
    else:
        tied_target = None

    working_tensors: dict[str, dict[str, Any]] = {}
    for name, meta in raw_tensors.items():
        dtype = storage_dtype_override or meta["dtype"]
        numel = int(meta["elements"])
        nbytes = tensor_nbytes(numel, dtype) if storage_dtype_override else int(meta["bytes"])
        working_tensors[name] = {
            "shape": list(meta["shape"]),
            "elements": numel,
            "dtype": dtype,
            "bytes": nbytes,
            "storage_key": meta.get("storage_key"),
            "alias_of": meta.get("alias_of"),
            "quantisation": meta.get("quantisation"),
            "requires_grad": meta.get("requires_grad", True),
        }

    if tied_target is not None and tied_target in working_tensors:
        if "output" not in working_tensors:
            src = working_tensors[tied_target]
            working_tensors["output"] = {
                "shape": list(src["shape"]),
                "elements": int(src["elements"]),
                "dtype": src["dtype"],
                "bytes": int(src["bytes"]),
                "storage_key": src.get("storage_key"),
                "alias_of": tied_target,
                "quantisation": src.get("quantisation"),
                "requires_grad": src.get("requires_grad", True),
                "alias_reason": "tied_output",
            }
        elif working_tensors["output"].get("alias_of") is None:
            src_key = working_tensors[tied_target].get("storage_key")
            out_key = working_tensors["output"].get("storage_key")
            if src_key is not None and src_key == out_key:
                working_tensors["output"]["alias_of"] = tied_target
                working_tensors["output"]["alias_reason"] = "shared_storage"
    elif tied_target is None and "output" not in working_tensors and "tokens" in working_tensors:
        explicit_untie = (
            params.get("untie_output") is True
            or ("tied_output" in params and not params["tied_output"])
            or ("tied_output" in config and config["tied_output"] is None)
        )
        if explicit_untie:
            src = working_tensors["tokens"]
            working_tensors["output"] = {
                "shape": list(src["shape"]),
                "elements": int(src["elements"]),
                "dtype": src["dtype"],
                "bytes": int(src["bytes"]),
                "storage_key": None,
                "alias_of": None,
                "quantisation": src.get("quantisation"),
                "requires_grad": True,
                "synthesized": True,
            }

    seen_storage: dict[Any, str] = {}
    alias_map: dict[str, str] = {}
    alias_groups_by_canonical: dict[str, dict[str, Any]] = {}

    unique_parameters = 0
    logical_parameters = 0
    unique_bytes = 0
    logical_bytes = 0
    trainable_elements = 0
    frozen_elements = 0

    per_block: dict[str, dict[str, Any]] = {}
    tensor_rows: dict[str, dict[str, Any]] = {}
    quantised_tensors: dict[str, dict[str, Any]] = {}
    dtypes_seen: set[str] = set()

    for name, info in working_tensors.items():
        _check(ctx)
        canonical_alias = info.get("alias_of")
        skey = info.get("storage_key")
        reason = info.get("alias_reason", "alias")
        if canonical_alias is None and skey is not None:
            if skey in seen_storage:
                canonical_alias = seen_storage[skey]
                reason = "shared_storage"
            else:
                seen_storage[skey] = name
        elif canonical_alias is None and skey is None:
            pass

        is_alias = canonical_alias is not None and canonical_alias in working_tensors and canonical_alias != name
        numel = int(info["elements"])
        nbytes = int(info["bytes"])
        dtype = info["dtype"]
        dtypes_seen.add(dtype)

        frozen = _is_frozen_name(name, frozen_rules) or (
            respect_requires_grad and not bool(info.get("requires_grad", True))
        )
        trainable = not frozen

        logical_parameters += numel
        logical_bytes += nbytes

        if is_alias:
            alias_map[name] = str(canonical_alias)
            grp = alias_groups_by_canonical.setdefault(
                str(canonical_alias),
                {
                    "canonical": str(canonical_alias),
                    "members": [str(canonical_alias)],
                    "elements": int(working_tensors[str(canonical_alias)]["elements"]),
                    "bytes": int(working_tensors[str(canonical_alias)]["bytes"]),
                    "reason": reason,
                },
            )
            if name not in grp["members"]:
                grp["members"].append(name)
        else:
            unique_parameters += numel
            unique_bytes += nbytes
            if trainable:
                trainable_elements += numel
            else:
                frozen_elements += numel

        qmeta = info.get("quantisation")
        if qmeta is None and DTYPE_SPECS[dtype]["quantised"]:
            qmeta = {
                "scheme": dtype,
                "bits_per_weight": DTYPE_SPECS[dtype]["bits"],
                "block_elements": DTYPE_SPECS[dtype]["block_elements"],
                "block_bytes": DTYPE_SPECS[dtype]["block_bytes"],
            }
        if qmeta is not None:
            quantised_tensors[name] = dict(qmeta) if isinstance(qmeta, dict) else {"scheme": str(qmeta)}

        block_name = _block_group(name)
        blk = per_block.setdefault(
            block_name,
            {
                "unique_elements": 0,
                "logical_elements": 0,
                "unique_bytes": 0,
                "logical_bytes": 0,
                "trainable_elements": 0,
                "frozen_elements": 0,
                "tensor_count": 0,
                "tensors": [],
            },
        )
        blk["logical_elements"] += numel
        blk["logical_bytes"] += nbytes
        blk["tensor_count"] += 1
        blk["tensors"].append(name)
        if not is_alias:
            blk["unique_elements"] += numel
            blk["unique_bytes"] += nbytes
            if trainable:
                blk["trainable_elements"] += numel
            else:
                blk["frozen_elements"] += numel

        tensor_rows[name] = {
            "shape": list(info["shape"]),
            "dtype": dtype,
            "elements": numel,
            "bytes": nbytes,
            "unique_elements": 0 if is_alias else numel,
            "unique_bytes": 0 if is_alias else nbytes,
            "trainable": trainable,
            "alias_of": str(canonical_alias) if is_alias else None,
            "block": block_name,
            "quantisation": quantised_tensors.get(name),
        }

    quant_summary: dict[str, Any] = {
        "is_quantised": bool(quantised_tensors or quant_override),
        "scheme": (
            quant_override.get("scheme")
            if isinstance(quant_override, dict) and quant_override.get("scheme")
            else (
                str(quant_override)
                if quant_override
                else (next(iter(quantised_tensors.values())).get("scheme") if quantised_tensors else "none")
            )
        ),
        "bits_per_weight": (
            (unique_bytes * 8.0 / unique_parameters) if unique_parameters > 0 else 0.0
        ),
        "quantised_tensor_count": len(quantised_tensors),
        "quantised_tensors": quantised_tensors,
    }

    arch = _infer_architecture(config, working_tensors)
    _progress(ctx, 1.0, "Parameter accounting complete")

    return {
        "schema": SCHEMA_VERSION,
        "operation": "estimate_parameters",
        "revision": revision,
        "unique_parameters": int(unique_parameters),
        "logical_parameters": int(logical_parameters),
        "trainable_elements": int(trainable_elements),
        "frozen_elements": int(frozen_elements),
        "unique_bytes": int(unique_bytes),
        "unique_bytes_human": format_bytes_binary(unique_bytes),
        "logical_bytes": int(logical_bytes),
        "logical_bytes_human": format_bytes_binary(logical_bytes),
        "storage_dtype": default_storage_dtype,
        "storage_dtypes": sorted(dtypes_seen),
        "display_precision": display_precision,
        "display_precision_affects_storage": False,
        "tied_output": tied_target,
        "aliases": list(alias_groups_by_canonical.values()),
        "alias_map": alias_map,
        "quantisation": quant_summary,
        "per_block": per_block,
        "architecture": arch,
        "tensors": tensor_rows,
        "units": {"counts": "elements", "storage": "bytes", "prefix": "binary"},
        "provenance": "exact",
    }


def kv_cache_bytes(
    layers: int,
    batch: int,
    retained_positions: int,
    kv_heads: int,
    head_width: int,
    element_bytes: int,
) -> int:
    _require_int(layers, "layers", 1)
    _require_int(batch, "batch", 1)
    _require_int(retained_positions, "retained_positions", 1)
    _require_int(kv_heads, "kv_heads", 1)
    _require_int(head_width, "head_width", 1)
    _require_int(element_bytes, "element_bytes", 1)
    return int(2 * layers * batch * retained_positions * kv_heads * head_width * element_bytes)


def attention_capture_bytes(
    batch: int,
    query_heads: int,
    query_length: int,
    key_length: int,
    element_bytes: int,
    layers: int = 1,
) -> int:
    _require_int(batch, "batch", 1)
    _require_int(query_heads, "query_heads", 1)
    _require_int(query_length, "query_length", 1)
    _require_int(key_length, "key_length", 1)
    _require_int(element_bytes, "element_bytes", 1)
    _require_int(layers, "layers", 1)
    return int(layers * batch * query_heads * query_length * key_length * element_bytes)


def plan_capture(params: dict[str, Any], ctx: Any = None) -> dict[str, Any]:
    """S06-R03: Pre-allocation capture sizing for full, selected and streamed scopes."""
    _check(ctx)
    _progress(ctx, 0.2, "Computing capture storage estimates")

    params = dict(params or {})
    arch: dict[str, int] = {}
    if params.get("model") is not None and params.get("query_heads") is None:
        param_report = estimate_parameters({"model": params["model"]}, ctx)
        arch = param_report["architecture"]

    batch = _require_int(params.get("batch_size", params.get("batch", 1)), "batch_size", 1)
    query_heads = _require_int(
        params.get("query_heads", params.get("heads", arch.get("query_heads", 0))),
        "query_heads",
        1,
    )
    seq_len_default = params.get("seq_len", params.get("tokens", arch.get("max_seq", 0)))
    query_length = _require_int(params.get("query_length", seq_len_default), "query_length", 1)
    key_length = _require_int(params.get("key_length", query_length), "key_length", 1)
    layers = _require_int(params.get("layers", 1), "layers", 1)

    if "element_bytes" in params and params["element_bytes"] is not None:
        elem_bytes = _require_int(params["element_bytes"], "element_bytes", 1)
        dtype_name = params.get("dtype", f"{elem_bytes * 8}-bit")
    else:
        dtype_name = normalize_dtype(params.get("dtype", "float16"))
        elem_bytes = dtype_size_bytes(dtype_name)

    default_limit = getattr(ctx, "memory", None) if ctx is not None else None
    limit_raw = params.get("limit_bytes", default_limit if isinstance(default_limit, int) and default_limit > 0 else GIB)
    limit_bytes = _require_int(limit_raw, "limit_bytes", 1)

    selected_queries = _require_int(params.get("selected_queries", 1), "selected_queries", 1)
    if selected_queries > query_length:
        raise ValueError(f"selected_queries ({selected_queries}) exceeds query_length ({query_length})")
    selected_heads = _require_int(params.get("selected_heads", query_heads), "selected_heads", 1)
    if selected_heads > query_heads:
        raise ValueError(f"selected_heads ({selected_heads}) exceeds query_heads ({query_heads})")
    selected_layers = _require_int(params.get("selected_layers", layers), "selected_layers", 1)
    if selected_layers > layers:
        raise ValueError(f"selected_layers ({selected_layers}) exceeds layers ({layers})")

    stream_chunk_queries = _require_int(params.get("stream_chunk_queries", 1), "stream_chunk_queries", 1)
    if stream_chunk_queries > query_length:
        stream_chunk_queries = query_length

    full_per_layer = attention_capture_bytes(batch, query_heads, query_length, key_length, elem_bytes, layers=1)
    full_total = full_per_layer * layers

    selected_per_layer = attention_capture_bytes(
        batch, selected_heads, selected_queries, key_length, elem_bytes, layers=1
    )
    selected_total = selected_per_layer * selected_layers

    stream_buffer_bytes = attention_capture_bytes(
        batch, query_heads, stream_chunk_queries, key_length, elem_bytes, layers=1
    )
    # Online streamed reduction stores 3 FP32 scalars (entropy, max weight, argmax index) per query-head
    reduction_fields = _require_int(params.get("stream_reduction_fields", 3), "stream_reduction_fields", 1)
    stream_reduction_bytes = int(layers * batch * query_heads * query_length * reduction_fields * 4)
    # Lossless full stream still emits full_total bytes of stored capture output
    stream_lossless_total = full_total

    packed_mask_bytes = (query_length * key_length + 7) // 8

    full_fits = full_total <= limit_bytes
    selected_fits = selected_total <= limit_bytes
    stream_lossless_fits = stream_lossless_total <= limit_bytes
    stream_buffer_fits = stream_buffer_bytes <= limit_bytes
    stream_reduction_fits = (stream_buffer_bytes + stream_reduction_bytes) <= limit_bytes

    per_query_row_bytes = attention_capture_bytes(batch, query_heads, 1, key_length, elem_bytes, layers=layers)
    per_head_full_bytes = attention_capture_bytes(batch, 1, query_length, key_length, elem_bytes, layers=layers)
    max_queries_fit = limit_bytes // per_query_row_bytes if per_query_row_bytes > 0 else 0
    max_heads_fit = limit_bytes // per_head_full_bytes if per_head_full_bytes > 0 else 0

    alternatives: list[dict[str, Any]] = []
    if not full_fits:
        alternatives.append(
            {
                "mode": "selected_queries",
                "description": (
                    f"Capture {selected_queries} query row(s) across {selected_heads} head(s) "
                    f"(up to {min(query_length, max_queries_fit)} rows fit under {format_bytes_binary(limit_bytes)})"
                ),
                "bytes": int(selected_total),
                "human": format_bytes_binary(selected_total),
                "max_queries_within_limit": int(min(query_length, max_queries_fit)),
                "fits": selected_fits,
            }
        )
        if max_heads_fit >= 1:
            head_subset = min(query_heads, max_heads_fit)
            subset_bytes = per_head_full_bytes * head_subset
            alternatives.append(
                {
                    "mode": "selected_heads",
                    "description": f"Capture full sequence for at most {head_subset} head(s)",
                    "heads": int(head_subset),
                    "bytes": int(subset_bytes),
                    "human": format_bytes_binary(subset_bytes),
                    "fits": subset_bytes <= limit_bytes,
                }
            )
        alternatives.append(
            {
                "mode": "streamed_reduction",
                "description": (
                    f"Stream {stream_chunk_queries} query row(s) at a time and retain "
                    f"{reduction_fields} summary metrics per query-head"
                ),
                "working_memory_bytes": int(stream_buffer_bytes),
                "output_bytes": int(stream_reduction_bytes),
                "bytes": int(stream_buffer_bytes + stream_reduction_bytes),
                "human": format_bytes_binary(stream_buffer_bytes + stream_reduction_bytes),
                "fits": stream_reduction_fits,
                "lossy": True,
            }
        )

    if full_fits:
        recommended = "full"
    elif selected_fits:
        recommended = "selected"
    elif stream_reduction_fits:
        recommended = "streamed_reduction"
    else:
        recommended = "none_within_limit"

    _progress(ctx, 1.0, "Capture plan ready")
    return {
        "schema": SCHEMA_VERSION,
        "operation": "plan_capture",
        "pre_allocation": True,
        "limit_bytes": int(limit_bytes),
        "limit_human": format_bytes_binary(limit_bytes),
        "dimensions": {
            "batch_size": batch,
            "layers": layers,
            "query_heads": query_heads,
            "query_length": query_length,
            "key_length": key_length,
            "dtype": dtype_name,
            "element_bytes": elem_bytes,
        },
        "full": {
            "bytes": int(full_total),
            "per_layer_bytes": int(full_per_layer),
            "human": format_bytes_binary(full_total),
            "fits": full_fits,
            "excess_bytes": int(max(0, full_total - limit_bytes)),
            "provenance": "exact",
        },
        "selected": {
            "queries": selected_queries,
            "heads": selected_heads,
            "layers": selected_layers,
            "bytes": int(selected_total),
            "per_layer_bytes": int(selected_per_layer),
            "human": format_bytes_binary(selected_total),
            "fits": selected_fits,
            "excess_bytes": int(max(0, selected_total - limit_bytes)),
            "provenance": "exact",
        },
        "streamed": {
            "chunk_queries": stream_chunk_queries,
            "working_memory_bytes": int(stream_buffer_bytes),
            "working_memory_human": format_bytes_binary(stream_buffer_bytes),
            "total_output_bytes": int(stream_lossless_total),
            "total_output_human": format_bytes_binary(stream_lossless_total),
            "reduction_output_bytes": int(stream_reduction_bytes),
            "reduction_output_human": format_bytes_binary(stream_reduction_bytes),
            "fits_working_memory": stream_buffer_fits,
            "fits_lossless_limit": stream_lossless_fits,
            "fits_reduction_limit": stream_reduction_fits,
            "fits": stream_lossless_fits,
            "provenance": "exact",
        },
        "packed_mask": {
            "bytes": int(packed_mask_bytes),
            "human": format_bytes_binary(packed_mask_bytes),
            "accounting": "separate_from_attention_values",
        },
        "recommended": recommended,
        "alternatives": alternatives,
        "units": {"storage": "bytes", "prefix": "binary"},
    }


def estimate_budget(params: dict[str, Any], ctx: Any = None) -> dict[str, Any]:
    """S06-R02: Itemised runtime memory, disk, pool and FLOPs budget."""
    _check(ctx)
    _progress(ctx, 0.15, "Estimating runtime budget")

    params = dict(params or {})
    param_report: dict[str, Any] | None = None
    arch: dict[str, int] = {
        "vocab_size": 0,
        "width": 0,
        "layers": 0,
        "query_heads": 0,
        "kv_heads": 0,
        "head_width": 0,
        "ff_width": 0,
        "max_seq": 0,
    }

    has_explicit_arch = any(
        k in params for k in ("layers", "kv_heads", "query_heads", "head_width", "weights_bytes")
    )
    use_model = params.get("model") is not None and not (params.get("model") == "" and has_explicit_arch and params.get("use_model") is False)
    if params.get("model") is not None and (params.get("model") != "" or not has_explicit_arch or params.get("use_model") is True):
        param_report = estimate_parameters({"model": params["model"]}, ctx)
        arch.update(param_report["architecture"])
    elif "weights" in params or "inspect" in params:
        param_report = estimate_parameters(params, ctx)
        arch.update(param_report["architecture"])

    layers = _require_int(params.get("layers", arch["layers"]), "layers", 1)
    batch = _require_int(params.get("batch_size", params.get("batch", 1)), "batch_size", 1)
    retained_positions = _require_int(
        params.get("retained_positions", params.get("seq_len", arch["max_seq"] or 32)),
        "retained_positions",
        1,
    )
    active_query_length = _require_int(
        params.get("active_query_length", retained_positions),
        "active_query_length",
        1,
    )

    query_heads = _require_int(
        params.get("query_heads", params.get("heads", arch["query_heads"] or params.get("kv_heads", 1))),
        "query_heads",
        1,
    )
    kv_heads = _require_int(
        params.get("kv_heads", arch["kv_heads"] if "query_heads" not in params and arch["kv_heads"] else query_heads),
        "kv_heads",
        1,
    )
    if kv_heads > query_heads:
        raise ValueError(f"kv_heads ({kv_heads}) cannot exceed query_heads ({query_heads})")

    head_width_default = arch["head_width"]
    if not head_width_default and arch["width"] and query_heads and arch["width"] % query_heads == 0:
        head_width_default = arch["width"] // query_heads
    head_width = _require_int(params.get("head_width", params.get("head_dim", head_width_default)), "head_width", 1)

    width = _require_int(
        params.get("width", arch["width"] if ("query_heads" not in params and "head_width" not in params and arch["width"]) else query_heads * head_width),
        "width",
        1,
    )
    ff_width = _require_int(params.get("ff_width", arch["ff_width"] or (4 * width)), "ff_width", 1)
    vocab_size = _require_int(params.get("vocab_size", arch["vocab_size"] or 0), "vocab_size", 0)

    kv_dtype = normalize_dtype(params.get("kv_dtype", params.get("dtype", "float16")))
    kv_elem_bytes = dtype_size_bytes(kv_dtype)
    act_dtype = normalize_dtype(params.get("activation_dtype", params.get("dtype", kv_dtype)))
    act_elem_bytes = dtype_size_bytes(act_dtype)
    weights_dtype = normalize_dtype(params.get("weights_dtype", param_report["storage_dtype"] if param_report else "float32"))

    mode = str(params.get("mode", "inference")).strip().lower()
    if mode not in {"inference", "train"}:
        raise ValueError(f"mode must be 'inference' or 'train', got {mode!r}")

    if "weights_bytes" in params and params["weights_bytes"] is not None:
        weights_bytes = _require_int(params["weights_bytes"], "weights_bytes", 0)
        weights_provenance = "exact"
    elif param_report is not None and not has_explicit_arch:
        weights_bytes = int(param_report["unique_bytes"])
        weights_provenance = "exact"
    else:
        per_layer_elems = (
            width * (query_heads * head_width)
            + 2 * width * (kv_heads * head_width)
            + (query_heads * head_width) * width
            + 2 * width * ff_width
            + 2 * width
        )
        embed_elems = vocab_size * width
        est_elems = layers * per_layer_elems + embed_elems + width
        weights_bytes = tensor_nbytes(est_elems, weights_dtype)
        weights_provenance = "estimated"

    kv_bytes = kv_cache_bytes(layers, batch, retained_positions, kv_heads, head_width, kv_elem_bytes)

    residual_bytes = 2 * batch * active_query_length * width * act_elem_bytes
    qkv_bytes = batch * active_query_length * (query_heads + 2 * kv_heads) * head_width * act_elem_bytes
    ffn_hidden_bytes = batch * active_query_length * ff_width * act_elem_bytes
    logits_bytes = batch * active_query_length * vocab_size * act_elem_bytes if vocab_size > 0 else 0

    if mode == "inference":
        live_activations_bytes = max(
            residual_bytes + qkv_bytes,
            residual_bytes + ffn_hidden_bytes,
            residual_bytes + logits_bytes,
        )
    else:
        live_activations_bytes = layers * (residual_bytes + qkv_bytes + ffn_hidden_bytes) + logits_bytes

    unfused_attention_upper_bound = attention_capture_bytes(
        batch, query_heads, active_query_length, retained_positions, act_elem_bytes, layers=1
    )
    if "scratch_bytes" in params and params["scratch_bytes"] is not None:
        scratch_bytes = _require_int(params["scratch_bytes"], "scratch_bytes", 0)
        scratch_provenance = "exact"
    else:
        tile_q = min(active_query_length, 128)
        scratch_bytes = attention_capture_bytes(
            batch, query_heads, tile_q, retained_positions, act_elem_bytes, layers=1
        )
        scratch_provenance = "estimated"

    capture_plan: dict[str, Any] | None = None
    capture_buffer_bytes = 0
    capture_disk_bytes = 0
    capture_cfg = params.get("capture")
    if isinstance(capture_cfg, dict) and capture_cfg.get("enabled", True):
        cap_params = {
            "batch_size": batch,
            "query_heads": query_heads,
            "query_length": capture_cfg.get("query_length", active_query_length),
            "key_length": capture_cfg.get("key_length", retained_positions),
            "layers": capture_cfg.get("layers", layers),
            "dtype": capture_cfg.get("dtype", act_dtype),
            "limit_bytes": capture_cfg.get("limit_bytes", params.get("capture_limit_bytes", GIB)),
            "selected_queries": capture_cfg.get("selected_queries", 1),
            "selected_heads": capture_cfg.get("selected_heads", query_heads),
            "selected_layers": capture_cfg.get("selected_layers", capture_cfg.get("layers", layers)),
            "stream_chunk_queries": capture_cfg.get("stream_chunk_queries", 1),
        }
        capture_plan = plan_capture(cap_params, ctx)
        cap_mode = str(capture_cfg.get("mode", "selected")).strip().lower()
        if cap_mode == "full":
            capture_buffer_bytes = int(capture_plan["full"]["bytes"])
        elif cap_mode == "selected":
            capture_buffer_bytes = int(capture_plan["selected"]["bytes"])
        elif cap_mode == "streamed":
            capture_buffer_bytes = int(capture_plan["streamed"]["working_memory_bytes"])
            if capture_cfg.get("spill_to_disk", True):
                capture_disk_bytes = int(capture_plan["streamed"]["total_output_bytes"])
        elif cap_mode == "streamed_reduction":
            capture_buffer_bytes = int(
                capture_plan["streamed"]["working_memory_bytes"]
                + capture_plan["streamed"]["reduction_output_bytes"]
            )
        else:
            raise ValueError(f"Unsupported capture mode {cap_mode!r}")
    elif "capture_buffer_bytes" in params:
        capture_buffer_bytes = _require_int(params["capture_buffer_bytes"], "capture_buffer_bytes", 0)

    host_copies_bytes = _require_int(
        params.get("host_copies_bytes", capture_buffer_bytes if params.get("capture_to_host") else 0),
        "host_copies_bytes",
        0,
    )
    disk_bytes = _require_int(params.get("disk_bytes", 0), "disk_bytes", 0) + capture_disk_bytes

    training_breakdown = {
        "gradients_bytes": 0,
        "master_weights_bytes": 0,
        "optimiser_state_bytes": 0,
        "total_bytes": 0,
    }
    if mode == "train":
        trainable_ratio = 1.0
        if param_report is not None and param_report["unique_parameters"] > 0:
            trainable_ratio = param_report["trainable_elements"] / param_report["unique_parameters"]
        grad_bytes = int(round(weights_bytes * trainable_ratio))
        optimiser = str(params.get("optimiser", params.get("optimizer", "sgd"))).strip().lower()
        if optimiser == "sgd":
            opt_bytes = grad_bytes if params.get("momentum", 0.0) else 0
        elif optimiser in {"adam", "adamw"}:
            opt_bytes = 2 * grad_bytes
        else:
            raise ValueError(f"Unsupported optimiser {optimiser!r}; use 'sgd', 'adam', or 'adamw'")
        master_bytes = weights_bytes if weights_dtype in {"float16", "bfloat16"} else 0
        training_breakdown = {
            "gradients_bytes": grad_bytes,
            "master_weights_bytes": master_bytes,
            "optimiser_state_bytes": opt_bytes,
            "total_bytes": grad_bytes + master_bytes + opt_bytes,
        }

    base_device_bytes = (
        weights_bytes
        + live_activations_bytes
        + scratch_bytes
        + kv_bytes
        + capture_buffer_bytes
        + training_breakdown["total_bytes"]
    )
    if "unmeasured_overhead_bytes" in params and params["unmeasured_overhead_bytes"] is not None:
        unmeasured_overhead_bytes = _require_int(params["unmeasured_overhead_bytes"], "unmeasured_overhead_bytes", 0)
    else:
        overhead_ratio = _require_finite_number(params.get("unmeasured_overhead_ratio", 0.05), "unmeasured_overhead_ratio", 0.0)
        unmeasured_overhead_bytes = int(round(base_device_bytes * overhead_ratio))

    device_demand_bytes = base_device_bytes + unmeasured_overhead_bytes
    host_demand_bytes = host_copies_bytes

    if "memory_topology" in params and params["memory_topology"] is not None:
        topology = str(params["memory_topology"]).strip().lower()
    elif "shared_pool" in params:
        topology = "shared" if bool(params["shared_pool"]) else "separate"
    else:
        topology = "shared"
    if topology not in {"shared", "separate"}:
        raise ValueError(f"memory_topology must be 'shared' or 'separate', got {topology!r}")

    ctx_mem = getattr(ctx, "memory", None) if ctx is not None else None
    default_pool = int(ctx_mem) if isinstance(ctx_mem, int) and ctx_mem > 0 else 16 * GIB
    ctx_disk = getattr(ctx, "disk", None) if ctx is not None else None
    disk_limit_bytes = _require_int(
        params.get("disk_limit_bytes", ctx_disk if isinstance(ctx_disk, int) and ctx_disk > 0 else 64 * GIB),
        "disk_limit_bytes",
        1,
    )

    if topology == "shared":
        if "shared_pool_bytes" in params and params["shared_pool_bytes"] is not None:
            pool_bytes = _require_int(params["shared_pool_bytes"], "shared_pool_bytes", 1)
        elif "device_memory_bytes" in params and "host_memory_bytes" in params:
            dev_m = _require_int(params["device_memory_bytes"], "device_memory_bytes", 1)
            host_m = _require_int(params["host_memory_bytes"], "host_memory_bytes", 1)
            # Shared pool cannot exceed the single physical pool size; never sum host + device.
            pool_bytes = min(dev_m, host_m) if dev_m != host_m else dev_m
        elif "device_memory_bytes" in params:
            pool_bytes = _require_int(params["device_memory_bytes"], "device_memory_bytes", 1)
        elif "host_memory_bytes" in params:
            pool_bytes = _require_int(params["host_memory_bytes"], "host_memory_bytes", 1)
        else:
            pool_bytes = default_pool

        combined_demand = device_demand_bytes + host_demand_bytes
        memory_pools = {
            "topology": "shared",
            "shared_pool": True,
            "pool_count": 1,
            "shared_pool_bytes": int(pool_bytes),
            "shared_pool_human": format_bytes_binary(pool_bytes),
            "device_bytes": int(pool_bytes),
            "host_bytes": int(pool_bytes),
            "effective_available_bytes": int(pool_bytes),
            "effective_available_human": format_bytes_binary(pool_bytes),
            "combined_demand_bytes": int(combined_demand),
            "combined_demand_human": format_bytes_binary(combined_demand),
            "headroom_bytes": int(pool_bytes - combined_demand),
            "fits": combined_demand <= pool_bytes,
            "note": "Device and host draw from a single shared physical memory pool; capacities are not additive.",
        }
    else:
        device_avail = _require_int(params.get("device_memory_bytes", default_pool), "device_memory_bytes", 1)
        host_avail = _require_int(params.get("host_memory_bytes", default_pool), "host_memory_bytes", 1)
        fits_device = device_demand_bytes <= device_avail
        fits_host = host_demand_bytes <= host_avail
        memory_pools = {
            "topology": "separate",
            "shared_pool": False,
            "pool_count": 2,
            "device_bytes": int(device_avail),
            "device_human": format_bytes_binary(device_avail),
            "host_bytes": int(host_avail),
            "host_human": format_bytes_binary(host_avail),
            "effective_available_bytes": int(device_avail + host_avail),
            "effective_available_human": format_bytes_binary(device_avail + host_avail),
            "device_demand_bytes": int(device_demand_bytes),
            "host_demand_bytes": int(host_demand_bytes),
            "device_headroom_bytes": int(device_avail - device_demand_bytes),
            "host_headroom_bytes": int(host_avail - host_demand_bytes),
            "fits_device": fits_device,
            "fits_host": fits_host,
            "fits": fits_device and fits_host,
            "note": "Device and host occupy separate physical memory pools.",
        }

    # FLOPs accounting per verification plan Section 4 (2*t*i*o per matmul)
    q_proj_flops = 2 * batch * active_query_length * width * (query_heads * head_width)
    kv_proj_flops = 2 * 2 * batch * active_query_length * width * (kv_heads * head_width)
    o_proj_flops = 2 * batch * active_query_length * (query_heads * head_width) * width
    ffn_flops = 2 * 2 * batch * active_query_length * width * ff_width
    dense_attn_flops = 4 * batch * query_heads * active_query_length * retained_positions * head_width
    if active_query_length == retained_positions:
        causal_cells = active_query_length * (active_query_length + 1) // 2
        causal_attn_flops = 4 * batch * query_heads * causal_cells * head_width
    else:
        causal_attn_flops = dense_attn_flops
    lm_head_flops = 2 * batch * active_query_length * width * vocab_size if vocab_size > 0 else 0

    total_matmul_flops_dense = layers * (q_proj_flops + kv_proj_flops + o_proj_flops + ffn_flops + dense_attn_flops) + lm_head_flops
    total_matmul_flops_causal = layers * (q_proj_flops + kv_proj_flops + o_proj_flops + ffn_flops + causal_attn_flops) + lm_head_flops

    fits_disk = disk_bytes <= disk_limit_bytes
    warnings: list[str] = []
    if not memory_pools["fits"]:
        warnings.append("Estimated peak memory demand exceeds configured memory ceiling.")
    if not fits_disk:
        warnings.append("Estimated disk usage exceeds configured disk ceiling.")

    _progress(ctx, 1.0, "Runtime budget estimated")
    return {
        "schema": SCHEMA_VERSION,
        "operation": "estimate_budget",
        "mode": mode,
        "dimensions": {
            "layers": layers,
            "batch_size": batch,
            "retained_positions": retained_positions,
            "active_query_length": active_query_length,
            "width": width,
            "query_heads": query_heads,
            "kv_heads": kv_heads,
            "head_width": head_width,
            "ff_width": ff_width,
            "vocab_size": vocab_size,
            "weights_dtype": weights_dtype,
            "kv_dtype": kv_dtype,
            "activation_dtype": act_dtype,
        },
        "itemised": {
            "weights_bytes": int(weights_bytes),
            "live_activations_bytes": int(live_activations_bytes),
            "scratch_bytes": int(scratch_bytes),
            "kv_cache_bytes": int(kv_bytes),
            "capture_buffer_bytes": int(capture_buffer_bytes),
            "host_copies_bytes": int(host_copies_bytes),
            "disk_bytes": int(disk_bytes),
            "unmeasured_overhead_bytes": int(unmeasured_overhead_bytes),
            "training": training_breakdown,
        },
        "itemised_human": {
            "weights": format_bytes_binary(weights_bytes),
            "live_activations": format_bytes_binary(live_activations_bytes),
            "scratch": format_bytes_binary(scratch_bytes),
            "kv_cache": format_bytes_binary(kv_bytes),
            "capture_buffer": format_bytes_binary(capture_buffer_bytes),
            "host_copies": format_bytes_binary(host_copies_bytes),
            "disk": format_bytes_binary(disk_bytes),
            "unmeasured_overhead": format_bytes_binary(unmeasured_overhead_bytes),
        },
        "materialised_upper_bounds": {
            "unfused_attention_layer_bytes": int(unfused_attention_upper_bound),
            "unfused_attention_layer_human": format_bytes_binary(unfused_attention_upper_bound),
            "fused_workspace_bytes": int(scratch_bytes),
            "fused_workspace_human": format_bytes_binary(scratch_bytes),
        },
        "provenance": {
            "weights_bytes": weights_provenance,
            "live_activations_bytes": "estimated",
            "scratch_bytes": scratch_provenance,
            "kv_cache_bytes": "exact",
            "capture_buffer_bytes": "exact",
            "host_copies_bytes": "exact",
            "disk_bytes": "exact",
            "unmeasured_overhead_bytes": "estimated",
        },
        "memory_pools": memory_pools,
        "disk": {
            "demand_bytes": int(disk_bytes),
            "limit_bytes": int(disk_limit_bytes),
            "fits": fits_disk,
        },
        "capture_plan": capture_plan,
        "flops": {
            "dense_total_flops": int(total_matmul_flops_dense),
            "causal_skipped_total_flops": int(total_matmul_flops_causal),
            "per_layer_projection_flops": int(q_proj_flops + kv_proj_flops + o_proj_flops + ffn_flops),
            "per_layer_attention_dense_flops": int(dense_attn_flops),
            "per_layer_attention_causal_flops": int(causal_attn_flops),
            "lm_head_flops": int(lm_head_flops),
            "causal_mask_policy": "both_dense_upper_bound_and_causal_lower_triangle_reported",
            "nonlinear_and_norm_policy": "excluded_from_matmul_flops",
        },
        "fits": bool(memory_pools["fits"] and fits_disk),
        "warnings": warnings,
        "units": {"storage": "bytes", "prefix": "binary", "compute": "FLOPs"},
    }


def _nearest_rank_percentile(sorted_values: list[float], percentile_int: int) -> float:
    n = len(sorted_values)
    rank = (percentile_int * n + 99) // 100
    rank = max(1, min(n, rank))
    return float(sorted_values[rank - 1])


def compute_timing_stats(
    samples_ms: list[float],
    warmups_ms: list[float] | None = None,
    warmup_count: int = 0,
) -> dict[str, Any]:
    _require_int(warmup_count, "warmup_count", 0)
    if not isinstance(samples_ms, (list, tuple)):
        raise ValueError("samples_ms must be a list of non-negative finite durations")

    validated_samples = [_require_finite_number(x, "sample_ms", 0.0) for x in samples_ms]
    if warmups_ms is not None:
        if not isinstance(warmups_ms, (list, tuple)):
            raise ValueError("warmups_ms must be a list of non-negative finite durations")
        excluded_warmups = [_require_finite_number(x, "warmup_ms", 0.0) for x in warmups_ms]
        measured = validated_samples
    else:
        if warmup_count > len(validated_samples):
            raise ValueError(
                f"warmup_count ({warmup_count}) exceeds total samples ({len(validated_samples)})"
            )
        excluded_warmups = validated_samples[:warmup_count]
        measured = validated_samples[warmup_count:]

    n = len(measured)
    if n == 0:
        return {
            "status": "unavailable",
            "sample_count": 0,
            "warmup_count": len(excluded_warmups),
            "warmups_ms": excluded_warmups,
            "samples_ms": [],
            "median_ms": None,
            "p95_ms": None,
            "mean_ms": None,
            "min_ms": None,
            "max_ms": None,
            "uncertainty": {"iqr_ms": None, "std_ms": None, "p25_ms": None, "p75_ms": None},
            "p95_method": "nearest_rank_ceil_0.95_n",
            "units": "ms",
        }

    ordered = sorted(measured)
    mid = n // 2
    if n % 2 == 1:
        median = float(ordered[mid])
    else:
        median = (ordered[mid - 1] + ordered[mid]) / 2.0

    p25 = _nearest_rank_percentile(ordered, 25)
    p75 = _nearest_rank_percentile(ordered, 75)
    p95 = _nearest_rank_percentile(ordered, 95)
    mean = sum(ordered) / n
    variance = sum((x - mean) ** 2 for x in ordered) / n
    std = math.sqrt(variance)

    return {
        "status": "measured",
        "sample_count": n,
        "warmup_count": len(excluded_warmups),
        "warmups_ms": excluded_warmups,
        "samples_ms": measured,
        "median_ms": float(median),
        "p95_ms": float(p95),
        "mean_ms": float(mean),
        "min_ms": float(ordered[0]),
        "max_ms": float(ordered[-1]),
        "uncertainty": {
            "iqr_ms": float(p75 - p25),
            "std_ms": float(std),
            "p25_ms": float(p25),
            "p75_ms": float(p75),
        },
        "p95_method": "nearest_rank_ceil_0.95_n",
        "units": "ms",
    }


def analyze_timing(params: dict[str, Any], ctx: Any = None) -> dict[str, Any]:
    """S06-R04: Stage-separated timing summary with warm-up exclusion, median and nearest-rank p95."""
    _check(ctx)
    _progress(ctx, 0.2, "Analysing stage timings")

    params = dict(params or {})
    raw_stages = params.get("stages")
    stage_results: dict[str, dict[str, Any]] = {}

    if raw_stages is not None:
        if not isinstance(raw_stages, dict):
            raise ValueError("stages must be a dict mapping stage name to samples or stage dict")
        for raw_name, entry in raw_stages.items():
            stage_name = STAGE_ALIASES.get(str(raw_name).strip().lower(), str(raw_name).strip().lower())
            if isinstance(entry, (list, tuple)):
                stage_results[stage_name] = compute_timing_stats(
                    list(entry),
                    warmups_ms=None,
                    warmup_count=int(params.get("warmup_count", 0)),
                )
            elif isinstance(entry, dict):
                stage_results[stage_name] = compute_timing_stats(
                    list(entry.get("samples_ms", [])),
                    warmups_ms=list(entry["warmups_ms"]) if "warmups_ms" in entry and entry["warmups_ms"] is not None else None,
                    warmup_count=int(entry.get("warmup_count", 0)),
                )
            else:
                raise ValueError(f"Unsupported stage timing entry for {raw_name!r}")

    if "samples_ms" in params:
        overall = compute_timing_stats(
            list(params["samples_ms"]),
            warmups_ms=list(params["warmups_ms"]) if "warmups_ms" in params and params["warmups_ms"] is not None else None,
            warmup_count=int(params.get("warmup_count", 0)),
        )
    elif len(stage_results) == 1:
        overall = dict(next(iter(stage_results.values())))
    elif "prefill" in stage_results and stage_results["prefill"]["sample_count"] > 0:
        overall = dict(stage_results["prefill"])
    elif stage_results:
        measured_medians = [
            st["median_ms"] for st in stage_results.values() if st.get("median_ms") is not None
        ]
        overall = {
            "status": "measured" if measured_medians else "unavailable",
            "sample_count": sum(int(st["sample_count"]) for st in stage_results.values()),
            "warmup_count": sum(int(st["warmup_count"]) for st in stage_results.values()),
            "warmups_ms": [w for st in stage_results.values() for w in st["warmups_ms"]],
            "median_ms": float(sum(measured_medians)) if measured_medians else None,
            "p95_ms": None,
            "units": "ms",
        }
    else:
        raise ValueError("Provide either 'samples_ms' or 'stages' with timing durations")

    canonical_view: dict[str, dict[str, Any]] = {}
    for stage in CANONICAL_STAGES:
        if stage in stage_results:
            canonical_view[stage] = stage_results[stage]
        else:
            canonical_view[stage] = compute_timing_stats([], warmups_ms=[])
    for extra_stage, stats in stage_results.items():
        if extra_stage not in canonical_view:
            canonical_view[extra_stage] = stats

    _progress(ctx, 1.0, "Timing analysis complete")
    return {
        "schema": SCHEMA_VERSION,
        "operation": "analyze_timing",
        "clock_source": str(params.get("clock_source", "monotonic")),
        "warmup_policy": "excluded_from_statistics_and_retained_in_report",
        "overall": overall,
        "median_ms": overall.get("median_ms"),
        "p95_ms": overall.get("p95_ms"),
        "sample_count": overall.get("sample_count"),
        "warmup_count": overall.get("warmup_count"),
        "warmups_ms": overall.get("warmups_ms"),
        "stages": canonical_view,
        "units": {"duration": "ms"},
    }


def merge_time_intervals(intervals: list[tuple[float, float]]) -> list[tuple[float, float]]:
    if not intervals:
        return []
    ordered = sorted(intervals, key=lambda pair: (pair[0], pair[1]))
    merged: list[tuple[float, float]] = [ordered[0]]
    for start, end in ordered[1:]:
        prev_start, prev_end = merged[-1]
        if start <= prev_end:
            merged[-1] = (prev_start, max(prev_end, end))
        else:
            merged.append((start, end))
    return merged


def _extract_event_interval(event: dict[str, Any], index: int) -> tuple[float | None, float | None, float]:
    if "start_s" in event and "end_s" in event:
        start_s = _require_finite_number(event["start_s"], f"events[{index}].start_s", 0.0)
        end_s = _require_finite_number(event["end_s"], f"events[{index}].end_s", 0.0)
        if end_s < start_s:
            raise ValueError(f"events[{index}] has end_s ({end_s}) < start_s ({start_s})")
        return start_s, end_s, end_s - start_s
    if "start_ms" in event and "end_ms" in event:
        start_s = _require_finite_number(event["start_ms"], f"events[{index}].start_ms", 0.0) / 1000.0
        end_s = _require_finite_number(event["end_ms"], f"events[{index}].end_ms", 0.0) / 1000.0
        if end_s < start_s:
            raise ValueError(f"events[{index}] has end_ms < start_ms")
        return start_s, end_s, end_s - start_s
    if "start_ns" in event and "end_ns" in event:
        start_s = _require_finite_number(event["start_ns"], f"events[{index}].start_ns", 0.0) / 1e9
        end_s = _require_finite_number(event["end_ns"], f"events[{index}].end_ns", 0.0) / 1e9
        if end_s < start_s:
            raise ValueError(f"events[{index}] has end_ns < start_ns")
        return start_s, end_s, end_s - start_s
    if "duration_s" in event:
        dur = _require_finite_number(event["duration_s"], f"events[{index}].duration_s", 0.0)
        return None, None, dur
    if "duration_ms" in event:
        dur = _require_finite_number(event["duration_ms"], f"events[{index}].duration_ms", 0.0) / 1000.0
        return None, None, dur
    raise ValueError(
        f"events[{index}] must provide start_s/end_s, start_ms/end_ms, start_ns/end_ns, duration_s, or duration_ms"
    )


def _aggregate_hw_group(records: list[dict[str, Any]]) -> dict[str, Any]:
    timed_intervals: list[tuple[float, float]] = []
    untimed_duration_s = 0.0
    kernel_sum_s = 0.0
    total_bytes = 0
    peak_alloc_values: list[int] = []
    util_weighted_sum = 0.0
    util_weight_s = 0.0
    util_present_count = 0
    util_missing_count = 0
    sources: set[str] = set()

    for rec in records:
        kernel_sum_s += rec["duration_s"]
        if rec["start_s"] is not None and rec["end_s"] is not None:
            timed_intervals.append((rec["start_s"], rec["end_s"]))
        else:
            untimed_duration_s += rec["duration_s"]
        total_bytes += rec["bytes_transferred"]
        if rec["peak_allocation_bytes"] is not None:
            peak_alloc_values.append(rec["peak_allocation_bytes"])
        if rec["utilisation"] is not None:
            util_present_count += 1
            weight = rec["duration_s"] if rec["duration_s"] > 0 else 1.0
            util_weighted_sum += rec["utilisation"] * weight
            util_weight_s += weight
        else:
            util_missing_count += 1
        sources.add(rec["source"])

    merged = merge_time_intervals(timed_intervals)
    active_timed_s = sum(end - start for start, end in merged)
    active_wall_s = active_timed_s + untimed_duration_s
    if merged:
        wall_span_s = (merged[-1][1] - merged[0][0]) + untimed_duration_s
    else:
        wall_span_s = active_wall_s

    overlap_detected = kernel_sum_s > active_wall_s + 1e-12
    concurrency_factor = (kernel_sum_s / active_wall_s) if active_wall_s > 0 else 0.0

    group_source = "estimated" if "estimated" in sources else ("measured" if "measured" in sources else "mock")
    if active_wall_s > 0:
        bytes_per_s = float(total_bytes / active_wall_s)
        gib_per_s = float(bytes_per_s / GIB)
        gb_per_s = float(bytes_per_s / 1e9)
        bw_status = group_source
    else:
        bytes_per_s = None
        gib_per_s = None
        gb_per_s = None
        bw_status = "unavailable"

    if peak_alloc_values:
        peak_alloc_metric = {
            "value": int(max(peak_alloc_values)),
            "human": format_bytes_binary(max(peak_alloc_values)),
            "status": group_source,
            "units": "bytes",
        }
    else:
        peak_alloc_metric = {
            "value": None,
            "human": None,
            "status": "unavailable",
            "units": "bytes",
        }

    if util_present_count == 0:
        util_metric = {
            "value": None,
            "status": "unavailable",
            "missing_count": util_missing_count,
            "units": "ratio",
        }
    elif util_missing_count > 0:
        util_metric = {
            "value": float(util_weighted_sum / util_weight_s),
            "status": "partial",
            "measured_count": util_present_count,
            "missing_count": util_missing_count,
            "units": "ratio",
        }
    else:
        util_metric = {
            "value": float(util_weighted_sum / util_weight_s),
            "status": group_source,
            "missing_count": 0,
            "units": "ratio",
        }

    return {
        "event_count": len(records),
        "active_wall_s": float(active_wall_s),
        "active_wall_ms": float(active_wall_s * 1000.0),
        "wall_span_s": float(wall_span_s),
        "wall_span_ms": float(wall_span_s * 1000.0),
        "kernel_sum_s": float(kernel_sum_s),
        "kernel_sum_ms": float(kernel_sum_s * 1000.0),
        "overlap_detected": overlap_detected,
        "concurrency_factor": float(concurrency_factor),
        "transfer_bytes": int(total_bytes),
        "transfer_human": format_bytes_binary(total_bytes),
        "bandwidth": {
            "bytes_per_s": bytes_per_s,
            "gib_per_s": gib_per_s,
            "gb_per_s": gb_per_s,
            "status": bw_status,
            "units": "GiB/s",
        },
        "peak_allocation": peak_alloc_metric,
        "utilisation": util_metric,
        "counter_sources": sorted(sources),
    }


def attribute_hardware(params: dict[str, Any], ctx: Any = None) -> dict[str, Any]:
    """S06-R05: Attribute elapsed time, peak allocation, bandwidth and utilisation per stage/operator."""
    _check(ctx)
    _progress(ctx, 0.2, "Attributing hardware metrics")

    params = dict(params or {})
    raw_events = params.get("events", params.get("counters"))
    if not isinstance(raw_events, list) or not raw_events:
        raise ValueError("events must be a non-empty list of hardware telemetry records")

    normalised: list[dict[str, Any]] = []
    by_stage: dict[str, list[dict[str, Any]]] = {}
    by_operator: dict[str, list[dict[str, Any]]] = {}

    for idx, ev in enumerate(raw_events):
        _check(ctx)
        if not isinstance(ev, dict):
            raise ValueError(f"events[{idx}] must be a dict")
        start_s, end_s, dur_s = _extract_event_interval(ev, idx)
        xfer = _require_int(ev.get("bytes_transferred", 0), f"events[{idx}].bytes_transferred", 0)
        peak_raw = ev.get("peak_allocation_bytes")
        peak_alloc = _require_int(peak_raw, f"events[{idx}].peak_allocation_bytes", 0) if peak_raw is not None else None
        util_raw = ev.get("utilisation", ev.get("utilization"))
        util_val = _require_finite_number(util_raw, f"events[{idx}].utilisation", 0.0) if util_raw is not None else None

        stage = STAGE_ALIASES.get(
            str(ev.get("stage", "unknown")).strip().lower(),
            str(ev.get("stage", "unknown")).strip().lower(),
        )
        operator = str(ev.get("operator", ev.get("name", f"op_{idx}"))).strip()
        source = str(ev.get("source", ev.get("status", "measured"))).strip().lower()
        if source not in {"measured", "estimated", "mock", "unavailable"}:
            raise ValueError(f"events[{idx}].source must be measured/estimated/mock/unavailable, got {source!r}")

        rec = {
            "name": str(ev.get("name", operator)),
            "stage": stage,
            "operator": operator,
            "start_s": start_s,
            "end_s": end_s,
            "duration_s": dur_s,
            "bytes_transferred": xfer,
            "peak_allocation_bytes": peak_alloc,
            "utilisation": util_val,
            "source": source,
        }
        normalised.append(rec)
        by_stage.setdefault(stage, []).append(rec)
        by_operator.setdefault(operator, []).append(rec)

    overall = _aggregate_hw_group(normalised)
    stages = {k: _aggregate_hw_group(v) for k, v in by_stage.items()}
    operators = {k: _aggregate_hw_group(v) for k, v in by_operator.items()}

    _progress(ctx, 1.0, "Hardware attribution complete")
    return {
        "schema": SCHEMA_VERSION,
        "operation": "attribute_hardware",
        "device": params.get("device", "cpu"),
        "overlap_policy": "union_of_active_intervals_never_summed_as_wall_time",
        "summary": overall,
        "stages": stages,
        "operators": operators,
        "units": {
            "time": "s",
            "storage": "bytes",
            "bandwidth": "GiB/s",
            "utilisation": "ratio",
        },
    }


def _read_rss_bytes() -> int | None:
    try:
        import psutil

        return int(psutil.Process().memory_info().rss)
    except Exception:
        return None


def profile_forward(params: dict[str, Any], ctx: Any = None) -> dict[str, Any]:
    """Measured CPU forward profiler (TINY or local SafeTensors model) covering S06-R04/R05/R06."""
    _check(ctx)
    _progress(ctx, 0.05, "Preparing forward profile")

    params = dict(params or {})
    model_path = params.get("model", "")
    if model_path is None:
        model_path = ""
    warmups = _require_int(params.get("warmups", 2), "warmups", 0)
    samples = _require_int(params.get("samples", 10), "samples", 1)
    decode_steps = _require_int(params.get("decode_steps", 2), "decode_steps", 0)
    device_name = str(params.get("device", "cpu")).strip().lower()
    if device_name != "cpu":
        raise ValueError(f"Only 'cpu' device is supported in portable reference profiler, got {device_name!r}")
    precision = normalize_dtype(params.get("precision", "float32"))
    measure_capture = bool(params.get("measure_capture_overhead", True))
    capture_hooks_raw = params.get("capture_hooks", ["blocks.0.attention", "blocks.1.attention"])
    if not isinstance(capture_hooks_raw, (list, tuple)):
        raise ValueError("capture_hooks must be a list of hook names")
    capture_hooks = [str(h) for h in capture_hooks_raw]
    export = bool(params.get("export", True))
    export_name = str(params.get("export_name", "profile_forward.json"))

    # Lazy ML imports
    import torch
    from deeptrainer import inference, models

    rss_before = _read_rss_bytes()
    tm_was_tracing = tracemalloc.is_tracing()
    if not tm_was_tracing:
        tracemalloc.start()
    else:
        tracemalloc.reset_peak()

    hw_events: list[dict[str, Any]] = []
    origin_ns = time.perf_counter_ns()

    # 1. Load stage
    _check(ctx)
    _progress(ctx, 0.15, "Loading model weights")
    t_load_0 = time.perf_counter_ns()
    config, weights = models.load_model(model_path)
    t_load_1 = time.perf_counter_ns()
    load_ms = (t_load_1 - t_load_0) / 1e6

    param_info = estimate_parameters({"weights": weights, "config": config}, ctx)
    vocab_size = int(param_info["architecture"]["vocab_size"])
    max_seq = int(param_info["architecture"]["max_seq"])
    weights_bytes = int(param_info["unique_bytes"])

    hw_events.append(
        {
            "name": "load_model",
            "stage": "load",
            "operator": "safetensors_load",
            "start_s": (t_load_0 - origin_ns) / 1e9,
            "end_s": (t_load_1 - origin_ns) / 1e9,
            "bytes_transferred": weights_bytes,
            "peak_allocation_bytes": weights_bytes,
            "utilisation": None,
            "source": "measured",
        }
    )

    # 2. Tokenisation / ID preparation stage
    _check(ctx)
    _progress(ctx, 0.25, "Preparing input token IDs")
    t_tok_0 = time.perf_counter_ns()
    raw_ids = params.get("ids")
    if raw_ids is None:
        raw_ids = [1, 3, 7]
    if isinstance(raw_ids, list) and raw_ids and isinstance(raw_ids[0], list):
        batch_ids = [[_require_int(tok, "ids", 0) for tok in row] for row in raw_ids]
    elif isinstance(raw_ids, list) and raw_ids:
        batch_ids = [[_require_int(tok, "ids", 0) for tok in raw_ids]]
    else:
        raise ValueError("ids must be a non-empty list of token IDs (or batch of lists)")

    seq_lens = {len(row) for row in batch_ids}
    if len(seq_lens) != 1 or 0 in seq_lens:
        raise ValueError("All sequences in ids batch must have equal non-zero length")
    input_length = next(iter(seq_lens))
    batch_size = len(batch_ids)
    if max_seq > 0 and input_length > max_seq:
        raise ValueError(f"Input length {input_length} exceeds model max_seq {max_seq}")
    if vocab_size > 0:
        for row in batch_ids:
            for tok in row:
                if tok >= vocab_size:
                    raise ValueError(f"Token ID {tok} out of range for vocab size {vocab_size}")
    id_tensor = torch.tensor(batch_ids, dtype=torch.long)
    t_tok_1 = time.perf_counter_ns()
    tok_ms = (t_tok_1 - t_tok_0) / 1e6

    hw_events.append(
        {
            "name": "prepare_ids",
            "stage": "tokenisation",
            "operator": "tensor_encode",
            "start_s": (t_tok_0 - origin_ns) / 1e9,
            "end_s": (t_tok_1 - origin_ns) / 1e9,
            "bytes_transferred": int(id_tensor.numel() * id_tensor.element_size()),
            "peak_allocation_bytes": int(id_tensor.numel() * id_tensor.element_size()),
            "utilisation": None,
            "source": "measured",
        }
    )

    # 3. Warm-ups (excluded from stats, retained in report)
    _progress(ctx, 0.35, "Running warm-up passes")
    prefill_warmups_ms: list[float] = []
    with torch.no_grad():
        for _ in range(warmups):
            _check(ctx)
            w0 = time.perf_counter_ns()
            _ = inference.forward(weights, id_tensor, config)
            w1 = time.perf_counter_ns()
            prefill_warmups_ms.append((w1 - w0) / 1e6)

    # 4. Measured prefill + first-token latency
    _progress(ctx, 0.50, "Measuring prefill and first-token latency")
    prefill_samples_ms: list[float] = []
    first_token_samples_ms: list[float] = []
    last_logits_shape: list[int] = []
    first_predicted_tokens: list[int] = []

    with torch.no_grad():
        for idx in range(samples):
            _check(ctx)
            p0 = time.perf_counter_ns()
            logits = inference.forward(weights, id_tensor, config)
            p1 = time.perf_counter_ns()
            if not bool(torch.isfinite(logits).all().item()):
                raise ValueError("Non-finite logits encountered during profiled forward pass")
            next_ids = torch.argmax(logits[:, -1, :], dim=-1)
            p2 = time.perf_counter_ns()

            prefill_samples_ms.append((p1 - p0) / 1e6)
            first_token_samples_ms.append((p2 - p0) / 1e6)
            last_logits_shape = [int(d) for d in logits.shape]
            first_predicted_tokens = [int(v) for v in next_ids.tolist()]

            if idx == 0:
                logits_bytes = int(logits.numel() * logits.element_size())
                hw_events.append(
                    {
                        "name": "prefill_forward",
                        "stage": "prefill",
                        "operator": "decoder_forward",
                        "start_s": (p0 - origin_ns) / 1e9,
                        "end_s": (p1 - origin_ns) / 1e9,
                        "bytes_transferred": weights_bytes + logits_bytes,
                        "peak_allocation_bytes": logits_bytes,
                        "utilisation": None,
                        "source": "measured",
                    }
                )

    # 5. Decode steps
    _progress(ctx, 0.68, "Measuring decode steps")
    decode_samples_ms: list[float] = []
    decoded_sequence = [list(row) for row in batch_ids]
    if decode_steps > 0:
        cur = id_tensor
        with torch.no_grad():
            for step in range(decode_steps):
                _check(ctx)
                if max_seq > 0 and cur.shape[1] >= max_seq:
                    break
                d0 = time.perf_counter_ns()
                step_logits = inference.forward(weights, cur, config)
                next_tok = torch.argmax(step_logits[:, -1, :], dim=-1, keepdim=True)
                d1 = time.perf_counter_ns()
                decode_samples_ms.append((d1 - d0) / 1e6)
                for b_idx, tok_val in enumerate(next_tok.squeeze(-1).tolist()):
                    decoded_sequence[b_idx].append(int(tok_val))
                cur = torch.cat([cur, next_tok], dim=1)
                if step == 0:
                    step_bytes = int(step_logits.numel() * step_logits.element_size())
                    hw_events.append(
                        {
                            "name": "decode_step",
                            "stage": "decode",
                            "operator": "decoder_step",
                            "start_s": (d0 - origin_ns) / 1e9,
                            "end_s": (d1 - origin_ns) / 1e9,
                            "bytes_transferred": weights_bytes + step_bytes,
                            "peak_allocation_bytes": step_bytes,
                            "utilisation": None,
                            "source": "measured",
                        }
                    )

    # 6. Capture overhead measurement
    _progress(ctx, 0.82, "Measuring capture hook overhead")
    hooked_warmups_ms: list[float] = []
    hooked_samples_ms: list[float] = []
    capture_overhead_ms: list[float] = []
    capture_raw_delta_ms: list[float] = []
    captured_summary: dict[str, dict[str, Any]] = {}
    total_captured_bytes = 0

    if measure_capture and capture_hooks:
        hook_set = set(capture_hooks)

        def _run_hooked() -> tuple[float, int, dict[str, dict[str, Any]]]:
            buf: dict[str, Any] = {}

            def _hook(name: str, tensor: Any) -> None:
                if name in hook_set:
                    buf[name] = tensor.detach().clone()
                return None

            c0 = time.perf_counter_ns()
            _ = inference.forward(weights, id_tensor, config, hook=_hook)
            c1 = time.perf_counter_ns()
            c_bytes = 0
            c_meta: dict[str, dict[str, Any]] = {}
            for k, v in buf.items():
                nbytes = int(v.numel() * v.element_size())
                c_bytes += nbytes
                c_meta[k] = {
                    "shape": [int(d) for d in v.shape],
                    "dtype": normalize_dtype(str(v.dtype)),
                    "bytes": nbytes,
                }
            return (c1 - c0) / 1e6, c_bytes, c_meta

        with torch.no_grad():
            for _ in range(warmups):
                _check(ctx)
                w_ms, _, _ = _run_hooked()
                hooked_warmups_ms.append(w_ms)
            for idx in range(samples):
                _check(ctx)
                c0 = time.perf_counter_ns()
                h_ms, c_bytes, c_meta = _run_hooked()
                c1 = time.perf_counter_ns()
                hooked_samples_ms.append(h_ms)
                delta = h_ms - prefill_samples_ms[idx]
                capture_raw_delta_ms.append(delta)
                capture_overhead_ms.append(max(0.0, delta))
                if idx == 0:
                    total_captured_bytes = c_bytes
                    captured_summary = c_meta
                    hw_events.append(
                        {
                            "name": "capture_hook_forward",
                            "stage": "capture_overhead",
                            "operator": "selective_capture",
                            "start_s": (c0 - origin_ns) / 1e9,
                            "end_s": (c1 - origin_ns) / 1e9,
                            "bytes_transferred": total_captured_bytes,
                            "peak_allocation_bytes": total_captured_bytes,
                            "utilisation": None,
                            "source": "measured",
                        }
                    )

    _, tm_peak = tracemalloc.get_traced_memory()
    if not tm_was_tracing:
        tracemalloc.stop()
    rss_after = _read_rss_bytes()

    stages = {
        "load": compute_timing_stats([load_ms], warmups_ms=[]),
        "tokenisation": compute_timing_stats([tok_ms], warmups_ms=[]),
        "prefill": compute_timing_stats(prefill_samples_ms, warmups_ms=prefill_warmups_ms),
        "first_token_latency": compute_timing_stats(first_token_samples_ms, warmups_ms=[]),
        "decode": compute_timing_stats(decode_samples_ms, warmups_ms=[]),
        "capture_overhead": compute_timing_stats(capture_overhead_ms, warmups_ms=[]),
    }

    hw_report = attribute_hardware({"device": device_name, "events": hw_events}, ctx)
    versions = software_versions()
    input_size = {"batch_size": batch_size, "input_length": input_length}
    synchronisation = "cpu_synchronous"

    result: dict[str, Any] = {
        "schema": SCHEMA_VERSION,
        "operation": "profile_forward",
        "timestamp_utc": _utc_now(),
        "clock_source": "perf_counter_ns",
        "device": device_name,
        "precision": precision,
        "synchronisation": synchronisation,
        "input_size": input_size,
        "model": model_path or "TINY_fixture",
        "model_revision": param_info.get("revision"),
        "software_versions": versions,
        "warmup_policy": f"{warmups}_warmups_excluded_from_statistics_and_retained",
        "median_ms": stages["prefill"]["median_ms"],
        "p95_ms": stages["prefill"]["p95_ms"],
        "sample_count": stages["prefill"]["sample_count"],
        "warmup_count": stages["prefill"]["warmup_count"],
        "warmups_ms": stages["prefill"]["warmups_ms"],
        "samples_ms": stages["prefill"]["samples_ms"],
        "stages": stages,
        "capture": {
            "enabled": bool(measure_capture and capture_hooks),
            "requested_hooks": capture_hooks,
            "captured_tensors": captured_summary,
            "captured_bytes": int(total_captured_bytes),
            "hooked_prefill": compute_timing_stats(hooked_samples_ms, warmups_ms=hooked_warmups_ms),
            "raw_delta_ms": capture_raw_delta_ms,
        },
        "inference_summary": {
            "logits_shape": last_logits_shape,
            "first_predicted_tokens": first_predicted_tokens,
            "decoded_sequence": decoded_sequence,
        },
        "memory": {
            "weights_bytes": weights_bytes,
            "python_traced_peak_bytes": int(tm_peak),
            "process_rss_before_bytes": rss_before,
            "process_rss_after_bytes": rss_after,
            "process_rss_delta_bytes": (rss_after - rss_before) if (rss_before is not None and rss_after is not None) else None,
            "status": "measured",
        },
        "hardware": hw_report,
        "parameters": {
            "unique_parameters": param_info["unique_parameters"],
            "unique_bytes": param_info["unique_bytes"],
        },
        "units": {"duration": "ms", "storage": "bytes", "bandwidth": "GiB/s"},
    }

    if export and ctx is not None and getattr(ctx, "work", None) is not None:
        export_payload = {
            "schema": EXPORT_SCHEMA_VERSION,
            "timestamp_utc": result["timestamp_utc"],
            "device": device_name,
            "precision": precision,
            "input_size": input_size,
            "synchronisation": synchronisation,
            "software_versions": versions,
            "raw_samples": {
                stage_name: {
                    "warmups_ms": stage_data["warmups_ms"],
                    "samples_ms": stage_data["samples_ms"],
                }
                for stage_name, stage_data in stages.items()
            },
            "summary": {
                "prefill_median_ms": stages["prefill"]["median_ms"],
                "prefill_p95_ms": stages["prefill"]["p95_ms"],
                "capture_overhead_median_ms": stages["capture_overhead"]["median_ms"],
            },
        }
        result["export"] = _write_work_json(ctx, export_name, export_payload)
    else:
        result["export"] = None

    _progress(ctx, 1.0, "Forward profile complete")
    return result


def _load_profile_input(value: Any, name: str, ctx: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return value
    if isinstance(value, str):
        path = _resolve_work_path(ctx, value)
        if not path.is_file():
            raise ValueError(f"{name} file does not exist under ctx.work: {value!r}")
        return json.loads(path.read_text(encoding="utf-8"))
    raise ValueError(f"{name} must be a profile dict or relative JSON path under ctx.work")


def _extract_profile_median(profile: dict[str, Any], stage: str | None, label: str) -> float:
    if stage:
        stages = profile.get("stages")
        if isinstance(stages, dict) and stage in stages and stages[stage].get("median_ms") is not None:
            return _require_finite_number(stages[stage]["median_ms"], f"{label}.stages.{stage}.median_ms", 0.0)
        raise ValueError(f"{label} does not contain a measured median for stage {stage!r}")
    if profile.get("median_ms") is not None:
        return _require_finite_number(profile["median_ms"], f"{label}.median_ms", 0.0)
    summary = profile.get("summary")
    if isinstance(summary, dict):
        for key in ("median_ms", "prefill_median_ms"):
            if summary.get(key) is not None:
                return _require_finite_number(summary[key], f"{label}.summary.{key}", 0.0)
    stages = profile.get("stages")
    if isinstance(stages, dict) and "prefill" in stages and stages["prefill"].get("median_ms") is not None:
        return _require_finite_number(stages["prefill"]["median_ms"], f"{label}.stages.prefill.median_ms", 0.0)
    if isinstance(profile.get("samples_ms"), list) and profile["samples_ms"]:
        stats = compute_timing_stats(profile["samples_ms"], warmups_ms=profile.get("warmups_ms"))
        if stats["median_ms"] is not None:
            return float(stats["median_ms"])
    raise ValueError(f"Could not extract median_ms from {label} profile")


def _extract_profile_metadata(profile: dict[str, Any]) -> dict[str, Any]:
    input_size = profile.get("input_size") if isinstance(profile.get("input_size"), dict) else {}
    input_length = (
        profile.get("input_length")
        if profile.get("input_length") is not None
        else (
            input_size.get("input_length")
            if input_size.get("input_length") is not None
            else (
                input_size.get("seq_len")
                if input_size.get("seq_len") is not None
                else input_size.get("tokens")
            )
        )
    )
    batch_size = (
        profile.get("batch_size")
        if profile.get("batch_size") is not None
        else input_size.get("batch_size")
    )
    precision_raw = profile.get("precision", profile.get("dtype"))
    precision = normalize_dtype(precision_raw) if precision_raw is not None else None
    sync = profile.get("synchronisation", profile.get("synchronization"))
    device = str(profile["device"]).strip().lower() if profile.get("device") is not None else None
    return {
        "device": device,
        "precision": precision,
        "input_length": int(input_length) if input_length is not None else None,
        "batch_size": int(batch_size) if batch_size is not None else None,
        "synchronisation": str(sync).strip().lower() if sync is not None else None,
        "model_revision": profile.get("model_revision"),
        "software_versions": profile.get("software_versions"),
    }


def _extract_raw_samples(profile: dict[str, Any]) -> dict[str, Any]:
    if isinstance(profile.get("raw_samples"), dict):
        return profile["raw_samples"]
    out: dict[str, Any] = {}
    if isinstance(profile.get("samples_ms"), list):
        out["overall"] = {
            "warmups_ms": list(profile.get("warmups_ms") or []),
            "samples_ms": list(profile["samples_ms"]),
        }
    if isinstance(profile.get("stages"), dict):
        for sname, sdata in profile["stages"].items():
            if isinstance(sdata, dict) and isinstance(sdata.get("samples_ms"), list):
                out[sname] = {
                    "warmups_ms": list(sdata.get("warmups_ms") or []),
                    "samples_ms": list(sdata["samples_ms"]),
                }
    return out


def compare_profiles(params: dict[str, Any], ctx: Any = None) -> dict[str, Any]:
    """S06-R06: Compare baseline and instrumented profiles, flag mismatches and export raw samples."""
    _check(ctx)
    _progress(ctx, 0.2, "Comparing baseline and instrumented profiles")

    params = dict(params or {})
    if "baseline" not in params or "instrumented" not in params:
        raise ValueError("compare_profiles requires both 'baseline' and 'instrumented' profiles")

    baseline = _load_profile_input(params["baseline"], "baseline", ctx)
    instrumented = _load_profile_input(params["instrumented"], "instrumented", ctx)
    stage = params.get("stage")
    if stage is not None:
        stage = STAGE_ALIASES.get(str(stage).strip().lower(), str(stage).strip().lower())

    base_median = _extract_profile_median(baseline, stage, "baseline")
    inst_median = _extract_profile_median(instrumented, stage, "instrumented")

    base_meta = _extract_profile_metadata(baseline)
    inst_meta = _extract_profile_metadata(instrumented)

    mismatches: list[dict[str, Any]] = []
    for field in ("device", "precision", "input_length", "batch_size", "synchronisation", "model_revision"):
        b_val = base_meta[field]
        i_val = inst_meta[field]
        if b_val is not None or i_val is not None:
            if b_val != i_val:
                mismatches.append(
                    {
                        "field": field,
                        "baseline": b_val,
                        "instrumented": i_val,
                        "reason": f"{field} differs between baseline ({b_val!r}) and instrumented ({i_val!r})",
                    }
                )

    b_sw = base_meta.get("software_versions")
    i_sw = inst_meta.get("software_versions")
    if isinstance(b_sw, dict) and isinstance(i_sw, dict) and b_sw != i_sw:
        mismatches.append(
            {
                "field": "software_versions",
                "baseline": b_sw,
                "instrumented": i_sw,
                "reason": "Software versions differ between baseline and instrumented runs",
            }
        )

    delta_ms = inst_median - base_median
    if base_median > 0.0:
        overhead_ratio: float | None = delta_ms / base_median
        overhead_percent: float | None = overhead_ratio * 100.0
        slowdown_factor: float | None = inst_median / base_median
        overhead_status = "computed"
    else:
        overhead_ratio = None
        overhead_percent = None
        slowdown_factor = None
        overhead_status = "undefined_zero_baseline"

    per_stage: dict[str, dict[str, Any]] = {}
    b_stages = baseline.get("stages")
    i_stages = instrumented.get("stages")
    if isinstance(b_stages, dict) and isinstance(i_stages, dict):
        common_stages = sorted(set(b_stages) & set(i_stages))
        for sname in common_stages:
            bm = b_stages[sname].get("median_ms") if isinstance(b_stages[sname], dict) else None
            im = i_stages[sname].get("median_ms") if isinstance(i_stages[sname], dict) else None
            if bm is not None and im is not None:
                s_delta = float(im) - float(bm)
                s_pct = (s_delta / float(bm) * 100.0) if float(bm) > 0 else None
                per_stage[sname] = {
                    "baseline_median_ms": float(bm),
                    "instrumented_median_ms": float(im),
                    "delta_ms": s_delta,
                    "overhead_percent": s_pct,
                }

    matched = len(mismatches) == 0
    versions = software_versions()

    export_info: dict[str, Any] | None = None
    if bool(params.get("export", True)) and ctx is not None and getattr(ctx, "work", None) is not None:
        export_name = str(params.get("export_name", "profile_comparison.json"))
        export_payload = {
            "schema": EXPORT_SCHEMA_VERSION,
            "timestamp_utc": _utc_now(),
            "matched": matched,
            "mismatches": mismatches,
            "metadata": {
                "baseline": {
                    "device": base_meta["device"],
                    "precision": base_meta["precision"],
                    "input_size": {
                        "batch_size": base_meta["batch_size"],
                        "input_length": base_meta["input_length"],
                    },
                    "synchronisation": base_meta["synchronisation"],
                    "software_versions": base_meta["software_versions"] or versions,
                },
                "instrumented": {
                    "device": inst_meta["device"],
                    "precision": inst_meta["precision"],
                    "input_size": {
                        "batch_size": inst_meta["batch_size"],
                        "input_length": inst_meta["input_length"],
                    },
                    "synchronisation": inst_meta["synchronisation"],
                    "software_versions": inst_meta["software_versions"] or versions,
                },
            },
            "raw_samples": {
                "baseline": _extract_raw_samples(baseline),
                "instrumented": _extract_raw_samples(instrumented),
            },
            "comparison": {
                "stage": stage or "overall",
                "baseline_median_ms": float(base_median),
                "instrumented_median_ms": float(inst_median),
                "delta_ms": float(delta_ms),
                "overhead_ratio": overhead_ratio,
                "overhead_percent": overhead_percent,
                "slowdown_factor": slowdown_factor,
                "per_stage": per_stage,
            },
        }
        export_info = _write_work_json(ctx, export_name, export_payload)

    _progress(ctx, 1.0, "Profile comparison complete")
    return {
        "schema": SCHEMA_VERSION,
        "operation": "compare_profiles",
        "stage": stage or "overall",
        "matched": matched,
        "comparable": matched,
        "mismatches": mismatches,
        "baseline_median_ms": float(base_median),
        "instrumented_median_ms": float(inst_median),
        "delta_ms": float(delta_ms),
        "overhead_ratio": overhead_ratio,
        "overhead_percent": overhead_percent,
        "slowdown_factor": slowdown_factor,
        "overhead_status": overhead_status,
        "per_stage": per_stage,
        "metadata": {
            "baseline": base_meta,
            "instrumented": inst_meta,
            "exporter_software_versions": versions,
        },
        "export": export_info,
        "units": {"duration": "ms", "overhead": "percent"},
    }


OPERATIONS = {
    "estimate_parameters": estimate_parameters,
    "estimate_budget": estimate_budget,
    "plan_capture": plan_capture,
    "analyze_timing": analyze_timing,
    "attribute_hardware": attribute_hardware,
    "profile_forward": profile_forward,
    "compare_profiles": compare_profiles,
}

EXAMPLES = {
    "estimate_parameters": {
        "model": "",
        "display_precision": "float32",
        "untie_output": False,
        "frozen": [],
    },
    "estimate_budget": {
        "layers": 2,
        "batch_size": 1,
        "retained_positions": 2048,
        "query_heads": 16,
        "kv_heads": 4,
        "head_width": 64,
        "kv_dtype": "float16",
        "activation_dtype": "float16",
        "mode": "inference",
        "memory_topology": "shared",
        "shared_pool_bytes": 16 * GIB,
    },
    "plan_capture": {
        "batch_size": 1,
        "query_heads": 32,
        "query_length": 8192,
        "key_length": 8192,
        "layers": 1,
        "dtype": "float16",
        "limit_bytes": 1 * GIB,
        "selected_queries": 1,
    },
    "analyze_timing": {
        "stages": {
            "prefill": {
                "warmups_ms": [500.0],
                "samples_ms": [float(i) for i in range(1, 21)],
            }
        }
    },
    "attribute_hardware": {
        "device": "mock_gpu",
        "events": [
            {
                "name": "weights_h2d",
                "stage": "load",
                "operator": "h2d_copy",
                "start_s": 0.0,
                "end_s": 0.5,
                "bytes_transferred": 1 * GIB,
                "peak_allocation_bytes": 1 * GIB,
                "utilisation": None,
                "source": "mock",
            }
        ],
    },
    "profile_forward": {
        "model": "",
        "ids": [1, 3, 7],
        "warmups": 2,
        "samples": 5,
        "decode_steps": 2,
        "capture_hooks": ["blocks.0.attention", "blocks.1.attention"],
        "measure_capture_overhead": True,
        "export": True,
    },
    "compare_profiles": {
        "baseline": {
            "median_ms": 10.0,
            "samples_ms": [9.8, 10.0, 10.2],
            "warmups_ms": [25.0],
            "device": "cpu",
            "precision": "float32",
            "input_size": {"batch_size": 1, "input_length": 3},
            "synchronisation": "cpu_synchronous",
        },
        "instrumented": {
            "median_ms": 12.0,
            "samples_ms": [11.8, 12.0, 12.2],
            "warmups_ms": [28.0],
            "device": "cpu",
            "precision": "float32",
            "input_size": {"batch_size": 1, "input_length": 3},
            "synchronisation": "cpu_synchronous",
        },
        "export": True,
    },
}
