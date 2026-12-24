"""Local-only, metadata-first SafeTensors importer. No code or pickle loaders."""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path, PureWindowsPath

from .common import file_signature as _signature
from .common import atomic_json, digest, fixture, guard, tiny
from .native import core
from .real import channel
from . import rotary

_MAX_HEADER = 32 * 1024**2
_ASSETS = ("config.json", "tokenizer.json", "tokenizer_config.json",
           "special_tokens_map.json", "provenance.json", "generation_config.json",
           "added_tokens.json", "chat_template.jinja", "vocab.json", "merges.txt")


def contained(root, name):
    """Reject nonportable names and escaping links before opening anything."""
    if (not isinstance(name, str) or not name or '\\' in name or ':' in name
            or Path(name).is_absolute() or PureWindowsPath(name).drive
            or any(part in ('', '.', '..') for part in name.split('/'))):
        raise ValueError(f"{name}: unsafe reference outside model root")
    try:
        path = (root / name).resolve(strict=True)
    except (OSError, RuntimeError) as exc:
        raise ValueError(f"{name}: missing or inaccessible dependency") from exc
    if not path.is_relative_to(root) or not path.is_file():
        raise ValueError(f"{name}: outside model root or not a regular file")
    return path


def _unique(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate key {key}")
        result[key] = value
    return result


def _parse(data, name):
    try:
        doc = json.loads(data.decode("utf-8"), object_pairs_hook=_unique,
                         parse_constant=lambda value: (_ for _ in ()).throw(
                             ValueError(f"invalid constant {value}")))
        if not isinstance(doc, dict):
            raise ValueError("expected JSON object")
        return doc
    except (ValueError, RecursionError) as exc:
        raise ValueError(f"{name}: {exc}") from exc


def _header(stream, name, size, cap):
    return core.safetensors_header(stream, name, size, cap)


def _dimensions(cfg, keys):
    for key in keys:
        if type(cfg.get(key)) is not int or not 0 < cfg[key] <= 2**31:
            raise ValueError(f"config.json: invalid dimension {key}")
    if cfg["layers"] > 4096 or cfg["width"] != cfg["heads"] * cfg["head_width"]:
        raise ValueError("config.json: invalid layer count or incompatible head width")


def _tiny_shapes(c):
    _dimensions(c, ("layers", "vocab", "width", "max_positions", "heads", "head_width", "mlp_width"))
    d, h = c["width"], c["mlp_width"]
    shapes = {"tokens": [c["vocab"], d], "positions": [c["max_positions"], d],
              "final_norm": [d]}
    if c.get("tied_output") is None:
        shapes["output"] = [c["vocab"], d]
    for i in range(c["layers"]):
        block = {"norm1": [d], "norm2": [d], "up": [d, h], "down": [h, d],
                 **{k: [d, d] for k in "qkvo"}}
        shapes.update({f"blocks.{i}.{k}": v for k, v in block.items()})
    return shapes


def _pythia_shapes(c):
    for key, source in (("layers", "num_hidden_layers"), ("width", "hidden_size"),
                        ("heads", "num_attention_heads"), ("mlp_width", "intermediate_size"),
                        ("max_positions", "max_position_embeddings"), ("vocab", "vocab_size")):
        if type(c.get(source)) is not int or c[source] < 1:
            raise ValueError(f"config.json: invalid dimension {source}")
        c[key] = c[source]
    c.update(head_width=c["width"] // c["heads"], parallel=True, tied_output=None)
    _dimensions(c, ("layers", "vocab", "width", "max_positions", "heads", "head_width", "mlp_width"))
    d, h = c["width"], c["mlp_width"]
    shapes = {"gpt_neox.embed_in.weight": [c["vocab"], d], "embed_out.weight": [c["vocab"], d],
              "gpt_neox.final_layer_norm.weight": [d], "gpt_neox.final_layer_norm.bias": [d]}
    for i in range(c["layers"]):
        for layer, shape in {"input_layernorm": [d], "post_attention_layernorm": [d],
                             "attention.query_key_value": [3 * d, d], "attention.dense": [d, d],
                             "mlp.dense_h_to_4h": [h, d], "mlp.dense_4h_to_h": [d, h]}.items():
            prefix = f"gpt_neox.layers.{i}.{layer}"
            shapes[prefix + ".weight"] = shape
            shapes[prefix + ".bias"] = shape[:1]
    return shapes


def execution_shapes(c):
    """Complete stage schema derived from the model type, never user bindings."""
    kind = c.get("model_type")
    if kind == "gpt_neox":
        return _pythia_shapes(c)
    if isinstance(kind, str) and kind in rotary.FAMILIES:
        return rotary.shapes(c)
    if kind in (None, "tiny") and c.get("family", "tiny") == "tiny":
        return _tiny_shapes(c)
    raise ValueError("Unsupported execution architecture")


def projection_flops(c):
    """Per-token, per-block projection estimate including active experts."""
    d, m = c["width"], c["mlp_width"]
    if c["family"] in ("tiny", "pythia"):
        return 2*d*(4*d + 2*m)
    attn = 2*c["head_width"]*(c["heads"] + c["kv_heads"])
    moe = c["family"] == "mixtral"
    return 2*d*(attn + (c["num_local_experts"] if moe else 0) +
                3*m*(c["num_experts_per_tok"] if moe else 1))


def _mapping(c, tensors):
    if any(c.get(k) for k in ("auto_map", "custom_op", "custom_operators", "custom_ops")):
        return "config.json: unrecognised custom operator or repository code"
    kind = c.get("model_type")
    if isinstance(kind, str) and kind in rotary.FAMILIES:
        required = {}
        try:
            shapes = execution_shapes(c)
        except ValueError as exc:
            return f"config.json: {exc}"
    elif kind == "gpt_neox":
        c["family"] = "pythia"
        required = {"hidden_act": "gelu", "use_parallel_residual": True,
                    "tie_word_embeddings": False, "rotary_pct": .25,
                    "rotary_emb_base": 10000, "layer_norm_eps": 1e-5}
        shapes = _pythia_shapes(c)
        if c.get("rope_scaling") or not c.get("attention_bias", True):
            return "config.json: unsupported rotary scaling or bias"
    elif kind in (None, "tiny") and c.get("family", c.get("model_type", "tiny" if "rms_epsilon" in c else "")) == "tiny":
        c["family"] = "tiny"
        required = {"ff": "relu", "bias": False, "position_mode": "learned_absolute",
                    "mask": "causal_inclusive"}
        if c.get("tied_output") not in ("tokens", None):
            return "config.json: unsupported tied_output"
        if type(c.get("rms_epsilon")) not in (int, float) or not 0 < c["rms_epsilon"] < 1:
            return "config.json: invalid rms_epsilon"
        shapes = _tiny_shapes(c)
    else:
        return "config.json: unknown architecture or missing configuration"
    for field, expected in required.items():
        if c.get(field) != expected:
            return f"config.json: unsupported {field}, expected {expected}"
    for name, shape in shapes.items():
        if name not in tensors:
            return f"config.json: missing required tensor {name}"
        actual = tensors[name]
        if actual["shape"] != shape:
            raise ValueError(f"{actual['file']}: {name} expected shape {shape}, observed {actual['shape']}")
        if actual["dtype"] not in ("F32", "F16", "BF16"):
            return f"{actual['file']}: {name} unsupported execution dtype {actual['dtype']}"
    extra = sorted(set(tensors) - set(shapes))
    if extra:
        return f"config.json: unrecognised binding {extra[0]}"
    return None


def _root(path):
    source = Path(path).expanduser().absolute()
    root = (source if source.is_dir() else source.parent).resolve(strict=True)
    if source.is_dir():
        if (root / "model.safetensors.index.json").exists():
            entry = "model.safetensors.index.json"
        elif (root / "model.safetensors").exists():
            entry = "model.safetensors"
        else:
            files = [p.name for p in root.glob("*.safetensors") if p.is_file()]
            if len(files) != 1:
                raise ValueError(
                    f"{root.name}: found {len(files)} SafeTensors files and no default shard index. "
                    "Select a .safetensors file or the .safetensors.index.json file directly.")
            entry = files[0]
    else:
        entry = source.name
    return root, entry


def _scan(path, ctx, headers_only=False):
    root, entry = _root(path)
    cap = min(_MAX_HEADER, ctx.memory if ctx else _MAX_HEADER)
    snapshots, docs, entries = {}, {}, {}

    def open_file(name):
        p = contained(root, name)
        snapshot = _signature(p.stat())
        if (p, snapshot) != snapshots.setdefault(name, (p, snapshot)):
            raise ValueError(f"{name}: changed source")
        f = p.open("rb")
        if _signature(os.fstat(f.fileno())) != snapshot:
            f.close()
            raise ValueError(f"{name}: changed source during open")
        return f

    def read_json(name):
        with open_file(name) as stream:
            if snapshots[name][1][2] > cap:
                raise ValueError(f"{name}: metadata exceeds budget")
            return _parse(stream.read(snapshots[name][1][2]), name)

    if entry.endswith(".safetensors.index.json"):
        mapping = read_json(entry).get("weight_map")
        if not isinstance(mapping, dict) or not mapping or any(
                not isinstance(v, str) or not v.endswith(".safetensors") for v in mapping.values()):
            raise ValueError(f"{entry}: invalid weight_map")
        names = sorted(set(mapping.values()))
    elif entry.endswith(".safetensors"):
        names, mapping = [entry], None
    else:
        raise ValueError(f"{entry}: only SafeTensors files and indices are accepted")
    for name in names:
        if ctx:
            ctx.check()
        with open_file(name) as stream:
            tensors = _header(stream, name, snapshots[name][1][2], cap)
        for key in tensors:
            if key in entries or (mapping and mapping.get(key) != name):
                raise ValueError(f"{name}: duplicate or incorrectly mapped tensor {key}")
        entries.update(tensors)
    if mapping and set(entries) != set(mapping):
        key = next(iter(set(mapping) - set(entries)))
        raise ValueError(f"{mapping[key]}: missing tensor {key}")
    for name in _ASSETS:
        if (root / name).exists() or (root / name).is_symlink():
            if name in ("config.json", "provenance.json"):
                docs[name] = read_json(name)
            else:
                with open_file(name):
                    pass
    if headers_only:
        return entries
    cfg = docs.get("config.json", {})
    reason = _mapping(cfg, entries)
    hashes = {}
    total = sum(s[2] for _, s in snapshots.values())
    done = 0
    for name in snapshots:
        sha = hashlib.sha256()
        with open_file(name) as stream:
            while chunk := stream.read(min(256 * 1024, cap)):
                if ctx:
                    ctx.check()
                    ctx.progress((done + len(chunk)) / total, f"Hashing {name}")
                sha.update(chunk)
                done += len(chunk)
            if _signature(os.fstat(stream.fileno())) != snapshots[name][1]:
                raise ValueError(f"{name}: changed source while hashing")
        hashes[name] = sha.hexdigest()
    _verify_paths(root, snapshots)
    info = _record(cfg, entries, hashes, reason, docs.get("provenance.json", {}))
    from .library import verified_source
    source = verified_source(root, entry, hashes, ctx)
    if source:
        info["hub"] = source
        info["provenance"] = dict(source=source["repo"], revision=source["revision"], licence=source["licence"])
        info["missing_provenance"] = [k for k, v in info["provenance"].items() if not v]
        _verify_paths(root, snapshots)
    return info, root, snapshots


def _verify_paths(root, snapshots):
    for name, (prior, stat) in snapshots.items():
        path = contained(root, name)
        if path != prior or _signature(path.stat()) != stat:
            raise ValueError(f"{name}: changed source, reimport before execution")


def _record(cfg, entries, hashes, reason, provenance):
    family = cfg.get("family")
    run = reason is None
    text = run and "tokenizer.json" in hashes and family == "pythia"
    aliases = {"output": "tokens"} if family == "tiny" and cfg.get("tied_output") == "tokens" else {}
    if run and cfg.get("tied_output") == rotary.EMBED:
        aliases[rotary.HEAD] = rotary.EMBED
    identity = {"adapter": "deeptrainer-1", "config": cfg, "files": hashes, "aliases": aliases}
    diagnostics = [reason] if reason else []
    if run and family in rotary.FAMILIES:
        diagnostics.append("Only uncached CPU inference with token IDs is supported. Analysis hooks are unavailable.")
    elif run and not text:
        diagnostics.append("tokenizer.json: text unavailable, provide explicit token IDs")
    return dict(revision=digest(identity), **identity, tensors=entries, provenance=provenance,
                missing_provenance=[k for k in ("source", "revision", "licence") if not provenance.get(k)],
                parameters=sum(v["elements"] for v in entries.values()),
                bytes=sum(v["bytes"] for v in entries.values()), diagnostics=diagnostics,
                capabilities=dict(inspect=True, run=run, partition=run and cfg["layers"] >= 2,
                                  hooks=run and family in ("tiny", "pythia"), text=text,
                                  train=run and family == "tiny"))


def inventory(path, ctx=None):
    """Read only headers, index and sidecar metadata. No executable revision yet."""
    return _scan(path, ctx, headers_only=True)


def inspect_model(path="", ctx=None):
    if path:
        return _scan(path, ctx)[0]
    data = fixture("TINY")
    cfg = dict(data["model"], family="tiny")
    entries = {}
    for name, shape in _tiny_shapes(cfg).items():
        n = math.prod(shape)
        entries[name] = dict(file=None, shape=shape, dtype="F32", offset=None,
                             bytes=4 * n, elements=n, storage_id=name)
    info = _record(cfg, entries, {"TINY": digest(data["weights"])}, None,
                   {"source": "DeepTrainer-Test-Vectors.json", "revision": "1.0"})
    info["revision"] = digest(data)
    return info


def align_tiny(weights, config):
    # SafeTensors header sizes change when the same TINY tensors are re-sharded.
    # Aligned small projections keep CPU matvec reduction order stable across layouts.
    if config.get("family")=="tiny":
        for key,value in weights.items():
            if value.data_ptr()%64:
                weights[key] = value.clone()
    return weights


def load_model(path="", expected_revision=None, ctx=None):
    if path:
        info, root, snapshots = _scan(path, ctx)
    else:
        info = inspect_model()
    if expected_revision and info["revision"] != expected_revision:
        raise ValueError("changed source: model revision mismatch, relink matching files")
    if not info["capabilities"]["run"]:
        raise ValueError(info["diagnostics"][0])
    if ctx:
        guard(info["parameters"] * 4, ctx.memory)
    if not path:
        return tiny()
    from safetensors.torch import load_file
    weights = {}
    for name in sorted({v["file"] for v in info["tensors"].values()}):
        if ctx:
            ctx.check()
        weights.update({k: t.float() for k, t in load_file(str(snapshots[name][0])).items()})
    _verify_paths(root, snapshots)
    return info["config"], align_tiny(weights,info["config"])


def write_tiny(folder, split=True):
    """Create an owned fixture in a new folder. External model sources are never edited."""
    from safetensors.torch import save_file
    config, weights = tiny()
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    atomic_json(folder / "config.json", config)
    if not split:
        save_file(weights, str(folder / "model.safetensors"))
    else:
        order = fixture("TINY")["weight_order"]
        boundary = order.index("blocks.1.norm1")
        mapping = {}
        for i, keys in enumerate((order[:boundary], order[boundary:]), 1):
            name = f"model-{i:05d}-of-00002.safetensors"
            save_file({k: weights[k] for k in keys}, str(folder / name))
            mapping.update({k: name for k in keys})
        atomic_json(folder / "model.safetensors.index.json", {"weight_map": mapping})
    return folder


def import_model(params, ctx):
    path = params.get("model", "")
    info = inspect_model(path, ctx)
    return dict(info, model=str(path))


def relink_model(params, ctx):
    info = import_model(params, ctx)
    if not params.get("revision") or params["revision"] != info["revision"]:
        raise ValueError("changed source: revision mismatch, select the original checkpoint")
    return info


def create_tiny(params, ctx):
    guard(5792, ctx.memory)
    guard(16384, ctx.disk)
    target = write_tiny(ctx.work / "TINY", params.get("split", True))
    return dict(inspect_model(target, ctx), owned="TINY")


OPERATIONS = {"import_model": import_model, "relink_model": relink_model,
              "create_tiny": create_tiny, "channel": channel}
EXAMPLES = {"import_model": {"model": ""}, "relink_model": {"model": "", "revision": ""},
            "create_tiny": {"split": True}, "channel": {"model": ""}}
