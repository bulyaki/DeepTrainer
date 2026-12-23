"""Bounded conversion and per-run qualification for local dense decoders."""
from __future__ import annotations

from importlib.metadata import version, PackageNotFoundError
import math
from pathlib import Path
import shutil

from .common import atomic_json, digest, file_sha, fixture, guard, tiny

OPSET = 17
ACTIONS = ("inspect", "forward", "capture", "patch", "backward", "export", "cache")


def _versions():
    versions = {}
    for k in ("torch", "safetensors", "onnx", "onnxruntime", "gguf"):
        try:
            versions[k] = version(k)
        except PackageNotFoundError:
            versions[k] = None
    return versions


def capabilities(p, ctx):
    versions = _versions()
    devices = {}
    if versions["torch"]:
        import torch
        devices["cpu"] = ["fp32", "fp16", "bf16"]
        if torch.backends.mps.is_available():
            devices["mps"] = ["fp32", "fp16"]
        if torch.cuda.is_available():
            devices["cuda"] = ["fp32", "fp16"] + (["bf16"] if torch.cuda.is_bf16_supported() else [])
    rows = []
    def add(fmt, family, backend, actions, reason, precision=("fp32",)):
        rows.append(dict(format=fmt, family=family, backend=backend, precision=list(precision),
                         supported={a: a in actions for a in ACTIONS}, limitation=reason,
                         qualification="requires per-run parity"))
    if versions["safetensors"]:
        add("safetensors", "unknown", "header", ["inspect"], "No executable mapping")
        if devices:
            add("safetensors", "tiny", "cpu", ACTIONS, "Training limited to CPU")
            add("safetensors", "pythia", "cpu", ["inspect", "forward", "capture", "patch", "export"],
                "No Pythia backward or cache")
            for backend, precision in devices.items():
                add("safetensors", "tiny", backend, ["forward", "capture"],
                    "Explicit device parity run only", precision)
    if versions["gguf"]:
        executable = devices and versions["onnx"] and versions["onnxruntime"]
        add("gguf", "deeptrainer-tiny-v1", "cpu", ["inspect", "forward"] if executable else ["inspect"],
            "F32, F16 and Q4_0 only. No live hooks or backward.")
    if versions["onnx"]:
        actions = ["inspect"] + (["forward", "export"] if versions["onnxruntime"] and devices else [])
        add("onnx", "tiny", "cpu", actions, "Opset 17 approved graph only. No live hooks or backward.")
    from .native import runtime
    return {"schema": "DEEPTRAINER.capabilities/1", "native":runtime(), "versions": versions, "devices": devices, "profiles": rows}


def drift(observed, reference, atol=1e-5, rtol=1e-5):
    import numpy as np
    a, b = np.asarray(observed, dtype="float64"), np.asarray(reference, dtype="float64")
    if a.shape != b.shape or not a.size or not np.isfinite(a).all() or not np.isfinite(b).all():
        return {"validated": False, "reason": "shape, empty or nonfinite discrepancy"}
    error = np.abs(a-b)
    worst = list(map(int, np.unravel_index(error.argmax(), error.shape)))
    return {"validated": bool(np.all(error <= atol + rtol*np.abs(b))),
            "max_abs": float(error.max()), "mean_abs": float(error.mean()), "index": worst,
            "count": int(error.size), "atol": atol, "rtol": rtol}


def _array(t):
    return t.detach().float().cpu().numpy()


def _ids(p, config):
    ids = p.get("ids", [1, 3, 7])
    if not isinstance(ids, list) or not 1 <= len(ids) <= min(256, config["max_positions"]) or any(
            type(i) is not int or not 0 <= i < config["vocab"] for i in ids):
        raise ValueError("Invalid or oversized input IDs")
    return ids


def device_parity(p, ctx):
    """Run only explicitly selected kernels. Never silently substitute another backend."""
    import torch
    from .inference import forward
    from .models import load_model
    devices = capabilities({}, ctx)["devices"]
    requested, precision = p.get("backend", "cpu"), p.get("precision", "fp32")
    profile = (requested, precision)
    if precision not in devices.get(requested, ()):
        if not p.get("allow_cpu_fallback", False):
            return {"executed": False, "requested": profile, "available": devices,
                    "reason": "Unavailable device or precision", "offered": ["cpu", "fp32"]}
        requested, precision = "cpu", "fp32"
    path = p.get("model", "")
    from .models import inspect_model
    info = inspect_model(path, ctx)
    config, weights = load_model(path, expected_revision=info["revision"], ctx=ctx)
    if config.get("family", "tiny") != "tiny":
        raise ValueError("Device profile only available for TINY")
    ids = _ids(p, config)
    guard(sum(t.numel() for t in weights.values()) * 16 + config["layers"] *
          (len(ids)**2 * config["heads"] * 64 + len(ids) * config["width"] * 256), ctx.memory)
    ctx.check()

    def run(backend, dtype):
        snapshots, placement = {}, {}
        def hook(name, x):
            placement[name] = [x.device.type, str(x.dtype)]
            if name.endswith(".head_output"):
                snapshots[name] = _array(x)
        logits = forward({k: t.to(device=backend, dtype=dtype) for k, t in weights.items()},
                         torch.tensor([ids], device=backend), config, hook)
        return _array(logits), snapshots, placement

    dtype = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}[precision]
    try:
        observed, heads, placement = run(requested, dtype)
    except (NotImplementedError, RuntimeError) as exc:
        if requested == "cpu":
            raise
        if not p.get("allow_cpu_fallback", False):
            return {"executed": False, "reason": str(exc)[:300], "offered": ["cpu", "fp32"]}
        requested, precision = "cpu", "fp32"
        observed, heads, placement = run(requested, torch.float32)
    reference, expected, _ = run("cpu", torch.float32)
    tol = {"fp32": 1e-4 if requested != "cpu" else 1e-5, "fp16": .02, "bf16": .05}[precision]
    result = {"executed": True, "requested": profile, "actual": [requested, precision],
              "fallback": profile != (requested, precision), "operations": placement,
              "revision": digest([info["revision"], p, placement, _versions()]),
              "model_revision": info["revision"], "versions": _versions(),
              "reference": "traceable CPU FP32",
              "logits": drift(observed, reference, tol, tol),
              "hooks": {k: drift(heads.get(k, []), v, tol, tol) for k, v in expected.items()}}
    if not p.get("model") and ids == [1,3,7]:
        result["golden"] = drift(observed[0], fixture("TINY")["expected_float64"]["logits"], tol, tol)
    return result


def reshard(p, ctx):
    """Publish a new single or split FP32 bundle after byte, topology and score checks."""
    import torch
    from safetensors.torch import save_file
    from .models import inspect_model, load_model, contained, _root
    from .inference import forward
    path = p.get("model", "")
    info = inspect_model(path, ctx)
    if any(t["dtype"] != "F32" for t in info["tensors"].values()):
        raise ValueError("Resharding currently preserves FP32 only")
    guard(info["bytes"] * 3, ctx.memory)
    cfg, weights = load_model(path, expected_revision=info["revision"], ctx=ctx)
    names = sorted(weights)
    count = int(p.get("shards", 2))
    if not 1 <= count <= len(names):
        raise ValueError("A shard needs at least one tensor")
    references = {}
    if path:
        root, _ = _root(path)
        references = {name: contained(root, name) for name in info["files"]
                      if not name.endswith((".safetensors", ".index.json"))}
    guard(info["bytes"] + sum(x.stat().st_size for x in references.values()) + 65536, ctx.disk)
    stage = ctx.work / "bundle.partial"
    stage.mkdir()
    final = ctx.work / "bundle"
    try:
        for name, source in references.items():
            shutil.copyfile(source, stage/name)
            if file_sha(stage/name) != info["files"][name]:
                raise ValueError(f"Changed asset {name}")
        if not path:
            atomic_json(stage/"config.json", cfg)
        mapping = {}
        for i in range(count):
            ctx.check()
            filename = "model.safetensors" if count == 1 else f"model-{i+1:05d}-of-{count:05d}.safetensors"
            part = {k: weights[k] for k in names[i*len(names)//count:(i+1)*len(names)//count]}
            save_file(part, stage/filename)
            mapping.update({k: filename for k in part})
        if count > 1:
            atomic_json(stage/"model.safetensors.index.json", {"weight_map": mapping})
        record = inspect_model(stage, ctx)
        out_cfg, restored = load_model(stage, expected_revision=record["revision"], ctx=ctx)
        if (info["aliases"] != record["aliases"] or restored.keys() != weights.keys()
                or any(not torch.equal(weights[k], restored[k]) for k in names)):
            raise ValueError("Binding or tensor drift")
        if info["capabilities"]["text"]:
            from .real import tokenizer
            text = p.get("text", fixture("CHANNEL")[0]["text"])
            ids = tokenizer(path).encode(text).ids
            if ids != tokenizer(stage).encode(text).ids:
                raise ValueError("Tokenization changed")
            _ids({"ids": ids}, cfg)
        else:
            ids = _ids(p, cfg)
        x = torch.tensor([ids])
        scores = drift(_array(forward(restored, x, out_cfg)), _array(forward(weights, x, cfg)))
        if not scores["validated"]:
            raise ValueError("Resharded decoder failed score parity")
        ctx.check()
        stage.rename(final)
        return {"bundle": final.name, "before": info["files"], "after": record["files"],
                "adapter": info["adapter"], "aliases": record["aliases"], "revision": record["revision"],
                "parameters": record["parameters"], "exact_weights": True, "ids": ids, "scores": scores}
    except BaseException:
        shutil.rmtree(stage, ignore_errors=True)
        raise


def _onnx_graph(config, weights):
    """Construct a primitive, dynamic-sequence graph without capturing Python code."""
    import numpy as np
    from onnx import TensorProto, helper as h, numpy_helper, checker
    nodes = []
    constants = {k: _array(t) for k, t in weights.items()}
    constants.update(zero=np.int64(0), one=np.int64(1), row=np.array([0]), col=np.array([1]),
                     epsilon=np.float32(config["rms_epsilon"]), neg_inf=np.float32(-math.inf),
                     scale=np.float32(math.sqrt(config["head_width"])),
                     heads=np.array([1, -1, config["heads"], config["head_width"]]),
                     channels=np.array([1, -1, config["width"]]))

    def op(kind, *inputs, **attrs):
        name = f"n{len(nodes)}"
        nodes.append(h.make_node(kind, list(inputs), [name], name=name, **attrs))
        return name

    def norm(x, k):
        variance = op("ReduceMean", op("Mul", x, x), axes=[-1], keepdims=1)
        return op("Mul", op("Div", x, op("Sqrt", op("Add", variance, "epsilon"))), k)

    length = op("Gather", op("Shape", "ids"), "one")
    pos = op("Range", "zero", length, "one")
    future = op("Greater", op("Unsqueeze", pos, "row"), op("Unsqueeze", pos, "col"))
    x = op("Add", op("Gather", "tokens", "ids"), op("Gather", "positions", pos))
    for i in range(config["layers"]):
        prefix = f"blocks.{i}."
        a = norm(x, prefix+"norm1")
        q, k, v = [op("Transpose", op("Reshape", op("MatMul", a, prefix+s), "heads"),
                      perm=[0, 2, 1, 3]) for s in "qkv"]
        scores = op("Div", op("MatMul", q, op("Transpose", k, perm=[0,1,3,2])), "scale")
        probs = op("Softmax", op("Where", future, "neg_inf", scores), axis=-1)
        pooled = op("Reshape", op("Transpose", op("MatMul", probs, v), perm=[0,2,1,3]), "channels")
        y = op("Add", x, op("MatMul", pooled, prefix+"o"))
        b = norm(x if config.get("parallel") else y, prefix+"norm2")
        x = op("Add", y, op("MatMul", op("Relu", op("MatMul", b, prefix+"up")), prefix+"down"))
    output = "tokens" if config.get("tied_output") else "output"
    logits = op("MatMul", norm(x, "final_norm"), op("Transpose", output, perm=[1,0]))
    graph = h.make_graph(nodes, "DEEPTRAINER.TINY/1",
        [h.make_tensor_value_info("ids", TensorProto.INT64, [1, "sequence"])],
        [h.make_tensor_value_info(logits, TensorProto.FLOAT, [1, "sequence", config["vocab"]])],
        [numpy_helper.from_array(np.asarray(t), name) for name, t in constants.items()])
    model = h.make_model(graph, producer_name="DeepTrainer", opset_imports=[h.make_opsetid("", OPSET)])
    model.ir_version = 9
    checker.check_model(model)
    return model


def inspect_onnx(model, root=None):
    from onnx import TensorProto
    from .models import contained
    def port(value):
        t = value.type.tensor_type
        return {"name": value.name, "dtype": TensorProto.DataType.Name(t.elem_type),
                "shape": [d.dim_param or (d.dim_value if d.HasField("dim_value") else None)
                          for d in t.shape.dim]}
    allowed = {"Mul", "ReduceMean", "Div", "Sqrt", "Add", "Gather", "Shape", "Range",
               "Greater", "Unsqueeze", "Transpose", "Reshape", "MatMul", "Softmax", "Where", "Relu"}
    errors = []
    ops = []
    for node in model.graph.node:
        ops.append(node.op_type)
        if node.domain or node.op_type not in allowed:
            errors.append(f"Unsupported operator {node.domain}.{node.op_type}")
    if [(o.domain, o.version) for o in model.opset_import] != [("", OPSET)]:
        errors.append("Only ai.onnx opset 17 supported")
    initializers = []
    for t in model.graph.initializer:
        external = {e.key:e.value for e in t.external_data}
        if external or t.data_location == TensorProto.EXTERNAL:
            try:
                contained(root, external.get("location", ""))
            except ValueError as e:
                errors.append(str(e))
            errors.append(f"{t.name}: external data is inspection-only")
        initializers.append({"name": t.name, "shape": list(t.dims), "dtype": TensorProto.DataType.Name(t.data_type),
                             "external": external})
    return {"inputs": [port(v) for v in model.graph.input], "outputs": [port(v) for v in model.graph.output],
            "operators": ops, "initializers": initializers, "diagnostics": errors,
            "opsets": {v.domain: v.version for v in model.opset_import}}


def _runtime(model):
    import onnxruntime as ort
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    return ort.InferenceSession(model.SerializeToString(), options, providers=["CPUExecutionProvider"])


def onnx_operation(p, ctx):
    import onnx
    from .models import load_model
    from .inference import forward
    source = p.get("path")
    if source:
        path = Path(source)
        guard(path.stat().st_size * 8, min(ctx.memory, 128 << 20))
        model = onnx.load_model(path, load_external_data=False)
        report = inspect_onnx(model, path.parent.resolve())
        if report["diagnostics"] or not p.get("execute", False):
            return dict(report, executed=False)
    import torch
    cfg, weights = load_model(p.get("model", ""), ctx=ctx)
    if cfg.get("family", "tiny") != "tiny" or cfg["layers"] > 32:
        raise ValueError("ONNX supports TINY up to 32 layers")
    guard(sum(t.numel() for t in weights.values()) * 32 + 65536 * cfg["layers"], ctx.memory)
    expected = _onnx_graph(cfg, weights)
    if source and model != expected:
        raise ValueError("Only the matching locally generated TINY graph can run")
    report = inspect_onnx(expected)
    session = _runtime(expected)
    checks = []
    for seq in p.get("sequences", [[1,3], [1,3,7]]):
        ctx.check()
        ids = torch.tensor([_ids({"ids": seq}, cfg)])
        guard(ids.numel() ** 2 * cfg["heads"] * 32
              + ids.numel() * (cfg["vocab"] + cfg["mlp_width"]) * 32, ctx.memory)
        actual = session.run(None, {"ids": ids.numpy()})[0]
        comparison = drift(actual, _array(forward(weights, ids, cfg)))
        if not comparison["validated"]:
            raise ValueError(f"Runtime failed parity {comparison}")
        checks.append({"ids": seq, "comparison": comparison, "logits": actual[0,-1,:64].tolist()})
    if not checks:
        raise ValueError("No validation sequences")
    if not source:
        target = ctx.work / "decoder.onnx"
        payload = expected.SerializeToString()
        guard(len(payload), ctx.disk)
        stage = target.with_suffix(".partial")
        stage.write_bytes(payload)
        ctx.check()
        stage.rename(target)
        report["export"] = target.name
    return dict(report, executed=True, checks=checks, versions=_versions(), backend="CPUExecutionProvider")


def decode_q4(raw):
    """Little-endian GGML Q4_0. The high nibbles are elements 16 through 31."""
    import numpy as np
    blocks = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 18)
    scales = blocks[:, :2].copy().view("<f2").astype(np.float32)
    packed = blocks[:, 2:]
    return (np.concatenate([packed & 15, packed >> 4], axis=1).astype(np.float32) - 8) * scales


def _write_gguf(path, weights):
    """TINY/1 stores logical row-major matrices as flat Q4_0 blocks, norm scales as F16."""
    import gguf
    import numpy as np
    writer = gguf.GGUFWriter(path, "deeptrainer-tiny-v1")
    try:
        for key, value in weights.items():
            if value.ndim == 1:
                writer.add_tensor(key, _array(value).astype(np.float16))
            elif key == "positions":
                writer.add_tensor(key, _array(value))
            else:
                dtype = gguf.GGMLQuantizationType.Q4_0
                encoded = gguf.quantize(_array(value).reshape(-1,32), dtype)
                writer.add_tensor(key, encoded, raw_dtype=dtype)
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_tensors_to_file()
    finally:
        writer.close()


def gguf_operation(p, ctx):
    import gguf
    import numpy as np
    from .inference import forward
    source = p.get("path")
    if source:
        path = Path(source)
    else:
        guard(1 << 20, ctx.memory)
        guard(16384, ctx.disk)
        path = ctx.work / "tiny.gguf"
        _write_gguf(path, tiny()[1])
    guard(path.stat().st_size * 8, min(ctx.memory, 512 << 20))
    try:
        reader = gguf.GGUFReader(path)
    except (KeyError, ValueError, IndexError, TypeError) as exc:
        return {"executed": False, "diagnostics": [f"Unsupported or invalid GGUF: {exc}"]}
    metadata = {k: {"type": [t.name for t in field.types], "value": field.contents(slice(0,64))}
                for k, field in reader.fields.items()}
    types = {t.name: t.tensor_type.name for t in reader.tensors}
    report = {"metadata": metadata, "versions": _versions(), "executed": False, "diagnostics": [],
              "tensors": {t.name: {"dtype": types[t.name], "shape": t.shape[::-1].tolist(),
                  "block_elements": gguf.GGML_QUANT_SIZES[t.tensor_type][0],
                  "block_bytes": gguf.GGML_QUANT_SIZES[t.tensor_type][1]} for t in reader.tensors}}
    for name, typ in types.items():
        if typ not in {"F32", "F16", "Q4_0"}:
            report["diagnostics"].append(f"{name}: unsupported type {typ}")
    if metadata.get("general.architecture", {}).get("value") != "deeptrainer-tiny-v1":
        report["diagnostics"].append("Only deeptrainer-tiny-v1 has a forward mapping")
    if reader.byte_order != "I":
        report["diagnostics"].append("Little endian required")
    if report["diagnostics"] or not p.get("execute", True):
        return report
    import torch
    cfg, base = tiny()
    weights = {}
    if set(base) != set(types) or len(base) != len(reader.tensors):
        raise ValueError("GGUF TINY tensor names do not match")
    for tensor in reader.tensors:
        ctx.check()
        name = tensor.name
        shapes = [list(base[name].shape)]
        if types[name] == "Q4_0":
            shapes.append([base[name].numel() // 32, 32])
        if tensor.n_elements != base[name].numel() or tensor.shape[::-1].tolist() not in shapes:
            raise ValueError(f"{name}: unexpected tensor shape")
        if types[name] == "Q4_0":
            value = decode_q4(tensor.data.tobytes())
            independent = gguf.dequantize(tensor.data, tensor.tensor_type).reshape(-1,32)
            if not np.array_equal(value, independent):
                raise ValueError(f"{name}: Q4_0 reader mismatch")
            if "block" not in report:
                report["block"] = {"tensor": name, "index": 0, "values": value[0].tolist(),
                                   "reader": "gguf.dequantize", "exact": True}
        else:
            value = np.array(tensor.data, dtype=np.float32, copy=True)
        weights[name] = torch.from_numpy(value).reshape(base[name].shape)
    ids = torch.tensor([_ids(p, cfg)])
    logits = _array(forward(weights, ids, cfg))
    independent = _runtime(_onnx_graph(cfg, weights)).run(None, {"ids": ids.numpy()})[0]
    parity = drift(logits, independent)
    if not parity["validated"]:
        raise ValueError(f"Decoded-weight runtime mismatch {parity}")
    report.update(executed=True, backend="CPU FP32", decoded_runtime_parity=parity,
                  logits=logits.tolist(), quantisation_qualified=False)
    if not source:
        loss = drift(logits, _array(forward(base, ids, cfg)))
        report["quantisation_vs_original"] = {k: loss[k] for k in ("max_abs", "mean_abs", "index")}
        report["export"] = path.name
    return report


OPERATIONS = {"capabilities": capabilities, "reshard": reshard, "device_parity": device_parity,
              "gguf": gguf_operation, "onnx": onnx_operation}
EXAMPLES = {"capabilities": {}, "reshard": {"model": "", "shards": 2},
            "device_parity": {"backend": "cpu", "precision": "fp32", "allow_cpu_fallback": False},
            "gguf": {"path": "", "execute": True, "ids": [1,3,7]},
            "onnx": {"path": "", "model": "", "sequences": [[1,3],[1,3,7]], "execute": True}}
