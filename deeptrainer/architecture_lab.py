"""Read architecture observations without loading checkpoints as executable code."""
from collections import Counter
import math
from pathlib import Path
import zipfile

from . import graph, models
from .common import digest, guard, tiny


class _Graph:
    """Qualified groups describe ownership. Only explicit ports create edges."""

    def __init__(self, fmt, ctx):
        self.fmt, self.ctx = fmt, ctx
        self.nodes, self.edges, self.diagnostics = {}, [], []
        self.topology = "hierarchy"
        self.provenance = {"revision_scope": "structure and types, excluding weight values and measurements"}
        self.budget = min(ctx.memory, 512 << 20)
        self.used = 0

    def _reserve(self, size):
        self.used += size
        guard(self.used, self.budget)
        if (len(self.nodes) + len(self.edges)) % 256 == 0:
            self.ctx.check()

    def node(self, kind, name, *, shape=(), dtype="", size=0, parameters=0, **extra):
        if not isinstance(name, str) or not name or len(name) > 4096 or name.count(".") > 64:
            raise ValueError("Invalid or oversize graph name")
        key = kind + ":" + name
        if key in self.nodes:
            raise ValueError(f"Duplicate graph identity {key}")
        parent = ""
        if kind in ("op", "tensor", "group"):
            group = name.rpartition(".")[0]
            if group:
                parent = "group:" + group
                if parent not in self.nodes:
                    self.node("group", group)
        self._reserve(2048 + 16 * len(name))
        self.nodes[key] = dict(id=key, label=name, kind=kind, parent=parent, shape=list(shape),
                               dtype=dtype, bytes=size, parameters=parameters,
                               tensors=int(kind == "tensor"), measurement=None, **extra)
        while parent:
            ancestor = self.nodes[parent]
            ancestor["parameters"] += parameters
            ancestor["bytes"] += size
            ancestor["tensors"] += int(kind == "tensor")
            parent = ancestor["parent"]
        return key

    def edge(self, source, target, **ports):
        if source not in self.nodes or target not in self.nodes:
            raise ValueError(f"Unresolved graph edge {source} to {target}")
        self._reserve(512 + len(source) + len(target))
        kind = "binding" if self.nodes[source]["kind"] == "tensor" else "dataflow"
        self.edges.append(dict(source=source, target=target, kind=kind, **ports))

    def inventory(self, entries):
        for name, t in sorted(entries.items()):
            self.node("tensor", name, shape=t["shape"], dtype=t["dtype"], size=t["bytes"],
                      parameters=t["elements"], file=t["file"], offset=t["offset"])

    def finish(self, measurements, unit):
        if not self.nodes:
            raise ValueError("Empty model graph")
        if not isinstance(unit, str) or not 1 <= len(unit.strip()) <= 32:
            raise ValueError("Expected a short measurement unit")
        if not isinstance(measurements, dict) or len(measurements) > len(self.nodes):
            raise ValueError("Expected measurements indexed by graph node ID")
        nodes = list(self.nodes.values())
        revision = digest([self.fmt, self.topology, self.edges,
                           [{k: v for k, v in n.items() if k not in ("file", "offset")} for n in nodes]])
        for key, value in measurements.items():
            if key not in self.nodes:
                raise ValueError(f"Unknown measurement node {key}")
            if type(value) not in (int, float) or not -1e308 <= value <= 1e308:
                raise ValueError(f"Expected a finite numeric measurement for {key}")
            self.nodes[key]["measurement"] = float(value)
        tensors = [n for n in nodes if n["kind"] == "tensor"]
        return dict(schema="DEEPTRAINER.graph/1", format=self.fmt, revision=revision, topology=self.topology,
                    nodes=nodes, edges=self.edges, tensors=len(tensors), unit=unit.strip(),
                    bytes=sum(t["bytes"] for t in tensors), parameters=sum(t["parameters"] for t in tensors),
                    diagnostics=list(dict.fromkeys(self.diagnostics)), provenance=self.provenance)


def _safe(g, path):
    if path:
        entries = models.inventory(path, g.ctx)
        root, _ = models._root(path)
        config = {}
        if (root / "config.json").exists():
            source = models.contained(root, "config.json")
            guard(source.stat().st_size, min(g.ctx.memory, 32 << 20))
            config = models._parse(source.read_bytes(), "config.json")
        reason = models._mapping(config, entries)
    else:
        info = models.inspect_model()
        entries, config, reason = info["tensors"], info["config"], None
    g.inventory(entries)
    if reason:
        g.diagnostics.append(reason + ". Tensor groups show names only. Operator dataflow is unavailable.")
        return
    g.topology = "logical"
    g.provenance.update(adapter=config["family"], sequence_length=min(3, config["max_positions"]))
    for name, n in graph.decoder(config, length=g.provenance["sequence_length"]).items():
        key = g.node("op", name, operator=n["op"], shape=n["shape"], dtype=n["dtype"])
        for source in n["bindings"]:
            g.edge("tensor:" + source, key)
        for source in n["inputs"]:
            g.edge("op:" + source, key)


def _gguf(g, path):
    from .engines_models import _gguf
    entries = {}
    _, meta = _gguf(path, inventory=entries)
    g.inventory(entries)
    g.provenance.update(architecture=meta["family"])
    g.diagnostics.append("GGUF records storage. Operator dataflow is unavailable.")


class _Ports:
    """Connect tensor names from a serialized, topologically ordered graph."""

    def __init__(self, g):
        self.g = g
        self.sources = {}
        g.topology = "dataflow"

    def publish(self, name, node):
        if not name or name in self.sources:
            raise ValueError(f"Missing or duplicate graph value {name!r}")
        self.sources[name] = node

    def consume(self, names, node):
        for i, name in enumerate(names):
            if not name:  # Omitted optional ONNX input
                continue
            if name not in self.sources:
                raise ValueError(f"Unresolved graph input {name} at {node}")
            self.g.edge(self.sources[name], node, value=name, port=i)


def _onnx(g, path):
    import onnx
    from .formats import inspect_onnx
    guard(path.stat().st_size * 8, g.budget)
    model = onnx.load_model(path, format="protobuf", load_external_data=False)
    meta = inspect_onnx(model, path.parent)
    g.diagnostics.extend(meta["diagnostics"])
    g.provenance.update(opsets=meta["opsets"], producer=model.producer_name, storage="logical tensor bytes")
    ports = _Ports(g)
    if not model.graph.output:
        raise ValueError("ONNX graph has no outputs")
    for t in meta["initializers"]:
        if any(d < 0 for d in t["shape"]):
            raise ValueError(f"Negative initializer dimension in {t['name']}")
        count = math.prod(t["shape"])
        dtype = t["dtype"]
        if dtype == "STRING":
            size = 0
            g.diagnostics.append("Variable-length string storage is excluded from byte totals.")
        else:
            bits = {"UINT4": 4, "INT4": 4, "FLOAT4E2M1": 4, "UINT2": 2, "INT2": 2}.get(dtype)
            if bits is None:
                bits = 8 * onnx.helper.tensor_dtype_to_np_dtype(onnx.TensorProto.DataType.Value(dtype)).itemsize
            size = (count * bits + 7) // 8
        key = g.node("tensor", t["name"], shape=t["shape"], dtype=dtype, size=size,
                     parameters=count, external=bool(t["external"]))
        ports.publish(t["name"], key)
    for value in meta["inputs"]:
        name = value["name"]
        if name not in ports.sources:
            ports.publish(name, g.node("input", name, dtype=value["dtype"], shape=value["shape"]))
    names = Counter(n.name for n in model.graph.node)
    outputs = {o["name"]: o for o in meta["outputs"]}
    for value in model.graph.value_info:
        t = value.type.tensor_type
        outputs[value.name] = dict(name=value.name,
            dtype=onnx.TensorProto.DataType.Name(t.elem_type),
            shape=[d.dim_param or (d.dim_value if d.HasField("dim_value") else None) for d in t.shape.dim])
    for i, n in enumerate(model.graph.node):
        operator = f"{n.domain}.{n.op_type}" if n.domain else n.op_type
        out = [name for name in n.output if name]
        name = n.name if n.name and names[n.name] == 1 else (out[0] if out else f"{operator}#{i}")
        value = outputs.get(out[0], {}) if len(out) == 1 else {}
        key = g.node("op", name, operator=operator, shape=value.get("shape", []), dtype=value.get("dtype", ""),
                     outputs=[outputs.get(label, {"name": label}) for label in out] if len(out) > 1 else [])
        ports.consume(n.input, key)
        for label in out:
            ports.publish(label, key)
        if any(a.type in (onnx.AttributeProto.GRAPH, onnx.AttributeProto.GRAPHS) for a in n.attribute):
            g.diagnostics.append("Nested ONNX graphs are represented by their enclosing operator.")
    for value in meta["outputs"]:
        key = g.node("output", value["name"], shape=value["shape"], dtype=value["dtype"])
        ports.consume([value["name"]], key)


def _trace(g):
    """Trace only the bundled decoder; never import a repository's Python modules."""
    import torch
    from .inference import forward

    config, weights = tiny()

    class Decoder(torch.nn.Module):
        def __init__(self):
            super().__init__()
            for i, tensor in enumerate(weights.values()):
                self.register_buffer(f"w{i}", tensor)

        def forward(self, ids):
            values = {k: getattr(self, f"w{i}") for i, k in enumerate(weights)}
            return forward(values, ids, config)

    ids = torch.tensor([[1, 3, 7]])
    module = Decoder()
    if g.fmt == "fx":
        from torch.fx.experimental.proxy_tensor import make_fx
        traced = make_fx(module)(ids)
    else:
        traced = torch.export.export(module, (ids,), strict=False).module()
    g.topology = "dataflow"
    g.provenance.update(torch=str(torch.__version__), example_ids=ids.tolist())
    names = {id(t): k for k, t in weights.items()}
    keys = {}
    for n in traced.graph.nodes:
        val = n.meta.get("val")
        fields = dict(shape=list(val.shape), dtype=str(val.dtype).removeprefix("torch.")) if torch.is_tensor(val) else {}
        if n.op == "get_attr":
            t = getattr(traced, n.target)
            name = names.get(id(t), n.target)
            # FX can emit multiple reads of a tied embedding. Both bind to one storage node.
            key = "tensor:" + name
            if key not in g.nodes:
                g.node("tensor", name, shape=t.shape, dtype=str(t.dtype).removeprefix("torch."),
                       parameters=t.numel(), size=t.numel() * t.element_size())
        elif n.op in ("placeholder", "output"):
            key = g.node("input" if n.op == "placeholder" else "output", n.name, **fields)
        else:
            key = g.node("op", n.name, operator=str(n.target), **fields)
        keys[n] = key
        for src in n.all_input_nodes:
            g.edge(keys[src], key)


# torch.export's serialized ScalarType values. Reading these does not import torch
# or deserialize the executable program, example inputs, state dict or constants.
_EXPORT_TYPES = {
    1: ("uint8", 1), 2: ("int8", 1), 3: ("int16", 2), 4: ("int32", 4), 5: ("int64", 8),
    6: ("float16", 2), 7: ("float32", 4), 8: ("float64", 8), 9: ("complex32", 4),
    10: ("complex64", 8), 11: ("complex128", 16), 12: ("bool", 1), 13: ("bfloat16", 2),
    28: ("uint16", 2), 29: ("float8_e4m3fn", 1), 30: ("float8_e5m2", 1),
    31: ("float8_e4m3fnuz", 1), 32: ("float8_e5m2fnuz", 1),
}


def _refs(arg):
    """Tensor arguments can be nested inside a list or an optional tensor."""
    if isinstance(arg, list):
        for entry in arg:
            yield from _refs(entry)
    elif isinstance(arg, dict):
        if "as_tensor" in arg:
            yield arg["as_tensor"]["name"]
        elif "as_tensors" in arg:
            for t in arg["as_tensors"]:
                yield t["name"]
        elif "as_optional_tensors" in arg:
            yield from _refs(arg["as_optional_tensors"])


def _export(g, path):
    """Only read the single graph JSON member of a PT2 archive."""
    try:
        with zipfile.ZipFile(path) as archive:
            entries = [n for n in archive.infolist() if n.filename.endswith("/models/model.json")
                       or n.filename.rsplit("/", 1)[-1] == "serialized_exported_program.json"]
            if len(entries) != 1:
                raise ValueError("Expected one serialized Export graph")
            item = entries[0]
            guard(item.file_size, min(g.budget // 8, 32 << 20))
            graph_doc = models._parse(archive.read(item), "Export graph")
        mod = graph_doc["graph_module"]
        data = mod["graph"]
        g.provenance.update(torch=graph_doc.get("torch_version"), storage="declared tensor bytes")
        g.diagnostics.append("Export view follows tensor ports. Python code and serialized state were not loaded.")
        ports = _Ports(g)
        weights = {}
        for spec in mod["signature"]["input_specs"]:
            for kind in ("parameter", "buffer", "tensor_constant"):
                if kind in spec:
                    t = spec[kind]
                    weights[t["arg"]["name"]] = t.get(kind + "_name") or t.get("tensor_constant_name")

        def fields(name, tensor=False):
            v = data["tensor_values"][name]
            dtype, width = _EXPORT_TYPES.get(v["dtype"], ("unknown", 0))
            shape = [s.get("as_int") for s in v["sizes"]]
            if any(d is not None and (type(d) is not int or d < 0) for d in shape):
                raise ValueError(f"Invalid Export shape for {name}")
            if tensor and (not width or None in shape):
                g.diagnostics.append(f"{name}: storage is unknown and excluded from totals")
            count = math.prod(shape) if tensor and None not in shape else 0
            return dict(shape=shape, dtype=dtype, parameters=count, size=count * width)

        for name in _refs(data["inputs"]):
            if name in weights:
                key = g.node("tensor", weights[name], **fields(name, True))
            else:
                key = g.node("input", name, **fields(name))
            ports.publish(name, key)
        for i, n in enumerate(data["nodes"]):
            outputs = list(_refs(n["outputs"]))
            name = outputs[0] if outputs else f"{n['target']}#{i}"
            key = g.node("op", name, operator=n["target"], **(fields(name) if len(outputs) == 1 else {}))
            ports.consume(_refs([p["arg"] for p in n["inputs"]]), key)
            for out in outputs:
                ports.publish(out, key)
        outputs = list(_refs(data["outputs"]))
        if not outputs:
            raise ValueError("Expected a tensor output in the Export graph")
        for i, name in enumerate(outputs):
            key = g.node("output", f"{i}.{name}", **fields(name))
            ports.consume([name], key)
    except (zipfile.BadZipFile, KeyError, TypeError, AttributeError, RecursionError) as error:
        raise ValueError(f"Invalid Export graph: {error}") from error


def graph_inspect(p, ctx):
    source = p.get("model", "")
    if not isinstance(source, str):
        raise ValueError("Expected a local model path")
    path = Path(source).expanduser().resolve(strict=True) if source else None
    fmt = p.get("format", "auto")
    if fmt == "auto":
        if not path:
            fmt = "builtin"
        else:
            fmt = {".gguf": "gguf", ".onnx": "onnx", ".pt2": "export"}.get(path.suffix.lower(), "safetensors")
    g = _Graph(fmt, ctx)
    g.provenance["source"] = path.name if path else "DeepTrainer TINY"
    ctx.check()
    if path is None and fmt in ("fx", "export"):
        _trace(g)
    elif (fmt == "builtin" and not path) or (fmt == "safetensors" and path):
        _safe(g, path)
    elif path and path.is_file() and fmt in ("onnx", "gguf", "export"):
        {"onnx": _onnx, "gguf": _gguf, "export": _export}[fmt](g, path)
    elif fmt == "fx":
        raise ValueError("FX tracing is limited to the bundled decoder. Select a .pt2 graph for external models.")
    else:
        raise ValueError("Expected a SafeTensors, GGUF, ONNX or Export model, or a bundled example")
    ctx.check()
    return g.finish(p.get("measurements", {}), p.get("unit", "ms"))


def graph_compare(p, ctx):
    left = graph_inspect(p, ctx)
    right = graph_inspect(dict(model=p.get("other", ""), format=p.get("other_format", "auto"),
                               measurements=p.get("other_measurements", {}), unit=left["unit"]), ctx)
    a, b = ({n["id"]: n for n in item["nodes"]} for item in (left, right))
    left_edges, right_edges = ({tuple(sorted(e.items())): e for e in item["edges"]} for item in (left, right))
    changed = []
    for key in sorted(a.keys() & b.keys()):
        fields = [f for f in ("shape", "dtype", "parameters", "bytes", "operator", "outputs", "measurement")
                  if a[key].get(f) != b[key].get(f)]
        if fields:
            changed.append(dict(id=key, fields=fields, before={f: a[key].get(f) for f in fields},
                                after={f: b[key].get(f) for f in fields}))
    return dict(schema="DEEPTRAINER.graph-compare/1", revision=left["revision"], other_revision=right["revision"],
                unit=left["unit"], added=[b[k] for k in sorted(b.keys() - a.keys())],
                removed=[a[k] for k in sorted(a.keys() - b.keys())], changed=changed,
                added_edges=[e for k, e in right_edges.items() if k not in left_edges],
                removed_edges=[e for k, e in left_edges.items() if k not in right_edges],
                diagnostics=left["diagnostics"] + right["diagnostics"])


OPERATIONS = {"graph_inspect": graph_inspect, "graph_compare": graph_compare}
EXAMPLES = {"graph_inspect": {"model": "", "format": "auto", "measurements": {}, "unit": "ms"},
            "graph_compare": {"model": "", "other": "", "format": "auto", "other_format": "auto",
                              "measurements": {}, "other_measurements": {}, "unit": "ms"}}
