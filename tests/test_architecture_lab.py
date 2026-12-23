"""U02 graph observations. No inference runtime or network needed for file inspection."""
from types import SimpleNamespace
import zipfile

import pytest

from deeptrainer import architecture_lab as lab, engines_models, formats
from deeptrainer.common import tiny


@pytest.fixture
def ctx(tmp_path):
    return SimpleNamespace(work=tmp_path, memory=512 << 20, disk=512 << 20, check=lambda: None,
                           progress=lambda *_: None)


def index(result):
    nodes = {n["id"]: n for n in result["nodes"]}
    assert len(nodes) == len(result["nodes"])
    assert all(not n["parent"] or nodes[n["parent"]]["kind"] == "group" for n in nodes.values())
    assert all(e["source"] in nodes and e["target"] in nodes for e in result["edges"])
    return nodes


def test_logical_decoder_and_overlay(ctx):
    graph = lab.graph_inspect({}, ctx)
    assert (graph["tensors"], graph["parameters"], graph["bytes"]) == (19, 1448, 5792)
    assert graph["topology"] == "logical"
    assert {"source": "tensor:tokens", "target": "op:logits", "kind": "binding"} in graph["edges"]
    assert {"source": "op:final_norm", "target": "op:logits", "kind": "dataflow"} in graph["edges"]
    measured = lab.graph_inspect({"measurements": {"op:logits": 0}}, ctx)
    nodes = index(measured)
    assert measured["revision"] == graph["revision"]
    assert nodes["op:logits"]["measurement"] == 0
    assert nodes["op:final_norm"]["measurement"] is None
    assert nodes["group:blocks"]["tensors"] == 16
    assert nodes["group:blocks.0"]["parent"] == "group:blocks"
    for bad in ({"bad": 42}, {"op:logits": True}, {"op:logits": float("nan")}):
        with pytest.raises(ValueError, match="measurement"):
            lab.graph_inspect({"measurements": bad}, ctx)


def test_unmapped_safetensors_and_comparison(ctx):
    import numpy as np
    from safetensors.numpy import save_file

    name = "blocks.0.cross_attn.k.weight"
    a, b = ctx.work / "a.safetensors", ctx.work / "b.safetensors"
    save_file({name: np.ones((5, 5), np.float16), "old": np.zeros(4, np.float32)}, str(a))
    save_file({name: np.ones((5, 8), np.float16), "new": np.ones(4, np.float32)}, str(b))
    graph = lab.graph_inspect({"model": str(a)}, ctx)
    nodes = index(graph)
    assert not graph["edges"] and graph["topology"] == "hierarchy" and graph["diagnostics"]
    assert nodes["tensor:" + name]["shape"] == [5, 5]
    assert nodes["group:blocks.0.cross_attn"]["bytes"] == 50
    assert graph["bytes"] == 66
    changes = lab.graph_compare({"model": str(a), "other": str(b),
                                 "measurements": {"tensor:" + name: 3.5}}, ctx)
    assert [r["id"] for r in changes["added"]] == ["tensor:new"]
    assert [r["id"] for r in changes["removed"]] == ["tensor:old"]
    updated = next(r for r in changes["changed"] if r["id"] == "tensor:" + name)
    assert updated["before"]["measurement"] == 3.5 and updated["after"]["measurement"] is None
    assert updated["after"]["bytes"] == 80 and updated["after"]["shape"] == [5, 8]
    a.write_bytes(b"unreadable")
    with pytest.raises(ValueError):
        lab.graph_inspect({"model": str(a)}, ctx)


def test_gguf_storage_and_original_reader(ctx):
    path = ctx.work / "tiny.gguf"
    formats._write_gguf(path, tiny()[1])
    original = engines_models._gguf(path)
    entries = {}
    assert engines_models._gguf(path, inventory=entries) == original
    graph = lab.graph_inspect({"model": str(path)}, ctx)
    nodes = index(graph)
    assert graph["format"] == "gguf" and not graph["edges"]
    assert (graph["tensors"], graph["parameters"]) == (19, 1448)
    assert nodes["tensor:tokens"]["dtype"] == "Q4_0"
    assert nodes["tensor:tokens"]["bytes"] == 128 // 32 * 18
    assert nodes["tensor:positions"]["shape"] == [32, 8]
    path.write_bytes(path.read_bytes()[:128])
    with pytest.raises(ValueError):
        lab.graph_inspect({"model": str(path)}, ctx)


def test_onnx_edges_preserve_port_and_unsupported_operator(ctx):
    import onnx
    path = ctx.work / "tiny.onnx"
    model = formats._onnx_graph(*tiny())
    model.graph.node[0].domain = "untrusted"
    model.graph.value_info.append(onnx.helper.make_tensor_value_info("n0", onnx.TensorProto.INT64, [2]))
    path.write_bytes(model.SerializeToString())
    graph = lab.graph_inspect({"model": str(path)}, ctx)
    nodes = index(graph)
    assert nodes["input:ids"]["shape"] == [1, "sequence"]
    assert nodes["op:n0"]["shape"] == [2] and nodes["op:n0"]["dtype"] == "INT64"
    assert "untrusted.Shape" in str(graph["diagnostics"])
    assert {"source": "op:n0", "target": "op:n1", "kind": "dataflow", "value": "n0", "port": 0} in graph["edges"]
    assert {"source": "tensor:one", "target": "op:n1", "kind": "binding", "value": "one", "port": 1} in graph["edges"]
    other = ctx.work / "other.onnx"
    model.graph.node[1].input[1] = "zero"
    other.write_bytes(model.SerializeToString())
    diff = lab.graph_compare({"model": str(path), "other": str(other)}, ctx)
    assert [e["value"] for e in diff["added_edges"]] == ["zero"]
    assert [e["value"] for e in diff["removed_edges"]] == ["one"]
    model.graph.node[1].input[0] = "no_producer"
    path.write_bytes(model.SerializeToString())
    with pytest.raises(ValueError, match="no_producer"):
        lab.graph_inspect({"model": str(path)}, ctx)


@pytest.mark.parametrize("fmt", ["fx", "export"])
def test_bundled_torch_trace_reuses_tied_weights(ctx, fmt):
    graph = lab.graph_inspect({"format": fmt}, ctx)
    nodes = index(graph)
    assert graph["topology"] == "dataflow"
    assert graph["tensors"] == 19 and graph["parameters"] == 1448
    assert len([e for e in graph["edges"] if e["source"] == "tensor:tokens"]) == 2
    assert any(n.get("operator") == "aten.relu.default" for n in nodes.values())


def test_export_archive_does_not_deserialize_code(ctx, monkeypatch):
    import torch
    path = ctx.work / "linear.pt2"
    model = torch.nn.Linear(3, 2)
    torch.export.save(torch.export.export(model, (torch.ones(1, 3),), strict=False), path)
    monkeypatch.setattr(torch, "load", lambda *_a, **_kw: pytest.fail("unsafe checkpoint load"))
    monkeypatch.setattr(torch.export, "load", lambda *_a, **_kw: pytest.fail("unsafe program load"))
    graph = lab.graph_inspect({"model": str(path)}, ctx)
    nodes = index(graph)
    assert graph["parameters"] == 8 and graph["bytes"] == 32
    assert nodes["tensor:weight"]["shape"] == [2, 3]
    assert any(e["source"] == "tensor:weight" and e["kind"] == "binding" for e in graph["edges"])
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("program.pkl", b"untrusted")
    with pytest.raises(ValueError, match="serialized Export"):
        lab.graph_inspect({"model": str(path)}, ctx)
    with pytest.raises(ValueError, match="FX tracing"):
        lab.graph_inspect({"model": str(path), "format": "fx"}, ctx)
