"""U03 local execution, numerical checks and loader boundaries."""
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from deeptrainer import frameworks as f


@pytest.fixture
def ctx(tmp_path):
    return SimpleNamespace(work=tmp_path, memory=2 << 30, disk=1 << 30,
                           check=lambda: None, progress=lambda *args: None)


def test_missing_runtime_and_closed_options(ctx, monkeypatch):
    def unavailable(name):
        raise ImportError(name)
    monkeypatch.setattr(f, "import_module", unavailable)
    probe = f.capabilities({}, ctx)
    assert probe["devices"] == [] and probe["providers"] == []
    assert "Unavailable torch" in probe["errors"]["torch"]
    with pytest.raises(ValueError, match="Unexpected"):
        f.generate({"trust_remote_code": True}, ctx)
    with pytest.raises(ValueError, match="Unexpected"):
        f.diffuse({"custom_pipeline": "plugin.py"}, ctx)
    with pytest.raises(ValueError, match="Unavailable torch"):
        f._settings({})


def test_decoder_controls_and_corrupt_components(ctx):
    p = dict(model=str(ctx.work), prompt="test")
    with pytest.raises(ValueError, match="max_new_tokens"):
        f.generate(dict(p, max_new_tokens=129), ctx)
    with pytest.raises(ValueError, match="temperature"):
        f.generate(dict(p, temperature=float("nan")), ctx)
    with pytest.raises(ValueError, match="multiple-of-eight"):
        f.diffuse(dict(p, width=513), ctx)
    index = dict(_class_name="StableDiffusionPipeline", unet=["local_code", "UNet2DConditionModel"])
    (ctx.work / "model_index.json").write_text(json.dumps(index))
    with pytest.raises(ValueError, match="Unsupported local"):
        f.diffuse(p, ctx)
    (ctx.work / "pytorch_model.bin").write_bytes(b"untrusted")
    with pytest.raises(ValueError, match="SafeTensors-only"):
        f._weights(ctx.work, ctx, [""], 0)


def test_real_pythia_greedy_decode(ctx):
    path = Path(os.environ.get("DEEPTRAINER_TEST_PYTHIA", Path(os.environ.get("DEEPTRAINER_BUILD_DIR", ".")) / "real/143000"))
    if not path.is_dir():
        pytest.skip("Provide the local Pythia-70M training step 143000 fixture in DEEPTRAINER_TEST_PYTHIA")
    pytest.importorskip("transformers")
    p = dict(model=str(path), prompt="The cat sat on the mat and the dog sat on the", max_new_tokens=3)
    result = f.generate(p, ctx)
    assert result["generated_ids"] == [1111, 15, 187] and result["text"] == " mat.\n"
    assert result["backend"] == "transformers" and len(result["revision"]) == 64
    ctx.memory = 1 << 20
    with pytest.raises(ValueError, match="resource_exhausted"):
        f.generate(p, ctx)


def test_real_diffusion_determinism(ctx):
    path = Path(os.environ.get("DEEPTRAINER_TEST_DIFFUSERS", Path(os.environ.get("DEEPTRAINER_BUILD_DIR", ".")) / "tiny-sd"))
    if not path.is_dir():
        pytest.skip("Provide a SafeTensors tiny Stable Diffusion directory in DEEPTRAINER_TEST_DIFFUSERS")
    pytest.importorskip("diffusers")
    from PIL import Image
    p = dict(model=str(path), prompt="a red apple", steps=2, width=32, height=32, seed=17)
    stages = []
    ctx.progress = lambda _, text: stages.append(text)
    first = f.diffuse(p, ctx)
    assert first["backend"] == "diffusers" and "Denoising step 2" in stages
    with Image.open(ctx.work / first["image"]) as image:
        assert image.size == (32, 32) and image.format == "PNG"
        assert any(hi > lo for lo, hi in image.getextrema())
    assert f.diffuse(p, ctx)["sha256"] == first["sha256"]
    assert f.diffuse(dict(p, seed=18), ctx)["sha256"] != first["sha256"]


@pytest.fixture
def graph(ctx):
    onnx = pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    from onnx import TensorProto as t, helper as h
    shape = ["batch", 2]
    nodes = [h.make_node("Cast", ["offset"], ["bias"], to=t.FLOAT),
             h.make_node("MatMul", ["features", "weights"], ["projected"]),
             h.make_node("Add", ["projected", "bias"], ["scores"])]
    g = h.make_graph(nodes, "prediction",
                     [h.make_tensor_value_info("features", t.FLOAT, shape),
                      h.make_tensor_value_info("offset", t.INT32, shape)],
                     [h.make_tensor_value_info("scores", t.FLOAT, shape)],
                     [h.make_tensor("weights", t.FLOAT, [2, 2], [2, 3, 4, 5], raw=False)])
    model = h.make_model(g, opset_imports=[h.make_opsetid("", 17)], ir_version=8)
    target = ctx.work / "numeric.onnx"
    onnx.save_model(model, target)
    return dict(model=str(target), inputs=dict(features=[[1.5, 2], [3, 4]], offset=[[1, -1], [2, 3]]))


def test_onnx_inspection_and_numerical_output(ctx, graph):
    report = f.onnx_run(dict(model=graph["model"], inspect_only=True), ctx)
    assert not report["executed"] and report["diagnostics"] == []
    assert report["input_specs"][1] == dict(name="offset", dtype="INT32", shape=["batch", 2])
    result = f.onnx_run(graph, ctx)
    assert result["revision"] == report["revision"]
    assert result["executed"] and result["provider"] == "CPUExecutionProvider"
    assert result["outputs"] == {"scores": [[12, 13.5], [24, 32]]}


@pytest.mark.parametrize("invalid,reason", [
    (dict(features=[1, 2]), "rank"),
    (dict(features=[[1, 2, 3]]), "dimension"),
    (dict(features=[[1, 2]]), "dimension"),
    (dict(offset=[[0.25, 1], [2, 3]]), "int32"),
    (dict(offset=[[2**32, 1], [2, 3]]), "int32"),
    (dict(offset=[[True, 1], [2, 3]]), "int32"),
    (dict(unexpected=[]), "named"),
    (dict(features=[[float("nan"), 1]]), "JSON"),
])
def test_onnx_invalid_feeds(ctx, graph, invalid, reason):
    graph["inputs"].update(invalid)
    with pytest.raises(ValueError, match=reason):
        f.onnx_run(graph, ctx)


def test_onnx_provider_and_cancellation(ctx, graph):
    with pytest.raises(ValueError, match="Unavailable local ONNX provider"):
        f.onnx_run(dict(graph, provider="AzureExecutionProvider"), ctx)
    ctx.memory = 512
    with pytest.raises(ValueError, match="resource_exhausted"):
        f.onnx_run(graph, ctx)
    def cancel():
        raise InterruptedError()
    ctx.check = cancel
    with pytest.raises(InterruptedError):
        f.onnx_run(graph, ctx)


def test_onnx_caps_broadcast_result_before_execution(ctx):
    onnx = pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    h = onnx.helper
    tensor = onnx.TensorProto.FLOAT
    g = h.make_graph([h.make_node("Add", ["x", "y"], ["sum"])], "broadcast",
                     [h.make_tensor_value_info("x", tensor, [257, 1]),
                      h.make_tensor_value_info("y", tensor, [1, 257])],
                     [h.make_tensor_value_info("sum", tensor, [257, 257])])
    model = h.make_model(g, opset_imports=[h.make_opsetid("", 17)], ir_version=8)
    path = ctx.work / "broadcast.onnx"
    onnx.save_model(model, path)
    p = dict(model=str(path), inputs=dict(x=[[1]] * 257, y=[[1] * 257]))
    with pytest.raises(ValueError, match="resource_exhausted"):
        f.onnx_run(p, ctx)


@pytest.mark.parametrize("custom", [True, False])
def test_onnx_inspect_unsupported_without_execution(ctx, graph, custom):
    import onnx
    model = onnx.load(graph["model"])
    if custom:
        model.graph.node[0].domain = "private"
        error = "Unsupported ONNX operator"
    else:
        t = model.graph.initializer[0]
        t.data_location = onnx.TensorProto.EXTERNAL
        t.external_data.add(key="location", value="../forbidden")
        error = "External ONNX"
    Path(graph["model"]).write_bytes(model.SerializeToString())
    report = f.onnx_run(dict(graph, inspect_only=True), ctx)
    assert not report["executed"] and error in report["diagnostics"][0]
    with pytest.raises(ValueError, match=error):
        f.onnx_run(graph, ctx)
