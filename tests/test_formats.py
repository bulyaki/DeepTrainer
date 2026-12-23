import json
from pathlib import Path
import os
from types import SimpleNamespace
import numpy as np
import pytest

from deeptrainer import formats as f


@pytest.fixture
def ctx(tmp_path):
    return SimpleNamespace(work=tmp_path, memory=2 << 30, disk=1 << 30, check=lambda: None,
                           progress=lambda *args: None)


@pytest.mark.parametrize("real", [False, True])
def test_S15_T01(ctx, real):
    source = ""
    if real:
        path = Path(os.environ.get("DEEPTRAINER_BUILD_DIR", ".")) / "real" / "143000"
        if not path.is_dir():
            pytest.skip("Provide REAL Pythia SafeTensors in external build directory")
        source = str(path)
    report = f.reshard({"model": source, "shards": 3}, ctx)
    print("Reshard REAL" if real else "Reshard TINY", report["parameters"], report["revision"], report["scores"])
    assert report["before"] != report["after"] and report["exact_weights"]
    assert len([x for x in report["after"] if x.endswith(".safetensors")]) == 3
    assert report["scores"]["max_abs"] == 0
    assert report["aliases"] == ({} if real else {"output":"tokens"})
    if real:
        assert len(report["ids"]) > 3
        assert report["before"]["tokenizer.json"] == report["after"]["tokenizer.json"]
    else:
        assert report["parameters"] == 1448


def test_S15_T02(ctx):
    import gguf
    from gguf import GGMLQuantizationType as Q
    raw = np.float16(.5).tobytes() + bytes((i | ((15-i)<<4)) for i in range(16))
    decoded = f.decode_q4(raw)
    expected = gguf.dequantize(np.frombuffer(raw, dtype="uint8").reshape(1,18), Q.Q4_0)
    np.testing.assert_array_equal(decoded, expected)
    assert decoded[0,0] == -4 and decoded[0,16] == 3.5
    result = f.gguf_operation({},ctx)
    print("Supported versions", result["versions"])
    print("GGUF runtime", result["decoded_runtime_parity"], "quantisation vs original", result["quantisation_vs_original"])
    assert result["block"]["exact"]
    assert {t["dtype"] for t in result["tensors"].values()} == {"F16","F32","Q4_0"}
    assert result["decoded_runtime_parity"]["validated"]
    json.dumps(result, allow_nan=False)
    invalid = ctx.work/"other.gguf"
    writer = gguf.GGUFWriter(invalid, "deeptrainer-tiny-v1")
    writer.add_tensor("other", np.ones(8,dtype=np.int32))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    bad = f.gguf_operation({"path": str(invalid)},ctx)
    assert not bad["executed"] and "unsupported type" in bad["diagnostics"][0]


def test_S15_T03(ctx):
    import onnx
    report = f.onnx_operation({},ctx)
    print("ONNX opset", report["opsets"], "comparisons", [r["comparison"] for r in report["checks"]])
    assert report["executed"] and report["inputs"][0]["shape"] == [1, "sequence"]
    assert [len(c["ids"]) for c in report["checks"]] == [2,3]
    assert all(c["comparison"]["validated"] for c in report["checks"])
    path = ctx.work/report["export"]
    assert f.onnx_operation({"path": str(path), "execute": True},ctx)["executed"]
    model = onnx.load(path)
    model.graph.node[0].op_type = "HiddenCode"
    model.graph.node[0].domain = "private"
    t = model.graph.initializer[0]
    onnx.external_data_helper.set_external_data(t, "missing.bin")
    t.ClearField("raw_data")
    bad = ctx.work/"custom.onnx"
    bad.write_bytes(model.SerializeToString())
    result = f.onnx_operation({"path":str(bad), "execute": True},ctx)
    assert not result["executed"] and "export" not in result
    assert "private.HiddenCode" in str(result["diagnostics"])
    assert "missing.bin" in str(result["diagnostics"])


def test_S15_T04(ctx):
    blocked = f.device_parity({"backend":"absent"},ctx)
    assert not blocked["executed"]
    fallback = f.device_parity({"backend":"absent","allow_cpu_fallback":True},ctx)
    assert fallback["fallback"] and fallback["golden"]["validated"]
    assert fallback["actual"] == ["cpu","fp32"]
    for device in f.capabilities({},ctx)["devices"]:
        report = f.device_parity({"backend":device},ctx)
        assert report["executed"] and report["logits"]["validated"]
        assert all(h["validated"] for h in report["hooks"].values())
        assert report["operations"]["logits"][0] == device
        print(device, report["golden"], report["hooks"])


def test_S15_T05(ctx,monkeypatch):
    import deeptrainer.inference as inference
    report = f.gguf_operation({},ctx)
    assert report["quantisation_vs_original"]["max_abs"] > report["decoded_runtime_parity"]["max_abs"]
    assert not report["quantisation_qualified"]
    forward = inference.forward
    def broken(w, ids, cfg, hook):
        def corrupt(name, value):
            hook(name, value + 1 if name == "blocks.0.head_output" and value.dtype.is_floating_point and str(value.dtype)=="torch.float16" else value)
        return forward(w, ids, cfg, corrupt)
    monkeypatch.setattr(inference, "forward", broken)
    result = f.device_parity({"precision":"fp16"},ctx)
    assert not result["hooks"]["blocks.0.head_output"]["validated"]
    assert result["hooks"]["blocks.1.head_output"]["validated"]


def test_S15_T06(ctx,monkeypatch):
    from deeptrainer.training import train
    from deeptrainer.debugger import debug
    table = f.capabilities({},ctx)
    profile = next(x for x in table["profiles"] if x["format"] == "onnx")
    assert profile["supported"]["forward"]
    assert not profile["supported"]["backward"] and not profile["supported"]["capture"]
    for handler in (train, debug):
        with pytest.raises(ValueError, match="unavailable"):
            handler({"format": "onnx"}, ctx)
    versions = dict(table["versions"], onnxruntime=None)
    monkeypatch.setattr(f,"_versions", lambda: versions)
    profile = next(x for x in f.capabilities({},ctx)["profiles"] if x["format"] == "onnx")
    assert profile["supported"]["inspect"] and not profile["supported"]["forward"]
