"""S02 checks use disposable assets. Never load repository code or pickle."""
from io import BytesIO
import json
from pathlib import Path
import shutil
from types import SimpleNamespace

import pytest

from deeptrainer.common import atomic_json, file_sha, tiny
from deeptrainer.models import _header, inspect_model, inventory, load_model, relink_model, write_tiny


def test_header_preserves_order_empty_axes_scalars_and_exact_budget():
    # Insertion order differs from byte order. The empty tensor shares a boundary.
    doc = {"__metadata__": {"format": "pt"},
           "z": {"shape": [], "dtype": "F32", "data_offsets": [2, 6]},
           "empty": {"shape": [2**62, 8, 0], "dtype": "F64", "data_offsets": [2, 2]},
           "α": {"shape": [2], "dtype": "U8", "data_offsets": [0, 2]}}
    blob = json.dumps(doc, ensure_ascii=False).encode()
    prefix = len(blob).to_bytes(8, "little")
    data = prefix + blob + bytes(6)
    stream = BytesIO(data)
    with pytest.raises(ValueError, match="oversized"):
        _header(stream, "stage", len(data), len(blob)-1)
    assert stream.tell() == 8
    stream.seek(0)
    entries = _header(stream, "stage", len(data), len(blob))
    assert stream.tell() == len(blob)+8
    assert list(entries) == ["z", "empty", "α"]
    assert entries["z"]["elements"] == 1 and entries["z"]["offset"] == len(blob)+10
    assert entries["empty"]["elements"] == entries["empty"]["bytes"] == 0
    assert entries["α"]["storage_id"] == "α"
    with pytest.raises(ValueError, match="incomplete payload"):
        _header(BytesIO(data+b"!"), "stage", len(data)+1, len(blob))


@pytest.mark.parametrize("blob,reason", [
    (b'{"__metadata__":{"a":"x","a":"y"}}', "duplicate key a"),
    (b'{"x":{"shape":[],"shape":[1]}}', "duplicate key shape"),
    (b'{"__metadata__":{"format":null}}', "invalid metadata"),
    (b'{"x":{"dtype":"F32","shape":[false],"data_offsets":[0,0]}}', "dimensions"),
    (b'{"x":{"dtype":"F32","shape":[0],"data_offsets":[0,0.0]}}', "offsets"),
    (b'{"x":{"dtype":"F64","shape":[1152921504606846976]}}', "overflow"),
])
def test_header_rejects_ambiguous_descriptors(blob, reason):
    data = len(blob).to_bytes(8, "little")+blob
    with pytest.raises(ValueError, match=reason):
        _header(BytesIO(data), "stage", len(data), len(blob))


def test_S02_T01_inventory(tmp_path, monkeypatch):
    root = write_tiny(tmp_path / "split")
    counts = {}
    original = Path.open

    class HeaderOnly:
        def __init__(self, stream):
            self.stream = stream

        def read(self, n):
            data = self.stream.read(n)
            counts.setdefault(Path(self.stream.name).name, []).append(len(data))
            return data

        def __getattr__(self, key):
            return getattr(self.stream, key)

        def __enter__(self):
            return self

        def __exit__(self, *_):
            self.stream.close()

    with monkeypatch.context() as patch:
        patch.setattr(Path, "open", lambda p, *a, **kw: HeaderOnly(original(p, *a, **kw))
                      if p.suffix == ".safetensors" else original(p, *a, **kw))
        entries = inventory(root)
    assert len(counts) == 2
    for name, sizes in counts.items():
        first = min(v["offset"] for v in entries.values() if v["file"] == name)
        assert sizes == [8, first - 8]
    info = inspect_model(root / "model.safetensors.index.json")
    assert info["parameters"] == 1448 and info["bytes"] == 5792
    assert info["aliases"] == {"output": "tokens"}
    assert entries == info["tensors"]
    _, weights = tiny()
    assert set(entries) == set(weights)
    for key, ref in entries.items():
        source = root / ref["file"]
        assert file_sha(source) == info["files"][ref["file"]]
        with source.open("rb") as stream:
            stream.seek(ref["offset"])
            assert stream.read(ref["bytes"]) == weights[key].numpy().tobytes()


@pytest.mark.parametrize("failure", ["truncated header", "duplicate", "overlap", "overflow",
                                     "missing shard", "wrong shape", "invalid dtype"])
def test_S02_T02_malformed(tmp_path, failure):
    root = write_tiny(tmp_path / "bad")
    path = sorted(root.glob("*.safetensors"))[0]
    raw = path.read_bytes()
    length = int.from_bytes(raw[:8], "little")
    header = json.loads(raw[8:8+length])
    if failure == "missing shard":
        path.unlink()
    elif failure == "truncated header":
        path.write_bytes(raw[:10])
    else:
        if failure == "overlap":
            header["blocks.0.q"]["data_offsets"] = header["blocks.0.k"]["data_offsets"]
        if failure == "overflow":
            header["tokens"]["shape"] = [2**62, 8]
        if failure == "wrong shape":
            header["tokens"]["shape"] = [8, 16]
        if failure == "invalid dtype":
            header["tokens"]["dtype"] = "FAKE"
        blob = json.dumps(header)
        if failure == "duplicate":
            blob = blob[:-1] + ',"tokens":{}}'
        path.write_bytes(len(blob).to_bytes(8, "little") + blob.encode() + raw[8+length:])
    before = {p: file_sha(p) for p in root.iterdir()}
    with pytest.raises(ValueError, match=path.name):
        load_model(root)
    assert before == {p: file_sha(p) for p in root.iterdir()}


def test_S02_T03_untrusted(tmp_path, monkeypatch):
    root = write_tiny(tmp_path / "unsafe")
    index = root / "model.safetensors.index.json"
    original = index.read_bytes()
    mapping = json.loads(original)
    outside = tmp_path / "sentinel.safetensors"
    outside.write_bytes(b"do not read")
    (root / "escape.safetensors").symlink_to(outside)
    open_file = Path.open

    def forbid_sentinel(p, *args, **kwargs):
        assert p.resolve() != outside
        return open_file(p, *args, **kwargs)

    monkeypatch.setattr(Path, "open", forbid_sentinel)
    for name in ["../sentinel.safetensors", "escape.safetensors", str(outside), "C:/escape.safetensors"]:
        mapping["weight_map"]["tokens"] = name
        atomic_json(index, mapping)
        with pytest.raises(ValueError, match="outside"):
            inspect_model(root)
    index.write_bytes(original)
    marker = root / "executed"
    (root / "custom.py").write_text(f"open({str(marker)!r}, 'w').close()")
    cfg = root / "config.json"
    atomic_json(cfg, dict(json.loads(cfg.read_bytes()), auto_map={"AutoModel": "custom.Marker"}))
    info = inspect_model(root)
    assert not info["capabilities"]["run"] and "tokens" in info["tensors"]
    with pytest.raises(ValueError, match="config.json: unrecognised custom"):
        load_model(root)
    assert not marker.exists()


def test_S02_T04_partial(tmp_path):
    root = write_tiny(tmp_path / "optional", False)
    info = inspect_model(root)
    assert info["capabilities"]["run"] and not info["capabilities"]["text"]
    assert load_model(root / "model.safetensors")[1]["tokens"].shape == (16, 8)
    (root / "config.json").unlink()
    info = inspect_model(root)
    assert not info["capabilities"]["run"] and info["capabilities"]["inspect"]
    assert info["tensors"]["tokens"]["shape"] == [16, 8]


def test_S02_T05_identity(tmp_path):
    root = write_tiny(tmp_path / "old", False)
    old = inspect_model(root)
    root = root.rename(tmp_path / "New é")
    assert inspect_model(root) == old
    atomic_json(root / "tokenizer.json", {"version": "1.0"})
    codec = inspect_model(root)
    source = root / "model.safetensors"
    data = bytearray(source.read_bytes())
    data[-1] ^= 1
    source.write_bytes(data)
    current = inspect_model(root)
    assert len({r["revision"] for r in [old, codec, current]}) == 3
    assert old["files"]["model.safetensors"] == codec["files"]["model.safetensors"]
    with pytest.raises(ValueError, match="revision mismatch"):
        load_model(root, expected_revision=codec["revision"])


def test_S02_T06_relink(tmp_path):
    root = write_tiny(tmp_path / "source")
    copy = shutil.copytree(root, tmp_path / "copy")
    revision = inspect_model(root)["revision"]
    shard = sorted(root.glob("*.safetensors"))[0]
    shard.unlink()
    with pytest.raises(ValueError, match="missing"):
        load_model(root, revision)
    good = (copy / shard.name).read_bytes()
    (copy / shard.name).write_bytes(good[:-1] + bytes([good[-1] ^ 1]))
    request = dict(model=copy, revision=revision)
    with pytest.raises(ValueError, match="revision mismatch"):
        relink_model(request, None)
    (copy / shard.name).write_bytes(good)
    assert relink_model(request, None)["revision"] == revision
    assert load_model(copy, revision)[1]["tokens"].shape == (16, 8)


def test_S02_T01_cancel_and_source_change(tmp_path):
    root = write_tiny(tmp_path / "race")
    ctx = SimpleNamespace(memory=1 << 20, check=lambda: None)

    def cancel(fraction, message):
        raise InterruptedError("cancelled")

    ctx.progress = cancel
    with pytest.raises(InterruptedError, match="cancelled"):
        inspect_model(root, ctx)

    def replace(fraction, message):
        # Mutate another member of the same frozen snapshot. Windows locks
        # the active stream, but the importer must also detect a swapped sibling.
        active = message.removeprefix("Hashing ")
        path = next(f for f in sorted(root.glob("*.safetensors")) if f.name != active)
        tmp = root / "new"
        tmp.write_bytes(path.read_bytes())
        tmp.replace(path)

    ctx.progress = replace
    with pytest.raises(ValueError, match="changed source"):
        inspect_model(root, ctx)


def test_S02_T04_S02_T07_missing_optional_and_required_assets(tmp_path):
    """An unresolved output must disable execution even with valid shape metadata."""
    import torch
    from safetensors.torch import save_file
    from tokenizers import Tokenizer, models
    from deeptrainer.real import forward

    root = tmp_path / "neox"
    root.mkdir()
    atomic_json(root / "config.json", dict(
        model_type="gpt_neox", vocab_size=16, hidden_size=8, num_attention_heads=1,
        intermediate_size=16, num_hidden_layers=1, max_position_embeddings=32,
        hidden_act="gelu", rotary_pct=.25, rotary_emb_base=10000, layer_norm_eps=1e-5,
        tie_word_embeddings=False, use_parallel_residual=True))
    names = {"gpt_neox.embed_in.weight": (16, 8), "embed_out.weight": (16, 8),
             "gpt_neox.final_layer_norm.weight": (8,), "gpt_neox.final_layer_norm.bias": (8,)}
    for op, shape in {"input_layernorm": (8,), "post_attention_layernorm": (8,),
                      "attention.query_key_value": (24, 8), "attention.dense": (8, 8),
                      "mlp.dense_h_to_4h": (16, 8), "mlp.dense_4h_to_h": (8, 16)}.items():
        names["gpt_neox.layers.0." + op + ".weight"] = shape
        names["gpt_neox.layers.0." + op + ".bias"] = shape[:1]
    weights = {name: torch.zeros(shape) for name, shape in names.items()}
    asset = root / "model.safetensors"
    save_file(weights, str(asset))
    tok = root / "tokenizer.json"
    Tokenizer(models.WordLevel({"x": 1})).save(str(tok))
    assert inspect_model(root)["capabilities"]["text"]
    tok.unlink()
    assert not inspect_model(root)["capabilities"]["text"]
    cfg, loaded = load_model(root)
    assert forward(loaded, torch.tensor([[1, 2]]), cfg).shape == (1, 2, 16)
    del loaded
    del weights["embed_out.weight"]
    save_file(weights, str(asset))
    assert not inspect_model(root)["capabilities"]["run"]
    with pytest.raises(ValueError, match="missing required tensor embed_out.weight"):
        load_model(root)
