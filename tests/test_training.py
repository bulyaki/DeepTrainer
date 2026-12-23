import math
import json
from types import SimpleNamespace
import pytest
import torch
from safetensors.torch import load_file

from deeptrainer.common import fixture, tiny
from deeptrainer.inference import forward
from deeptrainer import training as tr


def ctx(path):
    path.mkdir()
    return SimpleNamespace(work=path, memory=1<<26, disk=1<<26,
                           check=lambda: None, progress=lambda *args: None)


def test_S14_T01(tmp_path):
    data = fixture("TRAIN")
    data["held_out_sequences"].append(data["train_sequences"][0])
    p = {"dataset": data}
    c = ctx(tmp_path/"preview")
    result = tr.preview_training(p, c)
    assert result["preview"][0]["labels"] == [-100, 7, 3, 7, -100, -100]
    assert result["preview"][0]["ids"][-1] == 0
    assert result["plan"]["data"]["overlap_indices"] == [2]
    with pytest.raises(ValueError, match="overlaps"):
        tr.train(p, c)
    f = tmp_path / "input.jsonl"
    f.write_text(json.dumps({"prompt": "1 3", "completion": "7 3 7"}))
    assert tr.preview_training({"dataset": str(f)}, c)["preview"][0] == result["preview"][0]


def test_S14_T02(tmp_path):
    config, base = tiny()
    ids = torch.tensor([[1,3,7]])
    initial = forward(base, ids, config)
    c = ctx(tmp_path/"run")
    report = tr.train({"mode": "adapter", "targets": ["blocks.0.q"], "rank": 2}, c)
    assert report["trainable"] == 32
    _, tensor = tr._read(c.work/"adapter", c)
    assert sum(t.numel() for t in tensor.values()) == 32
    assert not torch.equal(forward(tr.effective(base, tensor, report["plan"]), ids, config), initial)
    assert torch.equal(initial, forward(base, ids, config))
    assert tr.publish_adapter({"adapter": str(c.work/"adapter"), "enabled": False}, c)["evaluation"]["loss"] == report["baseline"]["loss"]


def compare_weights(a, b):
    x, y = [load_file(d / "revision" / "model.safetensors") for d in (a, b)]
    assert x.keys() == y.keys()
    for k in x:
        torch.testing.assert_close(x[k], y[k], atol=1e-5, rtol=1e-5)


def test_S14_T03(tmp_path):
    p = tmp_path/"train.jsonl"
    p.write_text('{"prompt":"1 3","completion":"7 3 7"}\n{"prompt":"1 4","completion":"8 4"}\n')
    args = {"steps": 1, "dataset": str(p)}
    a = tr.train(args, ctx(tmp_path/"micro"))
    b = tr.train({**args, "microbatch": 2, "accumulate": 1}, ctx(tmp_path/"batch"))
    assert a["history"][0]["valid_tokens"] == 5
    assert a["history"][0]["loss"] == pytest.approx(b["history"][0]["loss"])
    compare_weights(tmp_path/"micro", tmp_path/"batch")


def test_S14_T04(tmp_path, monkeypatch):
    c = ctx(tmp_path/"cap")
    assert tr.train({"max_steps": 3}, c)["step"] == 3
    original = torch.nn.utils.clip_grad_norm_
    calls = []
    def inject(params, limit):
        if len(calls) == 1:
            params[0].grad.fill_(float("nan"))
        calls.append(True)
        return original(params, limit)
    monkeypatch.setattr(torch.nn.utils, "clip_grad_norm_", inject)
    d = ctx(tmp_path/"failure")
    result = tr.train({}, d)
    assert result["status"] == "nonfinite_gradient_or_loss" and result["step"] == 1
    assert tr._read(d.work / result["checkpoint"], d)[0]["step"] == 1
    assert not (d.work / "step-000002").exists()


def test_S14_T04_interrupted_checkpoint(tmp_path, monkeypatch):
    c = ctx(tmp_path/"disk")
    original = tr.atomic_json
    def exhaust(path, value):
        if path.parent.name == "step-000002.partial":
            raise OSError("disk full")
        original(path, value)
    monkeypatch.setattr(tr, "atomic_json", exhaust)
    with pytest.raises(OSError, match="disk full"):
        tr.train({}, c)
    assert tr._read(c.work/"step-000001", c)[0]["step"] == 1
    assert not (c.work/"step-000002").exists()
    assert not (c.work/"step-000002.partial").exists()


@pytest.mark.parametrize("optimizer", ["sgd", "adamw"])
def test_S14_T05(tmp_path, optimizer):
    args = {"optimizer": optimizer}
    whole = tr.train(args, ctx(tmp_path/"whole"))
    stage = tr.train({**args, "max_steps": 4}, ctx(tmp_path/"stage"))
    resume = str(tmp_path/"stage"/stage["checkpoint"])
    part = tr.train({**args, "resume": resume}, ctx(tmp_path/"part"))
    print(optimizer, "uninterrupted and resumed final losses",
          whole["history"][-1]["loss"], part["history"][-1]["loss"])
    assert [row["step"] for row in part["history"]] == [5,6,7,8]
    assert part["history"][-1]["loss"] == whole["history"][-1]["loss"]
    compare_weights(tmp_path/"whole", tmp_path/"part")
    data = fixture("TRAIN")
    data["train_sequences"][0][0] = 2
    with pytest.raises(ValueError, match="resume"):
        tr.train({**args, "resume": resume, "dataset": data}, ctx(tmp_path/"invalid"))
    manifest = tmp_path/"stage"/stage["checkpoint"]/"manifest.json"
    manifest.write_text(json.dumps({**json.loads(manifest.read_text()), "step": 2}))
    with pytest.raises(ValueError, match="digest mismatch"):
        tr.train({**args, "resume": resume}, ctx(tmp_path/"corrupt"))


def test_S14_T06(tmp_path):
    assert tr.metrics([.5, .125]) == pytest.approx({"loss": math.log(4), "tokens": 2, "perplexity": 4})
    assert tr.metrics([])["loss"] is None
    assert tr.train({}, ctx(tmp_path/"eval"))["variant"]["tokens"] == 6


def test_S14_T07(tmp_path, monkeypatch):
    c = ctx(tmp_path/"adapter-run")
    result = tr.train({"mode": "adapter"}, c)
    p = {"adapter": str(c.work / result["adapter"]), "merge": True}
    merged = tr.publish_adapter(p, ctx(tmp_path/"publish"))
    assert merged["evaluation"]["loss"] == result["variant"]["loss"]
    weights = load_file(tmp_path/"publish"/"revision"/"model.safetensors")
    config, base = tiny()
    _, tuned = tr._read(c.work/"adapter", c)
    ids = torch.tensor([[1,3,7]])
    torch.testing.assert_close(forward(weights, ids, config),
                               forward(tr.effective(base, tuned, result["plan"]), ids, config))
    base["tokens"][0, 0] += 1
    monkeypatch.setattr(tr, "tiny", lambda: (config, base))
    with pytest.raises(ValueError, match="base mismatch"):
        tr.publish_adapter(p, c)
