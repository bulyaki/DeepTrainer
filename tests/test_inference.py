import json
import math
from types import SimpleNamespace

import pytest
import torch

from deeptrainer.common import fixture, tiny
from deeptrainer.inference import KVCache, forward, infer, score_candidates, validate


@pytest.fixture()
def ctx(tmp_path):
    return SimpleNamespace(work=tmp_path, memory=2**28, disk=2**27,
                           check=lambda: None, progress=lambda *_: None)


def test_S05_T02(ctx):
    tiny_case = fixture("TINY")
    actual = {}
    cfg, w = tiny()
    forward(w, torch.tensor([tiny_case["ids"]]), cfg,
            lambda name, tensor: actual.update({name: tensor.detach()[0]}))
    for key, ref in tiny_case["expected_float64"].items():
        expected = torch.tensor(ref, dtype=torch.float64)
        observed = actual[key].double()
        diff = (observed - expected).abs()
        print(key, "max error", diff.max().item(), "at", (diff == diff.max()).nonzero()[0].tolist())
        torch.testing.assert_close(observed, expected, rtol=1e-5, atol=1e-5)
    result = infer({"ids": tiny_case["ids"]}, ctx)
    assert torch.tensor(result["probabilities"]).sum(-1).tolist() == pytest.approx([1.] * 3, abs=1e-5)
    assert torch.equal(torch.tensor(result["logits"]), actual["logits"])
    assert result["generated"] == []


def test_S05_T03(ctx):
    params = dict(ids=[1, 3, 7], max_new_tokens=3, sample=True, seed=22, temperature=0.6,
                  top_k=5, top_p=.8)
    generated = infer(params, ctx)["generated"]
    assert len(generated) == 3
    assert infer(params, ctx)["generated"] == generated
    stopped = infer(dict(params, stop_ids=generated[:1]), ctx)
    assert stopped["generated"] == generated[:1] and stopped["stop_reason"] == "stop_id"
    with pytest.raises(ValueError, match="temperature"):
        validate(dict(params, temperature=0))


def test_S05_T04():
    scores = score_candidates([1], [[0], [1]], torch.tensor([2., -2.]), None)
    assert scores["differences_left_minus_right"][0]["logit_difference"] == 4
    assert [x["tokens"][0]["rank"] for x in scores["candidates"]] == [1, 2]
    def continuation(ids):
        assert ids == [1, 0]
        return torch.tensor([math.log(3.), 0.])
    scores = score_candidates([1], [[0, 1]], torch.zeros(2), continuation)
    assert scores["candidates"][0]["log_probability"] == pytest.approx(math.log(.125))


def test_S05_T05(ctx):
    params = {"ids": [1] + [3] * 30, "max_new_tokens": 2}
    with pytest.raises(ValueError, match="by 1"):
        infer(params, ctx)
    spec = infer(dict(params, crop="left"), ctx)["spec"]
    assert spec["removed"] == [1] and spec["original_ids"] == params["ids"]
    assert spec["retained_positions"] == list(range(1, 31))


def test_S05_T06(ctx):
    a = infer({"ids": [1, 3, 7], "max_new_tokens": 4}, ctx)
    b = infer({"ids": [1, 3, 7], "max_new_tokens": 4, "cache": True}, ctx)
    assert [s["reused_prefix"] for s in b["steps"]] == [0, 3, 4, 5]
    for u, v in zip(a["steps"], b["steps"], strict=True):
        assert u["logits"] == pytest.approx(v["logits"], abs=1e-5)
    cfg, w = tiny()
    cache = KVCache()
    forward(w, torch.tensor([[1, 3, 7]]), cfg, cache=cache)
    changed = torch.tensor([[4, 3, 7, 2]])
    assert torch.equal(forward(w, changed, cfg, cache=cache), forward(w, changed, cfg))
    assert cache.reused == 0
    w["tokens"][1, 0] += 1
    forward(w, torch.tensor([[4, 3, 7, 2, 1]]), cfg, cache=cache)
    assert cache.reused == 0
    forward(w, torch.tensor([[4, 3, 7, 2, 1, 1]]), cfg, cache=cache, scope="changed")
    assert cache.reused == 0


def test_S05_T07(ctx):
    def fault(name, tensor):
        if name == "logits" and tensor.shape[1] == 4:
            return tensor * math.nan
    with pytest.raises(FloatingPointError, match="step 2"):
        infer({"max_new_tokens": 3}, ctx, hook=fault)
    ledger = json.loads((ctx.work / "ledger.json").read_text())
    assert ledger["pending_step"] == 2 and ledger["stop_reason"] == "failed"
    assert len(ledger["generated"]) == len(ledger["steps"]) == 1
    assert 0 < ledger["steps"][0]["probability"] < 1


def test_S05_T07_cancel(ctx):
    from deeptrainer.worker import Cancelled

    def interrupt(fraction, _message):
        if fraction > 0:
            raise Cancelled()
    ctx.progress = interrupt
    with pytest.raises(Cancelled):
        infer({"max_new_tokens": 3}, ctx)
    ledger = json.loads((ctx.work / "ledger.json").read_text())
    assert ledger["failed_step"] == 2 and ledger["stop_reason"] == "cancelled"
    assert ledger["generated"] == [7]
