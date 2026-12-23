"""Independent counterfactuals, frozen selection and null controls."""
from types import SimpleNamespace
import pytest
import torch
from deeptrainer import mechanisms as m
from deeptrainer.common import tiny
from deeptrainer.inference import forward


@pytest.fixture
def ctx():
    return SimpleNamespace(memory=1<<28,progress=lambda *_:None,check=lambda:None)


def test_observed_loss_matches_weight_edit_and_joint_control(ctx):
    cfg,w = tiny()
    ids = torch.tensor([[1,3,7]])
    def margin():
        logits = forward(w,ids,cfg)[0,-1]
        return float(logits[2]-logits[6])
    baseline = margin()
    result = m.attribute(dict(target=2,foil=6,components=["L0H0","L1M"]),ctx)
    w["blocks.0.o"][:cfg["head_width"]].zero_()
    one = margin()
    w["blocks.1.down"].zero_()
    both = margin()
    assert result["identity_error"]==0
    assert result["baseline"]==baseline
    assert abs(one-baseline)>1e-6
    assert result["nodes"][0]["effect"]==pytest.approx(baseline-one)
    edge = result["edges"][-1]
    assert edge["joint"]==pytest.approx(both)
    assert edge["effect"]==pytest.approx(one-both-result["nodes"][1]["effect"])
    assert all(e["effect"]==0 for e in m.attribute(dict(intervention="identity"),ctx)["edges"])


def test_planted_path_frozen_shortlist_and_null(monkeypatch,ctx):
    cfg,w = tiny()
    # Disable all residual contributions except the second MLP.
    for key in ("blocks.0.o","blocks.1.o","blocks.0.down"):
        w[key].zero_()
    monkeypatch.setattr(m,"load_model",lambda *args:(cfg,w))
    p = dict(m.EXAMPLES["hypothesis_search"],top=1,target=2,foil=6)
    result = m.search(p,ctx)
    assert result["shortlist"]==["L1M"]
    assert result["identity_error"]==0
    assert all(r["discovery"]==0 for r in result["candidates"][1:])
    assert result["candidates"][0]["status"]=="Supported"
    altered = m.search(dict(p,validation=[[3,8,1],[9,2,4]]),ctx)
    assert altered["discovery_id"]==result["discovery_id"]
    assert altered["validation_id"]!=result["validation_id"]
    null = m.search(dict(p,intervention="identity"),ctx)
    assert null["supported"]==0 and null["candidates"][0]["adjusted"]==1
    assert result==m.search(p,ctx)


def test_budget_disjoint_context_and_cancel(ctx):
    with pytest.raises(ValueError,match="overlap"):
        m.search(dict(position=1,discovery=[[1,2,3],[1,3,4]],validation=[[1,2,4],[2,2,3]]),ctx)
    with pytest.raises(ValueError,match="budget"):
        m.search(dict(budget=4),ctx)
    def stop(*_):
        ctx.check = lambda: (_ for _ in ()).throw(InterruptedError())
    ctx.progress = stop
    with pytest.raises(InterruptedError):
        m.search({},ctx)
