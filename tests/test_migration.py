from types import SimpleNamespace
import json

import pytest
import torch

from deeptrainer.common import file_sha, tiny
from deeptrainer.graph import decoder
from deeptrainer.inference import forward
from deeptrainer.migration import build, export_variant, preview_variant, transform
from deeptrainer.models import load_model, write_tiny


@pytest.fixture
def ctx(tmp_path):
    return SimpleNamespace(memory=1<<25,disk=1<<25,work=tmp_path,progress=lambda *_:None,check=lambda:None)


def test_S13_T01_dry_run(ctx):
    source = ctx.work/"source"
    write_tiny(source,False)
    original = file_sha(source/"model.safetensors")
    params = {"model":str(source),"edits":[{"action":"untie_output"},{"action":"duplicate_block"}]}
    plan = preview_variant(params,ctx)
    assert not plan["unresolved"] and len(plan["bindings"])==28
    assert plan["bindings"]["output"]["sources"]==["tokens"]
    assert plan["bindings"]["blocks.2.q"]["sources"]==["blocks.1.q"]
    assert file_sha(source/"model.safetensors")==original
    report = export_variant(params,ctx)
    assert report["bundle"]=="variant" and report["max_logit_change"]>0


def test_S13_T02_transforms():
    original = torch.arange(6).view(2,3)
    t,_ = transform([original],{"op":"transpose","axes":[0,1]})
    pieces = [transform([t],{"op":"split","axis":0,"start":i,"stop":j})[0] for i,j in ((0,1),(1,3))]
    joined,_ = transform(pieces,{"op":"merge","axis":0})
    assert torch.equal(joined.T,original)
    with pytest.raises(ValueError,match="allow_discard"):
        transform([original],{"op":"resize","shape":[1,3]})
    x, log = transform([original],{"op":"resize","shape":[1,3],"allow_discard":True})
    assert log["discarded"]==3 and torch.equal(x,original[:1])


def test_S13_T03_initialise(ctx):
    a,b = [build({"new":True,"seed":12},ctx,False) for _ in range(2)]
    assert a["parameter_digests"]==b["parameter_digests"]
    with pytest.raises(ValueError,match="blocks.0.q"):
        build({"bindings":{"blocks.0.q":{"source":"missing"}}},ctx,False)


def test_S13_T04_estimate(ctx):
    e = preview_variant({"edits":[{"action":"duplicate_block"}]},ctx)["estimate"]
    assert e["delta"]==528 and e["by_operation"]["blocks.2.o"]==384
    assert e["estimated_forward_seconds"] is None


def test_S13_T05_roundtrip(ctx):
    export_variant({},ctx)
    target = ctx.work/"variant"
    original_digest = file_sha(target/"model.safetensors")
    cfg, weights = load_model(str(target))
    orig_cfg, original = tiny()
    assert decoder(cfg)==decoder(orig_cfg)
    assert all(torch.equal(weights[k],x) for k,x in original.items())
    ids = torch.tensor([[1,3,7]])
    torch.testing.assert_close(forward(weights,ids,cfg),forward(original,ids,orig_cfg))
    def stop():
        raise InterruptedError()
    ctx.check = stop
    with pytest.raises(InterruptedError):
        export_variant({},ctx)
    assert file_sha(target/"model.safetensors")==original_digest
    assert json.loads((target/"design.json").read_text())["aliases"]=={"output":"tokens"}


def test_S13_T06_quality(ctx):
    params = {"edits":[{"action":"replace","path":"blocks.0.o","op":"zero","bindings":[]}]}
    result = build(params,ctx,False)
    assert result["validated"] and result["quality"]=="unevaluated"
    assert result["parent"] and result["max_logit_change"]>0
