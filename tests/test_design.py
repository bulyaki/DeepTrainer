import json

import pytest
import torch

from deeptrainer.common import fixture, tiny
from deeptrainer.design import Design, Operator

IDS = torch.tensor([[1,3,7]])


def test_S12_T01_history():
    cfg, weights = tiny()
    original = weights["blocks.1.q"].clone()
    d = Design(cfg, "original")
    old = d.revision
    d.edit({"action":"duplicate_block", "index":1})
    assert d.config["layers"] == 3 and d.revision != old
    d.undo()
    assert d.revision == old and torch.equal(original,weights["blocks.1.q"])
    d.redo()
    assert d.nodes["final_norm"]["inputs"] == ["blocks.2.output"]


def test_S12_T02_primitives():
    cfg, weights = tiny()
    d = Design(cfg)
    assert d.nodes["blocks.0.attention"]["shape"]==[1,2,3,3]
    logits = d.run(weights,IDS,1<<20)
    expected = torch.tensor(fixture("TINY")["expected_float64"]["logits"])
    torch.testing.assert_close(logits[0], expected,atol=1e-5,rtol=1e-5)


def test_S12_T03_bad_shape():
    cfg, weights = tiny()
    with pytest.raises(ValueError,match="blocks.0.q"):
        Design(dict(cfg,heads=3))
    d = Design(cfg)
    d.edit({"action":"connect","path":"blocks.0.output","inputs":["blocks.0.hidden","blocks.0.input"]})
    with pytest.raises(ValueError,match="blocks.0.output.*residual"):
        d.run(weights,IDS,1<<20)
    d.undo()
    d.edit({"action":"connect","path":"blocks.0.input","inputs":["blocks.0.output"]})
    with pytest.raises(ValueError, match="cycle.*blocks.0.input"):
        d.run(weights,IDS,1<<20)


def test_S12_T04_alias():
    d = Design(tiny()[0])
    for mode in ("linked","independent","copy"):
        d.edit({"action":"duplicate","path":"blocks.0.q","target":mode,"policy":mode})
    assert d.uses("blocks.0.q") == ["blocks.0.q","linked"]
    assert d.nodes["independent"]["bindings"] == ["independent"]
    assert d.policy["copy"]["source"] == "blocks.0.q"
    with pytest.raises(ValueError,match="blocks.0.q.*linked"):
        d.edit({"action":"resize_parameter","path":"blocks.0.q","shape":[8,4]})
    assert d.layout["blocks.0.q"] == [8,8]


def test_S12_T05_extension():
    cfg, weights = tiny()
    d = Design(cfg)
    d.edit({"action":"replace","path":"blocks.0.attention","op":"temperature",
            "attrs":{"scale":2}})
    d.registry["temperature",1] = Operator(lambda shapes, attrs:shapes[0],
                                         lambda xs,w,a:(xs[0]*a["scale"]).softmax(-1))
    assert d.capabilities()["forward"] and not d.capabilities()["training"]
    assert torch.isfinite(d.run(weights,IDS,1<<20)).all()
    restored = Design.restore(json.loads(json.dumps(d.record())))
    assert restored.revision==d.revision and not restored.capabilities()["forward"]
    assert restored.nodes["blocks.0.attention"]["attrs"]=={"scale":2}


def test_S12_T06_dry_run():
    cfg, weights = tiny()
    d = Design(cfg)
    d.edit({"action":"replace","path":"blocks.0.o","op":"reshape","attrs":{"shape":[999]}})
    with pytest.raises(ValueError,match="blocks.0.o"):
        d.run(weights,IDS,1<<20)
    d.undo()
    d.edit({"action":"replace","path":"blocks.0.o","op":"bad"})
    d.registry["bad",1] = Operator(lambda s,a:s[0],lambda xs,w,a:xs[0]*float("nan"))
    with pytest.raises(ValueError,match="blocks.0.o: nonfinite"):
        d.run(weights,IDS,1<<20)
    d.undo()
    assert torch.isfinite(d.run(weights,IDS,1<<20)).all()
