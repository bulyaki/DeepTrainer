from itertools import combinations
from pathlib import Path
from types import SimpleNamespace
import json
import os

import pytest
import torch

from deeptrainer import models, pipeline
from deeptrainer.common import tiny, atomic_json, guard
from deeptrainer.inference import forward


@pytest.fixture
def ctx(tmp_path):
    return SimpleNamespace(memory=1 << 30, disk=1 << 30, work=tmp_path,
                           check=lambda: None, progress=lambda *_: None)


def test_capacity_and_explicit_cut_boundaries(ctx):
    maximum = (1 << 64) - 1
    assert guard(maximum, maximum) == maximum
    for size in (-1, maximum + 1):
        with pytest.raises(ValueError, match="resource_exhausted"):
            guard(size, maximum)
    with pytest.raises(OverflowError):
        pipeline._partition([maximum, 1], 2, ctx)
    info = models.inspect_model()
    for cut in (0, -1, True, info["config"]["layers"], 1 << 64):
        with pytest.raises(ValueError, match="Inconsistent placement cuts"):
            pipeline.placed_plan(info, [cut], 1, ctx)


def test_minimax_matches_exhaustive_uneven_layers(ctx):
    for weights in ([200, 5, 1, 60, 99, 245], [3, 2, 1, 12, 2, 3, 8], [1]*8):
        n = len(weights)
        def peak(cuts):
            return max(sum(weights[a:b]) for a,b in zip([0]+list(cuts),list(cuts)+[n]))
        for count in range(2,n+1):
            selected = pipeline._partition(weights,count,ctx)
            assert len(selected)==count-1 and sorted(set(selected))==selected
            assert 0<selected[0]<=selected[-1]<n
            assert peak(selected)==min(map(peak,combinations(range(1,n),count-1)))


@pytest.mark.parametrize("source", ["builtin", "sharded", "untied"])
def test_tiny_handoff_and_integrity(ctx,source):
    if source=="builtin":
        path = ""
    elif source=="sharded":
        path = str(models.write_tiny(ctx.work/"input"))
    else:
        from safetensors.torch import save_file
        cfg,weights = tiny()
        cfg["tied_output"] = None
        weights["output"] = weights["tokens"].flip(0)
        path = str(ctx.work/"input")
        atomic_json(Path(path)/"config.json", cfg)
        save_file(weights,str(Path(path)/"model.safetensors"))
    info = models.import_model({"model":path},ctx)
    split = pipeline.plan(info,2,3,ctx)
    assert split["cuts"]==[1]
    assert split["payload"]==96 and split["messages"]==1
    assert split["overlap_bytes"]==(0 if source=="untied" else 16*8*4)
    assert sum(s["bytes"] for s in split["stages"])==info["parameters"]*4+split["overlap_bytes"]
    manifest = ctx.work/pipeline.export(info,split,ctx)
    cfg,w = models.load_model(path)
    for ids in ([1],[1,3,7],[4,2,8,5]):
        torch.testing.assert_close(pipeline.execute(manifest,ids,ctx),
                                   forward(w,torch.tensor([ids]),cfg),rtol=0,atol=0)
    doc = json.loads(manifest.read_bytes())
    second = manifest.parent/doc["stages"][1]["file"]
    with second.open("r+b") as stream:
        stream.seek(-1,2)
        value = stream.read(1)[0]
        stream.seek(-1,2)
        stream.write(bytes([value^1]))
    with pytest.raises(ValueError,match="checksum"):
        pipeline.execute(manifest,[1],ctx)


def test_invalid_pipeline_rejected_before_publication(ctx):
    info = models.inspect_model()
    for nodes,tokens in ((1,2),(3,1),(2,0),(2,33)):
        with pytest.raises(ValueError):
            pipeline.plan(info,nodes,tokens,ctx)
    split = pipeline.plan(info,2,1,ctx)
    with pytest.raises(ValueError,match="revision"):
        pipeline.export(info,dict(split,revision="other"),ctx)
    with pytest.raises(ValueError,match="Inconsistent"):
        pipeline.export(info,dict(split,cuts=[0]),ctx)
    ctx.disk=1
    with pytest.raises(ValueError,match="resource_exhausted"):
        pipeline.export(info,split,ctx)
    assert not (ctx.work/"pipeline").exists()


def test_pythia_export(ctx):
    path = Path(os.environ["DEEPTRAINER_BUILD_DIR"])/"real"/"143000"
    if not (path/"model.safetensors").is_file():
        pytest.skip("No local checkpoint")
    info = models.import_model({"model":str(path)},ctx)
    ids = [1,3,7,16,25]
    split = pipeline.plan(info,3,len(ids),ctx)
    assert split["cuts"]==[1,5] and split["overlap_bytes"]==0
    assert sum(s["bytes"] for s in split["stages"])==info["parameters"]*4
    assert split["payload"]==len(ids)*512*4*2 and split["messages"]==2
    assert all(alt["peak_bytes"]>split["peak_bytes"] for alt in split["alternatives"])
    manifest = ctx.work/pipeline.export(info,split,ctx)
    # The full FP32 model exceeds this replay budget but no stage does.
    ctx.memory=128 << 20
    actual = pipeline.execute(manifest,ids,ctx)
    cfg,weights = models.load_model(str(path))
    torch.testing.assert_close(actual,forward(weights,torch.tensor([ids]),cfg),rtol=0,atol=0)
