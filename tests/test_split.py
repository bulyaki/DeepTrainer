import json
from types import SimpleNamespace

import pytest
from deeptrainer import split,models


@pytest.fixture
def ctx(tmp_path):
    return SimpleNamespace(work=tmp_path,memory=2**30,disk=2**30,check=lambda:None,progress=lambda *_:None)


def test_planner_compares_link_totals_coverage_and_capacity(ctx):
    report = split.split_model({"export":True,"tokens":7,"mbps":10,"latency_ms":2,"max_tv":0},ctx)
    p,s,a,b = report["candidates"]
    assert report["recommended"]=="pipeline"
    assert p["link_ms"]==pytest.approx(2+7*8*4*.008/10)
    assert s["messages"]==8 and s["payload"]==8*p["payload"]
    assert sum(s["sizes"])==5792+s["shared"]
    assert s["sizes"]==a["sizes"]
    assert b["missing"]<=a["missing"] and b["extra"]>a["extra"]
    assert b["max_tv"]>0 and b["grade"]!="Within sample limit"
    assert len(b["dependencies"])==2 and len(b["routes"])==8
    assert json.loads((ctx.work/report["manifest"]).read_bytes())["revision"]==report["revision"]
    assert json.loads((ctx.work/"split.json").read_bytes())==report


def test_structure_only_no_profile_or_weight_load(ctx,monkeypatch):
    def fail(*args):
        pytest.fail("Unexpected measurement")
    monkeypatch.setattr(split.specialists,"analyze",fail)
    monkeypatch.setattr(models,"load_model",fail)
    r = split.split_model(dict(profile=False,memory_mib=.001),ctx)
    assert r["recommended"] is None and all(not c["fits"] for c in r["candidates"])
    with pytest.raises(ValueError,match="budget"):
        split.split_model(dict(profile=False,memory_mib=.001,export=True),ctx)
    for bad in (dict(nodes=3),dict(mbps=0),dict(overlap=91),dict(revision="changed")):
        with pytest.raises(ValueError):
            split.split_model(bad,ctx)


# Selected specifically to exercise the export gate. Generalization is checked
# separately on fresh prompts which must include both acceptance and rejection.
CHECKS = ["2 12", "15 12", "4 7", "8 7"]


def test_sweep_export_reopen_and_checked_fallback(ctx):
    import torch
    from deeptrainer.inference import forward
    report = split.split_model(dict(validation=CHECKS,sweep=True,compact="route-50"),ctx)
    routed = report["candidates"][2:]
    assert [c["overlap"] for c in routed] == [0,25,50,75,90]
    assert len({c["validation_id"] for c in routed}) == 1
    assert all(a["missing"] >= b["missing"] for a,b in zip(routed,routed[1:]))
    saved = report["compact"]
    assert all(s["matches"] == s["count"] == 2 and s["max_tv"]<.05 for s in saved["route_stats"])
    spec = dict(path=str(ctx.work/saved["manifest"]), digest=saved["digest"])
    cfg,weights = models.load_model()
    for text,expected in (("6 12","compact"),("1 1","exact fallback"),("1 2","exact fallback")):
        ids = list(map(int,text.split()))
        result = split.split_model(dict(probe=dict(spec,prompt=text)),ctx)
        base = forward(weights,torch.tensor([ids]),cfg)[0,-1].double().softmax(-1)
        assert result["decision"] == expected
        assert result["token"] == int(base.argmax())
        if expected=="exact fallback":
            assert result["p"] == float(base.max())
        if text=="1 2":
            assert result["compact_id"] == result["exact_id"] and result["tv"] > .05
        if text=="1 1":
            assert result["compact_id"] != result["exact_id"]
    with pytest.raises(ValueError,match="changed"):
        split.split_model(dict(probe=dict(spec,prompt="4 7",digest="wrong")),ctx)
    # A compact file changed in place cannot silently produce a new result.
    file = ctx.work/"compact"/"decoder-02.safetensors"
    with file.open("ab") as f:
        f.write(b"bad")
    with pytest.raises(ValueError,match="changed"):
        split.split_model(dict(probe=dict(spec,prompt="4 7")),ctx)


@pytest.mark.parametrize("params",[
    dict(calibration=["1","2"],validation=["1 1","1 1 1"],max_tv=1),
    dict(validation=CHECKS,max_tv=0),
    dict(validation=CHECKS,memory_mib=.003),
    dict(validation=["1 1","4 7"],max_tv=1),
])
def test_compact_refuses_uncovered_drift_capacity_or_wrong_answer(ctx,params):
    report = split.split_model(dict(params,compact="route-50"),ctx)
    assert report["compact"] is None and "refused" in report["fallback"]
    assert report["recommended"] in ("pipeline",None)
    assert not (ctx.work/"compact").exists()


def test_split_dialog_routes_saved_probe_and_restores_export(ctx):
    from PySide6.QtWidgets import QApplication
    from deeptrainer.split_ui import SplitWindow
    app = QApplication.instance() or QApplication([])
    w = SplitWindow()
    w.load(models.inspect_model())
    jobs = []
    def run(params):
        uid = str(len(jobs))
        work = ctx.work/uid
        work.mkdir()
        w.started(uid)
        result = split.split_model(params,SimpleNamespace(**{**vars(ctx),"work":work}))
        job = dict(id=uid,state="succeeded",params=params,result=result)
        jobs.append(job)
        w.finish(job,work)
    w.submit.connect(run)
    w.show()
    try:
        w.sweep.setChecked(True)
        w.test.setPlainText("\n".join(CHECKS))
        w.compare.click()
        app.processEvents()
        assert w.grid.rowCount()==7
        w.grid.selectRow(4)
        assert w.compact.isVisible() and w.compact.isEnabled()
        w.compact.click()
        assert w.preview.isVisible() and w.saved
        w.prompt.setText("1 1")
        w.run_saved.click()
        assert "Exact fallback" in w.hint.text() and w.job_id=="1"
        w.prompt.setText("6 12")
        w.run_saved.click()
        assert "Compact" in w.hint.text() and w.open.isEnabled()
        w.test.clear()
        assert not w.saved and not w.preview.isVisible()
        w.finish(jobs[1],ctx.work/"1")
        assert w.preview.isVisible() and w.grid.rowCount()==7
    finally:
        w.close()
