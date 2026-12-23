"""Measured profiler and two-client trace checks. No external endpoint is used."""
import json
import os
from types import SimpleNamespace
import pytest

os.environ.setdefault("QT_QPA_PLATFORM","offscreen")
from PySide6.QtWidgets import QApplication
from deeptrainer import device_trace as trace, fleet
from deeptrainer.device_trace_ui import Plot
from deeptrainer.worker import Cancelled


@pytest.fixture
def ctx(tmp_path):
    return SimpleNamespace(work=tmp_path,check=lambda:None,memory=1<<30,disk=1<<30,progress=lambda *_:None)


def test_overlapping_import_and_invalid_records(ctx):
    path = ctx.work/"recording.json"
    rows = [{"ph":"X","ts":3000,"dur":4000,"pid":0,"tid":3,"cat":"kernel","name":"matmul",
             "args":{"device":0,"stream":3,"private":"sensitive"}},
            {"ph":"B","ts":1000,"pid":8,"tid":2,"name":"operator","cat":"cpu_op"},
            {"ph":"X","ts":2200,"dur":800,"pid":0,"tid":1,"cat":"gpu_memcpy",
             "name":"Memcpy HtoD","args":{"bytes":42,"stream":1}},
            {"ph":"E","ts":4000,"pid":8,"tid":2}]
    path.write_text(json.dumps(dict(displayTimeUnit="ms",traceEvents=rows)))
    params = dict(source="chrome",trace_file=str(path))
    r = trace.device_trace(params,ctx)
    assert r["duration_ms"] == r["covered_ms"] == 6
    assert r["summed_ms"] == pytest.approx(7.8)
    assert r["kernels"] == 1 and r["kernel_covered_ms"] == 4
    assert len({e["lane"] for e in r["events"]}) == 3
    assert r["events"][1]["kind"]=="transfer" and r["events"][1]["bytes"]==42
    assert "sensitive" not in json.dumps(r)
    for invalid in ([rows[-1]], [rows[1]], [dict(rows[0],ts=float("nan"))],
                    [dict(rows[0],dur=-1)], [], {"traceEvents":"bad"}):
        path.write_text(json.dumps(invalid))
        with pytest.raises(ValueError):
            trace.device_trace(params,ctx)
    ctx.memory = 4
    with pytest.raises(ValueError,match="resource_exhausted"):
        trace.device_trace(params,ctx)


def test_cpu_profiler_and_explicit_device(ctx,monkeypatch):
    import torch
    result = trace.device_trace({"source":"cpu","steps":1},ctx)
    assert result["generated"]==[7] and result["kernel_covered_ms"] is None
    assert result["summed_ms"] > result["covered_ms"] > 0
    assert any(e["kind"]=="cpu" and e["name"].startswith("aten::") for e in result["events"])
    monkeypatch.setattr(torch.cuda,"is_available",lambda:False)
    with pytest.raises(ValueError,match="CUDA unavailable"):
        trace.device_trace({"source":"cuda"},ctx)


def test_measured_relay_and_replay(ctx,monkeypatch):
    replies = []
    real = fleet.infer
    def measured(*args,**kwargs):
        result = real(*args,**kwargs)
        replies.append(result)
        return result
    monkeypatch.setattr(fleet,"infer",measured)
    result = trace.device_trace({"source":"pipeline","steps":3},ctx)
    assert result["generated"]==[7,4,8]
    assert result["requests"]==len(result["events"])==6 and result["complete"]
    assert len({m["machine"] for m in replies[0]["stages"]})==2
    for index, event in enumerate(result["events"]):
        measurement = replies[index//2]["stages"][index%2]
        assert event["duration_ms"]==measurement["elapsed_ms"]
        assert event["compute_ms"]==measurement["ms"]
        assert event["step"]==index//2+1 and event["stage"]==index%2+1
        for field in ("input_bytes","output_bytes"):
            assert event[field]==measurement[field]
        assert event["encoded_bytes"]==measurement["input_base64_bytes"]+measurement["output_base64_bytes"]
    recording = ctx.work/"recording.json"
    recording.write_text(json.dumps(result))
    replay = dict(source="recording",trace_file=str(recording))
    assert trace.device_trace(replay,ctx)["events"]==result["events"]
    recording.write_text(json.dumps(dict(result,events=result["events"][:-1])))
    with pytest.raises(ValueError,match="Incomplete"):
        trace.device_trace(replay,ctx)
    assert result["peak_bytes"]==224 and result["tensor_bytes"]==960
    assert result["covered_ms"]<=result["duration_ms"]
    assert not {"ids","logits","token","endpoints","fingerprint"} & result.keys()
    assert not list(ctx.work.rglob("*.pem"))
    app = QApplication.instance() or QApplication([])
    view = Plot()
    view.resize(960,635)
    view.load(result)
    view.show()
    app.processEvents()
    assert not view.grab().isNull()
    selected = view.control({"event":3,"zoom":4})
    assert selected["stage"]==2 and selected["step"]==2
    chosen = result["events"][3]
    assert selected["seek_ms"] == pytest.approx(chosen["start_ms"]+chosen["duration_ms"]/2)
    assert view.control({"filter":"Stage 2"})["visible"]==3
    assert view.control({"filter":"unknown"})["event"] is None
    assert view.control({"filter":"","seek_ms":0,"playing":True,"speed":2})["playing"]
    view.tick -= result["duration_ms"]/1000+1
    view._advance()
    assert not view.control({})["playing"]
    assert view.control({})["seek_ms"]==result["duration_ms"]
    assert view.control({"playing":True})["seek_ms"]==0
    assert not view.control({"playing":False})["playing"]
    for settings in ({"zoom":0},{"event":6},{"event":-1},{"speed":float("nan")},{"seek_ms":-1}):
        with pytest.raises(ValueError):
            view.control(settings)
    view.close()


def test_partial_or_cancelled_pipeline_never_published(ctx,monkeypatch):
    def incomplete(*args,**kwargs):
        return dict(deployment="wrong",logits=[[.2,.9]])
    monkeypatch.setattr(fleet,"infer",incomplete)
    with pytest.raises(ValueError,match="incomplete"):
        trace.device_trace({"source":"pipeline"},ctx)
    def cancel():
        raise Cancelled
    ctx.check = cancel
    with pytest.raises(Cancelled):
        trace.device_trace({"source":"pipeline"},ctx)


def test_sensitive_pairing_remains_on_host_for_service_and_desktop(ctx,monkeypatch):
    import time
    from PySide6.QtCore import QSettings
    from PySide6.QtWidgets import QWidget
    from deeptrainer import fleet_ui, models, pipeline, research_controls
    from deeptrainer.common import file_sha
    from tests.test_network_host import client

    class Studio(QWidget):
        def __init__(self):
            super().__init__()
            self.reports = []
        def open_studio(self,key):
            assert key=="device_trace"
            return SimpleNamespace(display_external=self.reports.append)

    app = QApplication.instance() or QApplication([])
    parent = Studio()
    settings = QSettings(str(ctx.work/"trace.ini"),QSettings.Format.IniFormat)
    monkeypatch.setattr(fleet_ui,"QSettings",lambda *_:settings)
    w = fleet_ui.FleetWindow(parent)
    ctl = research_controls.Services()
    info = models.inspect_model()
    path = ctx.work/pipeline.export(info,pipeline.plan(info,2,3,ctx),ctx)
    try:
        with client(ctx.work/"one") as a,client(ctx.work/"two") as b:
            args = dict(manifest=str(path),endpoints=[a,b],deployment=file_sha(path),ids=[1,3,7],steps=2)
            fleet.deploy(args["endpoints"],path)
            assert "fleet.trace" in research_controls.catalog()
            with pytest.raises(ValueError):
                ctl.run("fleet.trace",dict(args,deployment="f"*64))
            assert [s["requests"] for s in fleet.status([a,b])]==[0,0]
            result = ctl.run("fleet.trace",args)
            assert result["generated"]==[7,4] and result["requests"]==4
            assert args["ids"]==[1,3,7]
            w.show()
            w.set_manifest(path)
            for i,ep in enumerate([a,b]):
                for j,k in enumerate(["url","fingerprint","token"]):
                    w.clients.cellWidget(i,j).setText(ep[k])
            w.count.setValue(2)
            w.trace.click()
            assert w.busy and w.cancel_button.isEnabled()
            timeout = time.monotonic()+10
            while w.busy:
                app.processEvents()
                time.sleep(.005)
                assert time.monotonic()<timeout
            assert parent.reports[0]["generated"]==[7,4]
            assert [s["requests"] for s in fleet.status([a,b])]==[4,4]
            encoded = json.dumps([result,parent.reports])
            for ep in [a,b]:
                for k in ["url","fingerprint","token"]:
                    assert ep[k] not in encoded
    finally:
        ctl.close()
        w.close()
        parent.close()
