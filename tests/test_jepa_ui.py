"""Linked navigation, mask re-runs, and asynchronous JEPA job controls."""
import os
os.environ.setdefault("QT_QPA_PLATFORM","offscreen")

import pytest
from PySide6.QtCore import QByteArray, QBuffer, QIODevice, Qt
from PySide6.QtGui import QImage
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from deeptrainer.desktop import style
from deeptrainer.jepa_ui import JepaDialog, MODES


def measurement(video=True):
    frames = []
    for color in (["#555555","#777777"] if video else ["#555555"]):
        photo = QImage(32,32,QImage.Format.Format_RGB32)
        photo.fill(color)
        data = QByteArray()
        stream = QBuffer(data)
        stream.open(QIODevice.OpenModeFlag.WriteOnly)
        assert photo.save(stream,"PNG")
        frames.append(bytes(data.toBase64()).decode("ascii"))
    n = len(frames)*4
    layers = []
    for layer in range(3):
        values = [float(i)/n for i in range(n)]
        layers.append(dict(layer=layer, norm=values, attention=values, rollout=values,
                           drift=values, similarity=values, context_shift=[None]+values[1:],
                           pca=[[i,50,105] for i in range(n)], clusters=[i%3 for i in range(n)],
                           effective_rank=2.,cka_final=.8,mean_drift=.3*layer))
    return dict(family="vjepa2" if video else "ijepa", name="Fixture", revision="abcd", parameters=11,
                demo=True, grid=[len(frames),2,2], frames=frames, masked=[0], anchor=1, layers=layers,
                cka=[[1,.7,.8],[.7,1,.9],[.8,.9,1]], temporal=[0,.5][:len(frames)],
                prediction_error=[.25]+[None]*(n-1) if video else None,
                mean_error=.25 if video else None, notes=[])


@pytest.fixture
def ui():
    app = QApplication.instance() or QApplication([])
    style(app)
    sent, stopped = [], []
    d = JepaDialog(None,lambda params:sent.append(params) or "active",stopped.append)
    d.show()
    app.processEvents()
    yield d, sent, stopped
    d.close()


def test_job_progress_cancel_and_previous_results(ui):
    d,sent,stopped = ui
    d.configure(dict(family="vjepa2", images=["1.png","2.png"],masked=[3],anchor=5))
    d.run.click()
    assert sent[0]["masked"]==[3] and sent[0]["images"]==["1.png","2.png"]
    d.update_job(dict(id="other",state="succeeded",result=measurement()))
    assert d.jid=="active" and not d.run.isEnabled() and d.data is None
    d.update_job(dict(id="active",state="running",fraction=.51,message="Encoding"))
    assert "Encoding" in d.status.text() and d.progress.value()==510
    d.stop.click()
    d.update_job(dict(id="active",state="cancelled"))
    assert d.run.isEnabled() and stopped==["active"]
    d.run.click()
    d.update_job(dict(id="active",state="succeeded",result=measurement()))
    d.set_view(mode="prediction_error")
    assert d.maps.values[0]==.25 and d.maps.values[1] is None
    d.configure(dict(family="ijepa"))
    d.display(measurement(False))
    with pytest.raises(ValueError):
        d.set_view(mode="prediction_error")
    assert not d.transport.isVisible() and d.frame.value()==0


def test_linked_patch_coordinates_and_capture(ui):
    d,sent,_ = ui
    d.configure(dict(family="vjepa2"))
    report = measurement()
    d.display(report)
    QApplication.processEvents()
    for key in MODES:
        state=d.set_view(mode=key,layer=1,patch=7,opacity=70)
        assert state["frame"]==1 and state["layer"]==1 and state["opacity"]==70
        assert not QImage.fromData(d.capture()).isNull()
    with pytest.raises(ValueError):
        d.set_view(frame=0,patch=7)
    assert state==d.view_state()
    d.last.click()
    assert d.params()["masked"]==[4,5,6,7]
    d.targets.click()
    a,b=d.maps.maps
    QTest.mouseClick(d.maps,Qt.MouseButton.LeftButton,pos=(a.topLeft()*.75+a.bottomRight()*.25).toPoint())
    QTest.mouseClick(d.maps,Qt.MouseButton.LeftButton,pos=(b.topLeft()*.25+b.bottomRight()*.75).toPoint())
    assert report["anchor"]==1 and report["masked"]==[0]
    d.run.click()
    assert sent[-1]["anchor"]==4 and sent[-1]["masked"]==[7]


def test_trend_identity_deltas_and_mask_disclosure():
    import csv
    from deeptrainer.jepa_trend import trend,csv_text
    a,b = measurement(),measurement()
    a["input_sha256"]=b["input_sha256"]="aa"
    b["layers"][1]["effective_rank"]=3.4
    b["layers"][1]["context_shift"]=[.4]*6+[None,None]
    b["masked"]=[6,7]
    b["mean_error"]=.75
    summary=trend({"one":a,"two":b},1)
    assert summary["rows"][1]["delta"]["effective_rank"]==pytest.approx(1.4)
    assert summary["rows"][1]["delta"]["mean_error"]==pytest.approx(.5)
    assert summary["rows"][1]["context_shift"]==pytest.approx(.4)
    assert summary["rows"][1]["mask_changed"]
    records=list(csv.DictReader(csv_text(summary).splitlines()))
    assert records[1]["mask_changed"]=="True" and records[1]["layer"]=="1"
    b["input_sha256"]="bb"
    with pytest.raises(ValueError,match="RGB input"):
        trend({"one":a,"two":b})


def test_scan_compare_reorder_and_reopen(ui):
    from types import SimpleNamespace
    from PySide6.QtWidgets import QWidget
    from deeptrainer.jepa_trend import TrendDialog
    reports = {k:dict(measurement(),input_sha256=d,revision=k) for k,d in
               [("early","xx"),("unrelated","yy"),("middle","xx"),("late","xx")]}
    source = SimpleNamespace(jobs={k:dict(operation="jepa_analyze",state="succeeded") for k in reports},
                             result=reports.__getitem__)
    window=QWidget()
    window.project=source
    opened=[]
    window.show_job=opened.append
    lab=JepaDialog(window,None,None)
    lab.display(reports["late"])
    dlg=TrendDialog(lab)
    dlg.show()
    for _ in range(75):
        if dlg.summary:
            break
        QTest.qWait(15)
    assert [r["job"] for r in dlg.summary["rows"]]==["early","middle","late"]
    dlg.jobs.item(0,0).setCheckState(Qt.CheckState.Unchecked)
    dlg.depth.setValue(1)
    assert dlg.summary["layer"]==1
    assert [r["job"] for r in dlg.summary["rows"]]==["middle","late"]
    dlg.chart.picked.emit(1)
    dlg.open_run.click()
    assert opened==["late"]
    window.deleteLater()
