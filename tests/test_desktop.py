from pathlib import Path
import os
import time
import pytest
from PySide6.QtWidgets import QApplication
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest

from deeptrainer.desktop import Window,style
from deeptrainer.workspace import Project,TERMINAL
from deeptrainer.common import fixture


def until(window, condition, timeout=45):
    end = time.monotonic()+timeout
    while not condition():
        QApplication.processEvents()
        time.sleep(.01)
        assert time.monotonic() < end, (window.status.text(),window.project.reason)
    QApplication.processEvents()


def job(w, jid):
    assert jid, w.status.text()
    until(w,lambda:w.seen.get(jid) in TERMINAL)
    record = w.project.jobs[jid]
    assert record["state"]=="succeeded",record.get("error")
    return record["result"]


@pytest.fixture
def window(tmp_path):
    app = QApplication.instance() or QApplication([])
    style(app)
    w = Window(Project.create(tmp_path / "Portable é.deeptrainer","Research"))
    w.show()
    until(w, lambda: bool(w.info))
    assert not w.project.hello["unavailable"]
    yield w
    w.close()


def test_select_individual_checkpoint_and_sharded_folder(window, tmp_path, monkeypatch):
    from PySide6.QtWidgets import QFileDialog
    from safetensors.numpy import save_file
    import numpy as np
    from deeptrainer.models import write_tiny, inventory

    directory = tmp_path / "collection"
    directory.mkdir()
    selected = directory / "high noise.safetensors"
    save_file({"weight": np.ones((2, 3), dtype=np.float16)}, str(selected))
    (directory / "other.safetensors").write_bytes(b"unrelated")
    with pytest.raises(ValueError, match="found 2 SafeTensors files"):
        inventory(directory)
    choices = iter([str(selected), "", str(selected)])
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *_: (next(choices), ""))
    window.visual(True)
    imported = job(window, window.browse_model())
    assert imported["model"] == str(selected)
    assert set(imported["tensors"]) == {"weight"} and not imported["capabilities"]["run"]
    assert window.left.isVisible() and window.pages.currentWidget() is window.tabs
    assert job(window, window.tensor("weight"))["slice_shape"] == [2, 3]
    count = len(window.job_ids)
    assert window.browse_model() is None and len(window.job_ids) == count
    assert job(window, window.browse_model(True))["revision"] == imported["revision"]

    folder = write_tiny(tmp_path / "sharded")
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *_: str(folder))
    assert job(window, window.browse_model(directory=True))["capabilities"]["run"]
    monkeypatch.setattr(QFileDialog, "getOpenFileName",
                        lambda *_: (str(folder / "model.safetensors.index.json"), ""))
    assert job(window, window.browse_model(True))["capabilities"]["run"]


def test_S01_T02_P1(window):
    w = window
    p = w.project
    assert w.info["parameters"] == 1448 and w.info["bytes"] == 5792
    revision = w.info["revision"]
    w.canvas.select("blocks.1")
    w.store("Inspect")
    data = job(w,w.tensor("blocks.1.q"))
    assert data["slice_shape"] == [8,8]
    assert w.tensor_view.grid.rowCount()==8
    w.configure("infer")
    result = job(w,w.run())
    expected = fixture("TINY")["expected_float64"]["logits"]
    for actual, ref in zip(result["logits"],expected,strict=True):
        assert actual == pytest.approx(ref,abs=1e-5)
    assert w.prediction.grid.columnCount()==16
    w.toggle_units()
    w.store("Predict")
    w.configure("profile_forward")
    profile = job(w,w.run())
    assert profile
    if os.getenv("DEEPTRAINER_SCREEN"):
        w.tabs.setCurrentIndex(0)
        QApplication.processEvents()
        w.grab().save(os.environ["DEEPTRAINER_SCREEN"])
    w.detach()
    w.project = None
    w.resize(990,670)
    w.attach(Project.open(p.root))
    until(w,lambda:bool(w.project.hello))
    w.restore("Inspect")
    assert w.units == "B" and w.tabs.currentIndex()==0 and w.info["revision"]==revision
    w.restore("Predict")
    assert w.units == "MiB" and w.tabs.currentIndex()==2 and w.info["revision"]==revision
    assert all(action.shortcut().toString() for action in w.view_menu.actions())


def test_P2(window):
    w = window
    w.configure("debug")
    jid = w.run()
    until(w,lambda:w.seen.get(jid) in TERMINAL|{"paused"})
    assert w.resume_btn.isEnabled(),w.status.text()
    w.resume()
    traced = job(w,jid)
    assert traced["trace"]["frames"]
    w.configure("replay")
    assert job(w,w.run())["can_fork"]
    w.configure("route")
    assert job(w,w.run())
    w.configure("experiment")
    assert job(w,w.run())
    w.configure("timeline")
    assert job(w,w.run())


def test_S16_T01_channel_desktop(window):
    path = Path(os.environ["DEEPTRAINER_BUILD_DIR"])/"real"/"143000"
    if not path.is_dir():
        pytest.skip("No pinned model")
    w = window
    job(w,w.submit("import_model",{"model":str(path)}))
    w.configure("channel")
    w.scale(2)
    w.editor.setFocus()
    before = len(w.job_ids)
    QTest.keyClick(w.editor,Qt.Key.Key_Return,Qt.KeyboardModifier.ControlModifier)
    until(w, lambda:len(w.job_ids)>before,5)
    jid = w.job_ids[0]
    result = job(w,jid)
    from deeptrainer.sdk import Client
    sdk_job = Client(w.project).submit("channel",w.project.jobs[jid]["params"])
    second = job(w,sdk_job)
    assert w.project.jobs[jid]["digest"]==w.project.jobs[sdk_job]["digest"]
    assert result["observations"]==second["observations"]
    assert w.evidence.summary.rowCount()==2


def test_S01_T05_interaction(window):
    w = window
    jid = w.submit("delay", {"seconds":30})
    until(w,lambda:w.seen.get(jid)=="running")
    w.canvas.load_model(dict(revision="LARGE",fixture="LARGE",config={},tensors={}))
    w.canvas.select("blocks.70.op88")
    bar = w.canvas.list.verticalScrollBar()
    bar.setValue(0)
    QApplication.processEvents()
    bar.setValue(180)
    QApplication.processEvents()
    assert bar.value()>0 and w.project.jobs[jid]["state"]=="running"
    start = time.monotonic()
    w.cancel()
    until(w,lambda:w.seen.get(jid)=="cancelled",2)
    assert time.monotonic()-start<2


def test_explore_model_and_behavior(window):
    w,e = window,window.explorer
    assert e.isVisible() and not w.right.isVisible()
    assert len(e.scene.parts)==6
    assert e.scene.parts[0]["size"]==384
    assert e.scene.parts[-1]["bindings"]==["tokens","final_norm"]
    w.grab()
    poly = next(poly for poly,i,h in e.scene.hits if i==1 and h==1 and poly.boundingRect().height()>10)
    QTest.mouseClick(e.scene,Qt.MouseButton.LeftButton,pos=poly.boundingRect().center().toPoint())
    assert e.stage.currentIndex()==1 and e.head.currentIndex()==1
    yaw = e.scene.yaw
    QTest.keyClick(e.scene,Qt.Key.Key_Right)
    assert e.scene.yaw!=yaw
    e.home.click()
    assert e.scene.yaw==yaw
    e.prompt.setText("1 3 7")
    e.buttons.button(1).click()
    result = job(w,w.visual_job)
    assert e.data==result and e.position.currentIndex()==2
    assert e.chart.isVisible() and e.head.currentIndex()==1
    w.grab()
    assert len(e.chart.hits)==6
    QTest.mouseClick(e.chart,Qt.MouseButton.LeftButton,pos=e.chart.hits[1][0].center().toPoint())
    assert e.position.currentIndex()==1 and "POSITION 2" in e.ranking.text()
    e.turn_off.click()
    altered = job(w,w.visual_job)
    assert altered["ablate"]==[0,1] and e.position.currentIndex()==1 and e.effect.isVisible()
    assert e.data["predictions"][1]["top"]==result["predictions"][1]["top"]
    e.buttons.button(2).click()
    e.layer.setCurrentIndex(1)
    e.focus.click()
    w.grab()
    assert e.chart.hits and e.chart.focused and e.chart.layer==1
    w.store("Patterns")
    e.buttons.button(3).click()
    w.grab()
    assert len(e.chart.hits)==6
    e.buttons.button(0).click()
    assert e.stage.currentIndex()==3
    e.open.click()
    assert job(w,w.job_ids[0])["name"]=="blocks.1.q"
    assert w.tabs.isVisible() and w.right.isVisible()
    w.restore("Patterns")
    assert e.isVisible() and e.mode=="similarity" and e.layer.currentIndex()==1 and e.position.currentIndex()==1
    e.prompt.selectAll()
    QTest.keyClicks(e.prompt,"bad")
    e.run.click()
    assert e.data is None and e.message.isVisible() and not e.position.isVisible()
    e.prompt.setText("16")
    e.run.click()
    until(w,lambda: w.visual_job is None)
    assert e.message.isVisible() and e.run.isEnabled() and e.data is None


def test_explore_revision_and_reopen(window):
    w,e = window,window.explorer
    e.run.click()
    measured = job(w,w.visual_job)
    uid = e.jid
    path = w.project.root
    w.detach()
    w.project = None
    w.attach(Project.open(path))
    until(w,lambda:bool(w.project.hello))
    assert e.data==measured and e.isVisible() and not w.right.isVisible()
    real = Path(os.environ["DEEPTRAINER_BUILD_DIR"])/"real"/"143000"
    if real.is_dir():
        job(w,w.submit("import_model",{"model":str(real)}))
        assert e.data is None and len(e.scene.parts)==14 and e.text_mode
        e.buttons.button(1).click()
        result = job(w,w.visual_job)
        assert e.data==result and e.data["revision"]==w.info["revision"]
        w.show_job(uid)
        assert e.data==result
        e.layer.setCurrentIndex(5)
        e.head.setCurrentIndex(7)
        e.detail.click()
        assert w.canvas.path=="blocks.5.attention" and w.canvas.isVisible()


def test_split_planner_connected_to_current_model_and_controller(window):
    w = window
    w.open_planner()
    d = w.planner
    d.compare.click()
    result = job(w,d.job_id)
    assert d.grid.rowCount()==4 and d.pieces.rowCount()==2
    d.grid.selectRow(3)
    assert "Top guess" in d.description.text()
    d.opts["tokens"].setValue(6)
    assert not d.pair.isEnabled() and d.report is None
    d.compare.click()
    job(w,d.job_id)
    d.export.click()
    exported = job(w,d.job_id)
    assert exported["manifest"] and Path(d.manifest).is_file()
    d.pair.click()
    assert w.fleet.isVisible() and w.fleet.plan["revision"]==result["revision"]
    assert not w.fleet.monitor.isChecked()
    w.open_client()
    assert w.host_window.isVisible() and w.host_window.server is None
    assert d.isVisible()


def test_first_run_guide_and_explicit_sample(window, tmp_path, monkeypatch):
    from PySide6.QtCore import QSettings
    from PySide6.QtWidgets import QFileDialog
    from PySide6.QtGui import QAction
    from deeptrainer.onboarding import welcome
    from deeptrainer.models import write_tiny

    settings = QSettings(str(tmp_path / "first.ini"), QSettings.Format.IniFormat)
    before = list(window.project.jobs)
    welcome(window, settings)
    guide = window.guide
    assert guide.isVisible() and guide.sample.isEnabled()
    guide.reject()
    welcome(window, QSettings(settings.fileName(), QSettings.Format.IniFormat))
    assert not guide.isVisible()
    reopen = next(a for a in window.findChildren(QAction) if a.text()=="Getting started…")
    reopen.trigger()
    guide.sample.click()
    assert window.lab.isVisible() and window.lab.op == "library_plan"
    assert window.lab.params() == {
        "repo": "EleutherAI/pythia-70m", "revision": "de3e4e2d6cbb3b1a51f90fe153ea51fcd8c7c852",
        "entry": "model.safetensors", "authenticated": False}
    assert list(window.project.jobs) == before
    window.lab.close()
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *_: ("", ""))
    window.open_guide().local.click()
    assert list(window.project.jobs) == before
    folder = write_tiny(tmp_path / "local", split=False)
    source = str(Path(folder) / "model.safetensors")
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *_: (source, ""))
    window.open_guide().local.click()
    assert job(window, next(reversed(window.project.jobs)))["model"] == source
    window.open_guide().tiny.click()
    job(window, next(reversed(window.project.jobs)))
    assert not window.info.get("model") and window.info["parameters"] == 1448
    window.explorer.run.click()
    until(window, lambda: bool(window.explorer.data))
    window.explorer.buttons.button(1).click()
    assert window.explorer.mode == "attention" and len(window.explorer.data["layers"]) == 2
    assert all(j["operation"] in ("import_model","explore") for j in window.project.jobs.values())
