"""Opt-in desktop view actions on live measured and revision-bound results."""
import base64
from concurrent.futures import ThreadPoolExecutor
import json

from PySide6.QtGui import QImage
from PySide6.QtWidgets import QApplication
import pytest

from deeptrainer.research_views import catalog, run
from tests.test_desktop import job, window


def capture(w, surface, jid):
    QApplication.processEvents()
    result = run(w, "view_capture", {"surface": surface, "job": jid})
    data = base64.b64decode(result["png"], validate=True)
    image = QImage.fromData(data, "PNG")
    assert image.width() == result["width"] > 10 and image.height() == result["height"] > 10
    return data


def test_measurements_and_capture_are_scoped(window):
    w = window
    model = w.current
    assert "view_capture" in catalog()
    assert "prompt" not in json.dumps(run(w, "view_state", {}))
    before = set(w.project.jobs)
    with pytest.raises(ValueError, match="completed"):
        run(w, "view_explore", {"mode": "attention"})
    assert set(w.project.jobs) == before
    first = capture(w, "map", model)
    run(w, "view_camera", {"yaw": 1.2, "zoom": 1.1})
    assert first != capture(w, "map", model)
    jid = w.submit("explore", {"model": "", "ids": [1, 3, 7, 2], "sweep": True})
    job(w, jid)
    run(w, "view_job", {"job": jid})
    with pytest.raises(ValueError, match="matching"):
        capture(w, "map", model)
    modes = ("attention", "changes", "similarity", "effects", "flow", "lens")
    images = set()
    for mode in modes:
        state = run(w, "view_explore", {"mode": mode, "layer": 1, "token": 2, "head": 1})
        assert (state["mode"], state["layer"], state["token"], state["head"]) == (mode, 1, 2, 1)
        images.add(capture(w, "chart", jid))
    assert len(images) == len(modes)
    run(w, "view_save", {"name": "Depth"})
    run(w, "view_explore", {"mode": "map", "stage": 1})
    restored = run(w, "view_restore", {"name": "Depth"})
    assert restored["mode"] == "lens" and restored["token"] == 2
    for surface, identifier in (("chart", model), ("host", jid), ("window", jid), ("prompt", jid)):
        with pytest.raises(ValueError, match="matching"):
            capture(w, surface, identifier)
    with ThreadPoolExecutor(max_workers=1) as pool:
        with pytest.raises(RuntimeError, match="thread"):
            pool.submit(run, w, "view_panel", {"panel": "network"}).result()


def test_workbench_charts_and_dialogs(window):
    w = window
    model = w.current
    run(w, "view_layout", {"controls": False, "history": True, "units": "MiB"})
    assert w.units == "MiB" and w.right.isHidden()
    run(w, "view_operation", {"operation": "infer"})
    assert w.operation.currentData() == "infer"
    run(w, "view_graph", {"path": "blocks.0.q", "zoom": .8, "action": "bookmark"})
    assert w.canvas.bookmarks == ["blocks.0.q"]
    capture(w, "graph", model)
    run(w, "view_design", {"job": model, "edit": {"action": "disable", "path": "blocks.0.q"}})
    assert w.canvas.nodes["blocks.0.q"]["disabled"]
    run(w, "view_design", {"job": model, "action": "undo"})
    assert not w.canvas.nodes["blocks.0.q"].get("disabled")
    jid = w.tensor("blocks.0.q")
    job(w, jid)
    run(w, "view_job", {"job": jid})
    run(w, "view_matrix", {"panel": "tensor", "mode": "line", "limits": [-2, 2]})
    capture(w, "tensor", jid)
    rejected = [("view_layout", {"history": 1}), ("view_graph", {"zoom": float("nan")}),
                ("view_panel", {"panel": "host", "start": True}), ("view_panel", {"panel": "close"}),
                ("view_job", {"job": "external"}), ("view_save", {"name": "Autosave"})]
    for name, params in rejected:
        with pytest.raises(ValueError):
            run(w, name, params)
    jid = w.submit("split_model", {"model": "", "nodes": 2, "profile": False})
    job(w, jid)
    run(w, "view_job", {"job": jid})
    run(w, "view_split", {"job": jid, "index": 1})
    assert w.planner.diagram.candidate["id"] == "sync"
    capture(w, "split", jid)
    for panel in ("split", "network", "host", "installer"):
        run(w, "view_panel", {"panel": panel})
        assert QApplication.activeModalWidget() is None
    assert not w.fleet.busy and w._install_view.isVisible() and w.host_window.isVisible()
