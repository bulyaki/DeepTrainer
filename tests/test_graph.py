import os
os.environ.setdefault("QT_QPA_PLATFORM","offscreen")

import pytest
from PySide6.QtWidgets import QApplication, QLabel
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest

from deeptrainer.canvas import Canvas
from deeptrainer.graph import decoder
from deeptrainer.models import inspect_model


@pytest.fixture
def canvas():
    app = QApplication.instance() or QApplication([])
    viewer = Canvas()
    viewer.resize(730,640)
    viewer.show()
    viewer.load_model(inspect_model())
    app.processEvents()
    yield viewer
    viewer.close()
    app.processEvents()


def test_S03_T01_hierarchy(canvas):
    assert canvas.select("blocks.1.q")
    n = canvas.nodes
    for target, sources in {"scores":["q","k"],"attention":["scores"],"head_output":["attention","v"],
                            "concat":["head_output"], "o":["concat"],"residual":["input","o"],
                            "output":["residual","down"]}.items():
        assert n["blocks.1."+target]["inputs"] == ["blocks.1."+key for key in sources]
    QApplication.processEvents()
    canvas.toggle()
    assert "blocks.1.q" not in canvas.indices
    canvas.toggle()
    assert canvas.path == "blocks.1.q"
    canvas.apply_edit({"action":"duplicate_block","index":1})
    assert "blocks.2" in canvas.indices
    canvas.undo()
    assert "blocks.2" not in canvas.indices
    canvas.redo()
    dispatched = []
    canvas.submit.connect(lambda op, params: dispatched.append((op,params)))
    canvas.dispatch("export_variant")
    assert dispatched[0][1]["edits"] == [{"action":"duplicate_block","index":1}]


def test_S03_T02_topology(canvas):
    parallel = decoder(dict(canvas.info["config"],parallel=True))
    assert parallel["blocks.0.norm2"]["inputs"] == ["blocks.0.input"]
    assert canvas.nodes["blocks.0.norm2"]["inputs"] == ["blocks.0.residual"]
    assert parallel["blocks.0.output"]["inputs"] == ["blocks.0.input","blocks.0.o","blocks.0.down"]
    assert parallel["logits"]["bindings"] == parallel["tokens"]["bindings"] == ["tokens"]


def test_S03_T03_port(canvas):
    assert canvas.select("blocks.0.q")
    assert "[1, 2, 3, 4]" in canvas.details.toPlainText()
    assert "blocks.0.scores" in canvas.details.toPlainText()
    assert canvas.select("tokens")
    assert "[16, 8]" in canvas.details.toPlainText()
    selected = []
    canvas.tensorSelected.connect(selected.append)
    canvas.open_tensor.click()
    assert selected == ["tokens"]


def test_S03_T04_keyboard(canvas):
    canvas.search.setText("blocks.1")
    QTest.keyClick(canvas.search,Qt.Key.Key_Return)
    canvas.bookmark()
    canvas.select("blocks.1.head.0")
    canvas.zoom(1.4)
    state = canvas.save_view()
    other = Canvas()
    other.load_model(canvas.info)
    other.restore_view(state)
    assert other.path=="blocks.1.head.0" and other.card.zoom==1.4
    other.back()
    assert other.path=="blocks.1" and other.bookmarks==["blocks.1"]


def test_S03_T05_stale(canvas):
    canvas.select("blocks.0.q")
    old = canvas.save_view()
    canvas.load_model(dict(canvas.info, revision="different"))
    canvas.restore_view(old)
    assert "Unresolved" in canvas.crumb.text()
    assert canvas.path!="blocks.0.q"
    canvas.load_model(inspect_model())
    assert canvas.path=="blocks.0.q"
    assert not canvas.select("deleted.path")
    assert "Unresolved" in canvas.crumb.text()


def test_S03_T06_large(canvas):
    canvas.load_model({"revision":"large", "fixture":"LARGE"})
    assert len(canvas.nodes)==10000 and len(canvas.indices)==100
    assert canvas.select("blocks.70.op88")
    QApplication.processEvents()
    assert len(canvas.indices)==200
    assert canvas.list.indexAt(canvas.list.rect().center()).isValid()
    assert not canvas.list.findChildren(QLabel)
    canvas.load_model({"revision":"unknown","config":{"family":"opaque"}})
    assert list(canvas.nodes)==["opaque"] and "No architecture mapping" in canvas.details.toPlainText()
