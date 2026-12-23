from pathlib import Path
from types import SimpleNamespace
import os

import pytest
import torch
from PySide6.QtCore import Qt, QTimer
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QTableWidget

from deeptrainer.explorer import Explorer
from deeptrainer.inference import forward
from deeptrainer.insights import explore
from deeptrainer.lens import readings
from deeptrainer.models import inspect_model, load_model


@pytest.fixture
def ctx():
    return SimpleNamespace(memory=1 << 30, check=lambda: None, progress=lambda *_: None)


@pytest.mark.parametrize("family", ["tiny", "pythia"])
def test_logit_lens_matches_model_with_later_blocks_bypassed(ctx, family):
    path = ""
    if family == "pythia":
        root = Path(os.environ.get("DEEPTRAINER_REAL_ROOT", Path(os.environ.get("DEEPTRAINER_BUILD_DIR", ".")) / "real"))
        if not (root / "143000" / "model.safetensors").is_file():
            pytest.skip("Pinned checkpoint absent")
        path = str(root / "143000")
    cfg, weights = load_model(path)
    ids = [1, 3, 7]
    result = explore(dict(model=path, ids=ids), ctx)
    # Bypass all later blocks to yield the actual model readout at each depth.
    for index, layer in enumerate(result["layers"]):
        captured = {}
        def bypass(name, tensor):
            if name == f"blocks.{index}.output":
                captured["at_depth"] = tensor
            if name == f"blocks.{len(result['layers'])-1}.output":
                return captured["at_depth"]
        scores = forward(weights, torch.tensor([ids]), cfg, bypass)[0].double().softmax(-1)
        for row, expected, pred in zip(layer["lens"], scores, result["predictions"], strict=True):
            assert row["id"] == int(expected.argmax())
            assert row["p"] == pytest.approx(float(expected.max()), abs=1e-9)
            assert row["candidates"] == pytest.approx([float(expected[t["id"]]) for t in pred["top"]], abs=1e-9)
    assert result["effects"] == []


def test_head_comparison_independent_forward_drift_and_reversal(ctx):
    ids = [1, 3, 7]
    data = explore(dict(ids=ids, sweep=True), ctx)
    cfg, original = load_model("")
    baseline = forward(original, torch.tensor([ids]), cfg)[0].double().softmax(-1)
    assert len(data["effects"]) == cfg["heads"] * cfg["layers"]
    for cell in data["effects"]:
        weights = original.copy()
        key = f"blocks.{cell['layer']}.o"
        weights[key] = original[key].clone()
        start = cell["head"] * cfg["head_width"]
        weights[key][start:start+cfg["head_width"]] = 0
        scores = forward(weights, torch.tensor([ids]), cfg)[0].double().softmax(-1)
        assert cell["winner"] == scores.argmax(-1).tolist()
        assert cell["p"] == pytest.approx(scores.gather(1,baseline.argmax(-1, keepdim=True)).flatten().tolist())
        assert cell["tv"] == pytest.approx(((scores-baseline).abs().sum(-1)/2).tolist(), abs=1e-7)
    assert explore(dict(ids=ids), ctx)["predictions"] == data["predictions"]
    with pytest.raises(ValueError, match="single head"):
        explore(dict(ids=ids, ablate=[0,0], sweep=True), ctx)


def test_interactive_charts_follow_token_layer_and_head(ctx):
    app = QApplication.instance() or QApplication([])
    e = Explorer()
    e.load(inspect_model("", ctx))
    runs = []
    def run(params):
        runs.append(params)
        e.measured(dict(id=len(runs), params=params, result=explore(params, ctx)))
    e.analyze.connect(run)
    e.resize(1150, 760)
    e.show()
    try:
        e.prompt.setText("1 3 7 3 9 5 3 7")
        e.switch(e.modes.index("flow"))
        app.processEvents()
        e.grab()
        assert len(e.chart.hits) == 6
        _, rows = readings("flow", e.data, 0, 0, 7)
        assert len(rows) == 8 and sum(float(row[-1]) for row in rows) == pytest.approx(100, abs=.001)
        QTest.keyClick(e.chart, Qt.Key.Key_Left)
        assert e.position.currentIndex() == 6
        e.switch(e.modes.index("lens"))
        e.grab()
        assert len(e.chart.hits) == 2
        QTest.keyClick(e.chart, Qt.Key.Key_Right)
        assert e.layer.currentIndex() == 1
        e.switch(e.modes.index("effects"))
        e.grab()
        assert len(e.chart.hits) == 4 and not e.effect.isVisible()
        QTest.mouseClick(e.chart, Qt.MouseButton.LeftButton, pos=e.chart.hits[1][0].center().toPoint())
        assert e.layer.currentIndex() == 0 and e.head.currentIndex() == 1
        e.sweep.click()
        assert runs[-1]["sweep"] and e.effect.isVisible() and "variation" in e.effect.text()
        inspected = []
        def inspect():
            d = app.activeModalWidget()
            table = d.findChild(QTableWidget)
            inspected.append((table.rowCount(), table.item(1,3).text(), table.currentRow()))
            d.reject()
        QTimer.singleShot(0, inspect)
        e.values.click()
        assert inspected == [(4, f"{100*e.data['effects'][1]['p'][6]:.8g}", 1)]
        e.baseline.click()
        assert not e.effect.isVisible() and not e.data["effects"]
        assert e.position.currentIndex() == 6 and e.data["ablate"] is None
        # A saved recording made before the new measurements can still be displayed.
        e.data.pop("effects")
        e.switch(e.modes.index("lens"))
        assert "older analysis" in e.story.text()
        e.grab()
    finally:
        e.close()
