"""Visible context, deterministic continuation, independent validation and reimport."""
import base64
from types import SimpleNamespace

import pytest
import torch
from PySide6.QtWidgets import QApplication

from deeptrainer import ijepa, jepa, jepa_train as training, jepa_train_ui
from deeptrainer.training import _read


def _ctx(root):
    root.mkdir()
    updates = []
    return SimpleNamespace(memory=128 << 20, disk=64 << 20, check=lambda:None, work=root,
                           progress=lambda f,s: updates.append(f), updates=updates)


def test_mask_isolation_and_teacher_gradient(tmp_path):
    ctx = _ctx(tmp_path / "context")
    cfg = ijepa._config("")[0]
    _, block, _ = ijepa._source("", cfg, ctx)
    student = {"layernorm."+k:v.clone().requires_grad_() for k,v in block("layernorm.").items()}
    teacher = {k:v.detach().clone().requires_grad_() for k,v in student.items()}
    params = training._init_predictor(64, 48, 7)
    for value in params.values():
        value.requires_grad_(True)
    pixels = torch.zeros(1, 3, 64, 64)
    loss, x = training._loss(pixels, [0, 1], cfg, block, student, teacher, params, ctx.check)
    loss.backward()
    assert all(t.grad is None for t in teacher.values())
    assert all(t.grad is not None and t.grad.norm() > 0 for t in [*student.values(), *params.values()])
    altered = pixels.clone()
    altered[:, :, :8, :16] = 1.
    other, y = training._loss(altered, [0, 1], cfg, block, student, teacher, params, ctx.check)
    torch.testing.assert_close(x, y, atol=0, rtol=0)
    assert loss.item() != other.item()


def test_exact_resume_reimport_and_controls(tmp_path):
    uninterrupted, partial, resumed = (_ctx(tmp_path / k) for k in ("full", "partial", "resumed"))
    options = dict(max_steps=4, train_layers=4, lr=.002)
    full = training.train(options, uninterrupted)
    first = training.train(dict(options, max_steps=2), partial)
    saved = str(partial.work / first["checkpoint"])
    continued = training.train(dict(options, resume=saved), resumed)
    assert full["history"] == continued["history"]
    assert continued["resumed_from"] == 2
    assert full["history"][0]["encoder_gradient"] > 0 and full["history"][0]["ema_delta"] > 0
    assert full["frozen_parameters"] == 0 and full["validation_loss"] >= 0
    assert resumed.updates == sorted(resumed.updates)
    states = [_read(ctx.work / case["checkpoint"], ctx)[1] for ctx,case in
              ((uninterrupted, full), (resumed, continued))]
    assert any(k.startswith("teacher.") for k in states[0])
    assert any(k.startswith("m:predictor.") for k in states[0])
    for key, tensor in states[0].items():
        torch.testing.assert_close(tensor, states[1][key], atol=0, rtol=0)
    image = torch.randn(1, 3, 64, 64, generator=torch.Generator().manual_seed(3))
    trained = resumed.work / continued["model"]
    actual = ijepa.encode(trained, image, resumed)
    original = ijepa.encode("", image, resumed)
    assert not torch.equal(original["states"][-1], actual["states"][-1])
    lab = jepa.analyze(dict(checkpoint=str(trained), family="ijepa"), resumed)
    assert 0 <= lab["mean_error"] <= 2 and lab["revision"] == actual["revision"]
    assert sum(d is not None for d in lab["prediction_error"]) == len(lab["masked"])
    # Fine-tune the exported model in another run. A frozen block must survive
    # unchanged while the student adapts and the supplied predictor is reused.
    other = _ctx(tmp_path / "tune")
    fine = training.train({"checkpoint":str(trained), "max_steps":1, "lr":1e-5}, other)
    assert fine["source_revision"] == actual["revision"] and fine["frozen_parameters"] > 0
    tuned = ijepa.encode(other.work / fine["model"], image, other)
    assert torch.equal(tuned["states"][1], actual["states"][1])
    assert not torch.equal(tuned["states"][-1], actual["states"][-1])
    params = _read(other.work/fine["checkpoint"], other)[1]
    assert (params["predictor.key"]-states[0]["predictor.key"]).abs().max() < 2e-5
    assert ijepa.encode(trained, image, resumed)["revision"] == actual["revision"]
    with pytest.raises(ValueError, match="Resume"):
        training.train(dict(options, resume=saved, seed=53), _ctx(tmp_path / "invalid"))
    with (trained / "predictor.safetensors").open("ab") as handle:
        handle.write(b"x")
    with pytest.raises(ValueError, match="predictor digest"):
        ijepa.encode(trained, image, resumed, masked=(2, 3))
    app = QApplication.instance() or QApplication([])
    view = jepa_train_ui.Plot()
    view.resize(680, 485)
    view.load(continued)
    view.show()
    app.processEvents()
    assert not view.grab().isNull()
    assert view.control(jepa_train_ui.control_example())["in_current_run"] is False
    assert view.control({"metric":"diversity", "step":4})["value"] == continued["history"][-1]["diversity"]
    with pytest.raises(ValueError):
        view.control({"step":0})
    view.close()


def test_disjoint_validation_and_limits(tmp_path):
    a, b = _ctx(tmp_path/"first"), _ctx(tmp_path/"other")
    _, imgs = jepa._frames([], 3, 64, a)
    paths = []
    for i,data in enumerate(imgs):
        f = tmp_path / f"frame{i}.png"
        f.write_bytes(base64.b64decode(data))
        paths.append(str(f))
    common = dict(images=paths[:1], train_layers=1, max_steps=1, optimizer="sgd")
    with pytest.raises(ValueError, match="overlap"):
        training.train(dict(common, validation=paths[:1]), a)
    first = training.train(dict(common, validation=[paths[1]]), a)
    other = training.train(dict(common, validation=[paths[2]]), b)
    assert first["loss"] == other["loss"]
    assert first["validation_loss"] != other["validation_loss"]
    assert first["plan_id"] != other["plan_id"]
    first_weights = _read(a.work/first["checkpoint"], a)[1]
    other_weights = _read(b.work/other["checkpoint"], b)[1]
    for k, value in first_weights.items():
        assert torch.equal(value, other_weights[k])
    tiny = _ctx(tmp_path/"limited")
    tiny.disk = 50
    with pytest.raises(ValueError, match="resource_exhausted"):
        training.train({"max_steps":1}, tiny)
    assert not list(tiny.work.iterdir())
    with pytest.raises(ValueError, match="mask_ratio"):
        training.train({"mask_ratio": 1}, tiny)
