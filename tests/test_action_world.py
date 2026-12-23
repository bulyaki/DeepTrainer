"""Action planning, masked temporal attention, and replay controls."""
import json
import math
from types import SimpleNamespace

import pytest
import torch

from deeptrainer import ac_weights, action_world


def _context():
    progress = []
    return SimpleNamespace(memory=2 << 30, check=lambda: None, reported=progress,
                           progress=lambda f, _: progress.append(f))


def test_learned_transition_reaches_goal_and_replays():
    ctx = _context()
    p = dict(start=[.3, .25], goal=[.5, .75], horizon=2, samples=2, seed=827,
             actions=[[[.1, .25], [.1, .25]], [[.1, .25], [-.1, -.25]]])
    report = action_world.run(p, ctx)
    assert report == json.loads(json.dumps(action_world.run(p, _context()), allow_nan=False))
    assert report["winner"] == 1 and report["cost"] < 1e-12
    assert report["model"]["validation_mae"] < 1e-12
    assert ctx.reported == sorted(ctx.reported) and ctx.reported[-1] == 1
    rows = report["candidates"]
    assert rows[0]["terminal"] == pytest.approx(.35)
    assert rows[1]["steps"][1] == rows[2]["steps"][1]
    assert rows[1]["steps"][2]["latent_sha256"] != rows[2]["steps"][2]["latent_sha256"]
    # Varying the scoring target may change the winner but never a fixed rollout.
    new = action_world.run(dict(p, goal=p["start"]), _context())
    assert new["winner"] == 0
    for before, after in zip(rows, new["candidates"], strict=True):
        assert [s["latent_sha256"] for s in before["steps"]] == [s["latent_sha256"] for s in after["steps"]]
    assert action_world.run(dict(p, seed=828), _context())["candidates"][-1]["actions"] != rows[-1]["actions"]


def test_invalid_interventions_and_checkpoint_boundaries(tmp_path):
    for settings in (dict(horizon=0), dict(observation="missing"), dict(actions=[[1,2]]),
                     dict(actions=[[[0,0,0]]], horizon=1), dict(start=[.1, float("nan")]),
                     dict(observations=[]), dict(samples=999), dict(horizon=True)):
        with pytest.raises(ValueError):
            action_world.run(settings, _context())
    from safetensors.torch import save_file
    save_file({"predictor.action_encoder.weight":torch.ones(7, 7)}, tmp_path/"model.safetensors")
    with pytest.raises(ValueError, match="prepared"):
        ac_weights.Checkpoint(tmp_path, _context(), 1)


def test_causal_frames_and_special_token_coordinates():
    # Within-frame attention is bidirectional and a future frame cannot leak into earlier outputs.
    rot, mask = ac_weights._positions(2, 2, 64, 2)
    assert mask[:6,:6].all() and not mask[:6,6:].any() and mask[6:].all()
    rng = torch.Generator().manual_seed(27)
    x = torch.randn(1, 2, 12, 64, generator=rng)
    rotated = rot(x)
    torch.testing.assert_close(rotated[:, :, :3], x[:, :, :3])
    torch.testing.assert_close(rotated[:, :, 6:8, 20:], x[:, :, 6:8, 20:])
    assert not torch.allclose(rotated[:, :, 6, :20], x[:, :, 6, :20])
    attention = torch.nn.functional.scaled_dot_product_attention
    y = attention(rotated, rotated, x, attn_mask=mask)
    x[:, :, 6:] += 20
    z = attention(rot(x), rot(x), x, attn_mask=mask)
    torch.testing.assert_close(y[:, :, :6], z[:, :, :6])
    assert not torch.allclose(y[:, :, 6:], z[:, :, 6:])
    pose = action_world._pose_step(torch.tensor([.4, .2, .3, math.pi/2, 0., 0., .9]),
                                   torch.tensor([.05, 0., 0., 0., 0., math.pi/2, .4]))
    torch.testing.assert_close(pose, torch.tensor([.45, .2, .3, math.pi/2, 0., math.pi/2, 1.]))


def test_plot_inspects_and_replays():
    from PySide6.QtWidgets import QApplication
    from deeptrainer.action_world_ui import Plot
    app = QApplication.instance() or QApplication([])
    plot = Plot()
    plot.load(action_world.run({}, _context()))
    plot.resize(810, 570)
    plot.show()
    app.processEvents()
    assert not plot.grab().isNull()
    assert plot.control(dict(sequence=0, step=2))["action"] == [0.,0.]
    assert plot.control(dict(sequence=1, step=4))["measurement"]["cost"] < 1e-12
    with pytest.raises(ValueError):
        plot.control(dict(step=-1))
    plot.control(dict(replay=True))
    assert plot.timer.isActive() and plot.state["step"] == 0
    plot._advance()
    assert plot.state["step"] == 1
    plot.close()
    assert not plot.timer.isActive()
