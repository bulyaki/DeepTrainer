import sys
from types import SimpleNamespace

import pytest
import torch

from deeptrainer import interpret_lab as lab
from deeptrainer.common import fixture, tiny
from deeptrainer.inference import forward
from deeptrainer.models import write_tiny


@pytest.fixture
def ctx():
    return SimpleNamespace(memory=1 << 30, check=lambda: None, progress=lambda *_: None)


def test_known_feature_and_replay_agree_with_golden_logits(ctx):
    case = fixture("TINY")
    reference = case["expected_float64"]
    result = lab.feature_study({}, ctx)
    assert result == lab.feature_study({}, ctx)
    assert result["inputs"]["clean"] == case["ids"]
    logits = reference["logits"][-1]
    assert result["clean"] == pytest.approx(logits[7] - logits[4], abs=1e-6)
    assert result["evaluations"] == len(result["trials"]) == 12
    assert result["identity_error"] == result["repeat_error"] == 0
    assert result["trials"][2]["score"] == result["corrupt"]
    assert result["trials"][-1]["score"] == result["clean"]
    row = result["features"][0]
    assert row["feature"] == 4
    assert row["clean"] == pytest.approx(reference["blocks.0.output"][-1][4], abs=1e-6)
    assert row["effect"] > 1.4
    assert row["recovery"] == pytest.approx(0.452181, abs=1e-5)
    assert row["ablation_effect"] < -0.09
    variation = [r["variation"] for r in result["features"]]
    assert variation == sorted(variation, reverse=True)


def test_last_mlp_ablation_matches_independent_projection_edit(ctx, tmp_path):
    source = write_tiny(tmp_path / "local")
    config, weights = tiny()
    params = dict(model=str(source), site="hidden", layer=1, features=[0, 1, 2, 3, 4, 5])
    study = lab.feature_study(params, ctx)
    row = max(study["features"], key=lambda r: abs(r["ablation_effect"]))
    assert abs(row["ablation_effect"]) > 1e-5
    # At the final MLP, earlier positions cannot influence the final token anymore.
    weights["blocks.1.down"][row["feature"]] = 0
    logits = forward(weights, torch.tensor([study["inputs"]["clean"]]), config)[0, -1]
    assert row["ablated"] == pytest.approx(float(logits[7] - logits[4]), abs=1e-6)
    assert lab.feature_study(params, ctx) == study


def test_zero_gap_is_undefined_and_ties_are_reproducible(ctx):
    params = dict(corrupt=[1, 3, 7], seed=48)
    result = lab.feature_study(params, ctx)
    assert result == lab.feature_study(params, ctx)
    assert result["gap"] == 0
    assert all(r["recovery"] is None and r["effect"] == r["variation"] == 0 for r in result["features"])


def test_bad_selections_fail_before_forward(ctx, monkeypatch):
    monkeypatch.setattr(lab, "forward", lambda *_: pytest.fail("unexpected forward"))
    for params in (dict(layer=2), dict(position=-2), dict(position=3), dict(corrupt=[1]),
                   dict(clean=[1, True, 4]), dict(foil=7), dict(features=[1, 1]), dict(features=[8]),
                   dict(budget=11), dict(top=9), dict(remote=True), dict(model="https://host/model"),
                   dict(backend="unrecognized"), dict(trust_remote_code=True)):
        with pytest.raises(ValueError):
            lab.feature_study(params, ctx)


def test_missing_backend_and_missed_hook_cannot_report_zero(ctx, monkeypatch):
    monkeypatch.setitem(sys.modules, "nnsight", None)
    with pytest.raises(ValueError, match="nnsight unavailable"):
        lab.feature_study(dict(backend="nnsight"), ctx)
    monkeypatch.setattr(lab, "forward", lambda w, ids, config, hook: forward(w, ids, config))
    with pytest.raises(ValueError, match="Expected one hit"):
        lab.feature_study({}, ctx)


@pytest.mark.parametrize("backend", ["transformer_lens", "nnsight"])
def test_local_framework_patch_and_ablation_match_native(ctx, backend):
    pytest.importorskip(backend)
    params = dict(features=[4, 1], budget=8)
    reference = lab.feature_study(params, ctx)
    result = lab.feature_study(dict(params, backend=backend), ctx)
    assert result["backend"] == backend and result["version"]
    assert result["features"] == reference["features"]
    assert result["trials"] == reference["trials"]
    assert result["identity_error"] == result["repeat_error"] == 0
