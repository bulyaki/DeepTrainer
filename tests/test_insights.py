import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from deeptrainer.common import canonical, fixture, tiny
from deeptrainer.inference import forward
from deeptrainer.insights import _patterns, explore


@pytest.fixture
def ctx():
    return SimpleNamespace(memory=1 << 30, check=lambda: None, progress=lambda *_: None)


def test_prompt_measurements_match_reference_and_weight_intervention(ctx):
    case = fixture("TINY")
    refs = case["expected_float64"]
    ids = case["ids"]
    result = explore(dict(ids=ids, ablate=[1, 0]), ctx)
    assert result["labels"] == ["1", "3", "7"]
    assert result["ablate"] == [1, 0]
    assert len(result["layers"]) == 2
    for i, layer in enumerate(result["layers"]):
        np.testing.assert_allclose(layer["attention"], refs[f"blocks.{i}.attention"], atol=1e-6)
        assert layer["explained"] == pytest.approx(1.)
        coords = np.array(layer["points"])
        out = np.array(refs[f"blocks.{i}.output"])
        np.testing.assert_allclose(np.linalg.norm(coords - coords[0], axis=1),
                                   np.linalg.norm(out - out[0], axis=1), atol=1e-6)
    delta = np.array(refs["blocks.1.output"]) - refs["blocks.0.output"]
    np.testing.assert_allclose(result["layers"][1]["change"], np.sqrt(np.mean(delta**2, axis=1)), atol=1e-6)
    # Independently eliminate the first head's contribution in the output projection.
    cfg, weights = tiny()
    weights["blocks.1.o"][:cfg["head_width"]] = 0
    muted = forward(weights, torch.tensor([ids]), cfg)[0].double().softmax(-1)
    expected = torch.tensor(refs["logits"], dtype=torch.float64).softmax(-1)
    for row, base, edited in zip(result["predictions"], expected, muted, strict=True):
        assert [choice["id"] for choice in row["top"]] == base.argsort(descending=True)[:5].tolist()
        assert [choice["p"] for choice in row["top"]] == pytest.approx(base.topk(5).values.tolist(), abs=1e-6)
        assert row["entropy"] == pytest.approx(float(-(base * base.log2()).sum()), abs=1e-6)
        assert row["ablated_p"] == pytest.approx(float(edited[base.argmax()]), abs=1e-7)
    assert any(abs(row["top"][0]["p"] - row["ablated_p"]) > 1e-5 for row in result["predictions"])


def test_clusters_neighbors_and_degenerate_data(ctx):
    data = np.array([[0., 0.], [1., 2.], [10., 20.], [1., 2.], [-1., -2.]])
    patterns = _patterns(data)
    assert patterns["nearest"][0] is None
    assert patterns["nearest"][2]["cosine"] == pytest.approx(1.)
    assert patterns["nearest"][4]["cosine"] == pytest.approx(-1.)
    assert patterns["clusters"][1] == patterns["clusters"][3] != patterns["clusters"][2]
    assert _patterns(data) == patterns
    layer = explore(dict(ids=[0]), ctx)["layers"][0]
    assert layer["points"] == [[0., 0.]] and layer["nearest"] == [None] and layer["explained"] == 0
    assert _patterns(np.zeros((5, 4)))["clusters"] == [0] * 5


def test_invalid_measurements(ctx):
    for params in (dict(ids=[]), dict(ids=[0]*25), dict(ids=[16]), dict(text="hello"),
                   dict(ids=[1], text="bad"), dict(ids=[1], revision="wrong"),
                   dict(ids=[0], ablate=[0, -1]), dict(ids=[0], ablate=[2, 0])):
        with pytest.raises(ValueError):
            explore(params, ctx)
    ctx.memory = 6000
    with pytest.raises(ValueError, match="resource_exhausted"):
        explore(dict(ids=[1, 3, 7]), ctx)


def test_real_prompt_reaches_last_head_and_fits_inline(ctx):
    root = Path(os.environ.get("DEEPTRAINER_REAL_ROOT", Path(os.environ.get("DEEPTRAINER_BUILD_DIR", ".")) / "real"))
    path = root / "143000"
    if not (path / "model.safetensors").is_file():
        pytest.skip("Pinned checkpoint absent")
    result = explore(dict(model=str(path), text=" cat" * 24, ablate=[5, 7]), ctx)
    assert result["labels"] == [" cat"] * 24
    assert len(canonical(result)) <= 512 * 1024
    assert len(result["layers"]) == 6
    attention = np.array(result["layers"][-1]["attention"])
    assert attention.shape == (8, 24, 24)
    assert not np.triu(attention, 1).any()
    np.testing.assert_allclose(attention.sum(axis=2), 1, atol=1e-5)
    assert any(abs(row["top"][0]["p"] - row["ablated_p"]) > 1e-6 for row in result["predictions"])
