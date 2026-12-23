import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from deeptrainer import models, specialists
from deeptrainer.inference import forward


@pytest.fixture
def ctx(tmp_path):
    return SimpleNamespace(memory=1 << 30, disk=1 << 30, work=tmp_path,
                           check=lambda: None, progress=lambda *_: None)


def test_planted_groups_and_dependency_accounting(ctx):
    # Two groups use opposite heads and different pairs of neurons.
    rows = np.array([[.9, .1, .5, .4, .1, 0], [.1, .9, 0, .1, .4, .5],
                     [.8, .2, .5, .4, .1, 0], [.2, .8, 0, .1, .4, .5]])[:, None, :]
    groups = specialists._groups(rows, 2, ctx)
    assert groups == [[0, 2], [1, 3]]
    demand = np.stack([rows[g].sum(axis=0) for g in groups])
    owners, machines, missing, deps = specialists._assign(demand, 2, 0, ctx)
    assert owners == [{"heads": [0, 1], "neurons": [0, 0, 1, 1]}]
    assert machines[1] == [dict(heads=[1], neurons=[2, 3])]
    assert missing == pytest.approx(.125)
    np.testing.assert_allclose(deps, [[0, .125], [.125, 0]])
    _, machines, missing, _ = specialists._assign(demand, 2, 50, ctx)
    assert machines[0] == [dict(heads=[0], neurons=[0, 1, 2])]
    assert missing == pytest.approx(.075)


def masked(config, weights, ids, machine):
    """Reference using full weights and masking, with no slicing of QKV or biases."""
    def mute(name, value):
        if name.endswith((".head_output", ".hidden")):
            layer = int(name.split(".")[1])
            result = torch.zeros_like(value)
            if name.endswith(".head_output"):
                keep = machine[layer]["heads"]
                result[:, keep] = value[:, keep]
            else:
                keep = machine[layer]["neurons"]
                result[:, :, keep] = value[:, :, keep]
            return result
    return forward(weights, torch.tensor([ids]), config, mute)


@pytest.mark.parametrize("real", [False, True])
def test_compact_decoders_match_independent_masked_reference(real, ctx):
    path = ""
    if real:
        path = Path(os.environ["DEEPTRAINER_BUILD_DIR"]) / "real" / "143000"
        if not (path / "model.safetensors").is_file():
            pytest.skip("Pinned checkpoint absent")
    info = models.import_model({"model": str(path)}, ctx)
    calibration = [[1, 3], [2, 5]]
    validation = [[5, 2], [3, 1]]
    candidates = specialists.analyze(info, calibration, validation, 2, 50, ctx)
    base, extra = candidates
    assert base["routes"] == extra["routes"] == [1, 0] and base["covered"]
    assert base["missing"] > extra["missing"] > 0
    assert base["sizes"][0] < extra["sizes"][0] < 4 * info["parameters"]
    cfg, weights = models.load_model(path)
    precise = {key:value.double() for key,value in weights.items()}
    for result in candidates:
        doc = json.loads((ctx.work/result["assignment_file"]).read_bytes())
        distances = []
        matches = 0
        for ids, route in zip(validation, result["routes"], strict=True):
            machine = doc["machines"][route]
            slim, subset = specialists._compact(cfg, weights, machine, ctx)
            assert sum(w.numel()*4 for w in subset.values()) == result["sizes"][route]
            assert slim["head_width"] == cfg["head_width"]
            compact = forward(subset, torch.tensor([ids]), slim)
            expected = masked(cfg, weights, ids, machine)
            torch.testing.assert_close(compact, expected, atol=1e-4, rtol=1e-4)
            # Different matrix widths can round differently before softmax. Check
            # the slicing identity independently with high precision as well.
            slim64, subset64 = specialists._compact(cfg, precise, machine, ctx)
            direct64 = forward(subset64, torch.tensor([ids]), slim64)
            masked64 = masked(cfg, precise, ids, machine)
            torch.testing.assert_close(direct64, masked64, atol=1e-8, rtol=1e-10)
            del subset64
            full = forward(weights, torch.tensor([ids]), cfg)[0, -1].double().softmax(-1)
            reduced = compact[0, -1].double().softmax(-1)
            distances.append(float((full - reduced).abs().sum()) / 2)
            matches += int(full.argmax() == reduced.argmax())
        assert result["max_tv"] == pytest.approx(max(distances), abs=1e-5)
        assert result["matches"] == matches


def test_uncovered_machine_and_invalid_splits(ctx):
    info = models.inspect_model()
    first = [[1], [2]]
    second = [[1, 1], [1, 1, 1]]
    result, = specialists.analyze(info, first, second, 2, 0, ctx)
    assert result["routes"] == [0, 0] and not result["covered"]
    for validation, nodes, overlap in ((first, 2, 0), ([[3], [3]], 2, 0), (second, 3, 0),
                                      ([[16], [3]], 2, 0), (second, 2, 91)):
        with pytest.raises(ValueError):
            specialists.analyze(info, first, validation, nodes, overlap, ctx)
    with pytest.raises(ValueError, match="revision"):
        specialists.analyze(dict(info, revision="changed"), first, second, 2, 0, ctx)
    ctx.memory = 5792
    with pytest.raises(ValueError, match="resource_exhausted"):
        specialists.analyze(info, first, second, 2, 0, ctx)
