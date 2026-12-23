import copy
import math
from types import SimpleNamespace

from deeptrainer import comparison as c
from deeptrainer.common import fixture
from deeptrainer.models import inspect_model


CTX = SimpleNamespace(memory=1 << 24, check=lambda: None)


def test_S11_T01():
    a = inspect_model()
    b = copy.deepcopy(a)
    b["aliases"] = {}
    b["config"].update(layers=3, tied_output=None)
    b["tensors"]["output"] = b["tensors"]["tokens"].copy()
    for k, v in a["tensors"].items():
        if k.startswith("blocks.1."):
            b["tensors"][k.replace("blocks.1.", "blocks.2.")] = v.copy()
    b["parameters"] = sum(t["elements"] for t in b["tensors"].values())
    b["revision"] = "variant"
    report = c.structure(a, b)
    assert report["aliases"]["output"] == ["tokens", None]
    assert report["parameter_delta"] == 128 + 528 and "blocks.2.q" in report["operations"]["added"]


def test_S11_T02():
    params = dict(left=[1, 0], right=[0, 1], logits=True, left_vocab="a", right_vocab="b")
    report = c.compare_arrays(params, CTX)
    assert report["l2"] == math.sqrt(2) and report["cosine"] == 0 and report["kl_nats"] is None
    assert c.compare_arrays(dict(params, left=[0, 0]), CTX)["cosine"] is None
    assert c.compare_arrays(dict(params, left_vocab="b"), CTX)["kl_nats"] > 0


def test_S11_T03():
    left = dict(id="case", text="Guitar:", target=" 3", ids=[1], target_ids=[3], tokenizer="a", score=-1)
    right = dict(left, target_ids=[2, 3], tokenizer="b", score=-1.5)
    result = c.behavior({"left": [left], "right": [right]}, CTX)
    assert result["paired"]["mean"] == -.5 and not result["rows"][0]["token_aligned"]
    assert "summed natural log" in result["convention"]


def test_S11_T04():
    track = c.Timeline(reversed(fixture("SERIES")))
    assert list(track.points) == [0, 10, 20, 30, 40] and track.points[30]["missing"]
    stale = track.select(10)
    live = track.select(40)
    assert stale.is_set() and track.accept(live, 40) and not track.accept(stale, 10)
    assert track.selected == track.value == 40


def test_S11_T05():
    report = c.timeline({}, CTX)
    assert report["unknown"] == [30] and report["drops"] == [{"last_above": 20, "observed": 40}]
    assert report["crossings"] == [{"lower_exclusive": 0, "upper_inclusive": 10,
                                    "observations": [10, 20], "confirmed": 20}]


def test_S11_T06():
    import numpy as np
    x = np.array([[1, 2]])
    w = np.diag([3, 4])
    o = np.array([[1], [-1]])
    assert np.array_equal(x @ w @ o, x @ w[:, ::-1] @ o[::-1])
    result = c.compare_arrays({"left": w, "right": w[:, ::-1], "alignment": {
        "method": "permutation", "reference": "planted", "uncertainty": 0, "axis": 1, "order": [1, 0]}}, CTX)
    assert result["raw_l2"] > 0 and result["l2"] == 0 and w[0, 0] == 3


def test_S11_T04_real_checkpoints():
    import json
    import os
    from pathlib import Path
    import pytest
    root = Path(os.environ.get("DEEPTRAINER_REAL_ROOT", Path(os.environ.get("DEEPTRAINER_BUILD_DIR", ".")) / "real"))
    if not all((root / str(step) / "model.safetensors").is_file() for step in (141000, 142000, 143000)):
        pytest.skip("Three local Pythia checkpoints required")
    reference = json.loads(Path(__file__).with_name("checkpoints.json").read_text(encoding="utf-8"))
    records = [dict(entry, model=str(root / str(entry["step"]))) for entry in reference]
    for item in records:
        result = c.timeline({"records": records[::-1], "stride": 1000, "selected": item["step"]},
                            SimpleNamespace(memory=1 << 30, check=lambda: None, progress=lambda *_: None))
        assert result["checkpoint"]["revision"] == item["revision"]
        assert result["points"] == records and not result["unknown"]
