from __future__ import annotations

import json
import math

import pytest
import torch

from deeptrainer.jepa_metrics import layer_metrics


class _RecordingCtx:
    def __init__(self, fail_on: int | None = None) -> None:
        self.calls = 0
        self.fail_on = fail_on

    def check(self) -> None:
        self.calls += 1
        if self.fail_on is not None and self.calls == self.fail_on:
            raise RuntimeError("cancelled")


def _make_row_stochastic(n: int, seed: int) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed)
    a = torch.rand((n, n), generator=gen, dtype=torch.float32) + 0.05
    return a / a.sum(dim=-1, keepdim=True)


def test_contract_shapes_types_and_json_safety() -> None:
    gen = torch.Generator().manual_seed(7)
    grid = [2, 2, 2]
    n, d, num_blocks = 8, 16, 3
    masked = [1, 5]
    visible = [i for i in range(n) if i not in masked]

    states = [torch.randn((n, d), generator=gen) for _ in range(num_blocks + 1)]
    attention = [_make_row_stochastic(n, seed=10 + i) for i in range(num_blocks)]
    context = [
        states[i][visible] + 0.1 * torch.randn((len(visible), d), generator=gen)
        for i in range(num_blocks + 1)
    ]
    ctx = _RecordingCtx()

    res = layer_metrics(
        states=states,
        attention=attention,
        context=context,
        masked=masked,
        grid=grid,
        anchor=2,
        clusters=3,
        ctx=ctx,
    )

    assert ctx.calls == num_blocks + 1
    assert set(res.keys()) == {"layers", "cka", "temporal"}
    assert len(res["layers"]) == num_blocks + 1
    assert len(res["cka"]) == num_blocks + 1
    assert all(len(row) == num_blocks + 1 for row in res["cka"])
    assert len(res["temporal"]) == grid[0]
    assert res["temporal"][0] == 0.0

    expected_keys = {
        "layer",
        "norm",
        "attention",
        "rollout",
        "similarity",
        "drift",
        "context_shift",
        "pca",
        "clusters",
        "effective_rank",
        "cka_final",
        "mean_drift",
    }
    for idx, layer in enumerate(res["layers"]):
        assert set(layer.keys()) == expected_keys
        assert layer["layer"] == idx
        assert len(layer["norm"]) == n
        assert len(layer["attention"]) == n
        assert len(layer["rollout"]) == n
        assert len(layer["similarity"]) == n
        assert len(layer["drift"]) == n
        assert len(layer["context_shift"]) == n
        assert len(layer["pca"]) == n
        assert all(
            len(rgb) == 3 and all(isinstance(c, int) and 0 <= c <= 255 for c in rgb)
            for rgb in layer["pca"]
        )
        assert len(layer["clusters"]) == n
        assert all(isinstance(c, int) and 0 <= c < 3 for c in layer["clusters"])
        assert layer["effective_rank"] >= 1.0
        assert layer["cka_final"] == pytest.approx(res["cka"][idx][-1], abs=1e-6)
        assert layer["mean_drift"] == pytest.approx(sum(layer["drift"]) / n, abs=1e-6)
        for m in masked:
            assert layer["context_shift"][m] is None
        for v in visible:
            val = layer["context_shift"][v]
            assert isinstance(val, float) and 0.0 <= val <= 2.0

    assert res["layers"][0]["attention"] == [0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    assert res["layers"][0]["rollout"] == [0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    assert res["layers"][0]["drift"] == [0.0] * n
    assert res["layers"][0]["mean_drift"] == 0.0

    for i in range(num_blocks + 1):
        assert res["cka"][i][i] == pytest.approx(1.0, abs=1e-6)
        for j in range(num_blocks + 1):
            assert res["cka"][i][j] == pytest.approx(res["cka"][j][i], abs=1e-6)
            assert 0.0 <= res["cka"][i][j] <= 1.0

    encoded = json.dumps(res, allow_nan=False)
    assert isinstance(encoded, str) and len(encoded) > 0


def test_analytical_rollout_distances_cka_rank_and_temporal() -> None:
    # 3 tubelets x 1 x 2 spatial patches -> N = 6, D = 4
    grid = [3, 1, 2]
    s0 = torch.tensor(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
        ],
        dtype=torch.float32,
    )
    # Layer 1: orthogonal rotation + positive scaling of s0 -> CKA(0, 1) == 1.0
    rot = torch.tensor(
        [
            [0.0, -1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, -1.0],
            [0.0, 0.0, 1.0, 0.0],
        ],
        dtype=torch.float32,
    )
    s1 = 3.0 * (s0 @ rot)
    # Layer 2 (final): t=0 [1,0], t=1 orthogonal [0,1], t=2 opposite to t=1 [0,-1]
    s2 = torch.tensor(
        [
            [1.0, 0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, -1.0, 0.0, 0.0],
            [0.0, -1.0, 0.0, 0.0],
        ],
        dtype=torch.float32,
    )

    a1 = torch.full((6, 6), 1.0 / 6.0)
    a2 = torch.zeros((6, 6))
    a2[:, 1] = 1.0
    a_hat1 = 0.5 * a1 + 0.5 * torch.eye(6)
    a_hat2 = 0.5 * a2 + 0.5 * torch.eye(6)
    expected_rollout_2 = (a_hat2 @ a_hat1)[0].tolist()

    masked = [2, 5]
    visible = [0, 1, 3, 4]
    context = [s0[visible].clone(), -s1[visible].clone(), s2[visible].clone()]

    res = layer_metrics(
        states=[s0, s1, s2],
        attention=[a1, a2],
        context=context,
        masked=masked,
        grid=grid,
        anchor=0,
        clusters=2,
        ctx=_RecordingCtx(),
    )

    assert res["layers"][2]["rollout"] == pytest.approx(expected_rollout_2, abs=1e-5)
    assert sum(res["layers"][2]["rollout"]) == pytest.approx(1.0, abs=1e-5)

    # Layer 0 vs Layer 1: exact orthogonal rotation -> drift == 1.0, CKA == 1.0
    assert res["layers"][1]["drift"] == pytest.approx([1.0] * 6, abs=1e-5)
    assert res["layers"][1]["mean_drift"] == pytest.approx(1.0, abs=1e-5)
    assert res["cka"][0][1] == pytest.approx(1.0, abs=1e-5)

    # Layer 0 has exact rank-1 centered variation across tokens -> effective_rank == 1.0
    assert res["layers"][0]["effective_rank"] == pytest.approx(1.0, abs=1e-5)

    # Context shift: layer 0 identical (0.0), layer 1 negated (2.0), masked -> None
    assert res["layers"][0]["context_shift"] == [0.0, 0.0, None, 0.0, 0.0, None]
    assert res["layers"][1]["context_shift"] == [2.0, 2.0, None, 2.0, 2.0, None]

    # Temporal: t=0 -> 0.0, t=1 vs t=0 orthogonal -> 1.0, t=2 vs t=1 opposite -> 2.0
    assert res["temporal"] == pytest.approx([0.0, 1.0, 2.0], abs=1e-5)


def test_determinism_pca_sign_and_clusters() -> None:
    # Two clean clusters in 3D, N=6 > D=3
    s0 = torch.tensor(
        [
            [-10.0, 0.1, 0.0],
            [-10.2, -0.1, 0.0],
            [-9.8, 0.0, 0.1],
            [10.0, 0.1, 0.0],
            [10.2, -0.1, 0.0],
            [9.8, 0.0, -0.1],
        ],
        dtype=torch.float32,
    )
    a1 = _make_row_stochastic(6, seed=99)
    res_a = layer_metrics(
        states=[s0, s0 * 2.0],
        attention=[a1],
        context=[s0, s0 * 2.0],
        masked=[],
        grid=[1, 2, 3],
        anchor=0,
        clusters=2,
        ctx=_RecordingCtx(),
    )
    res_b = layer_metrics(
        states=[s0, s0 * 2.0],
        attention=[a1],
        context=[s0, s0 * 2.0],
        masked=[],
        grid=[1, 2, 3],
        anchor=0,
        clusters=2,
        ctx=_RecordingCtx(),
    )

    assert res_a == res_b
    assert res_a["layers"][0]["clusters"] == [0, 0, 0, 1, 1, 1]
    assert res_a["layers"][0]["pca"] == res_a["layers"][1]["pca"]


def test_cancellation_checked_every_layer() -> None:
    states = [torch.randn(4, 8) for _ in range(4)]
    attention = [_make_row_stochastic(4, seed=i) for i in range(3)]
    ctx = _RecordingCtx(fail_on=2)

    with pytest.raises(RuntimeError, match="cancelled"):
        layer_metrics(
            states=states,
            attention=attention,
            context=states,
            masked=[],
            grid=[1, 2, 2],
            anchor=0,
            clusters=2,
            ctx=ctx,
        )

    assert ctx.calls == 2


def test_nonfinite_constant_and_degenerate_inputs() -> None:
    # Non-finite values, constant layer, all-zero attention, all masked, clusters > N
    s0 = torch.tensor(
        [
            [float("nan"), float("inf"), float("-inf"), 1.0],
            [1.0, 2.0, 3.0, 4.0],
            [float("inf"), 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
        ],
        dtype=torch.float32,
    )
    s1 = torch.ones((4, 4), dtype=torch.float32) * 5.0
    a1 = torch.full((4, 4), float("nan"))

    res = layer_metrics(
        states=[s0, s1],
        attention=[a1],
        context=[torch.empty((0, 4)), torch.empty((0, 4))],
        masked=[0, 1, 2, 3],
        grid=[2, 1, 2],
        anchor=0,
        clusters=10,
        ctx=_RecordingCtx(),
    )

    assert res["layers"][1]["effective_rank"] == 0.0
    assert res["layers"][1]["clusters"] == [0, 0, 0, 0]
    assert res["layers"][1]["pca"] == [[128, 128, 128]] * 4
    assert res["layers"][1]["rollout"] == [1.0, 0.0, 0.0, 0.0]
    assert res["layers"][0]["context_shift"] == [None, None, None, None]
    assert res["cka"][1][1] == 0.0
    assert res["temporal"] == [0.0, 0.0]

    # Single-token degenerate case (N=1, clusters=0)
    res_single = layer_metrics(
        states=[torch.zeros((1, 3)), torch.ones((1, 3))],
        attention=[torch.zeros((1, 1))],
        context=[torch.zeros((1, 3)), torch.ones((1, 3))],
        masked=[],
        grid=[1, 1, 1],
        anchor=0,
        clusters=0,
        ctx=_RecordingCtx(),
    )
    assert res_single["layers"][0]["clusters"] == [0]
    assert res_single["layers"][1]["rollout"] == [1.0]
    assert res_single["layers"][1]["drift"] == [1.0]
    assert res_single["temporal"] == [0.0]

    for payload in (res, res_single):
        encoded = json.dumps(payload, allow_nan=False)
        parsed = json.loads(encoded)
        assert isinstance(parsed, dict)
        for layer in parsed["layers"]:
            assert math.isfinite(layer["effective_rank"])
            assert math.isfinite(layer["cka_final"])
            assert math.isfinite(layer["mean_drift"])
