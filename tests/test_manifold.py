"""Focused pytest suite for deeptrainer.manifold.umap."""

from __future__ import annotations

import numpy as np
import pytest

from deeptrainer.manifold import umap


class _CancelledError(RuntimeError):
    """Sentinel exception raised by test cancellation context."""


class _CheckOnlyCtx:
    """Minimal context exposing only check()."""

    __slots__ = ("_limit", "calls")

    def __init__(self, limit: int | None = None) -> None:
        self._limit = limit
        self.calls = 0

    def check(self) -> None:
        self.calls += 1
        if self._limit is not None and self.calls >= self._limit:
            raise _CancelledError("cancelled")


@pytest.mark.parametrize("metric", ["euclidean", "cosine"])
def test_deterministic_same_seed_and_contract(metric: str) -> None:
    rng = np.random.default_rng(123)
    x = rng.normal(size=(24, 10))
    snapshot = x.copy()

    out1 = umap(x, neighbors=6, min_dist=0.1, epochs=40, seed=7, metric=metric)
    out2 = umap(x, neighbors=6, min_dist=0.1, epochs=40, seed=7, metric=metric)

    assert out1.shape == (24, 3)
    assert np.issubdtype(out1.dtype, np.floating)
    assert np.all(np.isfinite(out1))
    assert np.array_equal(out1, out2)
    assert np.array_equal(x, snapshot)


@pytest.mark.parametrize("metric", ["euclidean", "cosine"])
def test_stable_duplicates_zeros_and_rank_deficient(metric: str) -> None:
    # All-zero vectors
    zeros = np.zeros((10, 6), dtype=np.float64)
    z1 = umap(zeros, neighbors=4, epochs=30, seed=42, metric=metric)
    z2 = umap(zeros, neighbors=4, epochs=30, seed=42, metric=metric)
    assert z1.shape == (10, 3)
    assert np.all(np.isfinite(z1))
    assert np.array_equal(z1, z2)

    # Exact duplicates mixed with zero vectors
    dups = np.vstack(
        [
            np.zeros((4, 5)),
            np.tile(np.array([1.0, 2.0, -1.0, 0.5, 0.0]), (4, 1)),
            np.tile(np.array([-2.0, 0.5, 1.5, -1.0, 2.0]), (4, 1)),
        ]
    )
    d1 = umap(dups, neighbors=3, epochs=40, seed=11, metric=metric)
    d2 = umap(dups, neighbors=3, epochs=40, seed=11, metric=metric)
    assert d1.shape == (12, 3)
    assert np.all(np.isfinite(d1))
    assert np.array_equal(d1, d2)

    # Rank-deficient 1D line embedded in 8D and 1-column input
    t = np.linspace(-2.0, 2.0, 12)[:, None]
    rank1 = t * np.arange(1.0, 9.0)[None, :]
    r1 = umap(rank1, neighbors=4, epochs=30, seed=5, metric=metric)
    r2 = umap(t, neighbors=4, epochs=30, seed=5, metric=metric)
    assert r1.shape == (12, 3) and np.all(np.isfinite(r1))
    assert r2.shape == (12, 3) and np.all(np.isfinite(r2))


@pytest.mark.parametrize("metric", ["euclidean", "cosine"])
def test_distinct_planted_group_separation(metric: str) -> None:
    rng = np.random.default_rng(99)
    per_group = 16
    centers = np.array(
        [
            [10.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 10.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 10.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        ],
        dtype=np.float64,
    )
    groups = [
        center + rng.normal(0.0, 0.15, size=(per_group, centers.shape[1]))
        for center in centers
    ]
    x = np.vstack(groups)
    labels = np.repeat(np.arange(3), per_group)

    # neighbors < per_group yields a disconnected kNN graph across planted groups
    emb = umap(x, neighbors=8, min_dist=0.1, epochs=80, seed=42, metric=metric)
    assert emb.shape == (3 * per_group, 3)
    assert np.all(np.isfinite(emb))

    centroids = np.array([emb[labels == g].mean(axis=0) for g in range(3)])
    dists_to_centroids = np.linalg.norm(
        emb[:, None, :] - centroids[None, :, :], axis=2
    )
    nearest = np.argmin(dists_to_centroids, axis=1)
    assert np.array_equal(nearest, labels)

    intra_radii = [
        float(np.mean(np.linalg.norm(emb[labels == g] - centroids[g], axis=1)))
        for g in range(3)
    ]
    inter_dists = [
        float(np.linalg.norm(centroids[i] - centroids[j]))
        for i in range(3)
        for j in range(i + 1, 3)
    ]
    assert min(inter_dists) > 3.0 * max(intra_radii)


def test_cancellation_calls_check_each_epoch() -> None:
    rng = np.random.default_rng(7)
    x = rng.normal(size=(16, 4))

    cancelling_ctx = _CheckOnlyCtx(limit=3)
    with pytest.raises(_CancelledError):
        umap(x, neighbors=4, epochs=25, seed=42, ctx=cancelling_ctx)
    assert cancelling_ctx.calls == 3

    ok_ctx = _CheckOnlyCtx(limit=None)
    emb = umap(x, neighbors=4, epochs=10, seed=42, ctx=ok_ctx)
    assert ok_ctx.calls == 10
    assert emb.shape == (16, 3)
    assert np.all(np.isfinite(emb))


def test_input_and_option_validation() -> None:
    valid = np.arange(40, dtype=np.float64).reshape(10, 4)

    # Invalid x shapes, types, dtypes, and non-finite values
    with pytest.raises(ValueError):
        umap([[1.0, 2.0]] * 5)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        umap(np.ones((10,), dtype=np.float64))
    with pytest.raises(ValueError):
        umap(np.ones((3, 4), dtype=np.float64))
    with pytest.raises(ValueError):
        umap(np.ones((1025, 4), dtype=np.float64))
    with pytest.raises(ValueError):
        umap(np.empty((10, 0), dtype=np.float64))
    with pytest.raises(ValueError):
        umap(np.ones((10, 4), dtype=bool))
    with pytest.raises(ValueError):
        umap(np.ones((10, 4), dtype=np.complex128))
    bad_nan = valid.copy()
    bad_nan[0, 0] = np.nan
    with pytest.raises(ValueError):
        umap(bad_nan)
    bad_inf = valid.copy()
    bad_inf[1, 2] = np.inf
    with pytest.raises(ValueError):
        umap(bad_inf)

    # Bool and out-of-range options
    with pytest.raises(ValueError):
        umap(valid, neighbors=True)
    with pytest.raises(ValueError):
        umap(valid, neighbors=1)
    with pytest.raises(ValueError):
        umap(valid, neighbors=10)
    with pytest.raises(ValueError):
        umap(valid, neighbors=4.0)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        umap(valid, min_dist=False)
    with pytest.raises(ValueError):
        umap(valid, min_dist=-0.01)
    with pytest.raises(ValueError):
        umap(valid, min_dist=1.01)
    with pytest.raises(ValueError):
        umap(valid, min_dist=float("nan"))
    with pytest.raises(ValueError):
        umap(valid, epochs=True)
    with pytest.raises(ValueError):
        umap(valid, epochs=0)
    with pytest.raises(ValueError):
        umap(valid, epochs=1001)
    with pytest.raises(ValueError):
        umap(valid, seed=True)
    with pytest.raises(ValueError):
        umap(valid, seed=-1)
    with pytest.raises(ValueError):
        umap(valid, metric="manhattan")
    with pytest.raises(ValueError):
        umap(valid, ctx=object())
