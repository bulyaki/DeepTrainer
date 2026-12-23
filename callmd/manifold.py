"""Deterministic bounded 3-axis UMAP implementation using NumPy only."""

from __future__ import annotations

from collections.abc import Callable
import math

import numpy as np

_MIN_POINTS = 4
_MAX_POINTS = 1024
_MIN_EPOCHS = 1
_MAX_EPOCHS = 1000
_VALID_METRICS = ("euclidean", "cosine")


def _validate_int_option(
    value: object,
    name: str,
    *,
    low: int,
    high: int | None = None,
) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer, got {type(value).__name__}")
    ival = int(value)
    if ival < low or (high is not None and ival > high):
        if high is None:
            raise ValueError(f"{name} must be >= {low}, got {ival}")
        raise ValueError(f"{name} must be in [{low}, {high}], got {ival}")
    return ival


def _validate_min_dist(value: object) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        raise ValueError(f"min_dist must be a real number, got {type(value).__name__}")
    fval = float(value)
    if not math.isfinite(fval) or fval < 0.0 or fval > 1.0:
        raise ValueError(f"min_dist must be finite and in [0, 1], got {value!r}")
    return fval


def _validate_x(x: object) -> np.ndarray:
    if not isinstance(x, np.ndarray):
        raise ValueError(
            f"x must be a 2D real numeric numpy.ndarray, got {type(x).__name__}"
        )
    if x.ndim != 2:
        raise ValueError(f"x must be a 2D array of shape (N, D), got {x.ndim}D")
    if np.issubdtype(x.dtype, np.bool_) or not (
        np.issubdtype(x.dtype, np.floating) or np.issubdtype(x.dtype, np.integer)
    ):
        raise ValueError(f"x must have a real numeric dtype, got {x.dtype}")
    n, d = x.shape
    if n < _MIN_POINTS or n > _MAX_POINTS:
        raise ValueError(
            f"x must have between {_MIN_POINTS} and {_MAX_POINTS} rows, got {n}"
        )
    if d < 1:
        raise ValueError(f"x must have at least 1 column, got {d}")
    arr = np.asarray(x, dtype=np.float64)
    if not np.all(np.isfinite(arr)):
        raise ValueError("x must contain only finite values")
    return arr


def _duplicate_groups(arr: np.ndarray) -> list[np.ndarray]:
    canonical = np.ascontiguousarray(arr + 0.0, dtype=np.float64)
    buckets: dict[bytes, list[int]] = {}
    for idx in range(canonical.shape[0]):
        key = canonical[idx].tobytes()
        group = buckets.get(key)
        if group is None:
            buckets[key] = [idx]
        else:
            group.append(idx)
    return [np.array(idxs, dtype=np.intp) for idxs in buckets.values() if len(idxs) > 1]


def _pairwise_distances(
    arr: np.ndarray,
    metric: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    n = arr.shape[0]
    dup_groups = _duplicate_groups(arr)

    if metric == "euclidean":
        centered = arr - np.mean(arr, axis=0, keepdims=True)
        scale = float(np.max(np.abs(centered)))
        if scale == 0.0:
            return np.zeros((n, n), dtype=np.float64), centered, None
        xs = centered / scale
        gram = np.dot(xs, xs.T)
        sq_norms = np.einsum("ij,ij->i", xs, xs)
        dist_sq = sq_norms[:, None] + sq_norms[None, :] - 2.0 * gram
        np.maximum(dist_sq, 0.0, out=dist_sq)
        for group in dup_groups:
            dist_sq[np.ix_(group, group)] = 0.0
        np.fill_diagonal(dist_sq, 0.0)
        dists = np.sqrt(dist_sq)
        dists = 0.5 * (dists + dists.T)
        np.fill_diagonal(dists, 0.0)
        return dists, xs, gram

    # Cosine metric via unit-normalized Gram matrix
    row_max = np.max(np.abs(arr), axis=1)
    zero_mask = row_max == 0.0
    unit = np.zeros_like(arr, dtype=np.float64)
    nz_mask = ~zero_mask
    if np.any(nz_mask):
        scaled = arr[nz_mask] / row_max[nz_mask, None]
        norms = np.linalg.norm(scaled, axis=1, keepdims=True)
        unit[nz_mask] = scaled / norms

    sim = np.dot(unit, unit.T)
    np.clip(sim, -1.0, 1.0, out=sim)
    dists = 1.0 - sim
    if np.any(zero_mask):
        zero_idx = np.flatnonzero(zero_mask)
        dists[np.ix_(zero_idx, zero_idx)] = 0.0
    for group in dup_groups:
        dists[np.ix_(group, group)] = 0.0
    dists[dists < 1e-15] = 0.0
    np.clip(dists, 0.0, 2.0, out=dists)
    dists = 0.5 * (dists + dists.T)
    np.fill_diagonal(dists, 0.0)

    unit_centered = unit - np.mean(unit, axis=0, keepdims=True)
    return dists, unit_centered, None


def _knn_graph(dists: np.ndarray, neighbors: int) -> tuple[np.ndarray, np.ndarray]:
    work = dists.copy()
    np.fill_diagonal(work, np.inf)
    order = np.argsort(work, axis=1, kind="stable")[:, :neighbors]
    knn_dists = np.take_along_axis(dists, order, axis=1)
    return order, knn_dists


def _fuzzy_simplicial_set(
    knn_indices: np.ndarray,
    knn_dists: np.ndarray,
    n: int,
) -> np.ndarray:
    k = knn_dists.shape[1]
    # UMAP §3.1. The user chooses k other points and _knn_graph already
    # excludes the query itself. The sum over those k weights targets log2(k).
    target = math.log2(k)

    row_max = knn_dists[:, -1]
    row_scale = np.where(row_max > 0.0, row_max, 1.0)
    scaled = knn_dists / row_scale[:, None]

    # Local connectivity = 1.0: rho is the nearest strictly positive neighbor distance
    pos_mask = scaled > 0.0
    has_pos = np.any(pos_mask, axis=1)
    first_pos_idx = np.argmax(pos_mask, axis=1)
    rho = np.where(has_pos, scaled[np.arange(n), first_pos_idx], 0.0)
    shifted = np.maximum(scaled - rho[:, None], 0.0)

    lo = np.zeros(n, dtype=np.float64)
    hi = np.full(n, np.inf, dtype=np.float64)
    mid = np.ones(n, dtype=np.float64)

    for _ in range(64):
        psum = np.sum(np.exp(-shifted / mid[:, None]), axis=1)
        diff = psum - target
        active = np.abs(diff) >= 1e-5
        if not np.any(active):
            break
        too_high = active & (diff > 0.0)
        too_low = active & (diff < 0.0)

        hi = np.where(too_high, mid, hi)
        lo = np.where(too_low, mid, lo)

        mid_for_high = 0.5 * (lo + hi)
        mid_for_low = np.where(np.isinf(hi), mid * 2.0, 0.5 * (lo + hi))
        mid = np.where(too_high, mid_for_high, np.where(too_low, mid_for_low, mid))
        mid = np.clip(mid, 1e-12, 1e12)

    mean_row = np.mean(scaled, axis=1)
    floor = np.where(has_pos, 1e-3 * mean_row, 1e-12)
    sigma = np.maximum(mid, np.maximum(floor, 1e-12))

    vals = np.where(shifted <= 0.0, 1.0, np.exp(-shifted / sigma[:, None]))

    p = np.zeros((n, n), dtype=np.float64)
    rows = np.repeat(np.arange(n, dtype=np.intp), k)
    cols = knn_indices.ravel()
    p[rows, cols] = vals.ravel()
    np.fill_diagonal(p, 0.0)

    # Fuzzy set union via probabilistic t-conorm: P + P^T - P * P^T
    w = p + p.T - p * p.T
    np.clip(w, 0.0, 1.0, out=w)
    np.fill_diagonal(w, 0.0)
    return w


def _count_connected_components(w: np.ndarray) -> int:
    n = w.shape[0]
    rows, cols = np.nonzero(w > 1e-12)
    counts = np.bincount(rows, minlength=n)
    offsets = np.empty(n + 1, dtype=np.intp)
    offsets[0] = 0
    np.cumsum(counts, out=offsets[1:])

    visited = bytearray(n)
    components = 0
    stack: list[int] = []
    for start in range(n):
        if visited[start]:
            continue
        components += 1
        visited[start] = 1
        stack.append(start)
        while stack:
            node = stack.pop()
            for idx in range(int(offsets[node]), int(offsets[node + 1])):
                nbr = int(cols[idx])
                if not visited[nbr]:
                    visited[nbr] = 1
                    stack.append(nbr)
    return components


def _canonicalize_columns(coords: np.ndarray) -> np.ndarray:
    out = coords.copy()
    for col in range(out.shape[1]):
        idx = int(np.argmax(np.abs(out[:, col])))
        if out[idx, col] < 0.0:
            out[:, col] = -out[:, col]
    return out


def _finalize_init(coords: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    n = coords.shape[0]
    out = _canonicalize_columns(coords)
    out -= np.mean(out, axis=0, keepdims=True)
    max_abs = float(np.max(np.abs(out)))
    if max_abs > 1e-12:
        out *= 10.0 / max_abs
        out += rng.normal(0.0, 1e-4, size=(n, 3))
    else:
        out = rng.uniform(-1.0, 1.0, size=(n, 3))
    return out


def _pca_init(
    features: np.ndarray,
    gram: np.ndarray | None,
    rng: np.random.Generator,
) -> np.ndarray:
    n, d = features.shape
    coords = np.zeros((n, 3), dtype=np.float64)
    scale = float(np.max(np.abs(features)))
    if scale == 0.0:
        return _finalize_init(coords, rng)

    if gram is not None and d > n:
        g = 0.5 * (gram + gram.T)
        evals, evecs = np.linalg.eigh(g)
        top_vals = evals[-3:][::-1]
        top_vecs = evecs[:, -3:][:, ::-1]
        max_eval = float(top_vals[0])
        if max_eval > 0.0:
            thresh = 1e-12 * max_eval
            for col in range(3):
                if top_vals[col] > thresh:
                    coords[:, col] = top_vecs[:, col] * math.sqrt(float(top_vals[col]))
    elif d <= n:
        x_norm = features / scale
        cov = np.dot(x_norm.T, x_norm)
        cov = 0.5 * (cov + cov.T)
        evals, evecs = np.linalg.eigh(cov)
        take = min(3, d)
        top_vals = evals[-take:][::-1]
        top_vecs = evecs[:, -take:][:, ::-1]
        max_eval = float(top_vals[0])
        if max_eval > 0.0:
            thresh = 1e-12 * max_eval
            proj = np.dot(x_norm, top_vecs)
            for col in range(take):
                if top_vals[col] > thresh:
                    coords[:, col] = proj[:, col]
    else:
        x_norm = features / scale
        g = np.dot(x_norm, x_norm.T)
        g = 0.5 * (g + g.T)
        evals, evecs = np.linalg.eigh(g)
        top_vals = evals[-3:][::-1]
        top_vecs = evecs[:, -3:][:, ::-1]
        max_eval = float(top_vals[0])
        if max_eval > 0.0:
            thresh = 1e-12 * max_eval
            for col in range(3):
                if top_vals[col] > thresh:
                    coords[:, col] = top_vecs[:, col] * math.sqrt(float(top_vals[col]))

    return _finalize_init(coords, rng)


def _initial_embedding(
    w: np.ndarray,
    features: np.ndarray,
    gram: np.ndarray | None,
    rng: np.random.Generator,
) -> np.ndarray:
    n = w.shape[0]
    if _count_connected_components(w) > 1:
        return _pca_init(features, gram, rng)

    deg = np.sum(w, axis=1)
    if np.any(deg <= 0.0):
        return _pca_init(features, gram, rng)

    inv_sqrt_deg = 1.0 / np.sqrt(deg)
    norm_adj = (inv_sqrt_deg[:, None] * w) * inv_sqrt_deg[None, :]
    lap = np.eye(n, dtype=np.float64) - norm_adj
    lap = 0.5 * (lap + lap.T)

    evals, evecs = np.linalg.eigh(lap)
    if evals[1] <= 1e-9 or not np.all(np.isfinite(evecs[:, 1:4])):
        return _pca_init(features, gram, rng)

    return _finalize_init(evecs[:, 1:4], rng)


def _fit_ab_params(min_dist: float, spread: float = 1.0) -> tuple[float, float]:
    xv = np.linspace(0.0, spread * 3.0, 300, dtype=np.float64)[1:]
    yv = np.where(xv <= min_dist, 1.0, np.exp(-(xv - min_dist) / spread))
    log_x = np.log(xv)

    u = math.log(1.5)
    v = math.log(0.9)
    lam = 1e-3

    def _eval(u_val: float, v_val: float) -> tuple[np.ndarray, np.ndarray, float]:
        b_val = math.exp(v_val)
        exponent = np.clip(u_val + 2.0 * b_val * log_x, -60.0, 60.0)
        f_val = 1.0 / (1.0 + np.exp(exponent))
        res = f_val - yv
        cost_val = 0.5 * float(np.dot(res, res))
        return f_val, res, cost_val

    f, r, cost = _eval(u, v)

    for _ in range(100):
        b_val = math.exp(v)
        df_du = -f * (1.0 - f)
        df_dv = df_du * (2.0 * b_val * log_x)

        h00 = float(np.dot(df_du, df_du))
        h01 = float(np.dot(df_du, df_dv))
        h11 = float(np.dot(df_dv, df_dv))
        g0 = float(np.dot(df_du, r))
        g1 = float(np.dot(df_dv, r))

        d00 = h00 + lam * max(h00, 1e-8)
        d11 = h11 + lam * max(h11, 1e-8)
        det = d00 * d11 - h01 * h01
        if det <= 1e-24:
            lam = min(lam * 10.0, 1e12)
            continue

        step_u = -(d11 * g0 - h01 * g1) / det
        step_v = -(-h01 * g0 + d00 * g1) / det

        step_norm = math.hypot(step_u, step_v)
        if step_norm > 1.0:
            step_u /= step_norm
            step_v /= step_norm

        u_new = min(max(u + step_u, -10.0), 10.0)
        v_new = min(max(v + step_v, -5.0), 5.0)
        f_new, r_new, cost_new = _eval(u_new, v_new)

        if cost_new < cost:
            u, v, f, r, cost = u_new, v_new, f_new, r_new, cost_new
            lam = max(lam / 3.0, 1e-12)
            if step_norm < 1e-10:
                break
        else:
            lam = min(lam * 5.0, 1e12)
            if lam >= 1e12:
                break

    return math.exp(u), math.exp(v)


def _optimize_layout(
    embedding: np.ndarray,
    w: np.ndarray,
    a: float,
    b: float,
    epochs: int,
    rng: np.random.Generator,
    check: Callable[[], object] | None,
) -> np.ndarray:
    n = embedding.shape[0]
    y = embedding.copy()

    head, tail = np.nonzero(w > 0.0)
    if head.size == 0:
        for _ in range(epochs):
            if check is not None:
                check()
        return y

    weights = w[head, tail]
    max_weight = float(np.max(weights))
    if max_weight <= 0.0:
        for _ in range(epochs):
            if check is not None:
                check()
        return y

    threshold = (max_weight / float(epochs)) * (1.0 - 1e-12)
    keep = weights >= threshold
    head = head[keep]
    tail = tail[keep]
    weights = weights[keep]

    epochs_per_sample = max_weight / weights
    epoch_of_next_sample = epochs_per_sample.copy()

    negative_sample_rate = 5.0
    epochs_per_negative_sample = epochs_per_sample / negative_sample_rate
    epoch_of_next_negative_sample = np.zeros_like(epochs_per_sample)

    batch_size = max(32, n // 2)
    grad_buf = np.empty((n, 3), dtype=np.float64)

    for epoch in range(epochs):
        if check is not None:
            check()

        alpha = 1.0 - (float(epoch) / float(epochs))
        target_epoch = float(epoch + 1)

        active = np.flatnonzero(epoch_of_next_sample <= target_epoch + 1e-12)
        if active.size == 0:
            continue

        epoch_of_next_sample[active] += epochs_per_sample[active]

        n_neg = np.floor(
            (target_epoch - epoch_of_next_negative_sample[active])
            / epochs_per_negative_sample[active]
            + 1e-9
        ).astype(np.int64)
        np.maximum(n_neg, 0, out=n_neg)
        epoch_of_next_negative_sample[active] += (
            n_neg * epochs_per_negative_sample[active]
        )

        perm = rng.permutation(active.size)
        active = active[perm]
        n_neg = n_neg[perm]

        act_u = head[active]
        act_v = tail[active]

        for start in range(0, active.size, batch_size):
            end = start + batch_size
            bu = act_u[start:end]
            bv = act_v[start:end]
            bn_neg = n_neg[start:end]

            diff = y[bu] - y[bv]
            d2 = np.einsum("ij,ij->i", diff, diff)
            pos = d2 > 1e-12
            safe_d2 = np.where(pos, d2, 1.0)
            pow_b = np.power(safe_d2, b)
            attr_coeff = np.where(
                pos,
                (-2.0 * a * b * (pow_b / safe_d2)) / (1.0 + a * pow_b),
                0.0,
            )
            g_attr = np.clip(attr_coeff[:, None] * diff, -4.0, 4.0)

            total_neg = int(np.sum(bn_neg))
            if total_neg > 0:
                neg_u = np.repeat(bu, bn_neg)
                neg_v = rng.integers(0, n, size=total_neg)
                diff_neg = y[neg_u] - y[neg_v]
                d2_neg = np.einsum("ij,ij->i", diff_neg, diff_neg)
                rep_coeff = (2.0 * b) / (
                    (0.001 + d2_neg) * (1.0 + a * np.power(d2_neg, b))
                )
                rep_coeff = np.where(neg_v == neg_u, 0.0, rep_coeff)
                g_rep = np.clip(rep_coeff[:, None] * diff_neg, -4.0, 4.0)

                for c in range(3):
                    grad_buf[:, c] = (
                        np.bincount(bu, weights=g_attr[:, c], minlength=n)
                        - np.bincount(bv, weights=g_attr[:, c], minlength=n)
                        + np.bincount(neg_u, weights=g_rep[:, c], minlength=n)
                    )
            else:
                for c in range(3):
                    grad_buf[:, c] = (
                        np.bincount(bu, weights=g_attr[:, c], minlength=n)
                        - np.bincount(bv, weights=g_attr[:, c], minlength=n)
                    )

            np.clip(grad_buf, -4.0, 4.0, out=grad_buf)
            y += alpha * grad_buf

    return y


def umap(
    x: np.ndarray,
    *,
    neighbors: int = 12,
    min_dist: float = 0.1,
    epochs: int = 120,
    seed: int = 42,
    metric: str = "euclidean",
    ctx: object | None = None,
) -> np.ndarray:
    """Compute a deterministic 3-axis UMAP embedding of a finite (N, D) array."""
    arr = _validate_x(x)
    n = arr.shape[0]

    k = _validate_int_option(neighbors, "neighbors", low=2, high=n - 1)
    md = _validate_min_dist(min_dist)
    n_epochs = _validate_int_option(
        epochs, "epochs", low=_MIN_EPOCHS, high=_MAX_EPOCHS
    )
    seed_val = _validate_int_option(seed, "seed", low=0)

    if not isinstance(metric, str) or metric not in _VALID_METRICS:
        raise ValueError(
            f"metric must be one of {_VALID_METRICS}, got {metric!r}"
        )

    check: Callable[[], object] | None = None
    if ctx is not None:
        candidate = getattr(ctx, "check", None)
        if not callable(candidate):
            raise ValueError("ctx must provide a callable check() method")
        check = candidate

    rng = np.random.default_rng(seed_val)

    dists, init_features, gram = _pairwise_distances(arr, metric)
    knn_indices, knn_dists = _knn_graph(dists, k)
    graph = _fuzzy_simplicial_set(knn_indices, knn_dists, n)
    init = _initial_embedding(graph, init_features, gram, rng)
    a, b = _fit_ab_params(md, spread=1.0)
    embedding = _optimize_layout(init, graph, a, b, n_epochs, rng, check)

    return np.ascontiguousarray(embedding, dtype=np.float64)
