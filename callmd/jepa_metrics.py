from __future__ import annotations

import math
from typing import Any, Protocol, Sequence

import torch


class CancelContext(Protocol):
    def check(self) -> Any: ...


def _safe_float(
    value: float,
    lo: float | None = None,
    hi: float | None = None,
) -> float:
    v = float(value)
    if not math.isfinite(v):
        v = 0.0
    if lo is not None and v < lo:
        v = lo
    if hi is not None and v > hi:
        v = hi
    return 0.0 if v == 0.0 else v


def _sanitize_tensor(tensor: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    out = tensor.detach().to(device="cpu", dtype=dtype)
    return torch.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


def _norms_and_units(
    x: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    n, d = x.shape
    if n == 0 or d == 0:
        return (
            torch.zeros(n, dtype=torch.float64),
            torch.zeros((n, d), dtype=torch.float64),
            torch.zeros(n, dtype=torch.bool),
        )

    row_max = x.abs().amax(dim=-1, keepdim=True)
    has_mass = row_max > 0.0
    safe_max = torch.where(has_mass, row_max, torch.ones_like(row_max))
    scaled = x / safe_max
    scaled_norm = torch.linalg.vector_norm(scaled, dim=-1, keepdim=True)
    valid_2d = has_mass & (scaled_norm > 0.0)
    safe_snorm = torch.where(valid_2d, scaled_norm, torch.ones_like(scaled_norm))
    units = torch.where(valid_2d, scaled / safe_snorm, torch.zeros_like(scaled))
    norms = (scaled_norm * row_max).squeeze(-1)
    norms = torch.nan_to_num(norms, nan=0.0, posinf=0.0, neginf=0.0).clamp(min=0.0)
    return norms, units, valid_2d.squeeze(-1)


def _cosine_distance(
    u_a: torch.Tensor,
    valid_a: torch.Tensor,
    u_b: torch.Tensor,
    valid_b: torch.Tensor,
) -> torch.Tensor:
    both_valid = valid_a & valid_b
    both_zero = (~valid_a) & (~valid_b)
    dots = (u_a * u_b).sum(dim=-1).clamp(-1.0, 1.0)
    dist_valid = (1.0 - dots).clamp(0.0, 2.0)
    zeros = torch.zeros_like(dots)
    ones = torch.ones_like(dots)
    return torch.where(both_valid, dist_valid, torch.where(both_zero, zeros, ones))


def _sanitize_attention(attn: torch.Tensor, n: int) -> torch.Tensor:
    a = _sanitize_tensor(attn, torch.float32)
    if a.ndim != 2 or a.shape != (n, n):
        raise ValueError(f"Expected attention shape ({n}, {n}), got {tuple(a.shape)}")
    a = a.clamp(min=0.0)
    row_sum = a.sum(dim=-1, keepdim=True)
    has_mass = row_sum > 0.0
    safe_sum = torch.where(has_mass, row_sum, torch.ones_like(row_sum))
    return torch.where(has_mass, a / safe_sum, torch.zeros_like(a))


def _effective_rank_from_evals(evals: torch.Tensor, max_rank: int) -> float:
    if evals.numel() == 0 or max_rank <= 0:
        return 0.0
    max_eval = float(evals[-1].item())
    if not math.isfinite(max_eval) or max_eval <= 0.0:
        return 0.0
    tol = 1e-12 * max_eval
    pos = evals[evals > tol]
    if pos.numel() == 0:
        return 0.0
    sigmas = torch.sqrt(pos)
    total = float(sigmas.sum().item())
    if not math.isfinite(total) or total <= 0.0:
        return 0.0
    probs = sigmas / total
    entropy = float(-(probs * torch.log(probs)).sum().item())
    if not math.isfinite(entropy):
        return 0.0
    return _safe_float(math.exp(max(0.0, entropy)), 0.0, float(max_rank))


def _pca_channel_to_u8(col: torch.Tensor | None, n: int) -> list[int]:
    if col is None or n == 0:
        return [128] * n
    max_abs = float(col.abs().max().item())
    if not math.isfinite(max_abs) or max_abs <= 0.0:
        return [128] * n

    tie_mask = col.abs() >= (max_abs * (1.0 - 1e-9))
    first_idx = int(torch.nonzero(tie_mask, as_tuple=False)[0].item())
    if float(col[first_idx].item()) < 0.0:
        col = -col

    lo = float(col.min().item())
    hi = float(col.max().item())
    span = hi - lo
    if not math.isfinite(span) or span <= 1e-12 * max(1.0, abs(lo), abs(hi)):
        return [128] * n

    scaled = torch.clamp(torch.round(((col - lo) / span) * 255.0), 0.0, 255.0).to(
        torch.int64
    )
    return [int(v) for v in scaled.tolist()]


def _spectral_metrics(
    x: torch.Tensor,
) -> tuple[list[list[int]], float, torch.Tensor | None, torch.Tensor | None]:
    n, d = x.shape
    if n == 0:
        return [], 0.0, None, None
    if n == 1 or d == 0:
        return [[128, 128, 128] for _ in range(n)], 0.0, None, None

    x_c = x - x.mean(dim=0, keepdim=True)
    scale = float(x_c.abs().max().item())
    if not math.isfinite(scale) or scale <= 0.0:
        return [[128, 128, 128] for _ in range(n)], 0.0, None, None

    x_s = x_c / scale
    gram = x_s @ x_s.T
    gram = 0.5 * (gram + gram.T)

    frob = float(torch.linalg.norm(gram).item())
    if math.isfinite(frob) and frob > 0.0:
        cka_vec: torch.Tensor | None = (gram / frob).reshape(-1).to(dtype=torch.float32)
    else:
        cka_vec = None

    max_rank = min(n, d)
    if n <= d:
        evals, evecs = torch.linalg.eigh(gram)
        erank = _effective_rank_from_evals(evals, max_rank)
        max_eval = float(evals[-1].item())
        tol = 1e-12 * max_eval if max_eval > 0.0 else 0.0
        k = min(3, n)
        top_evals = evals[-k:].flip(0)
        top_evecs = evecs[:, -k:].flip(1)
        cols: list[torch.Tensor | None] = []
        for c in range(3):
            if c < k:
                ev = float(top_evals[c].item())
                if math.isfinite(ev) and ev > tol:
                    cols.append(top_evecs[:, c] * math.sqrt(ev))
                else:
                    cols.append(None)
            else:
                cols.append(None)
    else:
        cov = x_s.T @ x_s
        cov = 0.5 * (cov + cov.T)
        evals, evecs = torch.linalg.eigh(cov)
        erank = _effective_rank_from_evals(evals, max_rank)
        max_eval = float(evals[-1].item())
        tol = 1e-12 * max_eval if max_eval > 0.0 else 0.0
        k = min(3, d)
        top_evals = evals[-k:].flip(0)
        top_evecs = evecs[:, -k:].flip(1)
        cols = []
        for c in range(3):
            if c < k:
                ev = float(top_evals[c].item())
                if math.isfinite(ev) and ev > tol:
                    cols.append(x_s @ top_evecs[:, c])
                else:
                    cols.append(None)
            else:
                cols.append(None)

    ch0 = _pca_channel_to_u8(cols[0], n)
    ch1 = _pca_channel_to_u8(cols[1], n)
    ch2 = _pca_channel_to_u8(cols[2], n)
    pca_rgb = [[ch0[i], ch1[i], ch2[i]] for i in range(n)]
    return pca_rgb, erank, cka_vec, x_s


def _deterministic_kmeans(
    x_s: torch.Tensor | None,
    n: int,
    clusters: int,
    max_iter: int = 30,
) -> list[int]:
    if n == 0:
        return []
    k = min(int(clusters), n)
    if k <= 1 or x_s is None or x_s.shape[1] == 0:
        return [0] * n

    sq_norms = (x_s * x_s).sum(dim=-1)
    if float(sq_norms.max().item()) <= 0.0:
        return [0] * n

    first_idx = int(torch.argmax(sq_norms).item())
    centroid_indices = [first_idx]
    min_dist_sq = ((x_s - x_s[first_idx]) ** 2).sum(dim=-1)

    for _ in range(1, k):
        max_val = float(min_dist_sq.max().item())
        if not math.isfinite(max_val) or max_val <= 1e-12:
            break
        next_idx = int(torch.argmax(min_dist_sq).item())
        centroid_indices.append(next_idx)
        d_sq = ((x_s - x_s[next_idx]) ** 2).sum(dim=-1)
        min_dist_sq = torch.minimum(min_dist_sq, d_sq)

    k_eff = len(centroid_indices)
    if k_eff <= 1:
        return [0] * n

    centroids = x_s[centroid_indices].clone()
    labels = torch.full((n,), -1, dtype=torch.int64)

    for _ in range(max_iter):
        c_sq = (centroids * centroids).sum(dim=-1)
        dists = (
            sq_norms.unsqueeze(1) + c_sq.unsqueeze(0) - 2.0 * (x_s @ centroids.T)
        ).clamp(min=0.0)
        new_labels = torch.argmin(dists, dim=-1)
        if torch.equal(new_labels, labels):
            break
        labels = new_labels

        assigned_dists = dists.gather(1, labels.unsqueeze(1)).squeeze(1)
        for j in range(k_eff):
            mask = labels == j
            if bool(mask.any().item()):
                centroids[j] = x_s[mask].mean(dim=0)
            else:
                far_idx = int(torch.argmax(assigned_dists).item())
                centroids[j] = x_s[far_idx]
                assigned_dists[far_idx] = -1.0

    remap: dict[int, int] = {}
    out: list[int] = []
    for lbl in labels.tolist():
        mapped = remap.get(lbl)
        if mapped is None:
            mapped = len(remap)
            remap[lbl] = mapped
        out.append(mapped)
    return out


def layer_metrics(
    states: Sequence[torch.Tensor],
    attention: Sequence[torch.Tensor],
    context: Sequence[torch.Tensor] | None,
    masked: Sequence[int] | torch.Tensor | None,
    grid: Sequence[int],
    anchor: int,
    clusters: int,
    ctx: CancelContext | None = None,
) -> dict[str, Any]:
    with torch.no_grad():
        if len(grid) != 3:
            raise ValueError(f"grid must have 3 elements [T, H, W], got {len(grid)}")
        t_dim, h_dim, w_dim = int(grid[0]), int(grid[1]), int(grid[2])
        if t_dim < 0 or h_dim < 0 or w_dim < 0:
            raise ValueError(f"grid dimensions must be non-negative, got {grid}")

        num_layers = len(states)
        if num_layers == 0:
            return {
                "layers": [],
                "cka": [],
                "temporal": [0.0] * t_dim,
            }

        num_blocks = num_layers - 1
        if len(attention) != num_blocks:
            raise ValueError(
                f"Expected {num_blocks} attention matrices, got {len(attention)}"
            )
        if context is not None and len(context) != num_layers:
            raise ValueError(
                f"Expected {num_layers} context tensors, got {len(context)}"
            )

        first_state = states[0]
        if first_state.ndim != 2:
            raise ValueError(
                f"Expected 2D state tensor [N, D], got {tuple(first_state.shape)}"
            )
        n = int(first_state.shape[0])
        if t_dim * h_dim * w_dim != n:
            raise ValueError(
                f"grid product {t_dim}*{h_dim}*{w_dim}={t_dim * h_dim * w_dim} != N={n}"
            )

        anchor_idx = int(anchor)
        if n > 0 and not (0 <= anchor_idx < n):
            raise ValueError(f"anchor {anchor_idx} out of range [0, {n})")

        masked_set: set[int] = set()
        if masked is not None:
            raw_masked = (
                masked.tolist() if isinstance(masked, torch.Tensor) else list(masked)
            )
            for idx in raw_masked:
                i = int(idx)
                if 0 <= i < n:
                    masked_set.add(i)
        visible_indices = [i for i in range(n) if i not in masked_set]
        visible_idx_tensor = torch.tensor(visible_indices, dtype=torch.int64)

        eye_n = torch.eye(n, dtype=torch.float32) if n > 0 else torch.empty((0, 0), dtype=torch.float32)
        use_backward_rollout = num_blocks < n
        a_hats: list[torch.Tensor] = []
        rollout_mat: torch.Tensor = eye_n

        layers_out: list[dict[str, Any]] = []
        cka_vecs: list[torch.Tensor | None] = []

        prev_units: torch.Tensor | None = None
        prev_valid: torch.Tensor | None = None
        final_units: torch.Tensor | None = None
        final_valid: torch.Tensor | None = None

        for layer_idx in range(num_layers):
            if ctx is not None:
                ctx.check()
                if hasattr(ctx, "progress"):
                    ctx.progress(.78+.21*layer_idx/num_layers, f"Patch analysis · layer {layer_idx} of {num_blocks}")

            raw_state = states[layer_idx]
            if raw_state.ndim != 2 or int(raw_state.shape[0]) != n:
                raise ValueError(
                    f"State at layer {layer_idx} must have shape ({n}, D), got {tuple(raw_state.shape)}"
                )
            d = int(raw_state.shape[1])
            x = _sanitize_tensor(raw_state, torch.float64)

            norms, units, valid = _norms_and_units(x)
            norm_list = [_safe_float(v, 0.0) for v in norms.tolist()]

            if n == 0:
                attn_list: list[float] = []
                rollout_list: list[float] = []
                sim_list: list[float] = []
                drift_list: list[float] = []
                mean_drift = 0.0
                context_shift: list[float | None] = []
            else:
                if layer_idx == 0:
                    attn_list = [1.0 if i == anchor_idx else 0.0 for i in range(n)]
                    rollout_list = [1.0 if i == anchor_idx else 0.0 for i in range(n)]
                else:
                    a_norm = _sanitize_attention(attention[layer_idx - 1], n)
                    attn_list = [
                        _safe_float(v, 0.0, 1.0) for v in a_norm[anchor_idx].tolist()
                    ]

                    a_res = a_norm + eye_n
                    a_hat = a_res / a_res.sum(dim=-1, keepdim=True)
                    if use_backward_rollout:
                        a_hats.append(a_hat)
                        r_vec = a_hats[-1][anchor_idx]
                        for k in range(len(a_hats) - 2, -1, -1):
                            r_vec = r_vec @ a_hats[k]
                    else:
                        rollout_mat = a_hat @ rollout_mat
                        r_vec = rollout_mat[anchor_idx]

                    r_vec = r_vec.clamp(min=0.0)
                    r_sum = float(r_vec.sum().item())
                    if math.isfinite(r_sum) and r_sum > 0.0:
                        r_vec = r_vec / r_sum
                    rollout_list = [
                        _safe_float(v, 0.0, 1.0) for v in r_vec.tolist()
                    ]

                if bool(valid[anchor_idx].item()):
                    sims = (units @ units[anchor_idx]).clamp(-1.0, 1.0)
                    sims = torch.where(valid, sims, torch.zeros_like(sims))
                    sim_list = [_safe_float(v, -1.0, 1.0) for v in sims.tolist()]
                else:
                    sim_list = [0.0] * n

                if layer_idx == 0 or prev_units is None or prev_valid is None:
                    drift_list = [0.0] * n
                    mean_drift = 0.0
                else:
                    if prev_units.shape[1] == d:
                        drift_t = _cosine_distance(units, valid, prev_units, prev_valid)
                    else:
                        drift_t = torch.ones(n, dtype=torch.float64)
                    drift_list = [_safe_float(v, 0.0, 2.0) for v in drift_t.tolist()]
                    mean_drift = _safe_float(float(drift_t.mean().item()), 0.0, 2.0)

                context_shift = [None] * n
                if context is not None and len(visible_indices) > 0:
                    raw_ctx = context[layer_idx]
                    if raw_ctx.ndim != 2 or raw_ctx.shape != (len(visible_indices), d):
                        raise ValueError(
                            f"Context at layer {layer_idx} must have shape "
                            f"({len(visible_indices)}, {d}), got {tuple(raw_ctx.shape)}"
                        )
                    ctx_x = _sanitize_tensor(raw_ctx, torch.float64)
                    _, ctx_units, ctx_valid = _norms_and_units(ctx_x)
                    vis_units = units.index_select(0, visible_idx_tensor)
                    vis_valid = valid.index_select(0, visible_idx_tensor)
                    vis_dist = _cosine_distance(
                        vis_units, vis_valid, ctx_units, ctx_valid
                    )
                    for pos, v_idx in enumerate(visible_indices):
                        context_shift[v_idx] = _safe_float(
                            float(vis_dist[pos].item()), 0.0, 2.0
                        )

            pca_rgb, erank, cka_vec, x_s = _spectral_metrics(x)
            cluster_labels = _deterministic_kmeans(x_s, n, clusters)

            cka_vecs.append(cka_vec)
            layers_out.append(
                {
                    "layer": layer_idx,
                    "norm": norm_list,
                    "attention": attn_list,
                    "rollout": rollout_list,
                    "similarity": sim_list,
                    "drift": drift_list,
                    "context_shift": context_shift,
                    "pca": pca_rgb,
                    "clusters": cluster_labels,
                    "effective_rank": erank,
                    "cka_final": 0.0,
                    "mean_drift": mean_drift,
                }
            )

            prev_units = units
            prev_valid = valid
            if layer_idx == num_layers - 1:
                final_units = units
                final_valid = valid

        cka_matrix: list[list[float]] = [[0.0] * num_layers for _ in range(num_layers)]
        valid_cka = [i for i, vec in enumerate(cka_vecs) if vec is not None]
        if valid_cka:
            stacked = torch.stack([cka_vecs[i] for i in valid_cka], dim=0)  # type: ignore[misc]
            gram_dots = stacked @ stacked.T
            gram_dots = 0.5 * (gram_dots + gram_dots.T)
            gram_dots = gram_dots.clamp(0.0, 1.0)
            dots_list = gram_dots.tolist()
            for a_pos, i in enumerate(valid_cka):
                for b_pos, j in enumerate(valid_cka):
                    if i == j:
                        cka_matrix[i][j] = 1.0
                    else:
                        cka_matrix[i][j] = _safe_float(dots_list[a_pos][b_pos], 0.0, 1.0)

        last_idx = num_layers - 1
        for i, entry in enumerate(layers_out):
            entry["cka_final"] = cka_matrix[i][last_idx]

        temporal: list[float] = []
        if t_dim > 0:
            temporal.append(0.0)
            spatial = h_dim * w_dim
            if (
                t_dim > 1
                and spatial > 0
                and final_units is not None
                and final_valid is not None
            ):
                u_t = final_units.reshape(t_dim, spatial, -1)
                v_t = final_valid.reshape(t_dim, spatial)
                for t in range(1, t_dim):
                    dist_t = _cosine_distance(u_t[t], v_t[t], u_t[t - 1], v_t[t - 1])
                    temporal.append(_safe_float(float(dist_t.mean().item()), 0.0, 2.0))
            else:
                temporal.extend([0.0] * (t_dim - 1))

        return {
            "layers": layers_out,
            "cka": cka_matrix,
            "temporal": temporal,
        }
