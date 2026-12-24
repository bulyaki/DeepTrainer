"""Bounded projection, comparison and provenance for project figures."""
from collections import Counter
import math

import numpy as np

from .common import canonical, guard


def tsne(x, seed, n_iter, metric, ctx):
    """Exact three-dimensional t-SNE with per-row bandwidth matching."""
    n = len(x)
    if not 4 <= n <= 512:
        raise ValueError("Exact t-SNE requires 4 to 512 samples")
    guard(160*n*n + 32*x.size, ctx.memory)
    perp = min(30., max(2., (n-1)/3.))
    lr = max(10., n/12.)
    if metric == "cosine":
        d2 = np.clip(1 - x@x.T,0,2)**2
        zero = ~x.any(axis=1)
        d2[zero[:,None]&zero[None,:]] = 0
    else:
        norms = np.einsum("ij,ij->i", x, x)
        d2 = np.maximum(0, norms[:,None] + norms[None,:] - 2*x@x.T)
    np.fill_diagonal(d2,0.)
    if not np.any(d2):
        raise ValueError("t-SNE needs distinct rows")
    d2 /= d2.max()
    check = ctx.check
    target_h = math.log(perp)
    p_cond = np.zeros((n, n), dtype=np.float64)
    idx_all = np.arange(n)
    for i in range(n):
        check()
        mask = idx_all != i
        di = d2[i, mask]
        beta = 1.0
        beta_min = -math.inf
        beta_max = math.inf
        pi = np.full(n - 1, 1.0 / (n - 1), dtype=np.float64)
        for _ in range(50):
            scaled = -di * beta
            scaled -= float(np.max(scaled))
            exp_v = np.exp(scaled)
            sum_v = float(np.sum(exp_v))
            if sum_v <= 1e-300:
                pi = np.full(n - 1, 1.0 / (n - 1), dtype=np.float64)
                break
            pi = exp_v / sum_v
            nz = pi > 1e-300
            h_val = -float(np.sum(pi[nz] * np.log(pi[nz])))
            diff = h_val - target_h
            if abs(diff) < 1e-5:
                break
            if diff > 0.0:
                beta_min = beta
                beta = beta * 2.0 if math.isinf(beta_max) else 0.5 * (beta + beta_max)
            else:
                beta_max = beta
                beta = beta * 0.5 if math.isinf(beta_min) else 0.5 * (beta + beta_min)
            beta = min(max(beta, 1e-12), 1e12)
        p_cond[i, mask] = pi
    p = (p_cond + p_cond.T) / (2.0 * n)
    np.fill_diagonal(p, 0.0)
    p = np.maximum(p, 1e-12)
    np.fill_diagonal(p, 0.0)
    p /= float(np.sum(p))

    rng = np.random.default_rng(seed)
    y = rng.normal(0.0, 1e-4, size=(n, 3))
    velocity = np.zeros_like(y)
    gains = np.ones_like(y)
    exag_iters = min(60, n_iter // 4)

    for it in range(n_iter):
        check()
        sq = np.einsum("ij,ij->i", y, y)
        sq_y = sq[:, None] + sq[None, :] - 2.0 * (y @ y.T)
        np.maximum(sq_y, 0.0, out=sq_y)
        inv_q = 1.0 / (1.0 + sq_y)
        np.fill_diagonal(inv_q, 0.0)
        q_sum = max(float(np.sum(inv_q)), 1e-12)
        q = np.maximum(inv_q / q_sum, 1e-12)
        np.fill_diagonal(q, 0.0)

        p_eff = p * 4.0 if it < exag_iters else p
        w = (p_eff - q) * inv_q
        grad = 4.0 * (np.sum(w, axis=1, keepdims=True) * y - (w @ y))

        momentum = 0.5 if it < 50 else 0.8
        same_sign = (grad * velocity) > 0.0
        gains = np.where(same_sign, gains * 0.8, gains + 0.2)
        np.maximum(gains, 0.01, out=gains)

        velocity = momentum * velocity - lr * (gains * grad)
        y += velocity
        y -= np.mean(y, axis=0, keepdims=True)

    sq = np.einsum("ij,ij->i", y, y)
    sq_y = sq[:, None] + sq[None, :] - 2.0 * (y @ y.T)
    np.maximum(sq_y, 0.0, out=sq_y)
    inv_q = 1.0 / (1.0 + sq_y)
    np.fill_diagonal(inv_q, 0.0)
    q = np.maximum(inv_q / max(float(np.sum(inv_q)), 1e-12), 1e-12)
    mask = p > 1e-12
    kl = float(np.sum(p[mask] * np.log(p[mask] / q[mask])))
    kl = max(0.0, kl)

    summary = {
        "kl_divergence": kl,
        "perplexity": float(perp),
        "iterations": n_iter,
        "learning_rate": float(lr),
        "metric": metric,
    }
    return y, summary


def clusters(x, k, groups):
    """Measure agreement with supplied groups in nats, in the input space."""
    if not k:
        return {}
    import torch
    from .jepa_metrics import _deterministic_kmeans
    assignments = _deterministic_kmeans(torch.from_numpy(x), len(x), k)
    a, b = Counter(assignments), Counter(groups)
    n = len(x)
    mi = math.fsum(c/n * math.log(c*n/(a[i]*b[j]))
                   for (i,j),c in Counter(zip(assignments, groups)).items())
    return dict(clusters=assignments, effective_clusters=len(a), mutual_information_nats=mi)


def annotations(values, ids):
    if not isinstance(values, list) or len(values) > 64:
        raise ValueError("Choose at most 64 point annotations")
    notes = {}
    for row in values:
        if (not isinstance(row,dict) or row.keys() != {"id","text"}
                or type(row["id"]) is not int or row["id"] not in ids or row["id"] in notes
                or not isinstance(row["text"],str) or not 1 <= len(row["text"]) <= 100
                or not row["text"].isprintable()):
            raise ValueError("Annotations need a unique plotted id and a single line of text")
        notes[row["id"]] = row["text"]
    return values


def select(value, path):
    """Extract an explicit path or map a suffix over one bounded array."""
    if not isinstance(path,list) or len(path)>12 or path.count("*")>1:
        raise ValueError("Choose a short result path with at most one wildcard")
    for i,key in enumerate(path):
        if key=="*" and isinstance(value,list) and len(value)<=1024:
            return [select(row,path[i+1:]) for row in value]
        if ((type(key) is int and key>=0 and isinstance(value,list)) or
                (isinstance(key,str) and isinstance(value,dict))):
            value=value[key]
        else:
            raise ValueError("Invalid figure path")
    return value


def from_result(project, job, field, path, settings):
    """Materialize only the chosen numeric slice and a verifiable source link."""
    if not isinstance(settings,dict) or settings.keys()-{
            "method","seed","epochs","metric","neighbors","min_dist","labels","groups",
            "normalization","clusters","annotations","positions"}:
        raise ValueError("Unsupported projection option")
    record = project.jobs[job]
    matrix = select(project.result(job)[field],path)
    if not isinstance(matrix,list) or not 4<=len(matrix)<=1024:
        raise ValueError("Select a vector or matrix with 4 to 1024 rows")
    if isinstance(matrix[0],(int,float)):
        matrix = [[i,v] for i,v in enumerate(matrix)]
    if any(not isinstance(row,list) or len(row)>4096 or
           any(type(x) not in (int,float) for x in row) for row in matrix):
        raise ValueError("Select numeric data only")
    guard(len(canonical(matrix)), 1536<<10)
    source = dict(job=job, operation=record["operation"], sha256=record["sha256"], field=field, path=path)
    return dict(source="matrix", matrix=matrix, provenance=source, **settings)


def paths(result):
    """Offer bounded chart candidates, including repeated record columns."""
    choices = {}
    remaining = 8192

    def visit(data, path):
        nonlocal remaining
        remaining -= 1
        if remaining < 0 or len(path)>12 or len(choices)>=128:
            return
        if isinstance(data,dict):
            for key,value in data.items():
                if remaining<=0:
                    break
                visit(value,path+[key])
        elif isinstance(data,list) and data:
            if 4<=len(data)<=1024 and path:
                if isinstance(data[0],dict) and "*" not in path:
                    for key in list(data[0])[:32]:
                        if all(isinstance(row,dict) and key in row for row in data):
                            visit([row[key] for row in data],path+["*",key])
                elif all(type(v) in (int,float) for v in data):
                    choices[f"{'.'.join(map(str,path))}   ·   {len(data)} values"] = path[0],path[1:]
                    return
                elif (isinstance(data[0],list) and 1<=len(data[0])<=4096
                      and all(isinstance(row,list) and len(row)==len(data[0])
                              and all(type(x) in (int,float) for x in row) for row in data)):
                    choices[f"{'.'.join(map(str,path))}   ·   {len(data)} × {len(data[0])}"] = path[0],path[1:]
                    return
            for i,row in enumerate(data[:16]):
                if isinstance(row,(list,dict)):
                    visit(row,path+[i])
    if isinstance(result,dict):
        visit(result,[])
    return choices
