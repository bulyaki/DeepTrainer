"""Measured embedding projections with original-space neighbors and stable row IDs."""
import hashlib
import math
from types import SimpleNamespace

import numpy as np

from .common import digest, guard
from . import figures


def _int(number, lo, hi, name):
    if type(number) is not int or not lo <= number <= hi:
        raise ValueError(f"{name} must be an integer in {lo}–{hi}")
    return number


def _strings(p, key, default):
    rows = p.get(key, default)
    if (not isinstance(rows, list) or len(rows) != len(default) or
            any(not isinstance(s, str) or not 1 <= len(s) <= 128 for s in rows)):
        raise ValueError(f"Supply one short {key} entry per input row")
    return rows


def _selection(p, n, layers, width, ctx):
    selected = p.get("positions", list(range(n)))
    depths = p.get("depths", [p.get("depth", -1)])
    if (not isinstance(selected, list) or not 4 <= len(selected) <= 1024
            or any(type(i) is not int or not 0 <= i < n for i in selected)
            or len(set(selected)) != len(selected)):
        raise ValueError("Choose 4–1024 distinct source positions")
    if not isinstance(depths, list) or not 1 <= len(depths) <= 8 or ("depths" in p and "depth" in p):
        raise ValueError("Use depth or choose up to eight depths")
    chosen = [layers if i == -1 and type(i) is int else _int(i, 0, layers, "Depth") for i in depths]
    if len(set(chosen)) != len(chosen):
        raise ValueError("Choose distinct depths")
    m = len(selected)
    values = m * width * len(chosen)
    guard(values * 4, 16 << 20)
    guard(96 * values + 128 * m*m + 8192 * m * len(chosen), ctx.memory)
    guard(28 * values + 3072 * m * len(chosen), ctx.disk)
    return selected, chosen


def _matrix(p, ctx):
    matrix = p["matrix"]
    if not isinstance(matrix, list) or not 4 <= len(matrix) <= 1024 or not isinstance(matrix[0], list):
        raise ValueError("Provide a matrix with 4–1024 rows")
    width = _int(len(matrix[0]), 1, 4096, "Width")
    positions, _ = _selection(p, len(matrix), 0, width, ctx)
    guard(len(matrix) * width * 16, ctx.memory)
    for row in matrix:
        ctx.check()
        if not isinstance(row, list) or len(row) != width or any(
                type(x) not in (int, float) or not -1e30 <= x <= 1e30 for x in row):
            raise ValueError("Rows must have equal lengths and finite numeric coordinates within ±1e30")
    labels = [f"Row {i}" for i in range(len(matrix))]
    return {0: np.asarray(matrix, dtype=np.float64)[positions]}, positions, labels, ["Input"]*len(matrix), {
        "name": "User matrix", "revision": digest(matrix), "input_id": digest(matrix)}


def _language(p, ctx):
    import torch
    from . import models, real, inference
    path = p.get("model", "")
    info = models.inspect_model(path, ctx)
    cfg = info["config"]
    if not info["capabilities"]["hooks"]:
        raise ValueError("Token projection needs TINY or a supported Pythia checkpoint")
    if p.get("revision", info["revision"]) != info["revision"]:
        raise ValueError("Model revision changed")
    codec = real.tokenizer(path) if info["capabilities"]["text"] else None
    if "text" in p:
        if "ids" in p or not codec or not isinstance(p["text"], str) or len(p["text"]) > 8192:
            raise ValueError("Supply only short text with a local tokenizer, or use explicit IDs")
        raw = codec.encode(p["text"]).ids
    else:
        raw = p.get("ids", EXAMPLES["cloud"]["ids"])
    ids = inference._checked_ids(raw, cfg["vocab"], "cloud")
    n = len(ids)
    _int(n, 4, min(cfg["max_positions"], 1024), "Token count")
    positions, depths = _selection(p, n, cfg["layers"], cfg["width"], ctx)
    guard(4 * (info["parameters"] + n * (cfg["vocab"] + cfg["width"]*(12+len(depths)) +
          cfg["mlp_width"]*3 + 4*n*cfg["heads"])), ctx.memory)
    config, weights = models.load_model(path, info["revision"], ctx)
    names = {"embeddings" if depth == 0 else f"blocks.{depth-1}.output":depth for depth in depths}
    data = {}

    def observe(name, x):
        ctx.check()
        if name in names:
            data[names[name]] = x[0, positions].cpu().numpy()
            ctx.progress(.08 + .29*len(data)/len(names), f"Captured token depth {names[name]}")

    with torch.inference_mode():
        inference.forward(weights, torch.tensor([ids]), config, observe)
    labels = [((codec.decode([x],skip_special_tokens=False) if codec else "") or f"Token {x}")[:128] for x in ids]
    return {d:data[d] for d in depths}, positions, labels, [f"ID {x}" for x in ids], dict(
        name=cfg["family"].upper(), revision=info["revision"], input_id=digest(ids),
        tokens=[ids[i] for i in positions])


def _patches(p, ctx):
    import torch
    from . import jepa
    adapter = jepa._adapter(p["source"])
    path, paths = p.get("checkpoint", ""), p.get("images", [])
    if not isinstance(path,str) or not isinstance(paths,list) or not all(isinstance(v,str) and v for v in paths):
        raise ValueError("Choose a checkpoint folder and a list of image paths")
    cfg = adapter.describe(path)
    count = len(paths) or cfg["frames"]
    grid = jepa._grid(cfg, count)
    n = math.prod(grid)
    positions, depths = _selection(p, n, cfg["layers"], cfg["width"], ctx)
    guard(32*count*cfg["size"]**2 + 4*(cfg["layers"]+1)*n*(cfg["width"]+n), ctx.memory)
    rgb, _ = jepa._frames(paths, count, cfg["size"], ctx)
    pixels = ((rgb.float()/255-torch.tensor(cfg["mean"]))/torch.tensor(cfg["std"])).permute(0,3,1,2).contiguous()
    stage = SimpleNamespace(memory=ctx.memory, check=ctx.check, progress=lambda v,s:ctx.progress(.04+.33*v,s))
    with torch.inference_mode():
        full = adapter.encode(path, pixels, stage)
        if (full["grid"] != grid or adapter.describe(path) != cfg
                or p.get("revision",full["revision"]) != full["revision"]):
            raise ValueError("JEPA source changed")
        data = {depth:full["states"][depth][positions].cpu().numpy() for depth in depths}
    labels, groups = [], []
    for t,y,x in np.ndindex(*grid):
        labels.append(f"t{t} · y{y} x{x}")
        groups.append(f"Tubelet {t}" if grid[0]>1 else f"Row {y}")
    return data, positions, labels, groups, dict(name=("I-JEPA" if p["source"]=="ijepa" else "V-JEPA 2")+
        (" · local checkpoint" if path else " · untrained demo"), revision=full["revision"], grid=grid,
        tubelet=cfg["tubelet"], generated=not paths, input_id=hashlib.sha256(rgb.numpy().tobytes()).hexdigest())


def _values(x, metric):
    if metric == "cosine":
        norms = np.linalg.norm(x, axis=1, keepdims=True)
        return x / np.where(norms > 0, norms, 1.)
    return x


def _nearest(x, metric, k, ctx):
    import torch
    x = _values(x, metric)
    table = torch.from_numpy(np.ascontiguousarray(x))
    zero = ~x.any(axis=1)
    indexes, distances = [], []
    for start in range(0, len(x), 64):
        ctx.check()
        part = x[start:start+64]
        ids = np.arange(start, start+len(part))
        if metric == "cosine":
            d = np.clip(1 - np.dot(part,x.T), 0, 2)
            d[zero[ids,None]&zero[None,:]] = 0
        else:
            # Direct differences preserve distances between close, high-magnitude vectors.
            d = torch.cdist(table[start:start+64], table,
                            compute_mode="donot_use_mm_for_euclid_dist").numpy()
        d[np.arange(len(part)),ids] = np.inf
        nearest = np.argsort(d, axis=1, kind="stable")[:,:k]
        indexes.extend(nearest.tolist())
        distances.extend(np.take_along_axis(d,nearest,axis=1).tolist())
    return indexes, distances


def _pca(x):
    x = x - x.mean(0)
    # Solve the smaller covariance problem. Canonical signs keep camera axes stable.
    if len(x) <= x.shape[1]:
        w, u = np.linalg.eigh(np.dot(x,x.T))
        w[w < max(w[-1],0)*np.finfo(float).eps*len(w)] = 0
        z = u[:,::-1][:,:3] * np.sqrt(w[::-1][:3].clip(0))
    else:
        w, u = np.linalg.eigh(np.dot(x.T,x))
        z = np.dot(x,u[:,::-1][:,:3])
    z = np.pad(z, ((0,0),(0,3-z.shape[1])))
    z *= np.where(z[np.argmax(abs(z),axis=0),np.arange(3)] < 0, -1., 1.)
    var = (z*z).sum(0)
    return z, (var/(w.clip(0).sum() or 1.)).tolist()


def cloud(params, ctx):
    """Fit one three-axis projection per depth, preserving the source row index."""
    ctx.check()
    p = params
    source = p.get("source","language")
    method, metric = p.get("method","pca"), p.get("metric","euclidean")
    if method not in ("pca","umap","tsne") or metric not in ("euclidean","cosine"):
        raise ValueError("Select PCA, t-SNE or UMAP and Euclidean or cosine distance")
    seed = _int(p.get("seed",42), 0, 2**31-1, "Seed")
    epochs = _int(p.get("epochs",120), 10, 500, "Epochs")
    md = p.get("min_dist",.1)
    if type(md) not in (int,float) or not 0 <= md <= 1:
        raise ValueError("Minimum distance must lie between zero and one")
    ctx.progress(.01,"Preparing source vectors")
    if source == "language":
        arrays, ids, labels, groups, info = _language(p, ctx)
    elif source in ("ijepa","vjepa2"):
        arrays, ids, labels, groups, info = _patches(p, ctx)
    elif source == "matrix" and "matrix" in p:
        arrays, ids, labels, groups, info = _matrix(p, ctx)
    else:
        raise ValueError("Choose a language model, ijepa, vjepa2 or a labeled matrix")
    total, n = len(labels), len(ids)
    k = _int(p.get("neighbors", min(12,n-1)), 2, min(64,n-1), "Neighbors")
    labels, groups = _strings(p,"labels",labels), _strings(p,"groups",groups)
    normalization = p.get("normalization","none")
    if normalization not in ("none","center","zscore"):
        raise ValueError("Choose none, center or zscore")
    annotations = figures.annotations(p.get("annotations",[]), ids)
    clusters = _int(p.get("clusters",0), 0, min(n,32), "Clusters")
    notes = ["Neighbors use the input space after normalization. Plot distances can be misleading.",
             "Each depth is fitted independently. Compare neighborhoods, not absolute movement."]
    if method == "tsne":
        notes.append("t-SNE emphasizes local neighborhoods. Cluster size and separation can mislead.")
    if clusters:
        notes.append("K-means uses input vectors. Mutual information measures association with the supplied groups, without chance correction.")
    results = []
    for index,(depth, values) in enumerate(arrays.items()):
        start, span = .4 + .59*index/len(arrays), .59/len(arrays)
        ctx.check()
        ctx.progress(start,f"Depth {depth} · Measuring original neighbors")
        x = np.ascontiguousarray(values, dtype=np.float64)
        if not np.isfinite(x).all() or abs(x).max() > 1e30:
            raise ValueError("Invalid activation values")
        raw = x
        if normalization != "none":
            x = x - x.mean(axis=0)
            if normalization == "zscore":
                dev = x.std(axis=0)
                x /= np.where(dev>0,dev,1.)
        mining = figures.clusters(x, clusters, [groups[i] for i in ids])
        nearest, distance = _nearest(x, metric, k, ctx)
        ctx.progress(start+span*.1, f"Depth {depth} · Fitting {method.upper()}")
        var = None
        if method == "pca":
            z, var = _pca(_values(x,metric))
        elif method == "tsne":
            z, mining["tsne"] = figures.tsne(_values(x,metric), seed, epochs, metric, ctx)
        else:
            from .manifold import umap
            epoch = 0
            def check_epoch():
                nonlocal epoch
                ctx.check()
                epoch += 1
                ctx.progress(start+span*(.1+.77*epoch/epochs),
                             f"Depth {depth} · UMAP epoch {epoch} of {epochs}")
            stage = SimpleNamespace(check=check_epoch)
            z = np.asarray(umap(x, neighbors=k, min_dist=md, epochs=epochs, seed=seed,
                                metric=metric, ctx=stage), dtype=np.float64)
        if z.shape != (n,3) or not np.isfinite(z).all():
            raise ValueError("Invalid projection")
        ctx.progress(start+span*.9,f"Depth {depth} · Comparing neighborhoods")
        projected, _ = _nearest(z, "euclidean", k, ctx)
        recall = [len(set(a).intersection(b))/k for a,b in zip(nearest,projected)]
        results.append(dict(depth=depth, xyz=z.tolist(), vectors=raw.tolist(), explained=var, **mining,
                            nearest=[[ids[i] for i in row] for row in nearest], distances=distance,
                            recall=recall, preservation=float(np.mean(recall))))
    ctx.progress(1.,"Projection ready")
    return dict(schema="DEEPTRAINER.cloud/1", source=source, **info, dimensions=x.shape[1],
                source_count=total, count=n, ids=ids, labels=[labels[i] for i in ids],
                groups=[groups[i] for i in ids], layers=results, method=method, metric=metric,
                neighbors=k, seed=seed, min_dist=md, epochs=epochs, subsampled=n!=total,
                preservation=results[0]["preservation"],
                notes=notes, annotations=annotations, normalization=normalization,
                clusters=clusters, provenance=p.get("provenance"))


OPERATIONS = {"cloud":cloud}
EXAMPLES = {"cloud":dict(source="language", model="", ids=[1,3,7,9,4,2,6,8,1,7,6,8,5,1,9,7],
                         depths=[0,-1], method="pca", metric="euclidean", neighbors=3, seed=42,
                         min_dist=.1, epochs=120, normalization="none", clusters=0, annotations=[])}
