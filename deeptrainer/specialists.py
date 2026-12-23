"""Estimate routing trade-offs with physically sliced local FP32 decoders.

Contribution magnitudes are calibration proxies, not independence guarantees.
Only the held-out comparison measures prediction drift.
"""
import numpy as np

from .common import atomic_json, canonical, digest, guard
from .inference import _checked_ids, forward
from .models import load_model


def _groups(profiles, count, ctx):
    """Deterministic farthest-first k-means in square-root demand space."""
    x = np.sqrt(profiles.reshape(len(profiles), -1))
    centers = [x[0]]
    for _ in range(1, count):
        ctx.check()
        d = ((x - centers[-1]) ** 2).sum(axis=1)
        nearest = d if len(centers) == 1 else np.minimum(nearest, d)
        if nearest.max() == 0:
            raise ValueError("Need more distinct calibration activation profiles")
        centers.append(x[nearest.argmax()])
    previous = None
    for _ in range(50):
        ctx.check()
        dist = np.stack([((x - c)**2).sum(axis=1) for c in centers])
        labels = dist.argmin(axis=0)
        if np.array_equal(labels, previous):
            break
        if len(np.unique(labels)) < count:
            # Keep the last nonempty partition on a centroid tie.
            labels = previous
            break
        centers = [x[labels == i].mean(axis=0) for i in range(count)]
        previous = labels
    return [np.flatnonzero(labels == i).tolist() for i in range(count)]


def _owners(demand):
    """Reserve balanced slots first for units with the costliest second choice."""
    nodes, units = demand.shape
    remaining = [units // nodes + (i < units % nodes) for i in range(nodes)]
    ranking = np.argsort(-demand, axis=0, kind="stable")
    best, second = np.take_along_axis(demand, ranking[:2], axis=0)
    owner = np.empty(units, dtype=int)
    for u in np.argsort(second - best, kind="stable"):
        i = next(i for i in ranking[:, u] if remaining[i])
        owner[u] = i
        remaining[i] -= 1
    return owner


def _assign(demand, heads, overlap, ctx):
    nodes = len(demand)
    residual = np.zeros((nodes, nodes))
    owners = []
    machines = [[] for _ in range(nodes)]
    for layer in demand.transpose(1, 0, 2):
        ctx.check()
        owners.append({})
        for machine in machines:
            machine.append({})
        for kind, scores in (("heads", layer[:, :heads]), ("neurons", layer[:, heads:])):
            owner = _owners(scores)
            owners[-1][kind] = owner.tolist()
            for i, local in enumerate(scores):
                keep = owner == i
                others = np.flatnonzero(~keep)
                budget = len(others) * overlap // 100
                order = np.argsort(-local[others], kind="stable")
                keep[others[order[:budget]]] = True
                machines[i][-1][kind] = np.flatnonzero(keep).tolist()
                residual[i] += np.bincount(owner[~keep], weights=local[~keep], minlength=nodes)
    totals = demand.sum(axis=(1, 2))
    if (totals <= 0).any():
        raise ValueError("No measurable contribution for a calibration group")
    return owners, machines, float(residual.sum() / totals.sum()), (residual / totals[:, None]).tolist()


def _compact(config, weights, machine, ctx):
    """Gather only retained units. Unsliced tensors are shared but costed on every replica."""
    import torch
    compact = dict(weights)
    depth = config["head_width"]
    real = config.get("family") == "pythia"
    for i, block in enumerate(machine):
        ctx.check()
        heads = torch.tensor(block["heads"])
        neurons = torch.tensor(block["neurons"])
        channels = (heads[:, None] * depth + torch.arange(depth)).flatten()
        if real:
            key = f"gpt_neox.layers.{i}."
            # The fused axis packs all Q,K,V channels of one head before the next.
            qkv = (heads[:, None] * (3 * depth) + torch.arange(3 * depth)).flatten()
            for suffix in ("weight", "bias"):
                for field, indices in (("attention.query_key_value.", qkv),
                                       ("mlp.dense_h_to_4h.", neurons)):
                    k = key + field + suffix
                    compact[k] = weights[k].index_select(0, indices)
            for field, indices in (("attention.dense.weight", channels),
                                   ("mlp.dense_4h_to_h.weight", neurons)):
                compact[key + field] = weights[key + field].index_select(1, indices)
        else:
            key = f"blocks.{i}."
            for part in "qkv":
                compact[key + part] = weights[key + part].index_select(1, channels)
            compact[key + "o"] = weights[key + "o"].index_select(0, channels)
            compact[key + "up"] = weights[key + "up"].index_select(1, neurons)
            compact[key + "down"] = weights[key + "down"].index_select(0, neurons)
    cfg = dict(config, heads=len(machine[0]["heads"]), mlp_width=len(machine[0]["neurons"]))
    return cfg, compact


def _profile(config, weights, calibration, ctx):
    import torch
    h, d, w = config["heads"], config["head_width"], config["width"]
    rows = np.zeros((len(calibration), config["layers"], h + config["mlp_width"]))
    projections = []
    norms = []
    for i in range(config["layers"]):
        ctx.check()
        if config.get("family") == "pythia":
            key = f"gpt_neox.layers.{i}."
            out = weights[key + "attention.dense.weight"].T
            down = weights[key + "mlp.dense_4h_to_h.weight"].T
        else:
            key = f"blocks.{i}."
            out, down = weights[key + "o"], weights[key + "down"]
        projections.append(out.reshape(h, d, w))
        norms.append(down.norm(dim=1))

    def measure(name, tensor):
        ctx.check()
        if not name.endswith((".head_output", ".hidden")):
            return
        layer = int(name.split(".")[1])
        if name.endswith(".head_output"):
            values = torch.bmm(tensor[0], projections[layer]).norm(dim=-1).mean(dim=1)
            target = row[layer, :h]
        else:
            values = tensor[0].abs().mean(dim=0) * norms[layer]
            target = row[layer, h:]
        if not values.isfinite().all():
            raise ValueError(f"Nonfinite contribution at {name}")
        total = values.double().sum()
        if total > 0:
            target[:] = (values.double() / total).numpy()

    for index, (row, ids) in enumerate(zip(rows, calibration)):
        forward(weights, torch.tensor([ids]), config, measure)
        ctx.progress(.4 * (index + 1) / len(rows), "Measuring calibration contributions")
    return rows


def _normalize(rows):
    lengths = np.linalg.norm(rows, axis=1)
    if not np.isfinite(lengths).all() or (lengths == 0).any():
        raise ValueError("Cannot route a zero or nonfinite embedding")
    return rows / lengths[:, None]


def route(embeddings, ids, centers):
    queries = _normalize(embeddings[ids].double().mean(0).numpy()[None])
    scores = np.einsum("ij,kj->ik",queries,centers)
    if not np.isfinite(scores).all():
        raise ValueError("Nonfinite routing similarity")
    return int(scores.argmax())


def _route(embeddings, groups, calibration, validation, ctx):
    inputs = np.stack([embeddings[ids].double().mean(0).numpy() for ids in calibration])
    centers = _normalize(np.stack([inputs[group].mean(axis=0) for group in groups]))
    routes = []
    for ids in validation:
        ctx.check()
        routes.append(route(embeddings, ids, centers))
    return routes, centers.tolist()


def _compare(config, weights, machines, validation, routes, reference, ctx):
    import torch
    sizes, stats = [], []
    for index, machine in enumerate(machines):
        cfg, compact = _compact(config, weights, machine, ctx)
        sizes.append(sum(v.numel() * v.element_size() for v in compact.values()))
        tv, matches = [], 0
        for ids, route, baseline in zip(validation, routes, reference, strict=True):
            if route != index:
                continue
            ctx.check()
            logits = forward(compact, torch.tensor([ids]), cfg)[0, -1]
            if not logits.isfinite().all():
                raise ValueError("Nonfinite specialist prediction")
            scores = logits.double().softmax(-1)
            del logits
            tv.append(float((scores - baseline).abs().sum()) / 2)
            matches += int(scores.argmax() == baseline.argmax())
        stats.append(dict(count=len(tv), matches=matches, max_tv=max(tv, default=None)))
        del compact
    return sizes, stats


def analyze(info, calibration, validation, nodes, overlap, ctx, *, sweep=False):
    """Calibrate on the first split only. Test each overlap policy on unseen prompts."""
    import torch
    ctx.check()
    cfg = info["config"]
    if not info["capabilities"]["hooks"] or cfg.get("family") not in ("tiny", "pythia"):
        raise ValueError("Routing analysis requires a mapped TINY or Pythia decoder")
    if type(nodes) is not int or not 2 <= nodes <= min(8, cfg["heads"], cfg["mlp_width"]):
        raise ValueError("Choose 2 to 8 computers with at least one head and neuron each")
    if type(overlap) is not int or not 0 <= overlap <= 90:
        raise ValueError("Overlap must be an integer percentage from 0 to 90")
    limit = min(cfg["max_positions"], 64)
    for name, split in (("calibration", calibration), ("validation", validation)):
        if not isinstance(split, list) or not nodes <= len(split) <= 24:
            raise ValueError(f"Need {nodes} to 24 {name} prompts")
        for ids in split:
            _checked_ids(ids, cfg["vocab"], name)
            if len(ids) > limit:
                raise ValueError(f"Use at most {limit} tokens per {name} prompt")
        if len(set(map(tuple, split))) != len(split):
            raise ValueError(f"Use distinct {name} prompts")
    if set(map(tuple, calibration)).intersection(map(tuple, validation)):
        raise ValueError("Validation prompts must be unseen during calibration")
    n = max(map(len, calibration + validation))
    h, w, m, v = cfg["heads"], cfg["width"], cfg["mlp_width"], cfg["vocab"]
    # Full FP32 weights plus at most one compact copy, forward scratch, held-out
    # distributions, cluster scratch and Python index lists in the manifest.
    guard(8 * info["parameters"] + 4 * n * (v + (h + 24) * w + 4*m + 4*h*n) +
          8 * v * (len(validation) + 5) + 8 * w * (len(calibration) + len(validation) + nodes) +
          cfg["layers"] * (h + m) * (48 * len(calibration) + 128 * (nodes + 1)), ctx.memory)
    with torch.inference_mode():
        config, weights = load_model(info.get("model", ""), info["revision"], ctx)
        profiles = _profile(config, weights, calibration, ctx)
        groups = _groups(profiles, nodes, ctx)
        demand = np.stack([profiles[group].sum(axis=0) for group in groups])
        embeddings = weights["gpt_neox.embed_in.weight" if cfg["family"] == "pythia" else "tokens"]
        routes, centroids = _route(embeddings, groups, calibration, validation, ctx)
        reference = []
        for ids in validation:
            ctx.check()
            logits = forward(weights, torch.tensor([ids]), config)[0, -1]
            if not logits.isfinite().all():
                raise ValueError("Nonfinite reference prediction")
            reference.append(logits.double().softmax(-1))
            del logits
        results = []
        used = 0
        policies = sorted({0, 25, 50, 75, 90, overlap} if sweep else {0, overlap})
        for i, percent in enumerate(policies):
            ctx.progress(.5 + .35*i/len(policies), f"Validating {percent}% overlap")
            owners, machines, missing, dependencies = _assign(demand, h, percent, ctx)
            sizes, stats = _compare(config, weights, machines, validation, routes, reference, ctx)
            max_tv = max(s["max_tv"] for s in stats if s["count"])
            matches = sum(s["matches"] for s in stats)
            key = f"route-{percent}"
            filename = f"specialists/{key}.json"
            candidate = dict(id=key, overlap=percent, sizes=sizes, missing=missing,
                             dependencies=dependencies, groups=groups, routes=routes,
                             heads=[len(machine[0]["heads"]) for machine in machines],
                             neurons=[len(machine[0]["neurons"]) for machine in machines],
                             covered=len(set(routes)) == nodes, max_tv=max_tv, matches=matches,
                             assignment_file=filename, route_stats=stats,
                             calibration_id=digest(calibration), validation_id=digest(validation))
            manifest = dict(candidate, schema="DEEPTRAINER.specialists/1", revision=info["revision"],
                            owners=owners, machines=machines, centroids=centroids,
                            router="cosine of mean token embedding to group mean",
                            demand="mean projected L2 per unit, normalized by prompt, layer and type",
                            purpose="Analysis only. Missing demand does not establish independence.")
            used += len(canonical(manifest))
            guard(used, ctx.disk)
            ctx.check()
            atomic_json(ctx.work / filename, manifest)
            candidate["assignment_digest"] = digest(manifest)
            results.append(candidate)
        return results
