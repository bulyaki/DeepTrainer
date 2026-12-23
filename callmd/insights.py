"""Prompt-scale, worker-only measurements for the visual explorer."""
import math

import numpy as np

from .common import canonical, guard
from .inference import _checked_ids, forward
from .models import inspect_model, load_model
from .real import tokenizer


def _clusters(x):
    """Ward linkage in the original space. Break ties by earliest position."""
    n = len(x)
    target = min(3, math.ceil(math.sqrt(n)))
    groups = [[i] for i in range(n)]
    centers = x.copy()
    while len(groups) > 1:
        sizes = np.array([len(g) for g in groups])
        a, b = np.triu_indices(len(groups), 1)
        delta = centers[a] - centers[b]
        costs = np.einsum("ij,ij->i", delta, delta) * sizes[a] * sizes[b] / (sizes[a] + sizes[b])
        k = costs.argmin()
        # Never split identical representations just to populate each colour.
        if len(groups) <= target and costs[k] > 0:
            break
        i, j = a[k], b[k]
        groups[i].extend(groups.pop(j))
        centers[i] = x[groups[i]].mean(axis=0)
        centers = np.delete(centers, j, axis=0)
    labels = np.empty(n, dtype=int)
    for index, group in enumerate(groups):
        labels[group] = index
    return labels.tolist()


def _patterns(x):
    """Only the displayed coordinates use PCA. Comparisons use all dimensions."""
    centered = x - x.mean(axis=0)
    u, s, _ = np.linalg.svd(centered, full_matrices=False)
    points = np.zeros((len(x), 2))
    for j, scale in enumerate(s[:2]):
        axis = u[:, j]
        points[:, j] = axis * scale * np.sign(axis[np.abs(axis).argmax()])
    energy = s**2
    explained = float(energy[:2].sum() / energy.sum()) if energy.sum() else 0.0

    norms = np.linalg.norm(x, axis=1)
    unit = x / np.where(norms > 0, norms, 1)[:, None]
    cos = (unit @ unit.T).clip(-1, 1)
    cos[:, norms == 0] = cos[norms == 0, :] = -np.inf
    np.fill_diagonal(cos, -np.inf)
    nearest = [dict(index=int(j), cosine=float(row[j])) if np.isfinite(row[j]) else None
               for row, j in zip(cos, cos.argmax(axis=1))]
    return dict(points=points.tolist(), explained=explained, clusters=_clusters(x), nearest=nearest)


def _readout(x, weights, config):
    """Apply the checkpoint's actual final norm and vocabulary projection."""
    import torch
    from torch.nn import functional as F
    if config.get("family") == "pythia":
        prefix = "gpt_neox.final_layer_norm."
        norm = F.layer_norm(x, (config["width"],), weights[prefix+"weight"],
                            weights[prefix+"bias"], config["layer_norm_eps"])
        return F.linear(norm, weights["embed_out.weight"])
    norm = x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) +
                           config["rms_epsilon"]) * weights["final_norm"]
    return norm @ weights["tokens" if config.get("tied_output", "tokens") else "output"].T


def explore(params, ctx):
    import torch

    ctx.check()
    path = params.get("model", "")
    info = inspect_model(path, ctx)
    revision = info["revision"]
    if params.get("revision", revision) != revision:
        raise ValueError("Model revision mismatch. Relink the original checkpoint.")
    if not info["capabilities"]["hooks"]:
        raise ValueError(info["diagnostics"][0])
    cfg = info["config"]
    if ("text" in params) == ("ids" in params):
        raise ValueError("Supply either text or token IDs")
    codec = tokenizer(path) if info["capabilities"]["text"] else None
    if "text" in params:
        if not codec:
            raise ValueError("Tokenizer unavailable. Enter explicit token IDs.")
        if not isinstance(params["text"], str) or len(params["text"]) > 4096:
            raise ValueError("Enter a short text prompt of up to 24 tokens")
        raw = codec.encode(params["text"]).ids
    else:
        raw = params["ids"]
    limit = min(24, cfg["max_positions"])
    if not isinstance(raw, list) or not 1 <= len(raw) <= limit:
        raise ValueError(f"Explore needs 1 to {limit} tokens. Edit the prompt and retry.")
    ids = _checked_ids(raw, cfg["vocab"], "prompt")
    ablate = params.get("ablate")
    if ablate is not None and not (isinstance(ablate, list) and len(ablate) == 2 and
            all(type(i) is int and 0 <= i < count for i, count in zip(ablate, (cfg["layers"], cfg["heads"])))):
        raise ValueError("Select a valid layer and head to ablate")
    sweep = params.get("sweep", False)
    if type(sweep) is not bool or (sweep and ablate is not None):
        raise ValueError("Choose a single head or a comparison across heads")
    count = cfg["layers"] * cfg["heads"]
    if sweep and count > 64:
        raise ValueError("A comparison is limited to 64 heads. Test an individual head instead.")

    n = len(ids)
    cells = n * n * cfg["heads"] * cfg["layers"]
    if 4 * cells > 512 * 1024:
        raise ValueError("Too many attention cells for this model. Shorten the prompt.")
    # Weights, forward and scoring, pairwise Ward scratch, serialized maps.
    guard(4 * (info["parameters"] + n * (cfg["vocab"] * 7 + 3 * cfg["mlp_width"] +
                                       cfg["layers"] * cfg["width"])) +
          8 * (2 * n**2 + 24 * n) * cfg["width"] + 64 * cells, ctx.memory)
    config, weights = load_model(path, revision, ctx)
    layers = []
    residuals = []

    def label(token):
        return (codec.decode([token], skip_special_tokens=False) if codec else "") or str(token)

    def observe(name, tensor):
        nonlocal source, attention
        ctx.check()
        if name.endswith(".input"):
            source = tensor[0].double().numpy()
        elif name.endswith(".attention"):
            attention = tensor[0].double().numpy().round(6)
        elif name.endswith(".output"):
            out = tensor[0].double().numpy()
            if not (np.isfinite(out).all() and np.isfinite(attention).all()):
                raise FloatingPointError(f"Nonfinite activation at {name}")
            change = np.sqrt(np.mean((out - source)**2, axis=1))
            layers.append(dict(attention=attention.tolist(), change=change.tolist(), **_patterns(out)))
            residuals.append(tensor)
            ctx.progress(.35 * len(layers) / cfg["layers"], f"Measured {name}")

    def remove_head(name, tensor):
        ctx.check()
        if name == f"blocks.{li}.head_output":
            edited = tensor.clone()
            edited[:, hi] = 0
            return edited

    source = attention = None
    predictions = []
    with torch.inference_mode():
        tokens = torch.tensor([ids])
        logits = forward(weights, tokens, config, observe)[0]
        for row in logits:
            ctx.check()
            if not row.isfinite().all():
                raise FloatingPointError("Nonfinite prediction")
            probs = row.double().softmax(-1)
            entropy = float(torch.special.entr(probs).sum()) / math.log(2)
            ranked = row.argsort(descending=True, stable=True)[:5].tolist()
            top = [dict(id=i, label=label(i), p=float(probs[i])) for i in ranked]
            predictions.append(dict(top=top, entropy=entropy, ablated_p=None))
        # Keep one projected vocabulary at a time. Track the same final candidates
        # at every depth, even when they are absent from that layer's top five.
        for index, (block, residual) in enumerate(zip(layers, residuals, strict=True)):
            ctx.progress(.35 + .25 * index / len(layers), f"Reading layer {index+1}")
            rows = logits if index == len(layers)-1 else _readout(residual, weights, config)[0]
            block["lens"] = []
            for row, pred in zip(rows, predictions, strict=True):
                ctx.check()
                if not row.isfinite().all():
                    raise FloatingPointError("Nonfinite layer readout")
                probs = row.double().softmax(-1)
                best = int(row.argmax())
                ids_at_rank = [choice["id"] for choice in pred["top"]]
                block["lens"].append(dict(id=best, label=label(best), p=float(probs[best]),
                    candidates=probs[ids_at_rank].tolist()))
            del rows
        residuals.clear()

        heads = [divmod(i, cfg["heads"]) for i in range(count)] if sweep else (
            [ablate] if ablate is not None else [])
        effects = []
        for i, (li, hi) in enumerate(heads):
            ctx.progress(.6 + .4 * i / len(heads), f"Testing head {i+1} of {len(heads)}")
            altered = forward(weights, tokens, config, remove_head)[0]
            effect = dict(layer=li, head=hi, p=[], winner=[], tv=[])
            for row, base, prediction in zip(altered, logits, predictions, strict=True):
                ctx.check()
                if not row.isfinite().all():
                    raise FloatingPointError("Nonfinite prediction during ablation")
                winner = prediction["top"][0]["id"]
                probs = row.double().softmax(-1)
                effect["p"].append(float(probs[winner]))
                effect["winner"].append(int(row.argmax()))
                effect["tv"].append(float((base.double().softmax(-1) - probs).abs().sum()/2))
                if ablate is not None:
                    prediction["ablated_p"] = effect["p"][-1]
            effects.append(effect)
            del altered

    result = dict(revision=revision, ids=ids, labels=[label(i) for i in ids], predictions=predictions,
                  ablate=ablate, layers=layers, effects=effects,
                  method="Final normalization and output weights at each block. "
                         "Each head test zeroes one head at every position in an independent run.")
    if len(canonical(result)) > 512 * 1024:
        raise ValueError("Visual result too large. Shorten the prompt and retry.")
    ctx.progress(1., "Prompt measured")
    return result


OPERATIONS = {"explore": explore}
EXAMPLES = {"explore": {"model": "", "ids": [1, 3, 7]}}
