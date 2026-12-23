"""Reopenable local specialist decoders with a separate full-model quality check."""
from pathlib import Path
import tempfile

from . import models, specialists
from .common import atomic_json, canonical, digest, file_sha, file_signature, guard
from .inference import _checked_ids, forward


def _gate(stats, threshold):
    return all(type(s["count"]) is int and 0 < s["count"] <= 24 and s["matches"] == s["count"] and
               0 <= s["max_tv"] <= threshold for s in stats)


def _scratch(cfg, n):
    return (4*n*(cfg["vocab"] + 4*cfg["mlp_width"] + 4*cfg["heads"]*n + 24*cfg["width"]) +
            32*cfg["vocab"])


def _decoder(root, item, info, ctx):
    import torch
    from safetensors.torch import load_file
    ctx.check()
    source = models.contained(root, item["file"])
    snap = file_signature(source.stat())
    guard(source.stat().st_size, ctx.memory)
    if file_sha(source) != item["sha256"]:
        raise ValueError("Compact weights changed. Export again.")
    if not (type(item["heads"]) is int and 0 < item["heads"] <= info["config"]["heads"] and
            type(item["neurons"]) is int and 0 < item["neurons"] <= info["config"]["mlp_width"]):
        raise ValueError("Invalid compact decoder dimensions")
    config = dict(info["config"], heads=item["heads"], mlp_width=item["neurons"])
    compact = load_file(str(source))
    if file_signature(source.stat()) != snap or compact.keys() != info["tensors"].keys():
        raise ValueError("Compact checkpoint no longer matches this model")
    if sum(w.numel()*w.element_size() for w in compact.values()) != item["bytes"]:
        raise ValueError("Compact tensor sizes changed")
    channels = item["heads"] * config["head_width"]
    neurons = item["neurons"]
    slices = ({"attention.query_key_value.weight":(0,3*channels),
               "attention.query_key_value.bias":(0,3*channels),
               "attention.dense.weight":(1,channels),
               "mlp.dense_h_to_4h.weight":(0,neurons),
               "mlp.dense_h_to_4h.bias":(0,neurons),
               "mlp.dense_4h_to_h.weight":(1,neurons)} if config["family"]=="pythia" else
              {"q":(1,channels), "k":(1,channels), "v":(1,channels), "o":(0,channels),
               "up":(1,neurons), "down":(0,neurons)})
    for name, tensor in compact.items():
        shape = list(info["tensors"][name]["shape"])
        field = name.split(".", 3 if config["family"]=="pythia" else 2)[-1]
        if field in slices:
            axis, length = slices[field]
            shape[axis] = length
        if tensor.dtype != torch.float32 or list(tensor.shape) != shape:
            raise ValueError(f"Incompatible compact tensor {name}")
    return config, models.align_tiny(compact, config)


def _score(cfg, weights, ids, ctx):
    import torch
    ctx.check()
    logits = forward(weights, torch.tensor([ids]), cfg)[0,-1]
    if not logits.isfinite().all():
        raise ValueError("Nonfinite output while validating the compact decoder")
    return logits.double().softmax(-1)


def _difference(actual, reference):
    return float((actual - reference).abs().sum()/2)


def export(info, candidate, validation, threshold, ctx):
    """Publish only after retesting the serialized FP32 weights for every route."""
    import torch
    from safetensors.torch import save_file
    if not candidate["fits"] or not _gate(candidate["route_stats"], threshold):
        raise ValueError("Compact candidate failed the sample or memory limits")
    assignment = models.contained(ctx.work.resolve(), candidate["assignment_file"])
    guard(assignment.stat().st_size, min(ctx.memory, 32 << 20))
    layout = models._parse(assignment.read_bytes(), "layout")
    if (digest(layout) != candidate["assignment_digest"] or layout["revision"] != info["revision"]
            or layout["validation_id"] != digest(validation)):
        raise ValueError("The route assignment or validation sample changed")
    guard(sum(candidate["sizes"]) + assignment.stat().st_size +
          sum(p.stat().st_size for p in ctx.work.rglob("*") if p.is_file()) +
          len(layout["machines"]) * (4096 + len(info["tensors"])*512), ctx.disk)
    target = ctx.work / "compact"
    if target.exists():
        raise FileExistsError("This attempt already has a compact export")
    with tempfile.TemporaryDirectory(dir=ctx.work) as temp, torch.inference_mode():
        root = Path(temp).resolve() / "compact"
        root.mkdir()
        cfg, weights = models.load_model(info.get("model", ""), info["revision"], ctx)
        embeddings = weights["gpt_neox.embed_in.weight" if cfg.get("family") == "pythia" else "tokens"]
        routes = [specialists.route(embeddings, ids, layout["centroids"]) for ids in validation]
        if routes != layout["routes"]:
            raise ValueError("Cannot reproduce held-out routing")
        decoders, stats = [], []
        for i, machine in enumerate(layout["machines"]):
            ctx.progress(.86 + .12*i/len(layout["machines"]), f"Rechecking compact decoder {i+1}")
            slim, compact = specialists._compact(cfg, weights, machine, ctx)
            path = root / f"decoder-{i+1:02}.safetensors"
            save_file(compact, str(path))
            del compact
            item = dict(file=path.name, sha256=file_sha(path), bytes=candidate["sizes"][i],
                        heads=slim["heads"], neurons=slim["mlp_width"])
            decoders.append(item)
            saved_cfg, saved = _decoder(root, item, info, ctx)
            tv, matches = [], 0
            for ids, route in zip(validation, routes, strict=True):
                if route == i:
                    full = _score(cfg, weights, ids, ctx)
                    actual = _score(saved_cfg, saved, ids, ctx)
                    tv.append(_difference(actual, full))
                    matches += int(actual.argmax() == full.argmax())
            stats.append(dict(count=len(tv), matches=matches, max_tv=max(tv, default=None)))
            del saved
        if not _gate(stats, threshold):
            return None
        doc = dict(schema="DEEPTRAINER.compact/1", revision=info["revision"], config=info["config"],
                   decoders=decoders, route_stats=stats, threshold=threshold, candidate=candidate["id"],
                   calibration_id=layout["calibration_id"], validation_id=layout["validation_id"],
                   centroids=layout["centroids"], assignment_digest=candidate["assignment_digest"],
                   scope="Approximate next-token inference. Quality measured on held-out prompts only.")
        guard(len(canonical(doc)), 8 << 20)
        atomic_json(root / "manifest.json", doc)
        ctx.check()
        root.rename(target)
    return dict(manifest="compact/manifest.json", digest=digest(doc), candidate=candidate["id"],
                route_stats=stats)


def predict(info, path, expected, ids, ctx):
    """Run one selected compact decoder, without requiring full source weights."""
    import torch
    path = Path(path).resolve(strict=True)
    if not path.is_file() or path.name != "manifest.json":
        raise ValueError("Choose a compact manifest")
    guard(path.stat().st_size, min(ctx.memory, 8 << 20))
    doc = models._parse(path.read_bytes(), "compact manifest")
    if (digest(doc) != expected or doc.get("schema") != "DEEPTRAINER.compact/1" or
            doc["revision"] != info["revision"] or doc["config"] != info["config"]):
        raise ValueError("Compact manifest or model revision changed")
    nodes = len(doc["decoders"])
    cfg = info["config"]
    if not (2 <= nodes <= 8 and len(doc["route_stats"]) == len(doc["centroids"]) == nodes and
            0 <= doc["threshold"] <= 1 and _gate(doc["route_stats"], doc["threshold"])):
        raise ValueError("Compact quality checks missing or failed")
    ids = _checked_ids(ids, cfg["vocab"], "probe")
    n = len(ids)
    if n > min(64, cfg["max_positions"]):
        raise ValueError("Probe exceeds the context limit of 64 or the model limit")
    guard(max(d["bytes"] for d in doc["decoders"]) + _scratch(cfg, n), ctx.memory)
    with torch.inference_mode():
        # All replicas carry identical embeddings. Map the first file only for
        # routing, then release it before opening a different replica.
        config, weights = _decoder(path.parent, doc["decoders"][0], info, ctx)
        key = "gpt_neox.embed_in.weight" if cfg["family"] == "pythia" else "tokens"
        route = specialists.route(weights[key], ids, doc["centroids"])
        if route:
            del weights
            config, weights = _decoder(path.parent, doc["decoders"][route], info, ctx)
        return route, _score(config, weights, ids, ctx), doc["threshold"]


def probe(info, spec, ids, ctx):
    """A checked preview also runs the exact model. It is not a speed benchmark."""
    import torch
    ctx.progress(.1, "Reopening the validated specialist")
    route, scores, threshold = predict(info, spec["path"], spec["digest"], ids, ctx)
    ctx.progress(.6, "Checking against the full model")
    guard(4*info["parameters"] + _scratch(info["config"], len(ids)), ctx.memory)
    with torch.inference_mode():
        config, weights = models.load_model(info.get("model",""), info["revision"], ctx)
        full = _score(config, weights, ids, ctx)
        tv = _difference(scores, full)
        compact_id, exact_id = int(scores.argmax()), int(full.argmax())
        accepted = compact_id == exact_id and tv <= threshold
        answer = scores if accepted else full
        best = int(answer.argmax())
        label = str(best)
        if info["capabilities"]["text"]:
            from .real import tokenizer
            label = tokenizer(info["model"]).decode([best], skip_special_tokens=False)
        return dict(schema="DEEPTRAINER.probe/1", revision=info["revision"], route=route,
                    manifest_digest=spec["digest"], prompt_id=digest(ids),
                    compact_id=compact_id, exact_id=exact_id, tv=tv, threshold=threshold,
                    decision="compact" if accepted else "exact fallback",
                    token=best, label=label, p=float(answer[best]))
