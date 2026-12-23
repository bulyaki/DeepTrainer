"""Small, reproducible CPU training studio. Checkpoints contain only data, never pickle."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import time

from .common import atomic_json, digest, file_sha, fixture, guard, tiny


def _model(p, ctx):
    if p.get("format", "safetensors") != "safetensors":
        raise ValueError("Training unavailable: select a TINY SafeTensors revision")
    if not p.get("model"):
        guard(5792, ctx.memory)
        return tiny()
    from .models import inspect_model, load_model
    info = inspect_model(p["model"], ctx)
    guard(info["parameters"] * 4, ctx.memory)
    if info["config"].get("family", "tiny") != "tiny":
        raise ValueError("Backward support is limited to TINY")
    return load_model(p["model"], expected_revision=info["revision"], ctx=ctx)


def identity(config, weights):
    return digest({"config": {"family": "tiny", **config}, "weights": {
        name: [str(t.dtype), list(t.shape), hashlib.sha256(
            t.detach().cpu().contiguous().numpy().tobytes()).hexdigest()]
        for name, t in weights.items()}})


def prepare_record(ids, targets, length, vocab, pad=0, truncate=False):
    if not ids or any(type(i) is not int or not 0 <= i < vocab for i in [*ids, pad]):
        raise ValueError("Invalid token in dataset")
    if len(ids) > length and not truncate:
        raise ValueError("Example exceeds length. Enable truncate explicitly")
    if any(type(i) is not int or not 1 <= i < len(ids) for i in targets):
        raise ValueError("A target must have a preceding position inside its example")
    labels = [-100] * length
    for target in targets:
        if target < length:
            labels[target - 1] = ids[target]
    return {"ids": ids[:length] + [pad] * max(0, length - len(ids)), "labels": labels,
            "boundary": min(length, len(ids)), "truncated": max(0, len(ids) - length),
            "valid": sum(i != -100 for i in labels), "source_id": digest(ids)}


def _records(p, config, ctx):
    # Isolated rows prevent padding and neighbouring documents from contributing loss.
    length = int(p.get("length", 6))
    if not 2 <= length <= config["max_positions"]:
        raise ValueError("Invalid sequence length")
    data = p.get("dataset", fixture("TRAIN"))
    rows = {"train": [], "held_out": []}

    def add(split, ids, targets, pad=0):
        if split not in rows:
            raise ValueError("Split must be train or held_out")
        guard((sum(map(len, rows.values())) + 1) * (512 + 80 * length), ctx.memory)
        rows[split].append(prepare_record(ids, targets, length, config["vocab"], pad,
                                          p.get("truncate", False)))

    if isinstance(data, str):
        path = Path(data)
        guard(path.stat().st_size * 8, ctx.memory)
        encoder = None
        if p.get("tokenizer"):
            from tokenizers import Tokenizer
            tokenizer = Path(p["tokenizer"])
            guard(tokenizer.stat().st_size * 8, ctx.memory)
            encoder = Tokenizer.from_file(str(tokenizer))

        def encode(text):
            # The synthetic TINY fixture uses explicit whitespace-delimited token IDs.
            if encoder:
                return encoder.encode(text, add_special_tokens=False).ids
            try:
                return [int(i) for i in text.split()]
            except ValueError as e:
                raise ValueError("Provide tokenizer.json or space-separated IDs for TINY") from e

        with path.open(encoding="utf-8") as f:
            for line in f:
                ctx.check()
                if not line.strip():
                    continue
                obj = json.loads(line) if path.suffix.lower() == ".jsonl" else {"completion": line}
                prefix = encode(obj.get("prompt", ""))
                ids = prefix + encode(obj["completion"])
                add(obj.get("split", "train"), ids, range(max(1, len(prefix)), len(ids)))
    else:
        for split in rows:
            for ids in data.get(split + "_sequences", []):
                add(split, ids, data["loss_target_positions"], data.get("padding_id", 0))
    if not rows["train"]:
        raise ValueError("No training examples")
    seen = {r["source_id"] for r in rows["train"]}
    conflicts = [i for i, row in enumerate(rows["held_out"]) if row["source_id"] in seen]
    manifest = {"source": data if isinstance(data, str) else "TRAIN" if "dataset" not in p else "inline",
                "rights": p.get("rights", "unreviewed"), "packing": "one record per row",
                "tokenizer": file_sha(Path(p["tokenizer"])) if p.get("tokenizer") else "explicit IDs",
                "split_hashes": {k: digest(v) for k, v in rows.items()},
                "split_sizes": {k: len(v) for k, v in rows.items()}, "overlap_indices": conflicts}
    return rows, manifest


def _policy(p, base):
    mode = p.get("mode", "full")
    if mode not in ("fresh", "full", "freeze", "adapter"):
        raise ValueError("Unknown training mode")
    targets = p.get("targets", ["blocks.0.q"]) if mode in ("adapter", "freeze") else sorted(base)
    if not isinstance(targets, list) or not targets or len(set(targets)) != len(targets) or set(targets) - set(base):
        raise ValueError("Unknown or duplicate target parameters")
    rank = int(p.get("rank", 2))
    if mode == "adapter" and any(base[k].ndim != 2 or not 0 < rank <= min(base[k].shape)
                                 for k in targets):
        raise ValueError("Invalid adapter rank or matrix target")
    result = {"mode": mode, "targets": targets, "rank": rank, "scale": float(p.get("scale", 1)),
              "seed": int(p.get("seed", 7)), "optimizer": p.get("optimizer", "sgd"),
              "schedule": p.get("schedule", "constant"), "lr": float(p.get("lr", 0.01)),
              "clip": p.get("clip"), "microbatch": int(p.get("microbatch", 1)),
              "accumulate": int(p.get("accumulate", 2)), "steps": int(p.get("steps", 8)),
              "validate_every": int(p.get("validate_every", 4)), "device": "cpu",
              "precision": p.get("precision", "fp32"), "objective": "mean valid next-token NLL",
              "optimizer_settings": ({"beta1": 0.9, "beta2": 0.999, "eps": 1e-8, "weight_decay": 0.01}
                                     if p.get("optimizer") == "adamw" else {"momentum": 0, "weight_decay": 0}),
              "checkpoint": "every update"}
    if (result["optimizer"] not in ("sgd", "adamw") or result["schedule"] not in ("linear", "constant")
            or result["precision"] not in ("fp32", "fp64") or not math.isfinite(result["scale"])
            or not 0 < result["lr"] < math.inf or (result["clip"] is not None and not 0 < result["clip"] < math.inf)
            or min(result[k] for k in ("microbatch", "accumulate", "steps", "validate_every")) < 1):
        raise ValueError("Invalid CPU optimizer, schedule, precision, learning rate or batch limits")
    return result


def _prepare(p, ctx):
    config, base = _model(p, ctx)
    policy = _policy(p, base)
    rows, manifest = _records(p, config, ctx)
    plan = {"schema": "DEEPTRAINER.training/1", "base": identity(config, base), "data": manifest, **policy}
    n = sum(t.numel() for t in base.values())
    trained = sum(sum(base[k].shape) * plan["rank"] if plan["mode"] == "adapter"
                  else base[k].numel() for k in plan["targets"])
    size = 4 if plan["precision"] == "fp32" else 8
    length = len(rows["train"][0]["ids"])
    states = 3 if plan["optimizer"] == "adamw" else 1
    checkpoints = min(plan["steps"], int(p.get("max_steps", plan["steps"])))
    if checkpoints < 1:
        raise ValueError("Step cap must be positive")
    activation = plan["microbatch"] * length * (config["vocab"] + config["layers"] * (
        16 * config["width"] + 4 * config["mlp_width"] + 4 * length * config["heads"]))
    budget = {"memory_bytes": size * (4*n + (states + 6)*trained + 2*activation)
              + 16 * plan["microbatch"] * plan["accumulate"]
              + 1024 * checkpoints + sum(map(len, rows.values())) * (512 + 80 * length),
              "disk_bytes": size * (n + trained) + 32768 +
              checkpoints * (size * trained * states + 32768)}
    return config, base, rows, {"plan": plan, "plan_id": digest(plan), "trainable": trained,
                                "estimated": budget, "preview": rows["train"][:2],
                                "held_out_preview": rows["held_out"][:1]}


def preview_training(params, ctx):
    return _prepare(params, ctx)[3]


def _init(base, plan, rng):
    import torch
    result = {}
    for key in plan["targets"]:
        tensor = base[key]
        if plan["mode"] == "adapter":
            result[key+".A"] = torch.randn(tensor.shape[0], plan["rank"], generator=rng,
                                           dtype=tensor.dtype) * 0.02
            result[key+".B"] = tensor.new_zeros(plan["rank"], tensor.shape[1])
        elif plan["mode"] == "fresh":
            result[key] = (torch.ones_like(tensor) if tensor.ndim == 1 else
                           torch.randn(tensor.shape, generator=rng, dtype=tensor.dtype) * 0.02)
        else:
            result[key] = tensor.clone()
    return result


def effective(base, tuned, plan):
    if plan["mode"] != "adapter":
        return {**base, **tuned}
    return {**base, **{k: base[k] + plan["scale"] * (tuned[k+".A"] @ tuned[k+".B"])
                       for k in plan["targets"]}}


def metrics(probabilities):
    if not probabilities:
        return {"loss": None, "perplexity": None, "tokens": 0}
    if not all(0 < v <= 1 for v in probabilities):
        raise ValueError("Invalid target probability")
    loss = -math.fsum(math.log(v) for v in probabilities) / len(probabilities)
    return {"loss": loss, "perplexity": math.exp(loss) if loss < 709 else None,
            "tokens": len(probabilities)}


def _loss(config, weights, batch):
    import torch
    from .inference import forward
    ids = torch.tensor([r["ids"] for r in batch])
    labels = torch.tensor([r["labels"] for r in batch])
    logits = forward(weights, ids, config)
    value = torch.nn.functional.cross_entropy(logits.flatten(0, 1), labels.flatten(), reduction="sum")
    return value, int((logits.argmax(-1) == labels).sum())


def _evaluate(config, weights, rows, ctx):
    import torch
    n = correct = 0
    loss = 0.
    started = time.monotonic()
    with torch.no_grad():
        for row in rows:
            ctx.check()
            value, matches = _loss(config, weights, [row])
            loss += value.item()
            correct += matches
            n += row["valid"]
    if not math.isfinite(loss):
        raise ValueError("Nonfinite evaluation loss")
    return {"loss": loss/n if n else None, "tokens": n, "accuracy": correct/n if n else None,
            "perplexity": math.exp(loss/n) if n and loss/n < 709 else None,
            "seconds": time.monotonic() - started,
            "bytes": sum(t.numel() * t.element_size() for t in weights.values())}


def _save(path, tensors, metadata, limit):
    from safetensors.torch import save_file
    import shutil
    stage = path.with_name(path.name + ".partial")
    stage.mkdir()
    try:
        payload = stage / "state.safetensors"
        save_file({k: v.detach().contiguous() for k, v in tensors.items()}, payload,
                  metadata={"record": digest(metadata)})
        atomic_json(stage / "manifest.json", {**metadata, "sha256": file_sha(payload)})
        total = sum(f.stat().st_size for f in stage.iterdir())
        guard(total, limit)
        stage.rename(path)
        return total
    except BaseException:
        shutil.rmtree(stage, ignore_errors=True)
        raise


def _read(path, ctx):
    from safetensors import safe_open
    directory = Path(path)
    manifest = directory / "manifest.json"
    payload = directory / "state.safetensors"
    if manifest.is_symlink() or payload.is_symlink():
        raise ValueError("Linked checkpoint file")
    guard(payload.stat().st_size + manifest.stat().st_size * 8, ctx.memory)
    meta = json.loads(manifest.read_text("utf8"))
    with safe_open(payload, framework="pt", device="cpu") as f:
        if ((f.metadata() or {}).get("record") != digest({k:v for k,v in meta.items() if k != "sha256"})
                or file_sha(payload) != meta["sha256"]):
            raise ValueError("Checkpoint digest mismatch")
        return meta, {k: f.get_tensor(k) for k in f.keys()}


def _verify(tensors, expected):
    import torch
    if tensors.keys() != expected.keys() or any(t.shape != expected[k].shape or
            t.dtype != expected[k].dtype or not torch.isfinite(t).all() for k, t in tensors.items()):
        raise ValueError("Incompatible or nonfinite checkpoint tensors")


def _publish(ctx, config, weights, metadata, limit):
    import shutil
    from safetensors.torch import save_file
    stage = ctx.work / "revision.partial"
    stage.mkdir()
    try:
        save_file({k: v.detach().float().contiguous() for k, v in weights.items()},
                  stage / "model.safetensors")
        atomic_json(stage / "config.json", config)
        atomic_json(stage / "training.json", metadata)
        guard(sum(f.stat().st_size for f in stage.iterdir()), limit)
        stage.rename(ctx.work / "revision")
    except BaseException:
        shutil.rmtree(stage, ignore_errors=True)
        raise
    return "revision"


def publish_adapter(p, ctx):
    """Evaluate an adapter without mutating its base. Merge only on explicit request."""
    import torch
    config, base = _model(p, ctx)
    meta, tuned = _read(p["adapter"], ctx)
    plan = meta["plan"]
    if (plan["base"] != identity(config, base) or plan["mode"] != "adapter"
            or digest(plan) != meta["plan_id"] or meta["kind"] != "adapter"
            or any(plan[k] != v for k, v in _policy(plan, base).items())):
        raise ValueError("Adapter plan or exact base mismatch")
    base = {k: v.to(torch.float64 if plan["precision"] == "fp64" else torch.float32)
            for k, v in base.items()}
    _verify(tuned, _init(base, plan, torch.Generator()))
    weights = effective(base, tuned, plan) if p.get("enabled", True) else base
    rows, manifest = _records(p, config, ctx)
    if manifest["split_hashes"] != plan["data"]["split_hashes"]:
        raise ValueError("Supply original dataset for adapter evaluation")
    if manifest["overlap_indices"]:
        raise ValueError("Split overlap")
    report = {"base": plan["base"], "evaluation": _evaluate(config, weights, rows["held_out"], ctx),
              "enabled": p.get("enabled", True), "plan_id": meta["plan_id"]}
    if p.get("merge"):
        if not report["enabled"]:
            raise ValueError("Enable adapter to merge")
        report["revision"] = _publish(ctx, config, weights, meta, ctx.disk)
    return report


def _update(tuned, state, lr, step):
    """Use plain SGD unless AdamW moments were requested."""
    import torch
    with torch.no_grad():
        for key, t in tuned.items():
            if state:
                m, v = state["m:" + key], state["v:" + key]
                m.lerp_(t.grad, 0.1)
                v.mul_(0.999).addcmul_(t.grad, t.grad, value=0.001)
                denom = (v / (1 - 0.999**step)).sqrt().add_(1e-8)
                t.mul_(1 - lr * 0.01).addcdiv_(m, denom, value=-lr / (1 - 0.9**step))
            else:
                t.add_(t.grad, alpha=-lr)
            t.grad = None


def train(params, ctx):
    import torch
    config, base, rows, report = _prepare(params, ctx)
    plan = report["plan"]
    if plan["data"]["overlap_indices"]:
        raise ValueError("Training data overlaps held-out data. Review preview_training")
    guard(report["estimated"]["memory_bytes"], ctx.memory)
    guard(report["estimated"]["disk_bytes"], ctx.disk)
    remaining = ctx.disk
    cap = min(plan["steps"], int(params.get("max_steps", plan["steps"])))
    seconds = float(params.get("max_seconds", 3600))
    if not 0 < seconds < math.inf:
        raise ValueError("Time budget must be finite and positive")
    started = time.monotonic()
    deadline = started + seconds
    mb, acc = plan["microbatch"], plan["accumulate"]
    n = len(rows["train"])
    dtype = torch.float64 if plan["precision"] == "fp64" else torch.float32
    base = {k: v.detach().to(dtype) for k, v in base.items()}
    rng = torch.Generator().manual_seed(plan["seed"])
    tuned = _init(base, plan, rng)
    moments = {}
    if plan["optimizer"] == "adamw":
        moments = {prefix + k: torch.zeros_like(v) for k, v in tuned.items() for prefix in ("m:", "v:")}
    step = cursor = 0
    previous = None
    if params.get("resume"):
        meta, tensors = _read(params["resume"], ctx)
        if (meta["kind"] != "checkpoint" or meta["plan_id"] != report["plan_id"]
                or digest(meta["plan"]) != report["plan_id"]):
            raise ValueError("Incompatible resume plan, base or dataset")
        step, cursor = meta["step"], meta["cursor"]
        if (type(step) is not int or type(cursor) is not int or not 0 < step < cap
                or cursor != (step * mb * acc) % n or meta["scheduler_step"] != step):
            raise ValueError("Invalid checkpoint cursor or step cap")
        _verify(tensors, {**tuned, **moments, "generator": rng.get_state()})
        rng.set_state(tensors["generator"])
        tuned = {k: tensors[k] for k in tuned}
        moments = {k: tensors[k] for k in moments}
        previous = digest(meta)
    for t in tuned.values():
        t.requires_grad_(True)

    baseline = _evaluate(config, base, rows["held_out"], ctx)
    history = []
    status = "complete" if cap == plan["steps"] else "step_cap"
    checkpoint = None
    while step < cap:
        ctx.check()
        if time.monotonic() >= deadline:
            status = "time_cap"
            break
        batch = [rows["train"][(cursor+i) % n] for i in range(mb * acc)]
        valid = sum(r["valid"] for r in batch)
        if not valid:
            raise ValueError("No valid training labels in batch")
        loss = 0.
        tick = time.monotonic()
        for i in range(0, len(batch), mb):
            ctx.check()
            if time.monotonic() >= deadline:
                break
            value, _ = _loss(config, effective(base, tuned, plan), batch[i:i+mb])
            loss += value.item() / valid
            (value / valid).backward()
        if time.monotonic() >= deadline:
            status = "time_cap"
            break
        if any(t.grad is None for t in tuned.values()):
            raise ValueError("An unused parameter cannot be optimised")
        norm = torch.nn.utils.clip_grad_norm_(list(tuned.values()), plan["clip"] or math.inf)
        if not math.isfinite(loss) or not torch.isfinite(norm):
            status = "nonfinite_gradient_or_loss"
            break
        lr = plan["lr"] * (1-step/plan["steps"] if plan["schedule"] == "linear" else 1.)
        _update(tuned, moments, lr, step+1)
        if any(not torch.isfinite(t).all() for t in (*tuned.values(), *moments.values())):
            status = "nonfinite_update"
            break
        row = {"step": step+1, "loss": loss, "valid_tokens": valid, "gradient_norm": norm.item(),
               "lr": lr, "tokens_per_second": valid/max(time.monotonic()-tick, 1e-9)}
        if (step+1) % plan["validate_every"] == 0 or step+1 == cap:
            row["held_out"] = _evaluate(config, effective(base, tuned, plan), rows["held_out"], ctx)
        ctx.check()
        new_cursor = (cursor + mb * acc) % n
        record = {"kind": "checkpoint", "plan_id": report["plan_id"], "plan": plan, "step": step+1,
                  "cursor": new_cursor, "previous": previous, "observation": row,
                  "scheduler_step": step+1, "scaler": None}
        name = f"step-{step+1:06d}"
        remaining -= _save(ctx.work / name, {**tuned, **moments, "generator": rng.get_state()},
                           record, remaining)
        previous = digest(json.loads((ctx.work / name / "manifest.json").read_text("utf8")))
        checkpoint = name
        history.append(row)
        step, cursor = step+1, new_cursor
        ctx.progress(step/cap, f"Update {step} · loss {loss:.6f} · gradient {norm.item():.6f}")
    report.update(status=status, step=step, history=history[-100:], baseline=baseline,
                  checkpoint=checkpoint, checkpoint_id=previous,
                  limits={"steps": cap, "seconds": seconds})
    if checkpoint and status in ("complete", "step_cap"):
        ctx.check()
        held_out = history[-1]["held_out"]
        report["variant"] = held_out
        report["delta"] = {k: held_out[k]-baseline[k] if baseline[k] is not None and held_out[k] is not None
                           else None for k in ("accuracy", "loss", "perplexity", "seconds", "bytes")}
        meta = {"plan": plan, "plan_id": report["plan_id"], "checkpoint": previous,
                "step": step, "evaluation": held_out}
        if plan["mode"] == "adapter":
            _save(ctx.work / "adapter", tuned, {**meta, "kind": "adapter"}, remaining)
            report["adapter"] = "adapter"
        else:
            report["revision"] = _publish(ctx, config, effective(base, tuned, plan), meta, remaining)
    return report


OPERATIONS = {"preview_training": preview_training, "train": train, "publish_adapter": publish_adapter}
EXAMPLES = {
    "preview_training": {"model": "", "mode": "adapter", "targets": ["blocks.0.q"], "rank": 2},
    "train": {"model": "", "mode": "full", "steps": 8, "max_steps": 8, "lr": 0.01,
              "optimizer": "sgd", "schedule": "constant", "microbatch": 1, "accumulate": 2,
              "precision": "fp32", "seed": 7, "validate_every": 4, "max_seconds": 120},
    "publish_adapter": {"model": "", "adapter": "", "merge": False, "enabled": True},
}
