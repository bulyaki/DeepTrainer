"""Local decoder and immutable, bounded inference records. Torch is worker-only."""
from __future__ import annotations

from dataclasses import dataclass, field
import math
import os
import time

from .common import atomic_json, canonical, digest, file_sha, guard
from .worker import Cancelled
from . import rotary


@dataclass
class KVCache:
    """One sequence per cache. Only a strict causal extension can reuse it."""
    scope: tuple = ()
    prefix: tuple = ()
    layers: dict = field(default_factory=dict)
    reused: int = 0

    def prepare(self, ids, scope):
        if ids.shape[0] != 1:
            raise ValueError("KV cache supports batch one")
        sequence = tuple(ids[0].tolist())
        n = len(self.prefix)
        if self.scope != scope or len(sequence) <= n or sequence[:n] != self.prefix:
            self.layers.clear()
            n = 0
        self.reused = n
        # A fault or callback interrupt must not leave reusable partial state.
        self.prefix = ()
        self.scope = scope
        return sequence, n


def forward(weights, ids, config, hook=None, *, cache=None, scope=None, stage=None, incoming=None):
    """Differentiable TINY; a supplied cache returns only new query rows.

    Hook return values replace a logical output, never the backing parameter.
    Replay and training default to full causal evaluation. Optional before()
    observes the primary input, while hook() observes the result. A pipeline
    stage runs [start, stop), receiving and returning a residual at internal cuts.
    """
    import torch

    if stage is not None and cache is not None:
        raise ValueError("Pipeline stages require uncached evaluation")
    start, stop = stage if stage is not None else (0, config["layers"])
    if not 0 <= start < stop <= config["layers"] or bool(start) != (incoming is not None):
        raise ValueError("Invalid pipeline interval or missing incoming residual")
    if incoming is not None and incoming.shape != (*ids.shape, config["width"]):
        raise ValueError("Pipeline residual shape does not match token positions")
    if config.get("family") in rotary.FAMILIES:
        if hook is not None or cache is not None:
            raise ValueError("Rotary decoder requires uncached inference without hooks")
        return rotary.forward(weights, ids, config, start, stop, incoming)
    if config.get("family") == "pythia":
        if cache is not None:
            raise ValueError("Pythia cache unavailable. Choose uncached evaluation.")
        from .real import forward as real_forward
        return real_forward(weights, ids, config, hook, stage=stage, incoming=incoming)
    if config.get("family", "tiny") != "tiny":
        raise ValueError("Unsupported decoder architecture")

    before = getattr(hook, "before", None)
    def op(name, primary, compute):
        if before is not None:
            before(name, primary)
        result = compute()
        replacement = hook(name, result) if hook is not None else None
        if replacement is not None:
            if replacement.shape != result.shape or replacement.dtype != result.dtype:
                raise ValueError(f"{name} replacement must preserve shape and dtype")
            return replacement
        return result

    offset = 0
    if cache is not None:
        if hook is not None and scope is None:
            raise ValueError("An intervention-aware cache requires an explicit scope")
        binding = tuple((k, id(v), v._version) for k, v in weights.items())
        sequence, offset = cache.prepare(ids, (digest(config), binding, scope))
        ids = ids[:, offset:]
    batch, tokens = ids.shape
    heads, width = config["heads"], config["width"]
    depth = config.get("head_width", width // heads)
    positions = torch.arange(offset, offset + tokens, device=ids.device)
    future = torch.arange(offset + tokens, device=ids.device)[None, :] > positions[:, None]
    x = incoming if start else op("embeddings", ids, lambda: weights["tokens"][ids] + weights["positions"][positions])

    def norm(z, scale):
        return z * torch.rsqrt(z.square().mean(dim=-1, keepdim=True) + config["rms_epsilon"]) * scale

    for layer in range(start, stop):
        root = f"blocks.{layer}."
        x = op(root + "input", x, lambda: x)
        a = op(root + "norm1", x, lambda: norm(x, weights[root + "norm1"]))

        def project(key):
            projected = a @ weights[root + key]
            return projected.reshape(batch, tokens, heads, depth).transpose(1, 2)

        q = op(root + "q", a, lambda: project("q"))
        k = op(root + "k", a, lambda: project("k"))
        v = op(root + "v", a, lambda: project("v"))
        if cache is not None:
            if offset:
                prev_k, prev_v = cache.layers[layer]
                k, v = torch.cat([prev_k, k], dim=2), torch.cat([prev_v, v], dim=2)
            cache.layers[layer] = k, v
        scores = op(root + "scores", q, lambda: (
            (q @ k.transpose(-1, -2) / math.sqrt(depth)).masked_fill(future, -math.inf)))
        attention = op(root + "attention", scores, lambda: scores.softmax(dim=-1))
        pooled = op(root + "head_output", attention, lambda: attention @ v)
        out = op(root + "o", pooled, lambda: (
            pooled.transpose(1, 2).reshape(batch, tokens, heads * depth) @ weights[root + "o"]))
        y = op(root + "residual", x, lambda: x + out)
        ff = x if config.get("parallel") else y
        b = op(root + "norm2", ff, lambda: norm(ff, weights[root + "norm2"]))
        hidden = op(root + "hidden", b, lambda: torch.relu(b @ weights[root + "up"]))
        down = op(root + "down", hidden, lambda: hidden @ weights[root + "down"])
        x = op(root + "output", y, lambda: y + down)

    if stop < config["layers"]:
        return x
    out_weights = weights["tokens" if config.get("tied_output", "tokens") else "output"]
    logits = op("logits", x, lambda: norm(x, weights["final_norm"]) @ out_weights.T)
    if cache is not None:
        cache.prefix = sequence
    return logits


DEFAULTS = {"model": "", "max_new_tokens": 0, "sample": False, "seed": 7,
            "temperature": 1.0, "top_k": 0, "top_p": 1.0, "stop_ids": [],
            "cache": False, "crop": "error", "candidates": []}


def validate_backend(opts):
    if (opts.get("backend", "torch") != "torch" or opts.get("device", "cpu") != "cpu"
            or opts.get("precision", "float32") not in ("float32", "torch.float32")
            or opts.get("dtype", "float32") != "float32"):
        raise ValueError("Unsupported inference backend. Select Torch CPU float32.")


def validate(params):
    """Cheap host-side checks, repeated in the worker before model access."""
    opts = {**DEFAULTS, **params}
    validate_backend(opts)
    for key in ("sample", "cache"):
        if not isinstance(opts[key], bool):
            raise ValueError(f"{key} must be boolean")
    for key in ("max_new_tokens", "top_k", "seed"):
        if type(opts[key]) is not int or not 0 <= opts[key] < 2**63:
            raise ValueError(f"{key} must be a nonnegative integer below 2^63")
    if opts["sample"]:
        for field_name, upper in (("temperature", math.inf), ("top_p", 1.0)):
            x = opts[field_name]
            if type(x) not in (float, int) or not math.isfinite(x) or not 0 < x <= upper:
                raise ValueError(f"Invalid {field_name} for sampling")
    if opts["crop"] not in ("left", "error"):
        raise ValueError("Choose 'left' crop or 'error'")
    if "text" in opts and "ids" in opts:
        raise ValueError("Specify one of text or ids")
    return opts


def _checked_ids(values, vocab, name, empty=False):
    if not isinstance(values, list) or (not values and not empty):
        raise ValueError(f"{name} needs a list of token IDs")
    for token in values:
        if type(token) is not int or not 0 <= token < vocab:
            raise ValueError(f"{name} ID {token!r} outside [0,{vocab})")
    return list(values)


def _options(params, config):
    opts = validate(params)
    path, text = opts["model"], opts.get("text")
    vocab, limit = config["vocab"], config["max_positions"]
    if opts["cache"] and config.get("family", "tiny") != "tiny":
        raise ValueError(f"{config['family'].capitalize()} cache unavailable. Choose uncached evaluation.")
    if opts["top_k"] > vocab:
        raise ValueError("top_k exceeds vocabulary")
    _checked_ids(opts["stop_ids"], vocab, "stop", empty=True)
    if not isinstance(opts["candidates"], list) or len(opts["candidates"]) > 128:
        raise ValueError("Provide up to 128 ordered candidates")
    if text is not None or any(isinstance(c, str) for c in opts["candidates"]):
        if config.get("family") != "pythia":
            raise ValueError("Text tokenizer unavailable. Enter explicit IDs instead.")
        from .real import ledger, tokenizer
        codec = tokenizer(path)
    if text is not None:
        if not isinstance(text, str):
            raise ValueError("text must be a string")
        records = ledger(path, text)
        raw = _checked_ids([r["id"] for r in records], vocab, "prompt")
    else:
        raw = _checked_ids(opts.get("ids", [1, 3, 7]), vocab, "prompt")
        records = [{"id": t, "start": None, "end": None, "inserted": False} for t in raw]
    candidate_ids = []
    for item in opts["candidates"]:
        if isinstance(item, str):
            item = codec.encode(item, add_special_tokens=False).ids
        candidate_ids.append(_checked_ids(item, vocab, "candidate"))
    reserve = max([opts["max_new_tokens"]] + [len(c) - 1 for c in candidate_ids])
    removed = max(0, len(raw) + reserve - limit)
    if removed and (opts["crop"] != "left" or removed >= len(raw)):
        raise ValueError(f"Context exceeds {limit} by {removed} tokens. Shorten prompt or generation.")
    for i, entry in enumerate(records):
        entry.update(origin="prompt", original=i, position=i - removed if i >= removed else None)
    return {**opts, "prompt": text, "rendered_prompt": text, "template": None,
            "original_ids": raw, "removed": raw[:removed], "ids": raw[removed:],
            "retained_positions": list(range(removed, len(raw))), "prompt_tokens": records,
            "candidate_ids": candidate_ids}


def sample_token(row, opts, generator):
    import torch

    if not opts["sample"]:
        return int(row.argmax())
    # Subtract max before dividing: small positive temperatures remain well-defined.
    ordered, ids = row.double().sort(descending=True, stable=True)
    size = opts["top_k"] or len(row)
    scaled = (ordered[:size] - ordered[0]) / opts["temperature"]
    p = scaled.softmax(0)
    keep = p.cumsum(0) - p < opts["top_p"]
    index = torch.multinomial(p * keep, 1, generator=generator)
    return int(ids[index].item())


def token_score(row, token):
    return {"id": token, "logit": float(row[token]), "rank": 1 + int((row > row[token]).sum()),
            "probability": float(row.double().softmax(-1)[token]),
            "log_probability": float(row.double().log_softmax(-1)[token])}


def score_candidates(prompt, candidates, first, next_row):
    """Score each continuation from the same retained prefix, in input order."""
    results = []
    for candidate in candidates:
        scores = []
        for index, token in enumerate(candidate):
            row = first if not index else next_row(prompt + candidate[:index])
            if not row.isfinite().all():
                raise FloatingPointError("Nonfinite candidate logit")
            scores.append(token_score(row, token))
        results.append({"ids": candidate, "tokens": scores, "multi_token": len(scores) > 1,
                        "log_probability": math.fsum(s["log_probability"] for s in scores)})
    pairs = []
    for i, a in enumerate(results):
        for j, b in enumerate(results[i + 1:], i + 1):
            pairs.append({"left": i, "right": j,
                          "logit_difference": None if a["multi_token"] or b["multi_token"] else
                          a["tokens"][0]["logit"] - b["tokens"][0]["logit"],
                          "log_probability_difference": a["log_probability"] - b["log_probability"]})
    return {"prefix": prompt, "candidates": results, "differences_left_minus_right": pairs}


def _distribution(ctx, logits):
    """Return small prefill rows inline, otherwise pass a checked artifact."""
    if logits.numel() <= 4096:
        return {"logits": logits.tolist(), "probabilities": logits.double().softmax(-1).to(logits.dtype).tolist()}
    from safetensors.torch import save_file

    path = ctx.work / "distribution.safetensors"
    guard(2 * logits.numel() * logits.element_size() + 512, ctx.disk)
    save_file({"logits": logits.contiguous(), "probabilities": logits.double().softmax(-1).to(logits.dtype)}, str(path) + ".tmp")
    os.replace(str(path) + ".tmp", path)
    return {"distribution": {"file": path.name, "sha256": file_sha(path),
                             "shape": list(logits.shape), "axes": ["query", "vocabulary"],
                             "tensors": ["logits", "probabilities"]}}


def _load(opts, ctx):
    from .models import inspect_model, load_model
    path = opts["model"]
    meta = inspect_model(path, ctx=ctx)
    revision = meta["revision"]
    if opts.get("revision", revision) != revision:
        raise ValueError("Model revision mismatch. Relink the original checkpoint.")
    if not meta["capabilities"]["run"]:
        raise ValueError(meta["diagnostics"][0])
    config = meta["config"]
    spec = _options(opts, config)
    if "hub" in meta:
        spec["hub"] = meta["hub"]
    else:
        spec.pop("hub", None)
    length = len(spec["ids"]) + max([spec["max_new_tokens"]] + [len(x) - 1 for x in spec["candidate_ids"]])
    guard(meta["parameters"]*4 + scratch_bytes(config, length, cache=spec["cache"]), ctx.memory)
    config, weights = load_model(path, expected_revision=revision, ctx=ctx)
    return config, weights, revision, spec


def scratch_bytes(config, length, *, cache=False, distributions=True):
    """Batch-one FP32 prefill including grouped expansion, logits and optional cache."""
    width = max(config["width"], config["heads"] * config["head_width"])
    routing = 4*config["num_local_experts"] if config.get("family") == "mixtral" else 0
    return 4*length*((6 if distributions else 1)*config["vocab"] + 32*width +
                     4*config["mlp_width"] + 4*length*config["heads"] + routing +
                     (2*config["layers"]*width if cache else 0))


def infer(params, ctx, *, recorder=None, hook=None):
    """Run evaluation. Commit the valid prefix before entering the next step."""
    import torch

    if params.get("format", "safetensors") != "safetensors":
        raise ValueError("Select a supported adapter for this format")
    opts = validate(params)
    ctx.check()
    config, weights, revision, spec = _load(opts, ctx)
    spec.update(revision=revision, backend=f"torch-{torch.__version__}", device="cpu",
                precision=str(weights["tokens"].dtype if "tokens" in weights else
                              next(iter(weights.values())).dtype),
                adapter=config.get("family", "tiny"))
    count, ids = spec["max_new_tokens"], spec["ids"].copy()
    codec = None
    if spec["prompt"] is not None:
        from .real import tokenizer
        codec = tokenizer(spec["model"])
    if recorder is not None:
        recorder.bind(spec, config)
        hook = recorder
    cache = KVCache() if spec["cache"] else None
    rng = torch.Generator().manual_seed(spec["seed"])
    result = {"spec": spec, "spec_digest": digest(spec), "generated": [], "steps": [],
              "stop_reason": "running"}
    ledger_path = ctx.work / "ledger.json"

    def commit():
        ledger = {k: result[k] for k in ("spec_digest", "generated", "steps", "stop_reason",
                                         "pending_step", "failed_step") if k in result}
        guard(len(canonical(ledger)), ctx.disk)
        atomic_json(ledger_path, ledger)

    def continuation(prefix):
        ctx.check()
        return forward(weights, torch.tensor([prefix]), config)[0, -1]

    with torch.no_grad():
        for step in range(max(1, count)):
            result["pending_step"] = step + 1
            commit()
            try:
                ctx.check()
                ctx.progress(step / max(count, 1), "Prefill" if not step else f"Decode {step + 1}")
                if recorder is not None:
                    recorder.start(step, len(ids))
                start = time.monotonic_ns()
                rows = forward(weights, torch.tensor([ids]), config, hook, cache=cache,
                               scope=result["spec_digest"])[0]
                duration = time.monotonic_ns() - start
                if not rows.isfinite().all():
                    raise FloatingPointError(f"Nonfinite logit at step {step + 1}")
                if recorder is not None:
                    recorder.compare(rows, lambda: forward(weights, torch.tensor([ids]), config)[0])
                row = rows[-1]
                if step == 0:
                    result.update(_distribution(ctx, rows))
                    result.update(score_candidates(ids.copy(), spec["candidate_ids"], row, continuation))
                ctx.check()
                predicted = sample_token(row, spec, rng) if count else int(row.argmax())
                query = len(ids) - 1
                record = {**token_score(row, predicted), "step": step + 1, "query": query,
                          "original_query": query + len(spec["removed"]),
                          "local_query": len(rows) - 1, "forward_ns": duration,
                          "reused_prefix": cache.reused if cache is not None else 0}
                if codec is not None:
                    record["piece"] = codec.id_to_token(predicted)
                if row.numel() <= 256:
                    record["logits"] = row.tolist()
                result["steps"].append(record)
                if count:
                    ids.append(predicted)
                    result["generated"].append(predicted)
                if not count or predicted in spec["stop_ids"] or step + 1 == count:
                    result["stop_reason"] = "prefill" if not count else (
                        "stop_id" if predicted in spec["stop_ids"] else "max_new_tokens")
                    break
            except Cancelled:
                result.update(stop_reason="cancelled", failed_step=step + 1)
                commit()
                raise
            except (FloatingPointError, RuntimeError) as exc:
                result.update(stop_reason="failed", error=str(exc), failed_step=step + 1)
                commit()
                raise
    if codec is not None:
        result["generated_text"] = codec.decode(result["generated"], skip_special_tokens=False)
    result["pending_step"] = None
    commit()
    ctx.progress(1.0, "Inference complete")
    return result


OPERATIONS = {"infer": infer}
EXAMPLES = {"infer": {**DEFAULTS, "ids": [1, 3, 7], "max_new_tokens": 3, "candidates": [[3], [7]]}}
