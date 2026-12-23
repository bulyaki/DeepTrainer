"""Inspectable, offline Pythia FP32 adapter. No Transformers runtime dependency."""
from .common import fixture, guard


def tokenizer(path):
    from tokenizers import Tokenizer
    from .models import contained, _root
    if not path:
        raise ValueError("Select a local Pythia model with tokenizer.json")
    root, _ = _root(path)
    source = contained(root, "tokenizer.json")
    if source.stat().st_size > 32 * 1024**2:
        raise ValueError("tokenizer.json: exceeds supported 32 MiB limit")
    codec = Tokenizer.from_file(str(source))
    codec.no_truncation()
    codec.no_padding()
    return codec


def ledger(path, text):
    from unicodedata import combining
    from tokenizers.processors import ByteLevel
    codec = tokenizer(path)
    # The published processor trims spaces from spans. Keep original whitespace
    # for source navigation without changing any token IDs.
    if isinstance(codec.post_processor, ByteLevel):
        codec.post_processor = ByteLevel(trim_offsets=False)
    encoded = codec.encode(text)
    # Tokenizers reports character offsets. Several BPE fragments can legitimately
    # refer to the same multibyte character, so don't invent disjoint intervals.
    offsets = [0]
    for char in text:
        offsets.append(offsets[-1] + len(char.encode("utf-8")))
    # NFC composition can leave combining marks outside the reported span.
    # Extend only to the next token boundary, retaining the unnormalised bytes.
    spans = []
    for index, (i, j) in enumerate(encoded.offsets):
        limit = encoded.offsets[index + 1][0] if index + 1 < len(encoded.ids) else len(text)
        while j < limit and combining(text[j]):
            j += 1
        spans.append((i, j))
    rows = []
    for token, piece, (i, j), added in zip(encoded.ids, encoded.tokens, spans,
                                           encoded.special_tokens_mask, strict=True):
        known = not added and 0 <= i < j <= len(text)
        rows.append(dict(id=token, piece=piece, inserted=bool(added),
                         start=offsets[i] if known else None, end=offsets[j] if known else None))
    return rows


def forward(weights, ids, config, hook=None, *, stage=None, incoming=None):
    """Evaluate interleaved QKV with split-half RoPE on its configured prefix."""
    import torch
    from torch.nn import functional as F
    batch, length = ids.shape
    heads, depth = config["heads"], config["head_width"]
    if not 0 < length <= config["max_positions"]:
        raise ValueError("Pythia sequence outside model context")
    n = int(depth * config["rotary_pct"])
    if n <= 0 or n % 2:
        raise ValueError("config.json: expected positive even rotary dimension")
    inv = 1.0 / (config["rotary_emb_base"] ** (torch.arange(0, n, 2, device=ids.device).float() / n))
    angles = torch.outer(torch.arange(length, device=ids.device).float(), inv)
    cos, sin = angles.cos(), angles.sin()
    mask = torch.ones(length, length, dtype=torch.bool, device=ids.device).triu(1)

    def rotate(v):
        a, b = v[..., :n].chunk(2, dim=-1)
        return torch.cat((a*cos - b*sin, b*cos + a*sin, v[..., n:]), dim=-1)

    def layer_norm(x, key):
        return F.layer_norm(x, (config["width"],), weights[key + ".weight"],
                            weights[key + ".bias"], config["layer_norm_eps"])

    def linear(x, key):
        return F.linear(x, weights[key + ".weight"], weights[key + ".bias"])

    def observe(name, source, compute):
        before = getattr(hook, "before", None)
        if before:
            before(name, source)
        result = compute()
        edited = hook(name, result) if hook is not None else None
        if edited is None:
            return result
        if edited.shape != result.shape or edited.dtype != result.dtype:
            raise ValueError(f"{name}: incompatible replacement")
        return edited

    start, stop = stage if stage is not None else (0, config["layers"])
    x = incoming if start else observe("embeddings", ids, lambda: F.embedding(ids, weights["gpt_neox.embed_in.weight"]))
    for i in range(start, stop):
        key, name = f"gpt_neox.layers.{i}.", f"blocks.{i}."
        x = observe(name + "input", x, lambda: x)
        a = observe(name + "norm1", x, lambda: layer_norm(x, key + "input_layernorm"))
        packed = linear(a, key + "attention.query_key_value")
        grouped = packed.reshape(batch, length, heads, 3, depth).transpose(1, 2)
        q = observe(name + "q", a, lambda: rotate(grouped[..., 0, :]))
        k = observe(name + "k", a, lambda: rotate(grouped[..., 1, :]))
        v = observe(name + "v", a, lambda: grouped[..., 2, :])
        scores = observe(name + "scores", q, lambda:
                         ((q @ k.transpose(-1, -2)) * (depth ** -0.5)).masked_fill(mask, -torch.inf))
        p = observe(name + "attention", scores, lambda: scores.softmax(-1))
        pooled = observe(name + "head_output", p, lambda: p @ v)
        out = observe(name + "o", pooled, lambda:
                      linear(pooled.transpose(1, 2).flatten(2), key + "attention.dense"))
        b = observe(name + "norm2", x, lambda: layer_norm(x, key + "post_attention_layernorm"))
        hidden = observe(name + "hidden", b, lambda: F.gelu(linear(b, key + "mlp.dense_h_to_4h")))
        down = observe(name + "down", hidden, lambda: linear(hidden, key + "mlp.dense_4h_to_h"))
        x = observe(name + "output", x, lambda: down + out + x)
    if stop < config["layers"]:
        return x
    return observe("logits", x, lambda:
                   F.linear(layer_norm(x, "gpt_neox.final_layer_norm"), weights["embed_out.weight"]))


def channel(params, ctx):
    """Measure a fixed ordered candidate pair, preserving multi-token conditioning."""
    import torch
    from .models import inspect_model, load_model
    from .inference import score_candidates

    path = params.get("model", "")
    if not path:
        raise ValueError("CHANNEL requires a local Pythia SafeTensors folder and tokenizer.json")
    info = inspect_model(path, ctx)
    if not info["capabilities"]["text"]:
        raise ValueError("CHANNEL requires an executable Pythia model with tokenizer.json")
    codec = tokenizer(path)
    config, weights = load_model(path, params.get("revision", info["revision"]), ctx)
    order = [" 3", " 7"]
    ids = [codec.encode(c, add_special_tokens=False).ids for c in order]
    single = all(len(item) == 1 for item in ids)
    metric = "logit_margin" if single else "log_probability_margin"
    prompts = params.get("prompts", fixture("CHANNEL"))
    if not prompts:
        raise ValueError("At least one prompt is required")
    observations = []
    with torch.inference_mode():
        for i, item in enumerate(prompts):
            ctx.check()
            prefix = codec.encode(item["text"]).ids
            length = len(prefix) + max(map(len, ids)) - 1
            if not prefix or length > config["max_positions"]:
                raise ValueError(f"Prompt {item['id']}: empty or exceeds context")
            guard(4 * (info["parameters"] + 3 * length * config["vocab"] +
                       3 * length**2 * config["heads"] + 16 * length * config["width"]), ctx.memory)
            logits = forward(weights, torch.tensor([prefix]), config)[0]
            scores = score_candidates(prefix, ids, logits[-1],
                    lambda seq: forward(weights, torch.tensor([seq]), config)[0, -1])
            comparison = scores["differences_left_minus_right"][0]
            margin = comparison["logit_difference" if single else "log_probability_difference"]
            observations.append(dict(id=item["id"], text=item["text"], ids=prefix,
                                     margin=margin, metric=metric, candidates=scores["candidates"]))
            ctx.progress((i+1) / len(prompts), f"Scored {item['id']}")
    return dict(revision=info["revision"], candidate_order=order, observations=observations,
                delta=observations[1]["margin"] - observations[0]["margin"]
                if len(observations) == 2 else None, convention="left minus right; delta second minus first")
