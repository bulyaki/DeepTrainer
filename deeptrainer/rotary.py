"""Data-only, uncached CPU decoders with split-half rotary attention."""
import math

FAMILIES = {"llama": "Llama", "qwen2": "Qwen2", "mistral": "Mistral",
            "gemma": "Gemma", "mixtral": "Mixtral"}
EMBED = "model.embed_tokens.weight"
HEAD = "lm_head.weight"


def shapes(c):
    """Validate model semantics and derive the complete HF SafeTensors schema."""
    family = c["model_type"]
    gemma, moe = family == "gemma", family == "mixtral"
    c["family"] = family

    def dimension(key, maximum=2**31, default=None):
        value = c.get(key, default)
        if type(value) is not int or not 1 <= value <= maximum:
            raise ValueError(f"invalid {key}")
        return value

    def unsupported(key):
        raise ValueError(f"unsupported {family} {key}")

    if c.get("architectures") not in (None, [FAMILIES[family] + "ForCausalLM"]):
        unsupported("architectures")
    for key in ("quantization_config", "rope_scaling", "rope_parameters", "alibi",
                "attention_softcap", "attn_logit_softcapping", "final_logit_softcapping",
                "qk_norm", "mlp_bias", "use_sliding_window", "use_parallel_residual",
                "is_encoder_decoder", "add_cross_attention"):
        if c.get(key) not in (None, False):
            unsupported(key)
    if c.get("attention_bias", family == "qwen2") is not (family == "qwen2"):
        unsupported("attention_bias")
    if c.get("partial_rotary_factor", 1) != 1:
        unsupported("partial_rotary_factor")
    act = "gelu_pytorch_tanh" if gemma else "silu"
    if c.get("hidden_act", act) != act or c.get("hidden_activation") not in (None, act):
        unsupported("activation")
    n = dimension("num_hidden_layers", 512)
    d = dimension("hidden_size")
    h = dimension("num_attention_heads", 1024)
    kv = dimension("num_key_value_heads", h, h)
    depth = dimension("head_dim") if c.get("head_dim") is not None else d // h
    if h % kv or not depth or depth % 2 or (c.get("head_dim") is None and d % h):
        unsupported("grouped attention or rotary dimension")
    if c.get("layer_types") not in (None, ["full_attention"] * n):
        unsupported("layer_types")
    window = None
    if family in ("mistral", "mixtral"):
        window = c.get("sliding_window", 4096 if family == "mistral" else None)
        if window is not None:
            dimension("sliding_window", default=window)
    elif family != "qwen2" and c.get("sliding_window") is not None:
        unsupported("sliding_window")
    tie = c.get("tie_word_embeddings", gemma)
    if type(tie) is not bool:
        unsupported("tie_word_embeddings")
    eps = c.get("rms_norm_eps", 1e-5 if moe else 1e-6)
    theta = c.get("rope_theta", 1e6 if moe else 10000.)
    if type(eps) not in (float, int) or not 1e-30 <= eps < 1:
        unsupported("rms_norm_eps")
    if type(theta) not in (float, int) or not 1 <= theta <= 1e12:
        unsupported("rope_theta")
    v, m = dimension("vocab_size"), dimension("intermediate_size")
    experts = dimension("num_local_experts", 128) if moe else 0
    if moe:
        dimension("num_experts_per_tok", min(experts, 16))
    c.update(layers=n, vocab=v, width=d, heads=h, kv_heads=kv, head_width=depth,
             mlp_width=m, max_positions=dimension("max_position_embeddings"),
             rms_epsilon=eps, rotary_emb_base=theta, attention_window=window,
             tied_output=EMBED if tie else None, parallel=False, ff=act,
             position_mode="rotary", norm="unit_offset_rms" if gemma else "rms",
             embedding_scale=math.sqrt(d) if gemma else 1.)
    shapes = {EMBED: [v, d], "model.norm.weight": [d]}
    if not tie:
        shapes[HEAD] = [v, d]
    for layer in range(n):
        p = f"model.layers.{layer}."
        shapes[p+"input_layernorm.weight"] = shapes[p+"post_attention_layernorm.weight"] = [d]
        for key in "qkv":
            projection = p+"self_attn."+key+"_proj"
            channels = depth * (h if key == "q" else kv)
            shapes[projection+".weight"] = [channels, d]
            if family == "qwen2":
                shapes[projection+".bias"] = [channels]
        shapes[p+"self_attn.o_proj.weight"] = [d, h * depth]
        if moe:
            shapes[p+"block_sparse_moe.gate.weight"] = [experts, d]
            for expert in range(experts):
                e = p+f"block_sparse_moe.experts.{expert}."
                shapes[e+"w1.weight"] = shapes[e+"w3.weight"] = [m, d]
                shapes[e+"w2.weight"] = [d, m]
        else:
            shapes[p+"mlp.up_proj.weight"] = shapes[p+"mlp.gate_proj.weight"] = [m, d]
            shapes[p+"mlp.down_proj.weight"] = [d, m]
    return shapes


def _experts(x, weights, prefix, count):
    """Accumulate the selected gated projections in expert order."""
    import torch
    from torch.nn.functional import linear, silu
    flat = x.flatten(0, 1)
    scores = linear(flat, weights[prefix+"gate.weight"]).softmax(-1)
    gates, indices = scores.topk(count, dim=-1)
    gates = gates / gates.sum(-1, keepdim=True)
    out = torch.zeros_like(flat)
    for expert in indices.unique().tolist():
        rows, choices = (indices == expert).nonzero(as_tuple=True)
        key = prefix+f"experts.{expert}."
        selected = flat[rows]
        hidden = silu(linear(selected, weights[key+"w1.weight"])) * linear(selected, weights[key+"w3.weight"])
        out[rows] += linear(hidden, weights[key+"w2.weight"]) * gates[rows, choices, None]
    return out.view_as(x)


def forward(weights, ids, cfg, start, stop, incoming):
    import torch
    from torch.nn import functional as F
    if (ids.ndim != 2 or ids.dtype != torch.long or ids.device.type != "cpu"
            or not ids.shape[0] or not 1 <= ids.shape[1] <= cfg["max_positions"]
            or ids.min() < 0 or ids.max() >= cfg["vocab"]):
        raise ValueError("Expected CPU token IDs within the model vocabulary and context")
    if incoming is not None and (incoming.dtype != torch.float32 or incoming.device.type != "cpu"
                                 or not incoming.isfinite().all()):
        raise ValueError("Expected a finite FP32 CPU residual")
    batch, length = ids.shape
    heads, kv, depth = cfg["heads"], cfg["kv_heads"], cfg["head_width"]
    positions = torch.arange(length)
    freq = 1. / (cfg["rotary_emb_base"] ** (torch.arange(0, depth, 2).float() / depth))
    angles = torch.outer(positions.float(), freq)
    cos, sin = angles.cos(), angles.sin()
    distance = positions[:, None] - positions
    allowed = (distance >= 0) & (distance < (cfg["attention_window"] or length))
    gemma = cfg["family"] == "gemma"

    def norm(x, key):
        scale = weights[key+".weight"]
        return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + cfg["rms_epsilon"]) * (
            1 + scale if gemma else scale)

    def project(x, key):
        part = key + "_proj"
        values = F.linear(x, weights[part+".weight"], weights.get(part+".bias"))
        values = values.reshape(batch, length, -1, depth).transpose(1, 2)
        if key.endswith("v"):
            return values
        a, b = values.chunk(2, dim=-1)
        return torch.cat((a*cos - b*sin, b*cos + a*sin), dim=-1)

    x = incoming if start else F.embedding(ids, weights[EMBED]) * cfg["embedding_scale"]
    for layer in range(start, stop):
        p = f"model.layers.{layer}."
        a = norm(x, p+"input_layernorm")
        q, k, v = (project(a, p+"self_attn."+key) for key in "qkv")
        attended = F.scaled_dot_product_attention(
            q, k.repeat_interleave(heads // kv, 1), v.repeat_interleave(heads // kv, 1), attn_mask=allowed)
        x = x + F.linear(attended.transpose(1, 2).flatten(2), weights[p+"self_attn.o_proj.weight"])
        b = norm(x, p+"post_attention_layernorm")
        if cfg["family"] == "mixtral":
            down = _experts(b, weights, p+"block_sparse_moe.", cfg["num_experts_per_tok"])
        else:
            gate = F.linear(b, weights[p+"mlp.gate_proj.weight"])
            gate = F.gelu(gate, approximate="tanh") if gemma else F.silu(gate)
            hidden = gate * F.linear(b, weights[p+"mlp.up_proj.weight"])
            down = F.linear(hidden, weights[p+"mlp.down_proj.weight"])
        x = x + down
    if stop == cfg["layers"]:
        x = F.linear(norm(x, "model.norm"), weights[cfg["tied_output"] or HEAD])
    if not x.isfinite().all():
        raise FloatingPointError("Nonfinite decoder output")
    return x
