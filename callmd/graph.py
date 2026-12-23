"""Versioned mathematical graphs shared by the desktop and worker. No torch import."""
from collections import defaultdict
from math import prod

RESIDUAL = ["batch", "token", "width"]
HEAD = ["batch", "head", "token", "head_width"]
SCORE = ["batch", "head", "query", "key"]


def node(path, op, inputs=(), shape=(), axes=RESIDUAL, bindings=(), **attrs):
    return dict(id=path, op=op, version=1, inputs=list(inputs),
                shape=list(shape), axes=list(axes), dtype="float32",
                bindings=list(bindings), attrs=attrs)


def decoder(config, length=3, batch=1):
    """Expand a known adapter into logical ports, independently of fused kernels."""
    real = config.get("family") == "pythia" or config.get("model_type") == "gpt_neox"
    b, t = batch, length
    w, h, layers = config["width"], config["heads"], config["layers"]
    kv = config.get("kv_heads", h)
    if any(type(n) is not int or n <= 0 for n in (b, t, w, h, kv, layers)):
        raise ValueError("blocks.0.q: expected positive batch, length, width, head and block counts")
    if w % h or h % kv:
        raise ValueError(f"blocks.0.q: width {w} / {h} heads, {kv} KV heads must divide evenly")
    if layers > 512 or h > 1024 or t > config["max_positions"]:
        raise ValueError("decoder: design exceeds graph or context limit")
    d = w // h
    hidden = config["mlp_width"]
    residual = [b, t, w]
    parallel = config.get("parallel", config.get("use_parallel_residual", real))
    nodes = {}

    def add(path, op, inputs=(), shape=residual, axes=RESIDUAL, bindings=(), **attrs):
        nodes[path] = node(path, op, inputs, shape, axes, bindings, **attrs)
        return path

    def pair(name):
        return [name+".weight", name+".bias"]

    tokens = "gpt_neox.embed_in.weight" if real else "tokens"
    add("tokens", "embedding", bindings=[tokens])
    if real:
        last = "tokens"
    else:
        add("positions", "positions", bindings=["positions"])
        last = add("embeddings", "add", ["tokens", "positions"])
    for i in range(layers):
        p = f"blocks.{i}."
        a = f"gpt_neox.layers.{i}."
        x = add(p+"input", "identity", [last])
        n = add(p+"norm1", "layer_norm" if real else "rms_norm", [x],
                bindings=pair(a+"input_layernorm") if real else [p+"norm1"])
        for k in "qkv":
            count = h if k == "q" else kv
            add(p+k, "rotary_projection" if real and k != "v" else "projection",
                [n], [b, count, t, d], HEAD,
                pair(a+"attention.query_key_value") if real else [p+k],
                heads=count, part=k, fused=real)
        add(p+"scores", "masked_scores", [p+"q", p+"k"], [b,h,t,t], SCORE, scale=d**-0.5)
        add(p+"attention", "softmax", [p+"scores"], [b,h,t,t], SCORE)
        add(p+"head_output", "aggregate", [p+"attention", p+"v"], [b,h,t,d], HEAD)
        add(p+"concat", "merge_heads", [p+"head_output"])
        out = add(p+"o", "linear", [p+"concat"],
                  bindings=pair(a+"attention.dense") if real else [p+"o"])
        y = x if parallel else add(p+"residual", "add", [x, out])
        norm = add(p+"norm2", "layer_norm" if real else "rms_norm", [y],
                   bindings=pair(a+"post_attention_layernorm") if real else [p+"norm2"])
        up = add(p+"up", "linear", [norm], [b,t,hidden], RESIDUAL,
                 pair(a+"mlp.dense_h_to_4h") if real else [p+"up"])
        act = add(p+"hidden", "gelu" if real else "relu", [up], [b,t,hidden])
        down = add(p+"down", "linear", [act],
                   bindings=pair(a+"mlp.dense_4h_to_h") if real else [p+"down"])
        last = add(p+"output", "add", [x,out,down] if parallel else [y,down])
    add("final_norm", "layer_norm" if real else "rms_norm", [last],
        bindings=pair("gpt_neox.final_layer_norm") if real else ["final_norm"])
    output = tokens if config.get("tied_output", None if real else "tokens") else (
        "embed_out.weight" if real else "output")
    add("logits", "output", ["final_norm"], [b,t,config["vocab"]],
        ["batch","token","vocabulary"], [output])
    return nodes


def large_graph():
    """The deterministic LARGE workload with 1,000 independent binding names."""
    nodes = {}
    last = None
    for i in range(100):
        for j in range(100):
            path = f"blocks.{i}.op{j}"
            sources = [last] if last else []
            if j % 10 == 0:
                skip = last
                ref = f"matrix.{i * 10 + j // 10}"
            if j % 10 == 9 and skip:
                sources.append(skip)
            nodes[path] = node(path, "fixture", sources, [1,3,8], bindings=[ref])
            last = path
    return nodes


def from_info(info, length=3):
    config = info.get("config") or {}
    if info.get("fixture") == "LARGE":
        return large_graph()
    if info.get("capabilities", {}).get("run") is False:
        reason = next(iter(info.get("diagnostics", [])), "No executable architecture mapping")
        return {"opaque": node("opaque", "unknown", axes=[], provenance=reason)}
    if config.get("family") in ("tiny", "pythia") or (
            not config.get("family") and config.get("position_mode") == "learned_absolute"):
        try:
            return decoder(config, length)
        except (KeyError, ValueError, TypeError) as exc:
            return {"opaque": node("opaque", "unknown", axes=[], provenance=f"Incomplete graph: {exc}")}
    return {"opaque": node("opaque", "unknown", axes=[], provenance="No architecture mapping")}


def consumers(nodes):
    result = defaultdict(list)
    for path, n in nodes.items():
        for source in n["inputs"]:
            result[source].append(path)
    return result


def architecture(params, ctx):
    from .models import inspect_model
    info = inspect_model(params.get("model", ""), ctx=ctx)
    nodes = from_info(info, params.get("length", 3))
    uses = consumers(nodes)
    offset = params.get("offset", 0)
    if not isinstance(offset, int) or offset < 0:
        raise ValueError("offset must be a nonnegative integer")
    ports = []
    for path in list(nodes)[offset:offset+128]:
        n = nodes[path]
        ports.append({**n, "consumers": uses[path], "elements": prod(n["shape"]) if n["shape"] else None})
    return {"revision": info["revision"], "nodes": len(nodes), "offset": offset,
            "ports": ports, "capabilities": info["capabilities"]}


OPERATIONS = {"architecture": architecture}
EXAMPLES = {"architecture": {"model": "", "length": 3, "offset": 0}}
