"""CPU V-JEPA 2 encoder and target predictor for standard HF SafeTensors.

Tubelets are ordered by time, row, then column. Context inference excludes
target tokens *before* attention, preserving the original spatial coordinates.
Only local weights and configuration are read. There is no plugin loader.
"""
import math
from types import SimpleNamespace

from . import models
from .common import digest, guard


_DEMO = dict(model_type="vjepa2", crop_size=64, patch_size=8, tubelet_size=2,
             frames_per_clip=4, hidden_size=72, num_attention_heads=3,
             num_hidden_layers=4, mlp_ratio=2, pred_hidden_size=48,
             pred_num_attention_heads=2, pred_num_hidden_layers=2,
             pred_mlp_ratio=2, pred_num_mask_tokens=2)
_SEED = 238104


def _validate(raw):
    c = dict(layer_norm_eps=1e-6, qkv_bias=True, hidden_act="gelu", in_chans=3,
             mlp_ratio=4., pred_mlp_ratio=4.)
    c.update(raw)
    if (c.get("model_type") != "vjepa2" or c["hidden_act"] != "gelu" or
            c["in_chans"] != 3 or type(c["qkv_bias"]) is not bool or
            any(c.get(k) for k in ("auto_map", "custom_op", "custom_ops", "custom_operators",
                                   "quantization_config", "use_SiLU"))):
        raise ValueError("Expected an RGB V-JEPA 2 GELU checkpoint with a predictor")
    for k, cap in dict(crop_size=1024, patch_size=64, tubelet_size=8, frames_per_clip=512,
                       hidden_size=4096, pred_hidden_size=4096, num_hidden_layers=64,
                       pred_num_hidden_layers=64, pred_num_mask_tokens=128,
                       num_attention_heads=128, pred_num_attention_heads=128).items():
        if type(c.get(k)) is not int or not 1 <= c[k] <= cap:
            raise ValueError(f"Unsupported V-JEPA 2 dimension: {k}")
    if c["crop_size"] % c["patch_size"] or c["frames_per_clip"] % c["tubelet_size"]:
        raise ValueError("Video dimensions must be divisible by the tubelet dimensions")
    for k in ("mlp_ratio", "pred_mlp_ratio", "layer_norm_eps"):
        if type(c[k]) not in (int, float) or not 0 < c[k] <= (1 if k == "layer_norm_eps" else 12):
            raise ValueError(f"Invalid V-JEPA 2 {k}")
    for prefix in ("", "pred_"):
        width, heads = c[prefix + "hidden_size"], c[prefix + "num_attention_heads"]
        if width % heads or width // heads < 6 or int(width * c[prefix + "mlp_ratio"]) < 1:
            raise ValueError("Unsupported V-JEPA 2 head or intermediate size")
    return c


def _read(root, name):
    with models.contained(root, name).open("rb") as f:
        data = f.read((1 << 20) + 1)
    guard(len(data), 1 << 20)
    return models._parse(data, name)


def _config(path):
    """Read the local configuration without mapping or hashing the weight files."""
    processor = {}
    if not path:
        c = _validate(_DEMO)
    else:
        root, _ = models._root(path)
        c = _validate(_read(root, "config.json"))
        if (root / "video_preprocessor_config.json").exists():
            processor = _read(root, "video_preprocessor_config.json")
    if processor.get("do_rescale", True) is not True or processor.get("rescale_factor", 1/255) != 1/255:
        raise ValueError("V-JEPA 2 requires RGB pixels scaled to [0, 1]")
    mean = processor.get("image_mean", [.485, .456, .406])
    std = processor.get("image_std", [.229, .224, .225])
    if processor.get("do_normalize", True) is False:
        mean, std = [0.] * 3, [1.] * 3
    for v in (mean, std):
        if not isinstance(v, list) or len(v) != 3 or any(
                type(x) not in (int, float) or not -1e6 <= x <= 1e6 for x in v):
            raise ValueError("Expected finite RGB normalization values")
    if min(std) <= 0:
        raise ValueError("RGB standard deviations must be positive")
    return c, mean, std


def describe(path=""):
    c, mean, std = _config(path)
    return dict(size=c["crop_size"], frames=min(2*c["tubelet_size"], c["frames_per_clip"]),
                patch=c["patch_size"], tubelet=c["tubelet_size"], family="vjepa2",
                mean=mean, std=std, max_frames=c["frames_per_clip"], layers=c["num_hidden_layers"],
                width=c["hidden_size"], predictor_layers=c["pred_num_hidden_layers"],
                heads=c["num_attention_heads"], trained=bool(path),
                parameters=sum(math.prod(s) for s in _shapes(c).values()))


def _shapes(c):
    d, p = c["hidden_size"], c["pred_hidden_size"]
    shapes = {}

    def add(key, shape, bias=True):
        shapes[key + ".weight"] = shape
        if bias:
            shapes[key + ".bias"] = shape[:1]

    add("encoder.embeddings.patch_embeddings.proj",
        (d, 3, c["tubelet_size"], c["patch_size"], c["patch_size"]))
    shapes["predictor.embeddings.mask_tokens"] = (c["pred_num_mask_tokens"], 1, 1, p)
    add("predictor.embeddings.predictor_embeddings", (p, d))
    add("predictor.proj", (d, p))
    for name, prefix, width in (("encoder", "", d), ("predictor", "pred_", p)):
        mid = int(width*c[prefix + "mlp_ratio"])
        for i in range(c[prefix + "num_hidden_layers"]):
            key = f"{name}.layer.{i}."
            add(key + "norm1", (width,))
            add(key + "norm2", (width,))
            for projection in ("query", "key", "value"):
                add(key + "attention." + projection, (width, width), c["qkv_bias"])
            add(key + "attention.proj", (width, width))
            add(key + "mlp.fc1", (mid, width))
            add(key + "mlp.fc2", (width, mid))
        add(name + ".layernorm", (width,))
    return shapes


def _demo(shapes):
    import torch
    rng = torch.Generator().manual_seed(_SEED)
    weights = {}
    for k, shape in shapes.items():
        if k.endswith(".bias"):
            weights[k] = torch.zeros(shape)
        elif len(shape) == 1:
            weights[k] = torch.ones(shape)
        else:
            weights[k] = torch.randn(shape, generator=rng) * (math.prod(shape[1:]) ** -.5)
    return weights


def _load(path, ctx, n, c):
    import torch
    from safetensors import safe_open
    if path:
        # Reserve progress for computation even when hashing a large model.
        scan = SimpleNamespace(memory=ctx.memory, check=ctx.check,
                               progress=lambda f, s: ctx.progress(.18*f, s))
        info, root, snapshots = models._scan(path, scan)
        if _validate(info["config"]) != c:
            raise ValueError("V-JEPA 2 configuration changed during load")
    shapes = _shapes(c)
    count = sum(math.prod(s) for s in shapes.values())
    width = max(c["hidden_size"], c["pred_hidden_size"])
    heads = max(c["num_attention_heads"], c["pred_num_attention_heads"])
    # Include the full-view trace retained during a second, masked pass, plus
    # scratch for attention, projections and the largest weight conversion.
    trace = n*width + c["num_hidden_layers"]*n*(width+n)
    scratch = 3*heads*n*n + 32*n*width + 3*max(math.prod(s) for s in shapes.values())
    guard(4*(count + 2*trace + scratch), ctx.memory)
    if not path:
        return _demo(shapes), digest([c, _SEED, "untrained-video-1"]), count
    entries = info["tensors"]
    if set(entries) != set(shapes) or any(
            tuple(entry["shape"]) != shapes[k] or entry["dtype"] not in {"F32", "BF16", "F16"}
            for k, entry in entries.items()):
        raise ValueError("Expected standard V-JEPA 2 encoder and predictor weights matching config.json")
    weights = {}
    for name in sorted({t["file"] for t in entries.values()}):
        with safe_open(str(models.contained(root, name)), framework="pt", device="cpu") as f:
            for key in f.keys():
                ctx.check()
                tensor = f.get_tensor(key)
                if (key not in shapes or tuple(tensor.shape) != shapes[key] or
                        tensor.dtype not in (torch.float32, torch.float16, torch.bfloat16)):
                    raise ValueError("V-JEPA 2 source changed while loading")
                bounds = torch.aminmax(tensor)
                if not all(math.isfinite(v.item()) for v in bounds):
                    raise ValueError("Nonfinite V-JEPA 2 weight")
                # Keep reduced precision weights mapped until each matmul.
                weights[key] = tensor
    models._verify_paths(root, snapshots)
    return weights, info["revision"], count


def _rotary(ids, side, head_size):
    """Three rotary subspaces with the frequency ordering of HF V-JEPA 2."""
    import torch
    pairs = head_size // 6
    freq = (10000. ** (torch.arange(pairs, dtype=torch.float32)/pairs)).reciprocal()
    axes = torch.stack((ids // (side*side), ids // side % side, ids % side), dim=1)
    angles = (axes[..., None]*freq).repeat(1, 1, 2).flatten(1)
    cos, sin = angles.cos(), angles.sin()

    def apply(tensor):
        rotated = tensor[..., :6*pairs]
        a, b = rotated[..., ::2], rotated[..., 1::2]
        quarter = torch.stack((-b, a), dim=-1).flatten(-2)
        return torch.cat((rotated*cos + quarter*sin, tensor[..., 6*pairs:]), dim=-1)
    return apply


def _linear(w, x, key):
    from torch.nn.functional import linear
    bias = w.get(key + ".bias")
    return linear(x, w[key + ".weight"].float(), None if bias is None else bias.float())


def _stack(c, w, x, ids, ctx, states, attention, *, predictor, masked):
    from torch.nn.functional import gelu, layer_norm
    prefix, name = ("pred_", "predictor") if predictor else ("", "encoder")
    heads, depth = c[prefix + "num_attention_heads"], c[prefix + "num_hidden_layers"]
    head_size = x.shape[-1] // heads
    rotate = _rotary(ids, c["crop_size"] // c["patch_size"], head_size)
    total = c["num_hidden_layers"] + (c["pred_num_hidden_layers"] if masked else 0)

    def norm(y, key):
        return layer_norm(y, (y.shape[-1],), w[key + ".weight"].float(),
                          w[key + ".bias"].float(), c["layer_norm_eps"])

    for layer in range(depth):
        ctx.check()
        k = f"{name}.layer.{layer}."
        h = norm(x, k + "norm1")
        q, key, v = (_linear(w, h, k + "attention." + projection)
                     .view(len(ids), heads, head_size).transpose(0, 1)
                     for projection in ("query", "key", "value"))
        prob = ((rotate(q) @ rotate(key).transpose(-1, -2)) * (head_size**-.5)).softmax(-1)
        mixed = (prob @ v).transpose(0, 1).reshape_as(x)
        if not predictor:
            attention.append(prob.mean(0))
        del prob
        x = x + _linear(w, mixed, k + "attention.proj")
        up = _linear(w, norm(x, k + "norm2"), k + "mlp.fc1")
        x = x + _linear(w, gelu(up), k + "mlp.fc2")
        if not predictor and layer + 1 < depth:
            states.append(x)
        done = layer + 1 + (c["num_hidden_layers"] if predictor else 0)
        ctx.progress(.2 + .8*(done/total), f"V-JEPA 2 {name} {layer+1}/{depth}")
    return norm(x, name + ".layernorm")


def encode(path, pixels, ctx, masked=()):
    """Encode normalized TCHW RGB data and predict the supplied target IDs in order."""
    import torch
    from torch.nn.functional import conv3d
    ctx.check()
    c, _, _ = _config(path)
    side, tubelet = c["crop_size"] // c["patch_size"], c["tubelet_size"]
    if (pixels.ndim != 4 or tuple(pixels.shape[1:]) != (3, c["crop_size"], c["crop_size"]) or
            pixels.device.type != "cpu" or not pixels.is_floating_point() or
            len(pixels) % tubelet or not 1 <= len(pixels) <= c["frames_per_clip"]):
        raise ValueError("Expected a CPU RGB clip with the configured crop size and complete tubelets")
    grid = [len(pixels) // tubelet, side, side]
    n = math.prod(grid)
    if n > 4096:
        raise ValueError("V-JEPA 2 trace exceeds 4096 tokens. Use fewer frames.")
    if (len(masked) >= n or any(type(i) is not int or not 0 <= i < n for i in masked)
            or len(set(masked)) != len(masked)):
        raise ValueError("Mask must contain distinct valid target indices and leave visible context")
    guard(12*pixels.numel(), ctx.memory)
    if not pixels.isfinite().all():
        raise ValueError("Nonfinite video input")
    with torch.inference_mode():
        w, revision, parameters = _load(path, ctx, n, c)
        targets = torch.tensor(masked, dtype=torch.long)
        positions = torch.arange(n)
        visible = torch.ones(n, dtype=torch.bool)
        visible[targets] = False
        ids = positions[visible]
        patch = "encoder.embeddings.patch_embeddings.proj."
        stem = conv3d(pixels.float().transpose(0, 1)[None], w[patch+"weight"].float(),
                      w[patch+"bias"].float(), stride=(tubelet, c["patch_size"], c["patch_size"]))
        x = stem.flatten(2)[0].T[ids]
        states, attention = [x], []
        x = _stack(c, w, x, ids, ctx, states, attention, predictor=False, masked=bool(len(masked)))
        states.append(x)
        predicted = None
        if len(masked):
            # Populate positions in original order. Only projected context and
            # the learned mask vector enter the predictor.
            token = w["predictor.embeddings.mask_tokens"][1 % c["pred_num_mask_tokens"], 0]
            tokens = token.float().expand(n, -1).clone()
            tokens[ids] = _linear(w, x, "predictor.embeddings.predictor_embeddings")
            z = _stack(c, w, tokens, positions, ctx, states, attention, predictor=True, masked=True)
            predicted = _linear(w, z[targets], "predictor.proj")
        if not x.isfinite().all() or (predicted is not None and not predicted.isfinite().all()):
            raise ValueError("Nonfinite V-JEPA 2 output")
    return dict(states=states, attention=attention, revision=revision, parameters=parameters,
                grid=grid, family="vjepa2", predictor=predicted)
