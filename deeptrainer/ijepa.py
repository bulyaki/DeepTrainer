"""Local, layer-at-a-time I-JEPA encoder for visible-patch experiments."""
from contextlib import ExitStack
import math
from types import SimpleNamespace

from . import models
from .common import digest, guard


_DEMO = dict(model_type="ijepa", image_size=64, patch_size=8, hidden_size=48,
             num_hidden_layers=4, num_attention_heads=4, intermediate_size=96, layer_norm_eps=1e-6)


def _config(path):
    def read(name):
        source = models.contained(root, name)
        with source.open("rb") as stream:
            data = stream.read((1 << 20) + 1)
        guard(len(data), 1 << 20)
        return models._parse(data, name)

    cfg, processor = _DEMO, {}
    if path:
        root, _ = models._root(path)
        cfg = read("config.json")
        if (root / "preprocessor_config.json").exists():
            processor = read("preprocessor_config.json")
    for k, cap in dict(hidden_size=4096, intermediate_size=16384, num_attention_heads=64,
                       num_hidden_layers=64, image_size=2048, patch_size=64).items():
        if type(cfg.get(k)) is not int or not 1 <= cfg[k] <= cap:
            raise ValueError(f"Unsupported I-JEPA dimension {k}")
    eps = cfg.get("layer_norm_eps", 1e-12)
    if (cfg.get("model_type") != "ijepa" or cfg.get("hidden_act", "gelu") != "gelu"
            or cfg.get("num_channels", 3) != 3 or cfg["hidden_size"] % cfg["num_attention_heads"]
            or cfg["image_size"] % cfg["patch_size"] or cfg["image_size"] // cfg["patch_size"] > 64
            or type(cfg.get("qkv_bias", True)) is not bool or cfg.get("pruned_heads")
            or type(eps) not in (int, float) or not 0 < eps <= 1
            or any(cfg.get(k) for k in ("auto_map", "quantization_config", "custom_ops", "custom_op"))):
        raise ValueError("Requires a standard RGB I-JEPA encoder with GELU and square patches")
    if processor.get("do_rescale", True) is not True or processor.get("rescale_factor", 1/255) != 1/255:
        raise ValueError("Only I-JEPA preprocessing with pixels scaled to [0, 1] is supported")
    mean, std = (processor.get(k, [.5] * 3) for k in ("image_mean", "image_std"))
    if processor.get("do_normalize", True) is False:
        mean, std = [0.] * 3, [1.] * 3
    for vector in (mean, std):
        if not isinstance(vector, list) or len(vector) != 3 or not all(
                type(x) in (int, float) and -1e6 <= x <= 1e6 for x in vector):
            raise ValueError("Expected three finite RGB normalization values")
    if min(std) <= 0:
        raise ValueError("RGB standard deviations must be positive")
    return cfg, mean, std


def _shapes(cfg):
    d, m, p = cfg["hidden_size"], cfg["intermediate_size"], cfg["patch_size"]
    yield "embeddings.position_embeddings", (1, (cfg["image_size"] // p)**2, d)
    yield "embeddings.patch_embeddings.projection.weight", (d, 3, p, p)
    yield "embeddings.patch_embeddings.projection.bias", (d,)
    for i in range(cfg["num_hidden_layers"]):
        prefix = f"encoder.layer.{i}."
        for key, shape in (("attention.attention.query", (d, d)), ("attention.attention.key", (d, d)),
                           ("attention.attention.value", (d, d)), ("attention.output.dense", (d, d)),
                           ("layernorm_before", (d,)), ("layernorm_after", (d,)),
                           ("intermediate.dense", (m, d)), ("output.dense", (d, m))):
            yield prefix + key + ".weight", shape
            if not key.startswith("attention.attention.") or cfg.get("qkv_bias", True):
                yield prefix + key + ".bias", shape[:1]
    yield "layernorm.weight", (d,)
    yield "layernorm.bias", (d,)


def describe(path=""):
    cfg, mean, std = _config(path)
    return dict(family="ijepa", frames=1, tubelet=1, size=cfg["image_size"], patch=cfg["patch_size"],
                width=cfg["hidden_size"], layers=cfg["num_hidden_layers"], heads=cfg["num_attention_heads"],
                mean=mean, std=std, parameters=sum(math.prod(s) for _, s in _shapes(cfg)), trained=bool(path))


def _source(path, cfg, ctx):
    """Bind the validated model revision. Retain at most one layer of mapped weight pages."""
    import torch
    from safetensors import safe_open

    shapes = dict(_shapes(cfg))
    if not path:
        seed = 2217
        rng = torch.Generator().manual_seed(seed)
        fixture = {}
        for key, shape in shapes.items():
            if key.endswith(".bias"):
                value = torch.zeros(shape)
            elif len(shape) == 1:
                value = torch.ones(shape)
            else:
                value = torch.randn(shape, generator=rng) * .07
            fixture[key] = value
        return digest(["ijepa-demo-1", cfg, seed]), lambda prefix: {
            k[len(prefix):]: v for k, v in fixture.items() if k.startswith(prefix)}, lambda: None

    # Header checks precede the content hash, which can be several GiB.
    inventory = models.inventory(path, ctx)
    scope = "ijepa." if "ijepa.embeddings.position_embeddings" in inventory else ""
    for key, shape in shapes.items():
        meta = inventory.get(scope + key)
        if (not meta or tuple(meta["shape"]) != shape or meta["dtype"] not in ("F16", "BF16", "F32")):
            raise ValueError(f"Missing or incompatible I-JEPA tensor {key}")
    extra = set(inventory) - {scope + key for key in shapes}
    if extra - {"classifier.weight", "classifier.bias", scope + "pooler.dense.weight",
                scope + "pooler.dense.bias", scope + "embeddings.mask_token"}:
        raise ValueError("Unexpected tensors in I-JEPA encoder")
    guard(sum(t["bytes"] for t in inventory.values()), 16 << 30)
    proxy = SimpleNamespace(memory=ctx.memory, check=ctx.check,
                            progress=lambda f, msg: ctx.progress(.25 * f, msg))
    info, root, snapshots = models._scan(path, proxy)
    if info["config"] != cfg or info["tensors"] != inventory:
        raise ValueError("I-JEPA source changed during validation")

    def block(prefix):
        result, opened = {}, {}
        with ExitStack() as stack:
            for key in shapes:
                if not key.startswith(prefix):
                    continue
                full = scope + key
                file = inventory[full]["file"]
                if file not in opened:
                    opened[file] = stack.enter_context(safe_open(str(snapshots[file][0]), framework="pt", device="cpu"))
                result[key[len(prefix):]] = opened[file].get_tensor(full).float()
        return result

    return info["revision"], block, lambda: models._verify_paths(root, snapshots)


def _layer(x, w, heads, eps):
    import torch.nn.functional as F

    n, d = x.shape
    def norm(y, name):
        return F.layer_norm(y, (d,), w[name + ".weight"], w[name + ".bias"], eps)

    def linear(y, name):
        return F.linear(y, w[name + ".weight"], w.get(name + ".bias"))

    y = norm(x, "layernorm_before")
    q, k, v = (linear(y, "attention.attention." + key).reshape(n, heads, d // heads).transpose(0, 1)
               for key in ("query", "key", "value"))
    weights = ((q @ k.transpose(1, 2)) * (d // heads)**-.5).softmax(-1)
    output = (weights @ v).transpose(0, 1).reshape(n, d)
    x = x + linear(output, "attention.output.dense")
    hidden = F.gelu(linear(norm(x, "layernorm_after"), "intermediate.dense"))
    return x + linear(hidden, "output.dense"), weights.mean(0)


def encode(path, pixels, ctx, masked=()):
    """Encode one normalized RGB frame. Removing patches preserves their spatial positions."""
    import torch
    import torch.nn.functional as F

    ctx.check()
    cfg, _, _ = _config(path)
    p, d, m = cfg["patch_size"], cfg["hidden_size"], cfg["intermediate_size"]
    heads, depth, side = cfg["num_attention_heads"], cfg["num_hidden_layers"], cfg["image_size"] // p
    if (not isinstance(pixels, torch.Tensor) or pixels.ndim != 4 or pixels.shape[:2] != (1, 3)
            or not pixels.is_floating_point() or pixels.device.type != "cpu"
            or any(not 0 < s <= 2048 or s % p for s in pixels.shape[-2:])):
        raise ValueError("Supply one floating-point RGB image on CPU aligned to the I-JEPA patch grid")
    rows, cols = (s // p for s in pixels.shape[-2:])
    count = rows * cols
    if count > 4096:
        raise ValueError("I-JEPA accepts up to 4096 image patches")
    if (not isinstance(masked, (tuple, list)) or len(masked) >= count
            or any(type(i) is not int or not 0 <= i < count for i in masked)
            or len(masked) != len(set(masked))):
        raise ValueError("Mask must contain unique patch indices and leave at least one visible patch")
    removed = set(masked)
    keep = [i for i in range(count) if i not in removed]
    n = len(keep)
    # FP32 traces, per-head attention scores, layer temporaries, input and the largest weight block.
    retained = (depth + 1) * n * d + depth * n * n
    scratch = 3 * heads * n * n + n * (12 * d + 3 * m) + 4 * count * d + 3 * pixels.numel()
    weights = max(4 * d * d + 2 * d * m + 12 * d + m, (side**2 + 3 * p * p + 1) * d)
    guard(4 * (retained + scratch + (2 if path else depth + 2) * weights), ctx.memory)
    if not pixels.isfinite().all():
        raise ValueError("Nonfinite pixels")
    with torch.inference_mode():
        revision, block, verify = _source(path, cfg, ctx)
        w = block("embeddings.")
        x = F.conv2d(pixels.float(), w["patch_embeddings.projection.weight"],
                     w["patch_embeddings.projection.bias"], stride=p).flatten(2).transpose(1, 2)
        pos = w["position_embeddings"]
        if (rows, cols) != (side, side):
            image = pos.reshape(1, side, side, d).permute(0, 3, 1, 2)
            pos = F.interpolate(image, size=(rows, cols), mode="bicubic", align_corners=False)
            pos = pos.flatten(2).transpose(1, 2)
        x = (x + pos)[0, keep]
        del w, pos
        states, attention = [x], []
        eps = cfg.get("layer_norm_eps", 1e-12)
        for i in range(depth):
            ctx.check()
            ctx.progress(.25 + .75 * i / depth, f"I-JEPA encoder · block {i + 1} of {depth}")
            x, attn = _layer(x, block(f"encoder.layer.{i}."), heads, eps)
            if i == depth - 1:
                norm = block("layernorm.")
                x = F.layer_norm(x, (d,), norm["weight"], norm["bias"], eps)
            if not x.isfinite().all() or not attn.isfinite().all():
                raise ValueError(f"Nonfinite I-JEPA activations at block {i + 1}")
            states.append(x)
            attention.append(attn)
        grid = [1, rows, cols]
        predictor = None
        if masked and path and "deeptrainer_predictor_sha256" in cfg:
            from .jepa_train import predict_trained
            predictor = predict_trained(path, cfg, x, masked, grid, ctx)
            if not predictor.isfinite().all():
                raise ValueError("Nonfinite I-JEPA prediction")
        verify()
        ctx.progress(1., "I-JEPA encoding complete")
    return dict(states=states, attention=attention, revision=revision, grid=grid,
                family="ijepa", parameters=sum(math.prod(s) for _, s in _shapes(cfg)), predictor=predictor)
