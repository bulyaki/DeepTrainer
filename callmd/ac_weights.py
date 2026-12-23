"""Local SafeTensors adapter for Meta V-JEPA 2-AC ViT-g/16.

The public checkpoint uses a frozen ViT-g encoder and a 24-block, frame-causal
action predictor. Only two special tokens (action and pose) condition a frame.
The training checkpoint includes an unused extrinsics projection.
"""
from types import SimpleNamespace

from . import models
from .common import guard

FORMAT = "vjepa2-ac-vitg"
META_REVISION = "f62a7fd2a2ccb5ee7350d66c65302ad61c69472e5dedee3c0f9b515748809851"
_WIDTH, _DEPTH, _HEADS = 1408, 40, 22
_PRED, _BLOCKS, _PHEADS = 1024, 24, 16
SIDE = 16


def shapes():
    """Return the strict, fused-QKV Meta parameter layout, grouped for streaming."""
    def pair(name, shape):
        return {name+".weight": shape, name+".bias": shape[:1]}
    yield "encoder", pair("patch_embed.proj", (_WIDTH, 3, 2, 16, 16))
    for name, count, width, mid in (("encoder", _DEPTH, _WIDTH, 6144),
                                    ("predictor", _BLOCKS, _PRED, 4096)):
        if name == "predictor":
            yield name, {**pair("predictor_embed", (_PRED, _WIDTH)),
                         **pair("state_encoder", (_PRED, 7)), **pair("action_encoder", (_PRED, 7)),
                         **pair("extrinsics_encoder", (_PRED, 6))}
        for i in range(count):
            prefix = ("blocks." if name == "encoder" else "predictor_blocks.") + str(i) + "."
            block = {}
            for k, shape in (("norm1", (width,)), ("norm2", (width,)),
                             ("attn.qkv", (3*width, width)), ("attn.proj", (width, width)),
                             ("mlp.fc1", (mid, width)), ("mlp.fc2", (width, mid))):
                block.update(pair(prefix+k, shape))
            yield name, block
        if name == "encoder":
            yield name, pair("norm", (width,))
        else:
            yield name, {**pair("predictor_norm", (width,)), **pair("predictor_proj", (_WIDTH, width))}


def _linear(weights, x, name):
    from torch.nn.functional import linear
    return linear(x, weights[name+".weight"], weights[name+".bias"])


def _norm(weights, x, name):
    from torch.nn.functional import layer_norm
    return layer_norm(x, (x.shape[-1],), weights[name+".weight"], weights[name+".bias"], 1e-6)


def _positions(frames, side, head_width, special):
    """Match the pretrained repeated rotary frequencies including the trailing unrotated channels."""
    import torch
    tokens = side*side + special
    flat = torch.arange(frames*tokens)
    patch = (flat % tokens - special).clamp_min(0)
    xyz = torch.stack((flat//tokens, patch//side, patch % side), dim=1)
    pairs = head_width//6
    inv = (10000. ** (torch.arange(pairs).float()/pairs)).reciprocal()
    angles = (xyz[:, :, None]*inv).repeat(1, 1, 2).flatten(1)
    cos, sin = angles.cos(), angles.sin()

    def rotate(x):
        v = x[..., :6*pairs]
        quarter = torch.stack((-v[..., 1::2], v[..., ::2]), dim=-1).flatten(-2)
        return torch.cat((v*cos + quarter*sin, x[..., 6*pairs:]), dim=-1)
    # A frame sees its own pose, action and patches, plus all earlier frames.
    mask = None if not special else flat[:, None]//tokens >= flat[None, :]//tokens
    return rotate, mask


def _block(x, weights, prefix, heads, rotate, mask):
    import torch
    from torch.nn import functional as F
    b, n, width = x.shape
    h = _norm(weights, x, prefix+"norm1")
    if mask is None:
        qkv = _linear(weights, h, prefix+"attn.qkv")
    else:
        # Match the training code's matrix shapes. Combining all token types
        # into one GEMM changes the FP32 action projections on CPU.
        by_frame = h.view(b, -1, SIDE**2+2, width)
        action, pose, visual = by_frame.split((1, 1, SIDE**2), dim=2)
        parts = [_linear(weights, part.flatten(1, 2), prefix+"attn.qkv")
                 .view(b, by_frame.size(1), part.size(2), 3*width) for part in (action, pose, visual)]
        qkv = torch.cat(parts, dim=2)
    qkv = qkv.view(b, n, 3, heads, width//heads)
    q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
    y = F.scaled_dot_product_attention(rotate(q), rotate(k), v, attn_mask=mask)
    x = x + _linear(weights, y.transpose(1, 2).reshape_as(x), prefix+"attn.proj")
    h = _norm(weights, x, prefix+"norm2")
    return x + _linear(weights, F.gelu(_linear(weights, h, prefix+"mlp.fc1")), prefix+"mlp.fc2")


class Checkpoint:
    """Reopen one verified shard at a time to bound memory on small hosts."""
    def __init__(self, path, ctx, horizon):
        from safetensors import safe_open
        self.ctx = ctx
        self._open = safe_open
        guard((440 << 20) + horizon*(80 << 20), ctx.memory)
        scan = SimpleNamespace(check=ctx.check, memory=ctx.memory,
                               progress=lambda f, m: ctx.progress(.15*f, m))
        inventory = models.inventory(path, scan)
        expected = {name+"."+key: shape for name, block in shapes() for key, shape in block.items()}
        if (set(inventory) != set(expected) or any(
                tuple(item["shape"]) != expected[key] or item["dtype"] != "F32"
                for key, item in inventory.items())):
            raise ValueError("Expected prepared V-JEPA 2-AC ViT-g encoder and predictor SafeTensors")
        info, self.root, self.snapshots = models._scan(path, scan)
        if (info["config"].get("model_type") != FORMAT or info["tensors"] != inventory
                or info["config"].get("auto_map")):
            raise ValueError("Invalid or changed V-JEPA 2-AC checkpoint")
        self.revision = info["revision"]
        self.parameters = info["parameters"]
        self.source = info["config"].get("source_sha256")
        if self.source is not None and (not isinstance(self.source, str) or len(self.source) != 64 or
                                        any(char not in "0123456789abcdef" for char in self.source)):
            raise ValueError("Invalid conversion source digest")
        self.groups = []
        for name, block in shapes():
            mapping = {key: inventory[name+"."+key]["file"] for key in block}
            if len(set(mapping.values())) != 1:
                raise ValueError("Use one complete weight shard per AC block")
            self.groups.append((next(iter(mapping.values())), name, list(mapping)))

    def _group(self, i):
        self.ctx.check()
        file, name, keys = self.groups[i]
        models._verify_paths(self.root, {file: self.snapshots[file]})
        with self._open(str(self.snapshots[file][0]), framework="pt", device="cpu") as f:
            return {k: f.get_tensor(name+"."+k) for k in keys}

    def encode(self, frames):
        """Treat each still as one independently encoded repeated-frame tubelet."""
        import torch
        from torch.nn import functional as F
        if tuple(frames.shape) != (2, 3, 256, 256):
            raise ValueError("Supply exactly two RGB states at 256 × 256")
        w = self._group(0)
        x = F.conv3d(frames.unsqueeze(2).repeat(1, 1, 2, 1, 1),
                     w["patch_embed.proj.weight"], w["patch_embed.proj.bias"], stride=(2, 16, 16))
        x = x.flatten(2).transpose(1, 2)
        rotation, mask = _positions(1, SIDE, _WIDTH//_HEADS, 0)
        for i in range(_DEPTH):
            x = _block(x, self._group(i+1), f"blocks.{i}.", _HEADS, rotation, mask)
            self.ctx.progress(.15+.25*(i+1)/_DEPTH, f"Encoding start and goal · {i+1}/{_DEPTH}")
        z = F.layer_norm(_norm(self._group(_DEPTH+1), x, "norm"), (_WIDTH,))
        if not torch.isfinite(z).all():
            raise ValueError("Nonfinite V-JEPA 2-AC encoder output")
        return z.unbind(0)

    def next_state(self, history, actions, poses):
        """Return just the next representation. No target or future frame enters here."""
        import torch
        from torch.nn import functional as F
        t = len(history)
        if (not 1 <= t <= 4 or actions.shape != (t, 7) or poses.shape != (t, 7)
                or any(z.shape != (SIDE**2, _WIDTH) for z in history)):
            raise ValueError("Invalid V-JEPA 2-AC rollout dimensions")
        start = _DEPTH+2
        w = self._group(start)
        x = torch.cat((_linear(w, actions, "action_encoder")[:, None],
                       _linear(w, poses, "state_encoder")[:, None],
                       _linear(w, torch.stack(history), "predictor_embed")), dim=1)
        x = x.reshape(1, -1, _PRED)
        rotation, mask = _positions(t, SIDE, _PRED//_PHEADS, 2)
        for i in range(_BLOCKS):
            x = _block(x, self._group(start+i+1), f"predictor_blocks.{i}.", _PHEADS, rotation, mask)
        end = self._group(-1)
        y = _norm(end, x[0, -SIDE**2:], "predictor_norm")
        z = F.layer_norm(_linear(end, y, "predictor_proj"), (_WIDTH,))
        if not torch.isfinite(z).all():
            raise ValueError("Nonfinite V-JEPA 2-AC prediction")
        return z

    def verify(self):
        models._verify_paths(self.root, self.snapshots)
