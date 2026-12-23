"""Bounded I-JEPA training with a positional cross-attention predictor and EMA teacher."""
import hashlib
import math
import shutil
import time
from types import SimpleNamespace

from . import ijepa, jepa, models, training
from .common import atomic_json, digest, file_sha, guard


_DEFAULTS = dict(checkpoint="", images=[], validation=[], resume="", max_steps=8, max_seconds=180,
                 seed=17, optimizer="adamw", lr=.001, ema=.99, mask_ratio=.25, train_layers=1)
_FORMAT = "DEEPTRAINER.ijepa-training/1"


def _options(params):
    if not isinstance(params, dict) or params.keys() - _DEFAULTS.keys():
        raise ValueError("Unknown I-JEPA training option")
    p = {**_DEFAULTS, **params}
    for k, lo, hi in (("seed", 0, 2**31-1), ("max_steps", 1, 256), ("train_layers", 0, 4)):
        if type(p[k]) is not int or not lo <= p[k] <= hi:
            raise ValueError(f"Choose an integer {k} between {lo} and {hi}")
    for k, lo, hi in (("lr", 1e-8, .1), ("ema", 0., .99999), ("mask_ratio", .01, .9),
                      ("max_seconds", .001, 3600)):
        if type(p[k]) not in (float, int) or not lo <= p[k] <= hi:
            raise ValueError(f"Choose {k} between {lo} and {hi}")
    if p["optimizer"] not in ("adamw", "sgd"):
        raise ValueError("Choose adamw or sgd")
    for k in ("checkpoint", "resume"):
        if type(p[k]) is not str:
            raise ValueError("Select local I-JEPA and resume directories")
    for k, limit in (("images", 32), ("validation", 4)):
        if type(p[k]) is not list or len(p[k]) > limit or any(type(v) is not str or not v for v in p[k]):
            raise ValueError(f"Supply a list of up to {limit} local {k} files")
    if bool(p["images"]) != bool(p["validation"]):
        raise ValueError("Provide separate training and validation images or leave both blank for the demo")
    return p


def _dataset(p, spec, ctx):
    import torch
    size = spec["size"]
    paths = p["images"] + p["validation"]
    count = len(paths) or 5
    rgb, _ = jepa._frames(paths, count, size, ctx)
    hashes = [hashlib.sha256(frame.numpy().tobytes()).hexdigest() for frame in rgb]
    cut = len(p["images"]) or 4
    if set(hashes[:cut]) & set(hashes[cut:]):
        raise ValueError("Training and validation images overlap after preprocessing")
    frames = ((rgb.float()/255 - torch.tensor(spec["mean"])) / torch.tensor(spec["std"]))
    return frames.permute(0, 3, 1, 2).contiguous(), cut, hashes


def _init_predictor(n, d, seed):
    import torch
    r = min(64, d)
    rng = torch.Generator().manual_seed(seed)
    def matrix(out, width):
        return torch.randn(out, width, generator=rng) / math.sqrt(width)
    return {"query": matrix(n, r), "key": matrix(r, d), "value": matrix(r, d),
            "output": matrix(d, r), "bias": torch.zeros(d)}


def _predict(x, masked, pred):
    import torch.nn.functional as F
    query = pred["query"][list(masked)]
    attention = (query @ F.linear(x, pred["key"]).T / math.sqrt(query.shape[-1])).softmax(-1)
    latent = query + attention @ F.linear(x, pred["value"])
    return F.linear(F.gelu(latent), pred["output"], pred["bias"])


def _load_predictor(path, cfg, ctx):
    """Read the optional non-executable predictor named by a frozen checkpoint digest."""
    from safetensors.torch import load_file
    root, _ = models._root(path)
    side = cfg["image_size"] // cfg["patch_size"]
    file = models.contained(root, "predictor.safetensors")
    guard(file.stat().st_size, min(ctx.memory // 4, 32 << 20))
    if file_sha(file) != cfg["deeptrainer_predictor_sha256"]:
        raise ValueError("I-JEPA predictor digest mismatch")
    predictor = load_file(file)
    training._verify(predictor, _init_predictor(side*side, cfg["hidden_size"], 0))
    return predictor


def predict_trained(path, cfg, x, masked, grid, ctx):
    side = cfg["image_size"] // cfg["patch_size"]
    if grid != [1, side, side]:
        raise ValueError("The trained predictor requires its original patch grid")
    return _predict(x, masked, _load_predictor(path, cfg, ctx))


def _mask(side, ratio, seed):
    """Random rectangular block, sampled independently of content and iteration order."""
    import torch
    rng = torch.Generator().manual_seed(seed)
    length = max(1, min(side-1, round(side * math.sqrt(ratio))))
    width = max(1, min(side, round(ratio * side**2 / length)))
    top = int(torch.randint(side-length+1, (1,), generator=rng))
    left = int(torch.randint(side-width+1, (1,), generator=rng))
    return [(top+i)*side+left+j for i in range(length) for j in range(width)]


def _prefixes(depth):
    return ["embeddings."] + [f"encoder.layer.{i}." for i in range(depth)] + ["layernorm."]


def _select(weights, prefix):
    return {k[len(prefix):]: v for k, v in weights.items() if k.startswith(prefix)}


def _encode(image, masked, cfg, block, e, check):
    """Exclude withheld positions before any cross-patch operation."""
    import torch.nn.functional as F
    def weights(prefix):
        return _select(e, prefix) or block(prefix)
    w = weights("embeddings.")
    x = F.conv2d(image, w["patch_embeddings.projection.weight"], w["patch_embeddings.projection.bias"],
                 stride=cfg["patch_size"]).flatten(2).transpose(1, 2)
    x = (x + w["position_embeddings"])[0]
    if masked:
        removed = set(masked)
        x = x[[i for i in range(len(x)) if i not in removed]]
    eps = cfg.get("layer_norm_eps", 1e-12)
    for i in range(cfg["num_hidden_layers"]):
        check()
        x, _ = ijepa._layer(x, weights(f"encoder.layer.{i}."), cfg["num_attention_heads"], eps)
    w = weights("layernorm.")
    return F.layer_norm(x, (x.shape[-1],), w["weight"], w["bias"], eps)


def _loss(image, mask, cfg, block, student, teacher, predictor, check):
    import torch
    with torch.no_grad():
        target = _encode(image, [], cfg, block, teacher, check)[mask]
    visible = _encode(image, mask, cfg, block, student, check)
    prediction = _predict(visible, mask, predictor)
    return torch.nn.functional.smooth_l1_loss(prediction, target), visible


def _export(ctx, cfg, spec, block, student, predictor, verify, remaining):
    """Write standalone SafeTensors shards without materializing the complete encoder."""
    from safetensors.torch import save_file
    stage = ctx.work / "encoder.partial"
    stage.mkdir()
    try:
        mapping = {}
        prefixes = _prefixes(cfg["num_hidden_layers"])
        for i, prefix in enumerate(prefixes):
            ctx.check()
            ctx.progress(.83 + .15 * i/len(prefixes), f"Saving encoder group {i+1} of {len(prefixes)}")
            name = f"model-{i+1:05d}-of-{len(prefixes):05d}.safetensors"
            data = _select(student, prefix) or block(prefix)
            save_file({prefix+k: v.detach().contiguous() for k, v in data.items()}, stage / name)
            mapping.update({prefix+k: name for k in data})
            del data
        verify()
        save_file({k: v.detach().contiguous() for k, v in predictor.items()}, stage / "predictor.safetensors")
        atomic_json(stage / "model.safetensors.index.json", {"weight_map": mapping})
        atomic_json(stage / "preprocessor_config.json", {"image_mean": spec["mean"], "image_std": spec["std"]})
        atomic_json(stage / "config.json", dict(cfg, architectures=["IJepaModel"], torch_dtype="float32",
                    deeptrainer_predictor_sha256=file_sha(stage / "predictor.safetensors")))
        guard(sum(f.stat().st_size for f in stage.iterdir()), remaining)
        stage.rename(ctx.work / "encoder")
    except BaseException:
        shutil.rmtree(stage, ignore_errors=True)
        raise
    return "encoder"


def _resources(p, cfg, spec, ctx):
    depth, d, m = spec["layers"], spec["width"], cfg["intermediate_size"]
    if p["train_layers"] > depth:
        raise ValueError("Choose no more trainable blocks than the encoder depth")
    side = spec["size"] // spec["patch"]
    n = side * side
    if not 2 <= side <= 32:
        raise ValueError("The I-JEPA training grid must be 2–32 patches per side")
    prefixes = _prefixes(depth)
    if p["train_layers"] != depth:
        prefixes = prefixes[1+depth-p["train_layers"]:]
    tuned = sum(math.prod(shape) for k, shape in ijepa._shapes(cfg) if k.startswith(tuple(prefixes)))
    predictor = min(d, 64)*(n+3*d)+d
    state = 2*tuned + predictor + (2*(tuned+predictor) if p["optimizer"] == "adamw" else 0)
    images = len(p["images"] + p["validation"]) or 5
    # Include checkpoint serialization copies, gradients, tracked activations and one mapped frozen block.
    block = 4*d*d+2*d*m+12*d+m+spec["size"]**2*3*d//n+n*d
    scratch = (p["train_layers"]+1)*(24*n*d + 4*n*m + 4*spec["heads"]*n*n)
    memory = 4*(3*state+2*block+scratch+4*tuned+predictor) + 40*spec["size"]**2*images
    guard(memory, ctx.memory)
    return side, prefixes, tuned, predictor, 4*state+(2 << 20), 4*(spec["parameters"]+predictor)+(2 << 20)


def train(params, ctx):
    import torch
    p = _options(params)
    started = time.monotonic()
    path = p["checkpoint"]
    cfg, _, _ = ijepa._config(path)
    spec = ijepa.describe(path)
    side, prefixes, trained, pred_count, state_bytes, model_bytes = _resources(p, cfg, spec, ctx)
    ctx.progress(.005, "Preparing training and held-out images")
    frames, split, hashes = _dataset(p, spec, ctx)
    local = SimpleNamespace(memory=ctx.memory, check=ctx.check,
                            progress=lambda f, s: ctx.progress(.01+.4*f, s))
    source, block, verify = ijepa._source(path, cfg, local)
    plan = dict(schema=_FORMAT, base=source, mean=spec["mean"], std=spec["std"],
                train=hashes[:split], validation=hashes[split:],
                **{k:p[k] for k in ("seed", "train_layers", "ema", "lr", "optimizer", "mask_ratio")})
    plan_id = digest(plan)
    step, history = 0, []
    student = {prefix+k: v.clone() for prefix in prefixes for k, v in block(prefix).items()}
    teacher = {k:v.detach().clone() for k,v in student.items()}
    if path and "deeptrainer_predictor_sha256" in cfg:
        predictor = {k:v.clone() for k,v in _load_predictor(path, cfg, ctx).items()}
    else:
        predictor = _init_predictor(side**2, spec["width"], p["seed"])
    tuned = {**student, **{"predictor."+k:v for k,v in predictor.items()}}
    moments = ({tag+k:torch.zeros_like(v) for k,v in tuned.items() for tag in ("m:", "v:")}
               if p["optimizer"] == "adamw" else {})
    state = {**tuned, **moments, **{"teacher."+k:v for k,v in teacher.items()}}
    if p["resume"]:
        meta, saved = training._read(p["resume"], ctx)
        if meta["kind"] != _FORMAT or meta["plan_id"] != plan_id or digest(meta["plan"]) != plan_id:
            raise ValueError("Resume requires the same initial encoder, images, seed, mask and optimizer settings")
        step, history = meta["step"], meta["history"]
        if (type(step) is not int or not 0 < step < p["max_steps"] or type(history) is not list
                or len(history) != step or [r["step"] for r in history] != list(range(1, step+1))):
            raise ValueError("Increase max_steps beyond the saved step to resume")
        training._verify(saved, state)
        for key, tensor in state.items():
            tensor.copy_(saved[key])
        del saved
    initial = step
    disk = ctx.disk
    guard((p["max_steps"]-step)*state_bytes + model_bytes, disk)
    for v in tuned.values():
        v.requires_grad_(True)
    validation_masks = [_mask(side, p["mask_ratio"], 2**40+p["seed"]+i) for i in range(len(frames)-split)]
    ctx.progress(.12, "Preparing masked encoder updates")
    while step < p["max_steps"]:
        ctx.check()
        if time.monotonic()-started >= p["max_seconds"]:
            if step == initial:
                raise ValueError("Time limit expired before a training step. Increase max_seconds.")
            break
        mask = _mask(side, p["mask_ratio"], p["seed"]+step)
        index = step % split
        blocks = 0
        depth = spec["layers"]
        total_blocks = 2 * depth * (1 + len(validation_masks))
        def advance():
            nonlocal blocks
            ctx.check()
            phase = "Teacher" if blocks % (2 * depth) < depth else "Context"
            batch = "Training" if blocks < 2 * depth else "Validation"
            progress = (step-initial+blocks/total_blocks)/(p["max_steps"]-initial)
            ctx.progress(.12+.7*progress, f"{batch} · step {step+1} · {phase} block {blocks%depth+1} of {depth}")
            blocks += 1
        value, _ = _loss(frames[index:index+1], mask, cfg, block, student, teacher, predictor, advance)
        value.backward()
        if not torch.isfinite(value) or any(v.grad is None for v in tuned.values()):
            raise ValueError("Nonfinite loss or disconnected I-JEPA parameter")
        encoder_grad = math.sqrt(sum(v.grad.norm().item()**2 for v in student.values()))
        norm = torch.nn.utils.clip_grad_norm_(list(tuned.values()), 1., error_if_nonfinite=True)
        training._update(tuned, moments, p["lr"], step+1)
        with torch.no_grad():
            delta = 0.
            for k, target in teacher.items():
                delta += (target-student[k]).norm().item()**2
                target.lerp_(student[k], 1-p["ema"])
            validation, diversity = [], []
            for i, hidden in enumerate(validation_masks, split):
                ctx.check()
                loss, visible = _loss(frames[i:i+1], hidden, cfg, block, student, teacher, predictor, advance)
                validation.append(loss.item())
                diversity.append(visible.std(dim=0, unbiased=False).mean().item())
        if not all(math.isfinite(x) for x in validation+diversity+[delta]):
            raise ValueError("Nonfinite I-JEPA validation result")
        step += 1
        checkpoint = f"step-{step:06d}"
        row = dict(step=step, loss=value.item(), validation_loss=sum(validation)/len(validation),
                   diversity=sum(diversity)/len(diversity), gradient_norm=norm.item(), encoder_gradient=encoder_grad,
                   ema_delta=math.sqrt(delta)*(1-p["ema"]), checkpoint=checkpoint,
                   image=index, masked=mask)
        history.append(row)
        ctx.check()
        verify()
        record = dict(kind=_FORMAT, plan=plan, plan_id=plan_id, step=step, history=history)
        disk -= training._save(ctx.work / checkpoint, state, record, disk)
        ctx.progress(.12+.7*(step-initial)/(p["max_steps"]-initial),
                     f"Step {step} of {p['max_steps']} · train {value.item():.5g} · validation {row['validation_loss']:.5g}")
    model = _export(ctx, cfg, spec, block, student, predictor, verify, disk)
    ctx.progress(1., "Saved the encoder, predictor and resumable training state")
    return dict(schema=_FORMAT, family="ijepa", source_revision=source, plan_id=plan_id, plan=plan,
                model=model, checkpoint=checkpoint, steps=step, resumed_from=initial, history=history,
                status="complete" if step == p["max_steps"] else "time_cap", generated_input=not p["images"],
                demo_encoder=not path, loss=row["loss"], validation_loss=row["validation_loss"],
                validation_masks=validation_masks, grid=[1, side, side], trained_parameters=trained+pred_count,
                encoder_parameters=spec["parameters"], predictor_parameters=pred_count,
                frozen_parameters=spec["parameters"]-trained, trained_groups=prefixes+["predictor."],
                max_seconds=p["max_seconds"], max_steps=p["max_steps"],
                notes=["Smooth L1 predicts full-image teacher features at a withheld rectangle using visible patches only.",
                       "The predictor uses positional queries and a single cross-attention layer. The teacher follows encoder updates by EMA.",
                       "Validation uses fixed masks on separate images after each update. Diversity is mean feature standard deviation across visible patches.",
                       "Step and time limits are checked between updates. Publication of the final encoder can take additional time."])


OPERATIONS = {"jepa_train": train}
EXAMPLES = {"jepa_train": _DEFAULTS.copy()}
