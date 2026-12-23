"""Run paired full/visible-only JEPA passes inside a bounded project worker."""
import base64
import hashlib
import math
from pathlib import Path
from types import SimpleNamespace

from .common import digest, guard


def _frames(paths, count, size, ctx):
    """Decode only local stills. A moving geometric scene makes the no-input run repeatable."""
    import torch
    from PySide6.QtCore import QBuffer, QIODevice, Qt
    from PySide6.QtGui import QImage, QImageReader

    output, previews = [], []
    for i in range(count):
        ctx.check()
        if paths:
            path = Path(paths[i])
            if not path.is_file():
                raise ValueError(f"Frame {i+1} is unavailable")
            guard(path.stat().st_size, min(64 << 20, ctx.memory // 4))
            decoder = QImageReader(str(path))
            decoder.setAutoTransform(True)
            shape = decoder.size()
            if not shape.isValid() or shape.isEmpty() or bytes(decoder.format()).lower() not in (
                    b'png', b'jpg', b'jpeg', b'webp', b'bmp', b'tiff', b'ppm'):
                raise ValueError(f"Frame {i+1} requires a supported still image such as PNG or JPEG")
            guard(12 * shape.width() * shape.height(), min(ctx.memory // 2, 384 << 20))
            image = decoder.read()
            if image.isNull():
                raise ValueError(f"Frame {i+1} could not be decoded")
            image = image.convertToFormat(QImage.Format.Format_RGB888)
            side = min(image.width(), image.height())
            image = image.copy((image.width()-side)//2, (image.height()-side)//2, side, side)
            if side != size:
                image = image.scaled(size, size, Qt.AspectRatioMode.IgnoreAspectRatio, Qt.TransformationMode.SmoothTransformation)
            rgb = torch.frombuffer(image.bits(), dtype=torch.uint8).view(size, -1)[:, :3*size].reshape(size, size, 3).clone()
        else:
            y, x = torch.meshgrid(torch.arange(size)/size, torch.arange(size)/size, indexing="ij")
            rgb = torch.stack((22 + x*34, 38 + (1-y)*52, 70 + (1-y)*60), -1)
            rgb[y > .68] = torch.tensor([36., 128., 120.])
            rgb[(x > .66) & (x < .86) & (y > .35) & (y < .77)] = torch.tensor([103., 156., 218.])
            t = i/max(1, count-1)
            rgb[(x-.26-.39*t)**2 + (y-.48+.16*math.sin(t*math.pi))**2 < .14**2] = torch.tensor([254., 181., 61.])
            rgb = rgb.byte().contiguous()
            image = QImage(rgb.numpy().data, size, size, size*3, QImage.Format.Format_RGB888)
        buf = QBuffer()
        buf.open(QIODevice.OpenModeFlag.WriteOnly)
        if not image.save(buf, "PNG"):
            raise ValueError("Failed to store preview")
        previews.append(base64.b64encode(bytes(buf.data())).decode("ascii"))
        output.append(rgb)
    return torch.stack(output), previews


def _adapter(family):
    if family == "ijepa":
        from . import ijepa as adapter
    elif family == "vjepa2":
        from . import vjepa as adapter
    else:
        raise ValueError("Select ijepa or vjepa2")
    return adapter


def _grid(spec, count):
    if not 1 <= count <= min(16, spec.get("max_frames", spec["frames"])) or count % spec["tubelet"]:
        raise ValueError("Supply one image or an ordered sequence of complete video tubelets (up to 16 frames)")
    side = spec["size"] // spec["patch"]
    grid = [count // spec["tubelet"], side, side]
    if not 2 <= math.prod(grid) <= 1024:
        raise ValueError("The research view supports 2–1,024 patches. Shorten the clip or choose a smaller crop model.")
    return grid


def _mask(g, requested):
    t, h, w = g
    if not isinstance(requested, list) or any(type(i) is not int or not 0 <= i < t*h*w for i in requested):
        raise ValueError("Mask must contain valid flattened patch indices")
    if len(requested) >= t*h*w or len(set(requested)) != len(requested):
        raise ValueError("Choose unique targets and leave visible context")
    if requested:
        return sorted(requested)
    return [(t-1)*h*w + y*w + x for y in range(h//4, max(1,3*h//4)) for x in range(w//4, max(1,3*w//4))]


def describe(params, ctx):
    family = params.get("family", "ijepa")
    spec = _adapter(family).describe(params.get("checkpoint",""))
    return dict(spec, grid=_grid(spec, spec["frames"]), demo=not params.get("checkpoint"))


def analyze(params, ctx):
    import torch
    from .jepa_metrics import layer_metrics
    family = params.get("family", "ijepa")
    adapter = _adapter(family)
    path = params.get("checkpoint", "")
    paths = params.get("images", [])
    if not isinstance(path, str) or not isinstance(paths, list) or not all(isinstance(p,str) and p for p in paths):
        raise ValueError("Select a checkpoint folder and a list of frame paths")
    spec = adapter.describe(path)
    count = len(paths) or spec["frames"]
    grid = _grid(spec, count)
    n = math.prod(grid)
    anchor = params.get("anchor", 0)
    clusters = params.get("clusters", min(n, 4))
    if type(anchor) is not int or not 0 <= anchor < n or type(clusters) is not int or not 2 <= clusters <= min(12, n):
        raise ValueError("Check anchor and cluster count against the patch grid")
    masked = _mask(grid, params.get("masked", []))
    ctx.progress(.01, "Preparing aligned RGB frames")
    guard(count * spec["size"]**2 * 32 + (spec["layers"]+1)*n*(3*spec["width"]+5*n)*4, ctx.memory)
    rgb, frames = _frames(paths, count, spec["size"], ctx)
    pixels = ((rgb.float()/255 - torch.tensor(spec["mean"])) / torch.tensor(spec["std"])).permute(0,3,1,2).contiguous()
    image_id = hashlib.sha256(rgb.numpy().tobytes()).hexdigest()
    def run(hidden, start, weight, label):
        stage = SimpleNamespace(memory=ctx.memory, check=ctx.check,
                                progress=lambda v,s:ctx.progress(start+weight*v, label+" · "+s))
        out = adapter.encode(path, pixels, stage, hidden)
        if out["grid"] != grid or spec != adapter.describe(path):
            raise ValueError("Model configuration changed during analysis")
        return out
    with torch.inference_mode():
        ref = run([], .04, .33, "Full input")
        if params.get("revision") and params["revision"] != ref["revision"]:
            raise ValueError("The selected checkpoint revision has changed")
        partial = run(masked, .37, .4, "Visible context")
        if ref["revision"] != partial["revision"]:
            raise ValueError("Checkpoint changed between passes")
        partial.pop("attention")
        ctx.progress(.78, "Comparing patch trajectories and layer representations")
        metrics = layer_metrics(ref["states"], ref["attention"], partial["states"], masked,
                                grid, anchor, clusters, ctx)
        predicted = partial["predictor"]
        errors = mean_error = None
        notes = ["Attention and rollout describe associations. Context shift measures the effect of removing targets.",
                 "PCA and clusters are fitted separately at each depth. Their colors can change between layers."]
        if predicted is not None:
            target = ref["states"][-1][masked]
            distances = (1-torch.nn.functional.cosine_similarity(predicted, target, dim=-1)).clamp(0,2)
            mean_error = distances.mean().item()
            errors = [None]*n
            for idx, value in zip(masked, distances.tolist()):
                errors[idx] = value
            notes.append("Prediction compares masked latent vectors with the full-view encoder. It does not reconstruct pixels.")
        else:
            notes.append("I-JEPA encoder only. Removing patches tests context sensitivity. No trained predictor is supplied.")
        if not path:
            notes.insert(0,"Untrained demonstration weights. Do not interpret these patterns as learned knowledge.")
        if not paths:
            notes.append("Generated geometric input.")
        ctx.progress(1., "Patch analysis complete")
        return dict(schema="DEEPTRAINER.jepa/1", family=family, name=("I-JEPA" if family=="ijepa" else "V-JEPA 2")
                    + (" · local checkpoint" if path else " · untrained demo"), demo=not path,
                    generated_input=not paths, revision=ref["revision"], parameters=ref["parameters"], grid=grid,
                    frames=frames[::spec["tubelet"]], input_sha256=image_id, tubelet=spec["tubelet"], frame_count=count,
                    masked=masked, anchor=anchor, clusters=clusters, prediction_error=errors, mean_error=mean_error,
                    notes=notes, experiment_id=digest([ref["revision"], image_id, grid, masked, anchor, clusters, spec]),
                    final_rank=metrics["layers"][-1]["effective_rank"], **metrics)


OPERATIONS = {"jepa_analyze":analyze, "jepa_describe":describe}
EXAMPLES = {"jepa_analyze":dict(family="vjepa2", checkpoint="", images=[], masked=[], anchor=0, clusters=4),
            "jepa_describe":dict(family="ijepa",checkpoint="")}
