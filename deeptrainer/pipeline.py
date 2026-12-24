"""Exact contiguous pipeline planning, stage export and local handoff validation."""
from collections import defaultdict
from pathlib import Path
import tempfile
import shutil

from . import models, rotary
from .native import core
from .common import atomic_json, canonical, file_sha, guard, tiny
from .inference import _checked_ids, forward, scratch_bytes


def _layers(info):
    """Attach embeddings and readout to the end blocks, replicating tied rows."""
    cfg = info["config"]
    groups = [[] for _ in range(cfg["layers"])]
    prefix = {"tiny": "blocks.", "pythia": "gpt_neox.layers."}.get(cfg["family"], "model.layers.")
    for key in info["tensors"]:
        if key.startswith(prefix):
            groups[int(key[len(prefix):].split(".", 1)[0])].append(key)
        elif key in ("tokens", "positions", "gpt_neox.embed_in.weight", rotary.EMBED):
            groups[0].append(key)
            if key == cfg.get("tied_output"):
                groups[-1].append(key)
        else:
            groups[-1].append(key)
    return groups


def _partition(sizes, nodes, ctx):
    return core.partition(sizes, nodes, ctx.check)


def plan(info, nodes, tokens, ctx):
    """Minimize maximum resident FP32 weight bytes over all legal whole-block cuts."""
    return _plan(info, nodes, tokens, ctx, None)


def placed_plan(info, cuts, tokens, ctx):
    """Build a re-checkable manifest plan for an explicit measured placement."""
    if not isinstance(cuts, list) or any(type(c) is not int for c in cuts):
        raise ValueError("Inconsistent placement cuts")
    return _plan(info, len(cuts)+1, tokens, ctx, cuts)


def _plan(info, nodes, tokens, ctx, requested):
    ctx.check()
    cfg = info["config"]
    if not info["capabilities"]["run"] or cfg.get("family") not in ("tiny", "pythia", *rotary.FAMILIES):
        raise ValueError("Pipeline planning requires a validated decoder")
    n = cfg["layers"]
    if type(nodes) is not int or not (1 if requested is not None else 2) <= nodes <= min(n, 8):
        raise ValueError("Use 2 to 8 computers with at least one layer on each")
    if type(tokens) is not int or not 1 <= tokens <= cfg["max_positions"]:
        raise ValueError("Invalid prefill token count for this model")
    sizes = [sum(4*info["tensors"][k]["elements"] for k in group) for group in _layers(info)]
    cuts = _partition(sizes, nodes, ctx) if requested is None else list(requested)
    if any(not 0 < k < n for k in cuts) or not core.legal_cuts(cuts, n):
        raise ValueError("Inconsistent placement cuts")
    if nodes == 1:
        # Tied input/readout tensors share storage when one host runs the full model.
        sizes[-1] -= sum(sizes)-4*info["parameters"]
    payload = (nodes-1)*tokens*cfg["width"]*4

    def stages(points):
        return [dict(start=a, stop=b, bytes=size) for a, b, size in core.stages(sizes, points)]

    pieces = stages(cuts)
    # Compare nearby legal shifts and a layer-count split at the same node count.
    options = {tuple(i*n//nodes for i in range(1,nodes))}
    for i, cut in enumerate(cuts):
        for k in (cut-1, cut+1):
            if ([0]+cuts)[i] < k < (cuts+[n])[i+1]:
                options.add(tuple(cuts[:i]+[k]+cuts[i+1:]))
    options.discard(tuple(cuts))
    alternatives = [dict(cuts=list(o), peak_bytes=max(s["bytes"] for s in stages(list(o))),
                         payload=payload, messages=nodes-1) for o in sorted(options)]
    alternatives.sort(key=lambda p:p["peak_bytes"])
    return dict(revision=info["revision"], tokens=tokens, stages=pieces, cuts=cuts,
                **({"placement": "explicit"} if requested is not None else {}),
                peak_bytes=max(s["bytes"] for s in pieces),
                overlap_bytes=sum(sizes)-4*info["parameters"], payload=payload,
                messages=nodes-1, alternatives=alternatives)


def _read_stage(groups, stage, info, snapshots, ctx):
    from safetensors import safe_open
    by_file = defaultdict(list)
    for group in groups[stage["start"]:stage["stop"]]:
        for key in group:
            by_file[info["tensors"][key]["file"]].append(key)
    if not snapshots:
        weights = tiny()[1]
        return {k: weights[k] for k in by_file[None]}
    result = {}
    for name,keys in by_file.items():
        with safe_open(str(snapshots[name][0]), framework="pt", device="cpu") as f:
            for k in keys:
                ctx.check()
                result[k] = f.get_tensor(k).float()
    return result


def export(info, plan, ctx):
    """Publish a fresh stage directory only after checking the linked source."""
    from safetensors.torch import save_file
    ctx.check()
    path = info.get("model", "")
    current, root, snapshots = models._scan(path, ctx) if path else (models.inspect_model(), None, {})
    if current["revision"] != info["revision"] or current["revision"] != plan["revision"]:
        raise ValueError("Pipeline source revision mismatch")
    expected = _checked_plan(current, plan, ctx)
    groups = _layers(current)
    header_allowance = 512 * (len(current["tensors"]) + len(plan["stages"])) + len(canonical(current["config"])) + 4096
    guard(2*expected["peak_bytes"] + header_allowance, ctx.memory)
    codec = snapshots.get("tokenizer.json") if current["capabilities"]["text"] else None
    codec_bytes = guard(codec[1][2],32<<20) if codec else 0
    guard(sum(s["bytes"] for s in expected["stages"]) + header_allowance + codec_bytes, ctx.disk)
    target = ctx.work / "pipeline"
    if target.exists():
        raise FileExistsError("Pipeline already exists in this attempt")
    with tempfile.TemporaryDirectory(dir=ctx.work) as tmp:
        stage_dir = Path(tmp)/"pipeline"
        stage_dir.mkdir()
        stages = []
        for i,stage in enumerate(expected["stages"],1):
            ctx.check()
            weights = _read_stage(groups, stage, current, snapshots, ctx)
            file = stage_dir/f"stage-{i:02}.safetensors"
            save_file(weights, str(file))
            del weights
            stages.append(dict(stage,file=file.name,sha256=file_sha(file)))
        if snapshots:
            models._verify_paths(root, snapshots)
        ctx.check()
        expected.pop("alternatives")
        manifest = dict(expected, schema="DEEPTRAINER.pipeline/1", config=current["config"],
                        layout="batch,token,width", dtype="F32", stages=stages)
        if "hub" in current:
            manifest["hub"] = current["hub"]
        if codec:
            # Only the controller needs text conversion. Hosts receive numeric inputs.
            local = stage_dir/"tokenizer.json"
            shutil.copyfile(codec[0],local)
            if file_sha(local)!=current["files"]["tokenizer.json"]:
                raise ValueError("Tokenizer changed during stage export")
            manifest["tokenizer_sha256"] = current["files"]["tokenizer.json"]
        atomic_json(stage_dir/"manifest.json", manifest)
        guard(sum(f.stat().st_size for f in stage_dir.iterdir()), ctx.disk)
        stage_dir.rename(target)
    return "pipeline/manifest.json"


def _checked_plan(info, candidate, ctx):
    if candidate.get("placement") == "explicit":
        expected = placed_plan(info, candidate.get("cuts"), candidate["tokens"], ctx)
        if len(candidate["stages"]) != len(expected["stages"]):
            raise ValueError("Inconsistent placement stage count")
    else:
        expected = plan(info, len(candidate["stages"]), candidate["tokens"], ctx)
    for actual,wanted in zip(candidate["stages"], expected["stages"]):
        if any(actual.get(k)!=v for k,v in wanted.items()):
            raise ValueError("Stage does not match planned interval or weight size")
    if any(candidate.get(k)!=v for k,v in expected.items() if k not in ("alternatives","stages")):
        raise ValueError("Inconsistent pipeline plan")
    return expected


def execute(manifest_path, ids, ctx):
    """Replay exported stages one at a time. Only activations survive a handoff."""
    import torch
    from safetensors.torch import load_file
    ctx.check()
    path = Path(manifest_path).resolve(strict=True)
    guard(path.stat().st_size, min(ctx.memory,32 << 20))
    doc = models._parse(path.read_bytes(), path.name)
    if (doc.get("schema"),doc.get("layout"),doc.get("dtype")) != ("DEEPTRAINER.pipeline/1","batch,token,width","F32"):
        raise ValueError("Unsupported pipeline manifest")
    cfg = dict(doc["config"])
    if not isinstance(doc.get("stages"),list) or not 1 <= len(doc["stages"]) <= 8:
        raise ValueError("Invalid pipeline stage count")
    # Validate headers and adapter mapping before the first weight load.
    entries, sources = {}, []
    for i,stage in enumerate(doc["stages"],1):
        ctx.check()
        if stage["file"] != f"stage-{i:02}.safetensors":
            raise ValueError("Invalid stage filename")
        file = models.contained(path.parent,stage["file"])
        catalog = models.inventory(file,ctx)
        if (any(t["dtype"]!="F32" for t in catalog.values()) or
                any(catalog[k]["shape"]!=entries[k]["shape"] for k in catalog.keys() & entries.keys())):
            raise ValueError("Invalid FP32 stage dtype or shared weight shape")
        entries.update(catalog)
        sources.append((file,set(catalog)))
    reason = models._mapping(cfg,entries)
    if reason:
        raise ValueError(reason)
    if cfg != doc["config"]:
        raise ValueError("Inconsistent model configuration in pipeline manifest")
    ids = _checked_ids(ids,cfg["vocab"],"pipeline")
    n = len(ids)
    if not 1 <= n <= cfg["max_positions"]:
        raise ValueError("Pipeline input exceeds context")
    info = dict(config=cfg,tensors=entries,parameters=sum(v["elements"] for v in entries.values()),
                revision=doc["revision"],capabilities=dict(run=True))
    expected = _checked_plan(info,doc,ctx)
    groups = _layers(info)
    scratch = scratch_bytes(cfg, n, distributions=False)
    guard(expected["peak_bytes"] + scratch,ctx.memory)
    with torch.inference_mode():
        tokens = torch.tensor([ids])
        residual = None
        for stage,(file,keys) in zip(doc["stages"],sources):
            ctx.check()
            start,stop = stage["start"],stage["stop"]
            if keys != {k for g in groups[start:stop] for k in g} or file_sha(file) != stage["sha256"]:
                raise ValueError("Stage tensors or checksum do not match manifest")
            weights = models.align_tiny(load_file(str(file)),cfg)
            residual = forward(weights,tokens,cfg,stage=(start,stop),incoming=residual)
            del weights
        return residual


def compare(info, manifest_path, ids, ctx):
    """Replay the exported files and compare every logit against the original checkpoint."""
    import torch
    cfg = info["config"]
    ids = _checked_ids(ids, cfg["vocab"], "comparison")
    if len(ids) > cfg["max_positions"]:
        raise ValueError("Comparison exceeds model context")
    guard(4*info["parameters"] + scratch_bytes(cfg, len(ids)), ctx.memory)
    with torch.inference_mode():
        cfg, weights = models.load_model(info["model"], info["revision"], ctx)
        local = forward(weights, torch.tensor([ids]), cfg)
        observed = sum(x.numel()*x.element_size() for x in weights.values())
        del weights
        staged = execute(manifest_path, ids, ctx)
        error = (local - staged).abs()
        if not error.isfinite().all():
            raise FloatingPointError("Nonfinite comparison logits")
        return dict(ids=ids, shape=list(local.shape), max_abs_error=float(error.max()),
                    equal=torch.equal(local, staged), local_top=int(local[0,-1].argmax()),
                    split_top=int(staged[0,-1].argmax()), estimated_weight_bytes=4*info["parameters"],
                    observed_weight_bytes=observed)
