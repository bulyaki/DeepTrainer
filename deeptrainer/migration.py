"""Dry-run parameter accounting, deterministic binding and transactional export."""
from __future__ import annotations

import hashlib
from math import isfinite, prod
import os
from pathlib import Path
import tempfile

from .common import atomic_json, canonical, digest, file_sha, guard
from .design import Design
from .graph import decoder


def transform(inputs, spec):
    """Transform a list of tensors, recording complete source coordinates and any loss."""
    import torch
    if not inputs:
        raise ValueError("empty transform")
    x = inputs[0]
    op = spec["op"]
    if len(inputs) != 1 and op != "merge":
        raise ValueError("only merge accepts multiple sources")
    report = {"operation":spec, "sources":[list(t.shape) for t in inputs],
              "precision":str(x.dtype), "discarded":0, "information_loss":False}
    if op == "transpose":
        out = x.transpose(*spec["axes"])
    elif op == "permute":
        out = x.permute(spec["axes"])
    elif op == "split":
        a, start, stop = spec["axis"], spec["start"], spec["stop"]
        if not 0 <= start < stop <= x.shape[a]:
            raise ValueError("invalid split range")
        out = x.narrow(a, start, stop-start)
    elif op == "merge":
        if any(v.dtype != x.dtype for v in inputs):
            raise ValueError("explicit dtype conversion required")
        out = torch.cat(inputs,dim=spec["axis"])
    elif op == "resize":
        shape = spec["shape"]
        if len(shape) != x.ndim or any(type(n) is not int or n <= 0 for n in shape):
            raise ValueError("invalid resize shape")
        common = [min(m,n) for m,n in zip(x.shape,shape)]
        report["retained"] = [[0,k] for k in common]
        report["discarded"] = x.numel()-prod(common)
        report["information_loss"] = bool(report["discarded"])
        if report["discarded"] and not spec.get("allow_discard"):
            raise ValueError("resize requires explicit allow_discard")
        guard(prod(shape)*x.element_size(), spec.get("max_bytes",128<<20))
        out = x.new_full(shape, spec.get("fill",0))
        region = tuple(slice(n) for n in common)
        out[region] = x[region]
    elif op == "cast":
        dtype = {"float16":torch.float16, "float32":torch.float32,
                 "bfloat16":torch.bfloat16, "float64":torch.float64}[spec["dtype"]]
        out = x.to(dtype=dtype)
        report["information_loss"] = not torch.equal(out.to(x.dtype),x)
        if report["information_loss"] and not spec.get("allow_loss"):
            raise ValueError("precision change requires explicit allow_loss")
    else:
        raise ValueError(f"unsupported transform {op}")
    report.update(shape=list(out.shape), target_precision=str(out.dtype))
    return out, report


def preview(design, source_shapes, calibration=None):
    params = {}
    used = set()
    for path, n in design.nodes.items():
        for binding in n["bindings"]:
            if binding not in design.layout:
                raise ValueError(f"{path}: unresolved binding {binding}")
    for key, shape in design.layout.items():
        uses = design.uses(key)
        if not uses:
            continue
        rule = design.policy.get(key, {})
        sources = rule.get("sources", [rule.get("source",key)])
        kind = rule.get("mode","identical")
        if not isinstance(sources,list) or not sources or not all(isinstance(s,str) for s in sources):
            raise ValueError(f"{key}: expected a nonempty list of source names")
        if kind not in ("identical","copy","init","transform"):
            raise ValueError(f"{key}: unknown binding policy")
        if kind == "init":
            sources = []
        elif any(s not in source_shapes for s in sources):
            kind = "unresolved"
        elif kind != "transform" and (len(sources) != 1 or list(source_shapes[sources[0]]) != shape):
            kind = "unresolved"
        used.update(sources)
        params[key] = {"kind":kind, "sources":sources, "shape":shape, "uses":uses,
                       "aliased":len(uses)>1, "policy":rule}
    missing = [k for k,v in params.items() if v["kind"]=="unresolved"]
    total = sum(prod(v["shape"]) for v in params.values())
    delta = total-sum(prod(s) for s in source_shapes.values())
    t, c = design.length, design.config
    flops = {}
    for k,n in design.nodes.items():
        if n["op"] in ("linear","projection","output") and n["bindings"]:
            flops[k] = 2*t*prod(design.layout[n["bindings"][0]])
        if n["op"] in ("masked_scores","aggregate"):
            flops[k] = 2*t*t*c["width"]
    activations = 4 * sum(prod(n["shape"]) for n in design.nodes.values())
    kv = 2*c["layers"]*t*c.get("kv_heads",c["heads"])*(c["width"]//c["heads"])*4
    low = 4*total + kv
    seconds = None
    if calibration:
        rate = calibration.get("flops_per_second",0)
        if not calibration.get("name") or not isfinite(rate) or rate <= 0:
            raise ValueError("expected named calibration and positive FLOPs per second")
        seconds = sum(flops.values())/calibration["flops_per_second"]
    return {"parent":design.parent, "design":design.revision, "bindings":params,
            "unused":sorted(set(source_shapes)-used), "unresolved":missing,
            "estimate":{"parameters":total, "delta":delta, "fp32_bytes":4*total,
                        "delta_bytes":4*delta, "kv_bytes":kv, "adam_moments_bytes":8*total,
                        "training_activation_bytes":activations, "forward_flops":sum(flops.values()),
                        "by_operation":flops, "estimated_forward_seconds":seconds,
                        "calibration":calibration, "peak_bytes_range":[low, low+activations*3+12*total],
                        "method":"batch 1, FP32, dense MAC=2 including masked cells, excludes nonlinear ops and external runtime scratch"}}


def bind(report, source, seed=0, memory=128<<20):
    import torch
    if report["unresolved"]:
        raise ValueError("missing or incompatible: "+", ".join(report["unresolved"]))
    guard(report["estimate"]["fp32_bytes"], memory)
    result, evidence = {}, {}
    for key, desc in report["bindings"].items():
        shape, rule = desc["shape"], desc["policy"]
        if desc["kind"] == "init":
            state = int(digest([key,rule.get("seed",seed)])[:15],16)
            generator = torch.Generator().manual_seed(state)
            x = (torch.ones(shape) if len(shape)==1 else
                 torch.randn(shape,generator=generator)*rule.get("std",0.02))
        elif desc["kind"] == "transform":
            spec = {**rule["transform"], "max_bytes":memory}
            if spec["op"] == "merge":
                guard(sum(source[s].nbytes for s in desc["sources"]), memory)
            x, evidence[key] = transform([source[s] for s in desc["sources"]],spec)
        else:
            x = source[desc["sources"][0]]
        if list(x.shape) != shape or x.dtype != torch.float32 or not torch.isfinite(x).all():
            raise ValueError(f"{key}: expected finite FP32 {shape}")
        result[key] = x.contiguous().clone()
    return result, evidence


def _prepare(params, ctx):
    from .models import inspect_model
    path = params.get("model","")
    info = inspect_model(path, ctx=ctx)
    cfg = info["config"]
    if not info["capabilities"]["run"] or cfg.get("family") != "tiny":
        raise ValueError("design execution requires the TINY adapter")
    if params.get("revision") and params["revision"] != info["revision"]:
        raise ValueError("changed_source: reopen the original model before editing")
    guard(info["bytes"], ctx.memory)
    fresh = params.get("new", False)
    d = Design(params.get("config",cfg) if fresh else cfg, None if fresh else info["revision"])
    if fresh:
        d.policy = {k:{"mode":"init"} for k in d.layout}
    edits = params.get("edits",[])
    if len(edits)>128:
        raise ValueError("at most 128 changes per revision")
    for edit in edits:
        ctx.check()
        d.edit(edit)
        d.history.clear()
        if len(d.nodes)>10000:
            raise ValueError("design exceeds graph limit")
    for key,rule in params.get("bindings",{}).items():
        if key not in d.layout:
            raise ValueError(f"{key}: unknown destination or conflicting alias")
        d.policy[key] = rule
    report = preview(d, {k:n["shape"] for k,n in info["tensors"].items()}, params.get("calibration"))
    return d, report, info


def preview_variant(params, ctx):
    return _prepare(params,ctx)[1]


def build(params, ctx, export):
    import torch
    from .models import load_model
    from .inference import forward
    d, report, info = _prepare(params,ctx)
    path = params.get("model","")
    cap = d.capabilities()
    report.update(capabilities=cap, quality="unevaluated", training="evaluate before reuse",
                  seed=params.get("seed",0), validated=False)
    if not cap["forward"]:
        if export:
            guard(len(canonical(d.record())),ctx.disk)
            atomic_json(ctx.work/"design.json",d.record())
            report["design_only"] = "design.json"
        return report
    guard(info["bytes"]+report["estimate"]["peak_bytes_range"][1],ctx.memory)
    ctx.progress(.2,"Binding parameters")
    config, source = load_model(path,expected_revision=info["revision"],ctx=ctx)
    bound, transformations = bind(report, source, report["seed"], ctx.memory)
    report["transforms"] = transformations
    report["parameter_digests"] = {k:hashlib.sha256(x.numpy().tobytes()).hexdigest() for k,x in bound.items()}
    ctx.progress(.55,"Checking ports and CPU forward")
    ids = torch.tensor([[1,3,7]])
    with torch.no_grad():
        logits = d.run(bound, ids, ctx.memory)
        baseline = forward(source, ids, config)
    same_shape = baseline.shape == logits.shape
    report.update(validated=True, backend="cpu-fp32", ids=ids.tolist(),
                  max_logit_change=(baseline-logits).abs().max().item() if same_shape else None,
                  parent_top=baseline.argmax(-1).tolist(), variant_top=logits.argmax(-1).tolist())
    if not export:
        return report
    record = d.record()
    compatible = d.nodes == decoder(d.config,d.length) and d.config.get("kv_heads",d.config["heads"]) == d.config["heads"]
    if not compatible:
        guard(len(canonical(record)),ctx.disk)
        atomic_json(ctx.work/"design.json",record)
        report.update(design_only="design.json", reason="custom graph has no standard TINY weight export")
        return report
    from safetensors.torch import save_file
    ctx.progress(.8,"Staging portable TINY bundle")
    manifest = {"schema":"DEEPTRAINER.bundle/1", "graph":record, "mapping":report,
                "aliases":{"output":"tokens"} if d.config.get("tied_output") else {},
                "tokenizer_reference":info.get("tokenizer"), "source_revision":info["revision"],
                "operators":sorted({n["op"] for n in d.nodes.values()})}
    guard(len(canonical(manifest))+report["estimate"]["fp32_bytes"]+len(bound)*256+4096,ctx.disk)
    with tempfile.TemporaryDirectory(dir=ctx.work) as tmp:
        root = Path(tmp)/"variant"
        root.mkdir()
        file = root/"model.safetensors"
        save_file(bound,str(file))
        with file.open("rb+") as stream:
            os.fsync(stream.fileno())
        manifest["file_sha256"] = file_sha(file)
        atomic_json(root/"config.json", d.config)
        atomic_json(root/"design.json", manifest)
        reloaded_config, reloaded = load_model(str(root))
        for length in (2,3):
            actual = forward(reloaded,ids[:,:length],reloaded_config)
            torch.testing.assert_close(actual,logits[:,:length],rtol=1e-5,atol=1e-5)
        guard(sum(f.stat().st_size for f in root.iterdir()),ctx.disk)
        ctx.check()
        root.rename(ctx.work/"variant")
    report["bundle"] = "variant"
    report["sha256"] = manifest["file_sha256"]
    return report


def export_variant(params, ctx):
    return build(params,ctx,export=True)


OPERATIONS = {"preview_variant":preview_variant, "export_variant":export_variant}
EXAMPLES = {name:{"model":"", "edits":[{"action":"duplicate_block","index":1,"policy":"copy"},
                                      {"action":"untie_output"}],"seed":7} for name in OPERATIONS}
