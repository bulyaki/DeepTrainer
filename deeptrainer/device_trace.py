"""Measured CPU/CUDA activities, bounded Chrome imports and controller-side replay."""
from contextlib import ExitStack
from hashlib import sha256
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import threading
from time import perf_counter

from .common import digest, guard
from .inference import _checked_ids

MAX_TRACE = 24 << 20
MAX_EVENTS = 12000


def _coverage(rows):
    """Union length on a shared clock, including cross-lane overlap once."""
    stop = 0.
    total = 0.
    for row in rows:
        start = row["start_ms"]
        end = start+row["duration_ms"]
        total += max(0., end-max(start,stop))
        stop = max(stop,end)
    return total


def _report(source, backend, clock, rows, notes, **info):
    if not rows:
        raise ValueError("No timed activities to display")
    rows.sort(key=lambda r:(r["start_ms"],-r["duration_ms"]))
    for i,r in enumerate(rows):
        r["event"] = i
    elapsed = max(r["start_ms"]+r["duration_ms"] for r in rows)
    gpu = [r for r in rows if r["kind"]=="kernel"]
    if not gpu and source not in ("paired","pipeline"):
        notes.append("No GPU kernels recorded. GPU time is unknown.")
    return dict(schema="DEEPTRAINER.trace/1", source=source, backend=backend, clock=clock, unit="ms",
                events=rows, notes=notes, duration_ms=elapsed, covered_ms=_coverage(rows),
                summed_ms=math.fsum(r["duration_ms"] for r in rows), kernels=len(gpu),
                kernel_covered_ms=_coverage(gpu) if gpu else None, **info)


def _label(value, default, length=120):
    if type(value) not in (str,int):
        return default
    return " ".join(str(value).split())[:length] or default


def _time(value):
    if type(value) not in (float,int) or not -1e19 < value < 1e19:
        raise ValueError("Expected finite Chrome timestamps and durations in microseconds")
    return value


def _normalize(event, duration):
    """Chrome trace event ts/dur are microseconds, independent of displayTimeUnit."""
    args = event.get("args")
    if not isinstance(args,dict):
        args = {}
    name = _label(event.get("name"),"Unnamed")
    cat = _label(event.get("cat"),"uncategorized",40)
    device = _label(args.get("device"),"?",24)
    stream = _label(args.get("stream"),"?",24)
    pid,tid = (_label(event.get(k),"?",24) for k in ("pid","tid"))
    category = cat.lower()
    if "memcpy" in category or "memset" in category or name.lower().startswith(("memcpy","memset")):
        kind = "transfer"
    elif "kernel" in category or ("gpu" in category and "annotation" not in category):
        kind = "kernel"
    elif "cpu" in category or name.startswith("aten::") or "runtime" in category:
        kind = "cpu"
    else:
        kind = "other"
    if kind in ("kernel","transfer"):
        lane = f"GPU {device} · stream {stream if stream!='?' else tid}"
    else:
        lane = ("CPU " if kind=="cpu" else "Thread ")+f"{pid}/{tid}"
    size = args.get("bytes")
    if duration<0:
        raise ValueError("Chrome event duration cannot be negative")
    return dict(start_ms=_time(event.get("ts")), duration_ms=duration/1000, name=name, category=cat,
                kind=kind, lane=lane, bytes=size if type(size) is int and 0<=size<2**63 else None)


def _parse(path, ctx, source="chrome"):
    path = Path(path)
    if not path.is_file():
        raise ValueError("Choose a local Chrome trace JSON file")
    limit = min(MAX_TRACE, ctx.memory//16)
    with path.open("rb") as stream:
        raw = stream.read(limit+1)
    guard(len(raw),limit)
    ctx.check()
    document = json.loads(raw)
    rows = document.get("traceEvents") if isinstance(document,dict) else document
    if not isinstance(rows,list) or len(rows)>150000:
        raise ValueError("Expected an array of up to 150,000 Chrome trace events")
    output, stacks = [], {}
    skipped = missing = 0
    truncated = False
    for index,row in enumerate(rows):
        if not index%256:
            ctx.check()
        if not isinstance(row,dict):
            raise ValueError("Malformed trace entry")
        phase = row.get("ph")
        if phase in ("B","E"):
            key = (row.get("pid"),row.get("tid"))
            if not all(type(i) in (str,int) for i in key):
                raise ValueError("Begin/end events require a process and thread")
            if phase=="B":
                stacks.setdefault(key,[]).append(row)
                continue
            if not stacks.get(key):
                raise ValueError("Unmatched end event in Chrome trace")
            start = stacks[key].pop()
            duration = _time(row.get("ts"))-_time(start.get("ts"))
            row = start
        elif phase=="X":
            duration = _time(row.get("dur"))
        else:
            skipped += 1
            continue
        if len(output)==MAX_EVENTS:
            truncated = True
            break
        entry = _normalize(row, duration)
        missing += int(not all(k in row for k in ("pid","tid","name","cat")))
        output.append(entry)
    if not truncated and any(stacks.values()):
        raise ValueError("Unmatched begin event in Chrome trace")
    origin = min((r["start_ms"] for r in output),default=0.)
    for r in output:
        r["start_ms"] = (r["start_ms"]-origin)/1000
    notes = ["Chrome event times converted from µs. Covered time merges simultaneous and nested intervals.",
             "The cost table sums inclusive durations. Unknown stream or device IDs appear as ?."]
    if skipped:
        notes.append(f"Skipped {skipped:,} metadata or non-duration records.")
    if missing:
        notes.append(f"{missing:,} activities have missing category, name or thread metadata.")
    if truncated:
        notes.append(f"Truncated to the first {MAX_EVENTS:,} timed records. Totals cover only these records.")
    unit = _label(document.get("displayTimeUnit"),"unspecified",20) if isinstance(document,dict) else "unspecified"
    return _report(source, "Chrome trace" if source=="chrome" else "PyTorch profiler · "+source.upper(),
                   "Relative to first captured event",output,notes,original_unit="µs",display_unit=unit,
                   truncated=truncated,ignored=skipped,missing_metadata=missing,
                   trace_sha256=sha256(raw).hexdigest())


def _inputs(params,cfg):
    ids = _checked_ids(params.get("ids",[1,3,7]),cfg["vocab"],"Trace")
    steps = params.get("steps",3)
    if type(steps) is not int or not 1<=steps<=16 or len(ids)+steps-1>min(128,cfg["max_positions"]):
        raise ValueError("Use 1–16 steps within the context and 128-position limit")
    return ids,steps


def _profile(params,ctx,source):
    import torch
    from . import models
    from .inference import forward
    if source=="cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA unavailable on this host. Choose CPU explicitly or import a trace.")
    ctx.progress(.03,"Opening checkpoint")
    path = params.get("model","")
    info = models.inspect_model(path,ctx)
    ids,steps = _inputs(params,info["config"])
    cfg = info["config"]
    guard(info["parameters"]*4 + (len(ids)+steps)*cfg["vocab"]*8 + (32<<20), ctx.memory)
    guard((8<<20)+steps*cfg["layers"]*(256<<10),ctx.disk)
    cfg,weights = models.load_model(path,expected_revision=params.get("revision") or info["revision"],ctx=ctx)
    activities = [torch.profiler.ProfilerActivity.CPU]
    if source=="cuda":
        activities.append(torch.profiler.ProfilerActivity.CUDA)
        weights = {k:v.to("cuda") for k,v in weights.items()}
    ctx.progress(.15,"Warming up the selected device")
    generated = []
    with torch.inference_mode():
        tokens = torch.tensor([ids],device=source)
        forward(weights,tokens,cfg)
        if source=="cuda":
            torch.cuda.synchronize()
        ctx.check()
        with torch.profiler.profile(activities=activities) as prof:
            for step in range(steps):
                ctx.progress(.2+.6*step/steps,f"Capturing forward {step+1} of {steps}")
                ctx.check()
                with torch.profiler.record_function(f"DeepTrainer forward {step+1}"):
                    logits = forward(weights,tokens,cfg)[:,-1]
                    if not torch.isfinite(logits).all().item():
                        raise ValueError("Nonfinite forward output")
                    next_id = logits.argmax(-1,keepdim=True)
                    generated.append(next_id.item())
                    tokens = torch.cat((tokens,next_id),dim=1)
        ctx.progress(.85,"Reading timed activities")
        with TemporaryDirectory() as folder:
            trace = Path(folder)/"trace.json"
            prof.export_chrome_trace(str(trace))
            result = _parse(trace,ctx,source)
    if source=="cuda" and not result["kernels"]:
        raise ValueError("CUDA ran but kernel timing is unavailable. Check CUPTI or import a recorded trace.")
    result.update(revision=info["revision"], generated=generated, input_digest=digest(ids),
                  device=torch.cuda.get_device_name() if source=="cuda" else "CPU")
    return result


def _remote(params,ctx=None,notify=None):
    """Record each validated relay on the controller's monotonic clock."""
    from . import fleet
    import numpy as np
    endpoints, manifest = params["endpoints"],params["manifest"]
    if not isinstance(endpoints,list) or not 2<=len(endpoints)<=8:
        raise ValueError("Replay needs two to eight deployed stages")
    _,doc,deployment = fleet._manifest(manifest,len(endpoints))
    if "deployment" in params and params["deployment"]!=deployment:
        raise ValueError("Pipeline manifest changed before tracing")
    ids,steps = _inputs(params,doc["config"])
    ident = digest(ids)
    rows,generated = [],[]
    started = perf_counter()
    def progress(index,msg):
        if notify:
            notify(index,f"Step {step+1} of {steps} · {msg}")
        if ctx:
            ctx.check()
            ctx.progress(.2+.75*(step+index/len(endpoints))/steps,
                         f"Step {step+1} of {steps} · stage {index+1}")
    def capture(start,m):
        i = m["index"]
        if i != len(rows)%len(endpoints):
            raise ValueError("Out-of-order forward response")
        duration,compute = m["elapsed_ms"],m["ms"]
        if compute>duration+1.:
            raise ValueError("Remote compute exceeds measured controller interval")
        rows.append(dict(start_ms=(start-started)*1000,duration_ms=duration,kind="stage",
                         step=step+1,stage=i+1,lane=f"Stage {i+1}",category="HTTPS relay",
                         name=f"Step {step+1} · stage {i+1}",
                         compute_ms=compute,overhead_ms=max(0.,duration-compute),
                         input_bytes=m["input_bytes"],output_bytes=m["output_bytes"],
                         bytes=m["input_bytes"]+m["output_bytes"],
                         encoded_bytes=m["input_base64_bytes"]+m["output_base64_bytes"]))
    for step in range(steps):
        if ctx:
            ctx.check()
        if notify:
            notify(0,f"Checking deployment before step {step+1} of {steps}")
        result = fleet.infer(endpoints,manifest,ids,progress,last_only=True,on_stage=capture,
                             expected_deployment=deployment)
        if result["deployment"] != deployment or len(rows)!=(step+1)*len(endpoints):
            raise ValueError("Changed or incomplete pipeline during capture")
        token = int(np.argmax(result["logits"][-1]))
        generated.append(token)
        ids.append(token)
    if notify:
        notify(len(endpoints)-1,"Checking capture")
    notes = ["Controller time includes gaps for preflight checks and token selection.",
             "Stage bars span the measured request. Compute is a host duration. Relay is the remaining time, including serialization.",
             "Motion interpolates within requests. Payload counts include both directions, excluding headers and token IDs."]
    return _report("pipeline" if ctx else "paired", "Two loopback clients" if ctx else "Paired clients",
                   "Controller monotonic clock",rows,notes,revision=doc["revision"],input_digest=ident,
                   truncated=False, complete=True,generated=generated,stages=len(endpoints),steps=steps,
                   requests=len(rows),tensor_bytes=sum(r["bytes"] for r in rows),
                   encoded_bytes=sum(r["encoded_bytes"] for r in rows),
                   peak_bytes=max(r["bytes"] for r in rows),duration_ms_total=(perf_counter()-started)*1000)


def paired(params,progress=None):
    """Host-only action on an existing deployment. Never submit credentials to a worker."""
    return _remote(params,notify=progress)


def _loopback(params,ctx):
    from . import fleet, models, pipeline
    from .host import ClientHost, Server
    if params.get("model"):
        raise ValueError("Loopback replay uses built-in TINY. Use Paired to trace deployed checkpoints.")
    info = models.inspect_model()
    ids,steps = _inputs(params,info["config"])
    guard(1<<20,ctx.disk)
    ctx.progress(.03,"Exporting two TINY stages")
    plan = pipeline.plan(info,2,len(ids),ctx)
    manifest = ctx.work/pipeline.export(info,plan,ctx)
    with ExitStack() as stack:
        endpoints = []
        for i in range(2):
            ctx.check()
            root = stack.enter_context(TemporaryDirectory())
            host = ClientHost(root,ctx.memory,ctx.disk)
            server = stack.enter_context(Server(host,"127.0.0.1",0))
            thread = threading.Thread(target=server.serve_forever,args=(.025,),daemon=True)
            thread.start()
            stack.callback(thread.join)
            stack.callback(server.shutdown)
            endpoints.append(dict(url=f"https://127.0.0.1:{server.server_port}",
                                  token=host.token,fingerprint=host.fingerprint))
        ctx.progress(.12,"Loading both private loopback clients")
        fleet.deploy(endpoints,manifest,lambda *_:ctx.check())
        report = _remote(dict(manifest=manifest,endpoints=endpoints,ids=ids,steps=steps),ctx)
        if [s["requests"] for s in fleet.status(endpoints)] != [steps,steps]:
            raise ValueError("Inconsistent loopback request counts")
        return report


def _recording(path,ctx):
    """Reconstruct a relay trace from measurements, ignoring arbitrary metadata."""
    with Path(path).open("rb") as stream:
        raw = stream.read((1<<20)+1)
    guard(len(raw),min(ctx.memory//16,1<<20))
    doc = json.loads(raw)
    if (not isinstance(doc,dict) or doc.get("schema")!="DEEPTRAINER.trace/1" or
            doc.get("source") not in ("paired","pipeline") or doc.get("complete") is not True
            or doc.get("unit")!="ms"):
        raise ValueError("Choose a complete exported DeepTrainer stage trace")
    stages,steps = doc["stages"],doc["steps"]
    events = doc["events"]
    if (type(stages)!=int or type(steps)!=int or not 2<=stages<=8 or not 1<=steps<=16 or
            not isinstance(events,list) or len(events)!=stages*steps or doc["requests"]!=len(events)):
        raise ValueError("Incomplete step or stage count")
    rows = []
    last = 0.
    for i,r in enumerate(events):
        ctx.check()
        step,stage = i//stages+1,i%stages+1
        fields = ("input_bytes","output_bytes","encoded_bytes")
        if (not isinstance(r,dict) or (r.get("step"),r.get("stage"))!=(step,stage) or
                any(type(r[k])!=int or not 0<=r[k]<(1<<50) for k in fields)):
            raise ValueError("Out-of-order or invalid relay")
        start,duration,compute = (_time(r[k]) for k in ("start_ms","duration_ms","compute_ms"))
        if not (last<=start<=1e10 and 0<=duration<=1e10 and 0<=compute<=duration+1):
            raise ValueError("Invalid controller timing")
        last = start
        rows.append(dict(start_ms=start,duration_ms=duration,kind="stage",stage=stage,step=step,
                         lane=f"Stage {stage}",category="HTTPS relay",name=f"Step {step} · stage {stage}",
                         compute_ms=compute,overhead_ms=max(0.,duration-compute),
                         bytes=r["input_bytes"]+r["output_bytes"],**{k:r[k] for k in fields}))
    return _report(doc["source"],"Imported stage recording","Controller monotonic clock",rows,
                   ["Imported recording. Independent verification of the source is required.",
                    "Compute is a remote duration. Motion interpolates within requests."],
                   trace_sha256=sha256(raw).hexdigest(),complete=True,steps=steps,stages=stages,
                   requests=len(rows),tensor_bytes=sum(r["bytes"] for r in rows),
                   peak_bytes=max(r["bytes"] for r in rows),encoded_bytes=sum(r["encoded_bytes"] for r in rows))


def device_trace(params,ctx):
    source = params.get("source","cpu")
    ctx.check()
    if source=="chrome":
        ctx.progress(.1,"Reading local Chrome trace events")
        result = _parse(params.get("trace_file",""),ctx)
    elif source in ("cpu","cuda"):
        result = _profile(params,ctx,source)
    elif source=="recording":
        ctx.progress(.1,"Opening a recorded stage trace")
        result = _recording(params.get("trace_file",""),ctx)
    elif source=="pipeline":
        result = _loopback(params,ctx)
    else:
        raise ValueError("Choose cpu, cuda, chrome, pipeline or recording")
    ctx.check()
    ctx.progress(1.,"Capture ready")
    return result


OPERATIONS = {"device_trace":device_trace}
EXAMPLES = {"device_trace":dict(source="cpu",model="",ids=[1,3,7],steps=3,trace_file="")}
