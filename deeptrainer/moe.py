"""Expert placement study and stateless, pinned HTTPS expert execution.

The controller holds shared attention, routers and readout. Each expert request
uses one content-addressed shard. It cannot replace a resident pipeline.
"""
import base64
from concurrent.futures import ThreadPoolExecutor
import hashlib
import tempfile
import math
import re
from time import perf_counter

from . import fleet, models, moe_model, moe_placement
from .common import canonical, digest, file_sha, file_signature, guard


def _packed(x):
    return base64.b64encode(x.contiguous().numpy().tobytes()).decode("ascii")


def _unpack(value,n,width):
    import torch
    if not isinstance(value,str) or len(value)!=4*((4*n*width+2)//3):
        raise ValueError("Incorrect expert activation length")
    raw = bytearray(base64.b64decode(value,validate=True))
    if len(raw)!=4*n*width:
        raise ValueError("Truncated expert activation")
    x = torch.frombuffer(raw,dtype=torch.float32).view(n,width)
    if not x.isfinite().all():
        raise ValueError("Invalid expert activation")
    return x


def dispatch(host,path,doc):
    """Authenticated handler. Each call is bounded and independent of earlier calls."""
    from safetensors import safe_open
    import torch
    start = perf_counter()
    if path!="/v1/moe" or host.active is not None:
        raise ValueError("Expert study requires an idle client")
    key,revision,layout = doc["sha256"],doc["revision"],doc["layout"]
    if any(not isinstance(s,str) or not re.fullmatch("[0-9a-f]{64}",s) for s in (key,revision,layout)):
        raise ValueError("Invalid expert identity")
    layer,node,width,rows = (doc[k] for k in ("layer","node","width","rows"))
    if (any(type(v)!=int for v in (layer,node,width)) or not 0<=layer<32 or not 0<=node<8 or
            not 1<=width<=4096 or not isinstance(rows,list) or not 1<=len(rows)<=128):
        raise ValueError("Invalid expert batch dimensions")
    required = set()
    for row in rows:
        if not isinstance(row,list) or not 1<=len(row)<=8:
            raise ValueError("Invalid expert count")
        seen = set()
        for pair in row:
            if not isinstance(pair,list) or len(pair)!=2:
                raise ValueError("Expected an expert and weight")
            e,g = pair
            if (type(e)!=int or not 0<=e<64 or e in seen or
                    type(g) not in (int,float) or not 0<=g<=1):
                raise ValueError("Invalid gate")
            seen.add(e)
            required.add(e)
        if sum(g for _,g in row)>1.00001:
            raise ValueError("Invalid gate sum")
    artifact = models.contained(host.root,key+".safetensors")
    size = artifact.stat().st_size
    guard(size+len(rows)*width*48,host.memory)
    # One verified shard per client. Re-hash on changes or placement switches.
    # The existing request lock serializes this cache with all uploads.
    identity = (key,file_signature(artifact.stat()))
    if getattr(host,"_verified_expert",None)!=identity:
        if file_sha(artifact)!=key:
            raise ValueError("Expert checksum mismatch")
        host._verified_expert = identity
    with safe_open(str(artifact),framework="pt",device="cpu") as f:
        if f.metadata()!=dict(identity=digest([revision,layout,node])):
            raise ValueError("Expert revision or placement mismatch")
        available = set(f.keys())
        weights = {}
        for e in required:
            names = [f"{layer}.{e}.{i}" for i in (1,2,3)]
            if not set(names)<=available:
                raise ValueError("Expert missing from this shard")
            a,b,c = (f.get_tensor(name) for name in names)
            if (any(t.dtype!=torch.float32 or t.ndim!=2 for t in (a,b,c)) or a.shape!=c.shape or
                    a.shape!=b.T.shape or a.shape[1]!=width or not 1<=a.shape[0]<=16384):
                raise ValueError("Invalid expert weights")
            guard(size+len(rows)*(width*48+20*a.shape[0]),host.memory)
            weights[e] = (a,b,c)
        with torch.inference_mode():
            x = _unpack(doc["input"],len(rows),width)
            output = moe_model.evaluate(x,rows,weights.__getitem__)
    if identity!=(key,file_signature(artifact.stat())):
        host._verified_expert = None
        raise ValueError("Expert shard changed during inference")
    ms = (perf_counter()-start)*1000
    host.last_ms = ms
    host.requests += 1
    return dict(output=_packed(output),request=digest(doc),ms=ms)


def _upload(model,endpoints,layout,check):
    """Transmit only assigned SwiGLU weights, in client order."""
    from safetensors.torch import save
    revision = model[2]
    identity = digest(layout)
    shards = []
    for node,endpoint in enumerate(endpoints):
        check()
        weights = {f"{l}.{e}.{i}":x for l,layer in enumerate(layout)
                   for e,copies in enumerate(layer) if node in copies
                   for i,x in enumerate(moe_model.tensors(model[1],l,e),1)}
        raw = save(weights,metadata=dict(identity=digest([revision,identity,node])))
        key = hashlib.sha256(raw).hexdigest()
        # Use the same content-verified upload protocol as exact pipeline stages.
        with tempfile.TemporaryFile() as f:
            f.write(raw)
            f.seek(0)
            reply = fleet._request(endpoint,"PUT","/v1/stages/"+key,upload=f)
        if reply.get("sha256")!=key:
            raise ValueError("Expert shard upload failed checksum validation")
        shards.append(dict(sha256=key,bytes=len(raw)))
    return shards


def _live(model,endpoints,layout,ids,reference,check):
    import torch
    started = perf_counter()
    shards = _upload(model,endpoints,layout,check)
    uploaded = perf_counter()
    measurements = []
    def infer(layer,x,rows):
        routes = layout[layer]
        load = [0]*len(endpoints)
        batches = {}
        for i,row in enumerate(rows):
            placement = moe_placement.route(routes,[e for e,_ in row],load)
            for e,gate in row:
                batches.setdefault(placement[e],{}).setdefault(i,[]).append((e,gate))
        def send(node):
            selected = batches[node]
            # Leave room for base64, gate metadata and the 1 MiB request cap.
            chunk = min(128,150000//x.shape[1])
            results = []
            keys = list(selected)
            for lo in range(0,len(keys),chunk):
                check()
                idx = keys[lo:lo+chunk]
                doc = dict(layer=layer,revision=model[2],node=node,layout=digest(layout),
                           sha256=shards[node]["sha256"],width=x.shape[1],
                           rows=[selected[i] for i in idx],input=_packed(x[idx]))
                request_bytes = guard(len(canonical(doc)),1<<20)
                reply = fleet._request(endpoints[node],"POST","/v1/moe",data=doc)
                if (reply.get("request")!=digest(doc) or type(reply.get("ms")) not in (int,float)
                        or not 0<=reply["ms"]<math.inf):
                    raise ValueError("Mismatched expert response")
                values = _unpack(reply.get("output"),len(idx),x.shape[1])
                results.append((idx,values,dict(layer=layer,node=node,ms=reply["ms"],
                                tensor_bytes=8*values.numel(),body_bytes=request_bytes+len(canonical(reply)))))
            return results
        output = torch.zeros_like(x)
        with ThreadPoolExecutor(max_workers=len(endpoints)) as pool:
            for result in pool.map(send,sorted(batches)):
                for idx,values,measurement in result:
                    output[idx] += values
                    measurements.append(measurement)
        return output
    actual,observed = moe_model.forward(model,ids,infer)
    expected,trace = reference
    distribution = (expected.double().softmax(-1)-actual.double().softmax(-1)).abs().sum(-1)*.5
    difference = float((expected-actual).abs().max())
    same_routes = all([i for i,_ in a]==[i for i,_ in b]
                      for left,right in zip(observed,trace) for a,b in zip(left,right))
    return dict(shards=shards,upload_ms=(uploaded-started)*1000,elapsed_ms=(perf_counter()-uploaded)*1000,
                messages=len(measurements)*2,tensor_bytes=sum(m["tensor_bytes"] for m in measurements),
                body_bytes=sum(m["body_bytes"] for m in measurements),batches=measurements,
                max_abs=difference,max_tv=float(distribution.max()),same_routes=same_routes,
                matched=int((expected.argmax(-1)==actual.argmax(-1)).sum()),positions=len(ids),
                next_id=int(actual[-1].argmax()))


def study(path="",calibration=None,validation=None,nodes=2,replicas=2,endpoints=(),capacity=None,*,cancel=None,map_path=""):
    """Compare identical prefill workloads. Omit endpoints for local route replay."""
    def check():
        if cancel and cancel.is_set():
            raise InterruptedError('Stopped between operations.')
    check()
    calibration = moe_model.CALIBRATION if calibration is None else calibration
    validation = moe_model.VALIDATION if validation is None else validation
    if isinstance(calibration,str) or isinstance(validation,str):
        from .real import tokenizer
        if not path or not all(isinstance(v,str) and 0<len(v)<=4096 for v in (calibration,validation)):
            raise ValueError("Text needs two short prompts and a Mixtral directory containing tokenizer.json")
        codec = tokenizer(path)
        calibration,validation = [codec.encode(text).ids for text in (calibration,validation)]
    if calibration==validation:
        raise ValueError("Use a distinct held-out sequence")
    model = moe_model.load(path)
    cfg,_,revision,source = model
    width,count = cfg["hidden_size"],cfg["num_local_experts"]
    size = width*cfg["intermediate_size"]*12
    if type(nodes)!=int or type(replicas)!=int or not 2<=nodes<=min(8,count):
        raise ValueError("Use between two and eight computers, up to the expert count")
    if not 0<=replicas<=64:
        raise ValueError("Use up to 64 extra copies")
    if endpoints:
        if len(endpoints)!=nodes or any(not e["url"].startswith("https://") for e in endpoints):
            raise ValueError("Pair one HTTPS client per selected computer")
        states = fleet.status(endpoints)
        if (any("error" in s or s["active"] or s.get("busy") for s in states)
                or len({s["machine"] for s in states})!=nodes):
            raise ValueError("Pair distinct reachable idle clients and unload active pipelines")
        reserve = len(validation)*(width*48+20*cfg["intermediate_size"])+(1<<20)
        live_limits = [(s["memory"]-reserve)//size for s in states]
        capacity = live_limits if capacity is None else [min(x,y) for x,y in zip(capacity,live_limits,strict=True)]
    check()
    _,train = moe_model.forward(model,calibration)
    if map_path:
        with open(map_path,"rb") as f:
            payload = f.read((32<<20)+1)
        guard(len(payload),32<<20)
        saved = models._parse(payload,"placement report")
        if (saved.get("schema")!="DEEPTRAINER.experts/1" or saved.get("revision")!=revision
                or saved.get("calibration_id")!=digest(calibration) or saved.get("nodes")!=nodes
                or saved.get("layout_id")!=digest(saved.get("layout"))):
            raise ValueError("Map changed, or checkpoint, calibration IDs or computer count differ")
        sequential,_ = moe_placement.sequential_layout(len(train),count,nodes,capacity)
        layout = moe_placement.restore_layout(saved["layout"],len(train),count,nodes,replicas,capacity)
        for baseline,candidate,rows in zip(sequential,layout,train):
            def peak(plan):
                return max(moe_placement.traffic([plan],[rows],width,size,nodes)["load"])
            if peak(candidate)>max(peak(baseline),math.ceil(sum(map(len,rows))*1.5/nodes)):
                raise ValueError("Saved map exceeds calibration load limit under current capacities")
    else:
        sequential,layout = moe_placement.place(train,count,nodes,replicas,capacity,check)
    check()
    reference = moe_model.forward(model,validation)
    logits,test = reference
    def describe(plan,trace):
        return moe_placement.traffic(plan,trace,width,size,nodes)
    study = dict(schema="DEEPTRAINER.experts/1",source=source,revision=revision,origin="controller",
                 method="Co-activation swaps and marginal replication. FP32, no pruning.",
                 load_limit="Per-layer calibration peak capped at the larger of the original peak and 1.5 times mean calls.",
                 layout_id=digest(layout),reused_map=bool(map_path),
                 calibration_id=digest(calibration),validation_id=digest(validation),
                 trace_id=digest([train,test]),calibration_positions=len(calibration),positions=len(validation),
                 layers=len(layout),experts=count,width=width,top_k=cfg["num_experts_per_tok"],
                 nodes=nodes,capacity=capacity,replica_budget=replicas,expert_bytes=size,
                 affinity=[dict(hits=h,matrix=m) for h,m in (moe_placement.affinity(row,count) for row in train)],
                 validation=test,baseline_layout=sequential,layout=layout,
                 calibration_baseline=describe(sequential,train),calibration_optimized=describe(layout,train),
                 baseline=describe(sequential,test),optimized=describe(layout,test),
                 reference_next_id=int(logits[-1].argmax()),live=None)
    if endpoints:
        study["live"] = {name:_live(model,endpoints,placement,validation,reference,check)
                         for name,placement in (("baseline",sequential),("optimized",layout))}
    return study
