"""Controller for explicitly paired DeepTrainer hosts. All operations are synchronous."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import hashlib
import hmac
import http.client
import ipaddress
import math
import os
from pathlib import Path
import re
import ssl
from time import perf_counter
from urllib.parse import urlsplit

from . import models
from .common import canonical, file_signature
from .inference import _checked_ids
from .native import core

_MAX = 128 << 20
_HEX = re.compile(r"[0-9a-f]{64}")


def _address(endpoint):
    try:
        url = endpoint["url"]
        token = endpoint["token"]
        pin = endpoint.get("fingerprint", "").replace(":", "").lower()
        addr = urlsplit(url)
        port = addr.port
        host = addr.hostname
    except (KeyError, AttributeError, TypeError, ValueError):
        raise ValueError("Invalid client address or pairing details") from None
    if (not isinstance(url, str) or not url.isascii() or not url.isprintable() or " " in url
            or not host or not port or addr.scheme not in ("https","http")
            or addr.username is not None or addr.path not in ("","/") or addr.query or addr.fragment
            or "?" in url or "#" in url
            or not re.fullmatch(r"[A-Za-z0-9.:-]+(?:%[A-Za-z0-9_.-]{1,32})?",host)):
        raise ValueError("Use a direct https://host:port address without credentials or paths")
    if ":" in host:
        literal = ipaddress.IPv6Address(host)
        if (not re.fullmatch(r"\[[^\]]+\]:[0-9]+",addr.netloc) or literal.is_unspecified
                or literal.is_multicast or bool(literal.scope_id) != literal.is_link_local):
            raise ValueError("Use a bracketed IPv6 address and a local interface for link-local addresses")
    elif not re.fullmatch(r"[A-Za-z0-9.-]+:[0-9]+",addr.netloc):
        raise ValueError("Use a direct https://host:port address without credentials or paths")
    if addr.scheme == "http":
        try:
            loopback = ipaddress.ip_address(host).is_loopback
        except ValueError:
            loopback = False
        if not loopback or pin:
            raise ValueError("HTTP requires a loopback IP without a certificate pin")
    elif not _HEX.fullmatch(pin):
        raise ValueError("Enter the client's SHA-256 certificate fingerprint")
    if not isinstance(token,str) or not re.fullmatch(r"[A-Za-z0-9._~+/=-]{1,1024}",token):
        raise ValueError("Enter a valid client pairing token")
    return host,port,pin


def validate_endpoint(endpoint):
    """Check the pairing fields without contacting any host."""
    _address(endpoint)


def _chunks(stream, size, notify):
    sent, last = 0, perf_counter()
    while chunk := stream.read(256*1024):
        yield chunk
        sent += len(chunk)
        if sent == size or perf_counter()-last >= .25:
            notify(sent,size)
            last = perf_counter()


def _request(endpoint, method, path, *, data=None, upload=None, limit=1<<20, on_transfer=None):
    host,port,pin = _address(endpoint)
    timeout = 5 if method=="GET" else (300 if upload else 120)
    if pin:
        # Pairing trusts only this exact certificate, including self-signed LAN hosts.
        context = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
        context.check_hostname = False
        context.verify_mode = ssl.CERT_NONE
        conn = http.client.HTTPSConnection(host,port,timeout=timeout,context=context)
    else:
        conn = http.client.HTTPConnection(host,port,timeout=timeout)
    try:
        conn.connect()
        conn.auto_open = False  # never transparently retry on a new, unchecked socket
        if pin:
            observed = hashlib.sha256(conn.sock.getpeercert(binary_form=True)).hexdigest()
            if not hmac.compare_digest(observed,pin):
                raise ValueError("Client certificate fingerprint mismatch")
        headers = {"Authorization":"Bearer "+endpoint["token"],"Connection":"close"}
        body = None
        if upload:
            size = os.fstat(upload.fileno()).st_size
            body = _chunks(upload,size,on_transfer) if on_transfer else upload
            headers["Content-Length"] = str(size)
            headers["Content-Type"] = "application/octet-stream"
            conn.blocksize = 256*1024
        elif data is not None:
            body = canonical(data)
            if len(body)>_MAX:
                raise ValueError("Client request exceeds 128 MiB")
            headers["Content-Type"] = "application/json"
        conn.request(method,path,body,headers)
        with conn.getresponse() as response:
            if response.status not in (200,201):
                reason = {401:"Check pairing token",403:"Access denied",409:"Check deployment identity",
                          413:"Check client memory and payload limits"}.get(response.status,"Check client state")
                raise ValueError(f"HTTP {response.status}. {reason}")
            if response.length is not None and response.length>limit:
                raise ValueError("Oversize client response")
            raw = response.read(limit+1)
            if len(raw)>limit:
                raise ValueError("Oversize client response")
            try:
                result = models._parse(raw,"client response")
            except ValueError:
                raise ValueError("Invalid client response") from None
            if "error" in result:
                raise ValueError("Client reported an error")
            return result
    except TimeoutError:
        raise ValueError("Client timeout") from None
    except (OSError,http.client.HTTPException,OverflowError,UnicodeError):
        raise ValueError("Client unavailable or connection interrupted") from None
    finally:
        conn.close()


def _status(endpoint):
    try:
        reply = _request(endpoint,"GET","/v1/status")
        state = {k:reply.get(k) for k in ("machine","memory","requests","last_ms","active")}
        state["busy"] = reply.get("busy",False)
        if "disk" in reply or "cache_free" in reply:
            if (type(reply.get("disk")) is not int or type(reply.get("cache_free")) is not int
                    or not 0 <= reply["cache_free"] <= reply["disk"] < 2**63):
                raise ValueError("Invalid client cache limits")
            state.update(disk=reply["disk"],cache_free=reply["cache_free"])
        if "inventory" in reply:
            from .discovery import validate_inventory
            state["inventory"] = validate_inventory(reply["inventory"])
        if (not isinstance(state["machine"],str) or not 1<=len(state["machine"].strip())<=128
                or not state["machine"].isprintable() or type(state["busy"]) is not bool
                or type(state["memory"]) is not int or not 0<state["memory"]<2**63
                or type(state["requests"]) is not int or not 0<=state["requests"]<2**63
                or type(state["last_ms"]) not in (int,float) or not 0<=state["last_ms"]<math.inf
                or "active" not in reply):
            raise ValueError("Invalid host identity or state")
        active = state["active"]
        if active is not None:
            if (not isinstance(active,dict)
                    or not all(isinstance(active.get(k),str) and _HEX.fullmatch(active[k])
                               for k in ("deployment","revision","sha256"))
                    or not all(type(active.get(k)) is int for k in ("index","start","stop","bytes"))
                    or not 0<=active["index"]<8 or not 0<=active["start"]<active["stop"]<=4096
                    or not 0<active["bytes"]<=state["memory"]):
                raise ValueError("Invalid active stage description")
            state["active"] = {k:active[k] for k in ("deployment","revision","sha256","index","start","stop","bytes")}
        # Never return an echoed credential to the UI or diagnostic logs.
        secret = endpoint["token"]
        if len(secret)>=8 and secret in canonical(state).decode():
            raise ValueError("Unexpected credential in status response")
        return state
    except ValueError as exc:
        return {"error":str(exc)}


def status(endpoints):
    """Report all hosts in display order, including the offline ones."""
    with ThreadPoolExecutor(max_workers=8) as pool:
        return list(pool.map(_status,endpoints))


def memory_limit(state):
    available = state.get("inventory",{}).get("ram_available")
    return state["memory"] if available is None else min(state["memory"], available)


def capacity(state):
    """Conservative solver ceiling for a fresh stage on this specific peer."""
    limits = (memory_limit(state), state.get("cache_free"), state.get("inventory",{}).get("disk_free"))
    return min(size for size in limits if size is not None)


def _manifest(path,count):
    path = Path(path).resolve(strict=True)
    with path.open("rb") as stream:
        raw = stream.read((32<<20)+1)
    if len(raw)>32<<20:
        raise ValueError("Oversize pipeline manifest")
    doc = models._parse(raw,"manifest")
    if (doc.get("schema"),doc.get("layout"),doc.get("dtype"))!=("DEEPTRAINER.pipeline/1","batch,token,width","F32"):
        raise ValueError("Choose a DeepTrainer FP32 pipeline manifest")
    stages = doc.get("stages")
    cfg = doc.get("config")
    if not isinstance(stages,list) or not 1<=count<=8 or len(stages)!=count:
        raise ValueError("Pair one distinct client per pipeline stage, in stage order")
    if (not isinstance(cfg,dict) or cfg.get("family") not in ("tiny","pythia","llama","qwen2","mistral","gemma","mixtral")
            or not all(type(cfg.get(k)) is int and 0<cfg[k]<=2**31 for k in ("width","vocab","layers","max_positions"))
            or cfg["layers"]>4096
            or not isinstance(doc.get("revision"),str) or not _HEX.fullmatch(doc["revision"])):
        raise ValueError("Invalid pipeline configuration or revision")
    start = 0
    for i,stage in enumerate(stages,1):
        if (not isinstance(stage,dict) or stage.get("file")!=f"stage-{i:02}.safetensors"
                or not isinstance(stage.get("sha256"),str) or not _HEX.fullmatch(stage["sha256"])
                or not all(type(stage.get(k)) is int for k in ("start","stop","bytes"))
                or stage["start"]!=start or stage["stop"]<=start or stage["bytes"]<=0):
            raise ValueError(f"Invalid manifest stage {i}")
        start = stage["stop"]
    if start!=cfg["layers"]:
        raise ValueError("Pipeline does not cover all layers")
    return path.parent,doc,hashlib.sha256(raw).hexdigest()


def _check(endpoints,doc,deployment=None):
    states = status(endpoints)
    seen = set()
    for i,(state,part) in enumerate(zip(states,doc["stages"],strict=True)):
        if "error" in state:
            raise ValueError(f"Client {i+1}: {state['error']}")
        if state["machine"] in seen:
            raise ValueError(f"Client {i+1} duplicates a paired machine")
        seen.add(state["machine"])
        if deployment:
            active = state["active"] or {}
            expected = dict(revision=doc["revision"],sha256=part["sha256"],bytes=part["bytes"],
                            start=part["start"],stop=part["stop"])
            if (not core.relay_matches(i,active.get("index"),active.get("deployment")==deployment)
                    or any(active.get(k)!=v for k,v in expected.items())):
                raise ValueError(f"Client {i+1} is not running this stage. Deploy the matching pipeline.")
        elif state["busy"]:
            raise ValueError(f"Client {i+1} is busy. Retry when it is idle.")
    return states


def _verified_files(root,doc,stack,progress):
    """Check every header and digest before the first upload. Keep those same files open."""
    from .pipeline import _layers
    cfg = dict(doc["config"])
    shapes = models.execution_shapes(cfg)
    meta = {k:dict(shape=v,dtype="F32") for k,v in shapes.items()}
    reason = models._mapping(cfg,meta)
    if reason:
        raise ValueError(reason)
    if cfg != doc["config"]:
        raise ValueError("Inconsistent model configuration in pipeline manifest")
    groups = _layers(dict(tensors=meta,config=cfg))
    files = []
    for i,stage in enumerate(doc["stages"]):
        if progress:
            progress(i,"Checking weights")
        try:
            name = stage["file"]
            file = models.contained(root,name)
            stream = stack.enter_context(file.open("rb"))
            signature = file_signature(os.fstat(stream.fileno()))
            catalog = models._header(stream,name,signature[2],32<<20)
            expected = {k for group in groups[stage["start"]:stage["stop"]] for k in group}
            if (set(catalog) != expected or sum(t["bytes"] for t in catalog.values())!=stage["bytes"] or
                    any(t["dtype"]!="F32" or t["shape"]!=shapes[k] for k,t in catalog.items())):
                raise ValueError("Wrong tensor sizes or precision")
            stream.seek(0)
            if hashlib.file_digest(stream,"sha256").hexdigest()!=stage["sha256"]:
                raise ValueError("Stage checksum mismatch")
            stream.seek(0)
            files.append((stream,signature))
        except (ValueError,OSError) as exc:
            raise ValueError(f"Stage {i+1}: {exc}") from None
    return files


def _preflight(endpoints, states, doc, files, skipped):
    from .host import reservation
    tokens = doc.get("tokens",1)
    if type(tokens) is not int or tokens < 1:
        raise ValueError("Invalid planned token count")
    for i,state in enumerate(states):
        if i in skipped:
            continue
        stage = doc["stages"][i]
        _,_,need = reservation(doc["config"],tokens,stage["bytes"],i==len(states)-1,True)
        if need > memory_limit(state):
            raise ValueError(f"Client {i+1} has insufficient memory for this stage and its working space")
        size = files[i][1][2]
        free = state.get("inventory",{}).get("disk_free")
        if free is not None and size > free:
            raise ValueError(f"Client {i+1} has insufficient free disk space for upload")
        if state.get("cache_free",size) < size:
            # Replacing the same cached file does not consume a second cache slot.
            reply = _request(endpoints[i],"POST","/v1/probe",data=dict(cached=stage["sha256"]))
            if reply.get("cached_bytes") != size:
                raise ValueError(f"Client {i+1} has insufficient stage cache space")


def deploy(endpoints,manifest_path,progress=None,*,recover=None):
    root,doc,deployment = _manifest(manifest_path,len(endpoints))
    states = _check(endpoints,doc)
    skipped = set()
    if recover is not None:
        if deployment!=recover:
            raise ValueError("Recovery manifest changed")
        for i,state in enumerate(states):
            active = state["active"]
            if active:
                if (not core.relay_matches(i,active["index"],active["deployment"]==deployment)
                        or active["revision"]!=doc["revision"]
                        or any(active[k]!=doc["stages"][i][k] for k in ("sha256","start","stop","bytes"))):
                    raise ValueError("Another deployment is active. Automatic recovery stopped.")
                skipped.add(i)
    with ExitStack() as stack:
        files = _verified_files(root,doc,stack,progress)
        _preflight(endpoints,states,doc,files,skipped)
        for i,(stream,signature) in enumerate(files):
            if i in skipped:
                continue
            if progress:
                progress(i,f"Uploading stage {i+1}/{len(files)} · {signature[2]:,} bytes")
            if file_signature(os.fstat(stream.fileno()))!=signature:
                raise ValueError(f"Stage {i+1} changed during deployment")
            try:
                expected = doc["stages"][i]["sha256"]
                def transferred(sent,total):
                    progress(i,f"Stage {i+1}/{len(files)} · sent {sent:,} of {total:,} bytes")
                ack = _request(endpoints[i],"PUT","/v1/stages/"+expected,upload=stream,
                               on_transfer=transferred if progress else None)
                if ack.get("sha256")!=expected:
                    raise ValueError("Incorrect stage checksum acknowledged")
            except ValueError as exc:
                raise ValueError(f"Client {i+1} upload failed. {exc}") from None
    # Do not disturb any running model until every host has the new bytes.
    for i,stage in enumerate(doc["stages"]):
        if i in skipped:
            continue
        if progress:
            progress(i,"Loading stage")
        data = dict(revision=doc["revision"],config=doc["config"],deployment=deployment,index=i,
                    count=len(endpoints),stage={k:stage[k] for k in ("start","stop","bytes","sha256")})
        try:
            if recover is not None:
                data["recover"] = True
            _request(endpoints[i],"POST","/v1/activate",data=data)
        except ValueError as exc:
            raise ValueError(f"Client {i+1} activation failed. Rollout incomplete. {exc}") from None
    return dict(deployment=deployment,machines=_check(endpoints,doc,deployment),
                upload_bytes=[0 if i in skipped else signature[2] for i,(_,signature) in enumerate(files)])


def infer(endpoints,manifest_path,ids,progress=None,*,last_only=False,on_stage=None,expected_deployment=None):
    """Relay one prefill through every stage and return unmodified FP32 logits."""
    import numpy as np
    started = perf_counter()
    _,doc,deployment = _manifest(manifest_path,len(endpoints))
    if expected_deployment is not None and deployment != expected_deployment:
        raise ValueError("Pipeline manifest changed before forward")
    cfg = doc["config"]
    ids = _checked_ids(ids,cfg["vocab"],"pipeline")
    if type(last_only) is not bool:
        raise ValueError("last_only must be a boolean")
    # Validate all hop sizes before contacting clients, including the final readout.
    frames = [core.relay_frame(len(ids),cfg["max_positions"],cfg["width"],cfg["vocab"],
                               i==len(endpoints)-1,last_only) for i in range(len(endpoints))]
    states = _check(endpoints,doc,deployment)
    incoming,prior_size,prior_encoded = None,0,0
    measurements = []
    for i,endpoint in enumerate(endpoints):
        final = i==len(endpoints)-1
        rows,cols,size,encoded = frames[i]
        if progress:
            progress(i,f"Running stage {i+1}/{len(endpoints)} · {prior_size:,} activation bytes in · {size:,} bytes out")
        start = perf_counter()
        data = dict(deployment=deployment,index=i,ids=ids,incoming=incoming)
        if last_only and final:
            data["last_only"] = True
        try:
            result = _request(endpoint,"POST","/v1/forward",data=data,limit=min(_MAX,encoded+65536))
            incoming = result.get("output")
            ms = result.get("ms")
            if (not core.relay_matches(i,result.get("index"),result.get("deployment")==deployment)
                    or type(ms) not in (int,float) or not 0<=ms<math.inf or not isinstance(incoming,str)):
                raise ValueError("Invalid response identity, timing or payload")
            raw = core.relay_decode(incoming,rows,cols)
            if final:
                values = np.frombuffer(raw,dtype="<f4")
            del raw
        except ValueError as exc:
            raise ValueError(f"Client {i+1} inference failed. {exc}") from None
        measurements.append(dict(index=i,machine=states[i]["machine"],ms=ms,
                                 elapsed_ms=(perf_counter()-start)*1000,
                                 input_base64_bytes=prior_encoded,output_base64_bytes=encoded,
                                 input_bytes=prior_size,output_bytes=size))
        if on_stage:
            on_stage(start, dict(measurements[-1]))
        prior_size,prior_encoded = size,encoded
    logits = values.reshape(rows,cfg["vocab"]).tolist()
    return dict(deployment=deployment,stages=measurements,logits=logits,elapsed_ms=(perf_counter()-started)*1000)


def stop(endpoints,deployment):
    """Unload only the specified deployment, reporting all clients that could not be verified."""
    if not isinstance(deployment,str) or not _HEX.fullmatch(deployment) or not endpoints:
        raise ValueError("Select a valid deployment and paired clients")
    errors = []
    for i,(endpoint,state) in enumerate(zip(endpoints,status(endpoints))):
        active = state.get("active")
        if active and active.get("deployment")==deployment:
            try:
                _request(endpoint,"POST","/v1/unload",data={"deployment":deployment})
            except ValueError as exc:
                errors.append(f"Client {i+1}: {exc}")
    states = status(endpoints)
    for i,state in enumerate(states):
        if "error" in state or state["active"] is not None:
            errors.append(f"Client {i+1}: "+state.get("error","A stage is still active"))
    if errors:
        raise ValueError("Unload incomplete. "+"; ".join(errors))
    return dict(deployment=deployment,machines=states)
