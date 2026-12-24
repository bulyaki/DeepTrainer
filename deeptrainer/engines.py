"""User-approved native inference engines. Clients accept profile names only."""
import atexit
import http.client
import ipaddress
import math
import os
from pathlib import Path
import platform
import re
import shutil
import socket
import subprocess
import threading
import time

from . import models
from .common import canonical, file_signature
from .engines_models import inspect_model

BINARIES = {"llama.cpp":"llama-server","ollama":"ollama","mlx":"mlx_lm.server"}
PORTS = {"llama.cpp":8080,"ollama":11434,"mlx":8081}
ROUTES = ("/v1/engine",)
_NAME = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,63}")


def discover():
    """Report available executables without invoking them."""
    return {key:shutil.which(binary) for key,binary in BINARIES.items()}


def _port(port):
    if type(port)!=int or not 1 <= port <= 65535:
        raise ValueError("Use a port in 1–65535")
    return port


def _http(port,path,data=None,timeout=5):
    # No redirects, environment proxies or remote addresses.
    conn = http.client.HTTPConnection("127.0.0.1",_port(port),timeout=timeout)
    try:
        conn.request("GET" if data is None else "POST",path,
                     None if data is None else canonical(data),{"Content-Type":"application/json"})
        r = conn.getresponse()
        if r.status != 200:
            raise ValueError(f"Engine returned HTTP {r.status}. Check the model, context and server.")
        body = r.read((4<<20)+1)
        if len(body)>4<<20:
            raise ValueError("Oversized engine response")
        return models._parse(body,"engine response")
    except (OSError,http.client.HTTPException) as e:
        raise ValueError("Local engine unavailable or timed out") from e
    finally:
        conn.close()


def catalog(engine,port):
    """List a local server's models without loading any new model."""
    if engine not in BINARIES:
        raise ValueError("Unknown engine")
    ollama = engine=="ollama"
    doc = _http(port,"/api/tags" if ollama else "/v1/models")
    rows = doc.get("models" if ollama else "data")
    if not isinstance(rows,list) or len(rows)>5000:
        raise ValueError("Invalid model list")
    result = []
    for row in rows:
        if not isinstance(row,dict):
            raise ValueError("Invalid model")
        name = row.get("name" if ollama else "id")
        if not isinstance(name,str) or not name or len(name)>4096 or not name.isprintable():
            raise ValueError("Invalid model identifier")
        details = row.get("details") or {}
        if not isinstance(details,dict):
            raise ValueError("Invalid model details")
        if ollama and (_cloud(name) or row.get("remote_host") or row.get("remote_model")):
            continue
        result.append(dict(model=name,engine=engine,precision=details.get("quantization_level"),
                           family=details.get("family"),bytes=row.get("size"),revision=row.get("digest")))
    return result


def _cloud(name):
    return name.lower().endswith((":cloud","-cloud"))


def _rpc(value):
    if not value:
        return ""
    targets = value.split(",")
    if len(set(targets))!=len(targets) or len(targets)>16:
        raise ValueError("Use up to 16 distinct RPC workers")
    for target in targets:
        address,_,port = target.partition(":")
        ip = ipaddress.IPv4Address(address)
        if not (ip.is_loopback or any(ip in ipaddress.ip_network(net) for net in
                ("10.0.0.0/8","172.16.0.0/12","192.168.0.0/16"))) or not port.isdecimal():
            raise ValueError("Use a trusted private IPv4 address and port for each RPC worker")
        _port(int(port))
    return value


class _Profile:
    def __init__(self,config):
        self.name = config["name"]
        self.engine = config["engine"]
        self.port = _port(config["port"])
        self.context = config.get("context",4096)
        self.model = config["model"]
        self.executable = config.get("executable","")
        self.rpc = _rpc(config.get("rpc",""))
        self.split = config.get("split","")
        self.process = None
        self.lock = threading.Lock()
        self.closed = False
        self.revision = None
        if not _NAME.fullmatch(self.name) or self.engine not in BINARIES:
            raise ValueError("Use a short profile name with letters, numbers, dots, hyphens or underscores")
        if not isinstance(self.model,str) or not self.model or len(self.model)>4096 or not self.model.isprintable():
            raise ValueError("Choose a local model")
        if type(self.context)!=int or not 16<=self.context<=1048576:
            raise ValueError("Invalid context size")
        if self.rpc and not (self.engine=="llama.cpp" and self.executable and config.get("trust_rpc") is True):
            raise ValueError("RPC requires a managed llama.cpp server and an explicitly trusted isolated transport")
        if self.split:
            parts = self.split.split(",")
            if (not self.rpc or len(parts)>32 or
                    not all(re.fullmatch(r"[0-9]{1,6}(?:\.[0-9]{1,6})?",v) for v in parts)
                    or sum(map(float,parts))<=0):
                raise ValueError("Supply positive combined split proportions for the devices in llama.cpp order")
        if self.engine=="ollama" and _cloud(self.model):
            raise ValueError("Only locally installed Ollama tags are supported")
        if self.executable:
            exe = Path(self.executable).expanduser().resolve(strict=True)
            if not exe.is_file() or not os.access(exe,os.X_OK) or exe.suffix.lower() in (".cmd",".bat"):
                raise ValueError("Choose an executable server binary")
            self.executable = str(exe)
            self.signature = file_signature(exe.stat())
            if self.engine=="mlx" and (platform.system()!="Darwin" or platform.machine()!="arm64"):
                raise ValueError("Managed MLX requires Apple silicon")
            if self.engine!="ollama":
                self.model = str(Path(self.model).expanduser().resolve(strict=True))
                metadata = inspect_model(self.model)
                if self.engine not in metadata["engines"]:
                    raise ValueError("Incompatible format, unsupported architecture or missing tokenizer")
                self.revision = metadata["revision"]
                if metadata["context"] and self.context>metadata["context"]:
                    raise ValueError(f"Set context to at most {metadata['context']} for this model")
        else:
            self._check_model()

    def summary(self):
        name = Path(self.model).name if self.executable and self.engine!="ollama" else self.model
        if "/" in name or "\\" in name:
            name = name.replace("\\","/").rsplit("/",1)[-1]
        return dict(name=self.name,engine=self.engine,model=name,context=self.context,
                    managed=bool(self.executable),rpc_workers=len(self.rpc.split(",")) if self.rpc else 0,
                    revision=self.revision)

    def command(self):
        args = [self.executable]
        if self.engine=="ollama":
            return args+["serve"]
        args += ["--host","127.0.0.1","--port",str(self.port),"--model",self.model]
        if self.engine=="llama.cpp":
            args += ["--alias",self.name,"--ctx-size",str(self.context)]
            if self.rpc:
                args += ["--rpc",self.rpc,"--n-gpu-layers","999","--split-mode","layer"]
                if self.split:
                    args += ["--tensor-split",self.split]
        return args

    def _id(self):
        if self.executable:
            if self.engine=="llama.cpp":
                return self.name
            if self.engine=="mlx":
                return "default_model"
        return self.model

    def _check_model(self):
        if self.executable and (self.process is None or self.process.poll() is not None):
            raise ValueError("Start the managed profile first")
        if self.engine=="mlx" and self.executable:
            # The model catalog scans a Hugging Face cache that need not exist
            # when loading a standalone local directory in offline mode.
            if _http(self.port,"/health").get("status")!="ok":
                raise ValueError("MLX has not finished loading the model")
            return
        rows = catalog(self.engine,self.port)
        row = next((r for r in rows if r["model"]==self._id()),None)
        if not row:
            raise ValueError("The selected model is no longer advertised on this engine")
        if self.engine=="ollama":
            info = _http(self.port,"/api/show",{"model":self.model})
            if info.get("remote_host") or info.get("remote_model"):
                raise ValueError("Cloud models are disabled")
            if self.revision and self.revision!=row["revision"]:
                raise ValueError("Ollama tag has changed. Approve the new revision.")
            self.revision = row["revision"]

    def _start(self):
        from .store import require_direct
        require_direct("Starting an external runtime")
        if self.process and self.process.poll() is None:
            return
        if file_signature(Path(self.executable).stat())!=self.signature:
            raise ValueError("Server executable changed. Renew approval.")
        if self.engine!="ollama" and inspect_model(self.model)["revision"]!=self.revision:
            raise ValueError("Model changed. Inspect it and renew approval.")
        with socket.socket() as sock:
            try:
                sock.bind(("127.0.0.1",self.port))
            except OSError:
                raise ValueError("Port already in use. Attach explicitly or choose an unused port.") from None
        env = {k:v for k,v in os.environ.items() if not k.startswith(("LLAMA_ARG_","_PYI_"))}
        env.update(HF_HUB_OFFLINE="1",OLLAMA_HOST=f"127.0.0.1:{self.port}",OLLAMA_NO_CLOUD="1",
                   PYINSTALLER_RESET_ENVIRONMENT="1")
        self.process = subprocess.Popen(self.command(),env=env,stdin=subprocess.DEVNULL,
                                        stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
        deadline = time.monotonic()+85
        while not self.closed and time.monotonic()<deadline:
            if self.process.poll() is not None:
                raise ValueError(f"Engine exited during launch (code {self.process.returncode})")
            try:
                if self.engine=="mlx":
                    self._check_model()
                else:
                    catalog(self.engine,self.port)
                return
            except ValueError:
                time.sleep(.2)
        raise ValueError("Engine startup cancelled or timed out")

    def _stop(self):
        if self.process and self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(5)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait(3)
        self.process = None

    def run(self,action,payload):
        if not self.lock.acquire(False):
            raise ValueError("Profile busy")
        try:
            if self.closed:
                raise ValueError("Profile revoked")
            if action=="stop" and self.executable:
                self._stop()
                return dict(**self.summary(),state="Stopped")
            if action=="start" and self.executable:
                try:
                    self._start()
                    self._check_model()
                except Exception:
                    self._stop()
                    raise
            else:
                self._check_model()
            if action=="generate":
                return self._generate(**payload)
            if action in ("start","stop") and self.engine=="ollama":
                _http(self.port,"/api/generate",dict(model=self.model,stream=False,
                      keep_alive=0 if action=="stop" else "5m"),90)
            if action=="stop" and self.engine!="ollama":
                raise ValueError("Attached server is independently managed. Only owned processes can stop.")
            return dict(**self.summary(),state="Unloaded" if action=="stop" else "Ready")
        finally:
            self.lock.release()

    def _generate(self,messages,max_tokens,temperature):
        if (not isinstance(messages,list) or not 1<=len(messages)<=128 or
                any(not isinstance(m,dict) or set(m)!={"role","content"} or
                    m["role"] not in ("system","user","assistant") or
                    not isinstance(m["content"],str) for m in messages)
                or len(canonical(messages))>65536):
            raise ValueError("Use a bounded conversation with plain text messages")
        if (type(max_tokens)!=int or not 1<=max_tokens<=min(self.context,4096)
                or type(temperature) not in (float,int) or not 0<=temperature<=2):
            raise ValueError("Invalid generation budget or temperature")
        start = time.monotonic()
        body = dict(model=self._id(),messages=messages,stream=False)
        if self.engine=="ollama":
            res = _http(self.port,"/api/chat",dict(**body,options=dict(num_predict=max_tokens,
                        temperature=temperature,num_ctx=self.context)),100)
            if res.get("model") not in (None,self.model) or not res.get("done"):
                raise ValueError("Engine did not complete the selected model request")
            text = res["message"]["content"]
            finish = res.get("done_reason")
            counts = res.get("prompt_eval_count"),res.get("eval_count")
            decode = res.get("eval_duration")
        else:
            res = _http(self.port,"/v1/chat/completions",dict(**body,max_tokens=max_tokens,
                        temperature=temperature),100)
            choice = res["choices"][0]
            text,finish = choice["message"]["content"],choice.get("finish_reason")
            usage = res.get("usage") or {}
            counts = usage.get("prompt_tokens"),usage.get("completion_tokens")
            decode = None
        if (not isinstance(text,str) or len(text.encode())>262144 or
                any(c is not None and (type(c)!=int or not 0<=c<=2**31) for c in counts)):
            raise ValueError("Malformed engine completion")
        elapsed = (time.monotonic()-start)*1000
        measured = counts[1]*1e9/decode if counts[1] and type(decode)==int and decode>0 else None
        return dict(**self.summary(),text=text,finish_reason="length" if finish=="length" else "stop",
                    prompt_tokens=counts[0],completion_tokens=counts[1],elapsed_ms=elapsed,
                    decode_tokens_s=measured)

    def close(self):
        self.closed = True
        with self.lock:
            self._stop()


_registry_lock = threading.Lock()
_local = {}


def _registry(host):
    if host is None:
        return _local
    return vars(host).setdefault("_engine_profiles",{})


def approve(config,host=None):
    """Only called locally. Remote messages cannot create or modify an approval."""
    from .store import require_direct
    require_direct("External runtime profiles")
    profile = _Profile(config)
    with _registry_lock:
        entries = _registry(host)
        if getattr(host,"_engines_closed",False):
            raise ValueError("Client stopped")
        if profile.name in entries or len(entries)>=64:
            raise ValueError("Revoke the old name first or choose a different name (64 maximum)")
        entries[profile.name] = profile
    return profile.summary()


def revoke(name,host=None):
    with _registry_lock:
        profile = _registry(host).pop(name,None)
    if profile:
        profile.close()


def shutdown(host=None):
    with _registry_lock:
        if host is not None:
            host._engines_closed = True
        entries = _registry(host)
        profiles_to_close = list(entries.values())
        entries.clear()
    for profile in profiles_to_close:
        profile.close()


atexit.register(shutdown)


def dispatch(host,path,doc):
    if path not in ROUTES or not isinstance(doc,dict):
        raise ValueError("Invalid engine operation")
    action = doc.get("action")
    if action=="list" and set(doc)=={"action"}:
        with _registry_lock:
            return {"profiles":[p.summary() for p in _registry(host).values()]}
    args = {"messages","max_tokens","temperature"} if action=="generate" else set()
    if (action not in ("status","start","stop","generate") or set(doc)!={"action","name"}|args
            or not isinstance(doc.get("name"),str)):
        raise ValueError("Invalid engine request")
    with _registry_lock:
        profile = _registry(host).get(doc["name"])
    if not profile:
        raise ValueError("Profile unavailable. Approve it locally on the selected client.")
    try:
        return profile.run(action,{k:doc[k] for k in args})
    except (KeyError,TypeError,IndexError,AttributeError) as e:
        raise ValueError("Malformed native engine response") from e
    except (OSError,ValueError,subprocess.SubprocessError) as exc:
        if host is None:
            raise
        raise ValueError("Native engine operation failed. Check the approved profile on the client.") from exc


def control(endpoint,action,name=None,**params):
    request = dict(action=action,**params)
    if name is not None:
        request["name"] = name
    if endpoint is None:
        return dispatch(None,ROUTES[0],request)
    from .fleet import _request
    return _request(endpoint,"POST",ROUTES[0],data=request)


def profiles(endpoint=None):
    return control(endpoint,"list")["profiles"]


def generate(endpoint,name,messages,max_tokens=32,temperature=0.0):
    return control(endpoint,"generate",name,messages=messages,max_tokens=max_tokens,temperature=temperature)


def __getattr__(name):
    if name=="EngineDialog":
        from .engines_ui import EngineDialog
        return EngineDialog
    raise AttributeError(name)


def benchmark(endpoint,name,messages,max_tokens=32,repeats=3,cancel=None,host=None):
    """Run an excluded warmup and keep one row per measured native call."""
    import statistics
    if type(repeats)!=int or not 1<=repeats<=30:
        raise ValueError("Select 1–30 samples")
    samples = []
    for i in range(repeats+1):
        if cancel and cancel.is_set():
            raise InterruptedError("Stopped before the next generation")
        start = time.monotonic()
        try:
            if host is None:
                row = generate(endpoint,name,messages,max_tokens)
            else:
                row = dispatch(host,ROUTES[0],dict(action="generate",name=name,messages=messages,
                                                   max_tokens=max_tokens,temperature=0.0))
        except (ValueError,OSError):
            if i==0:
                raise
            samples.append({"failed":True})
            continue
        elapsed = (time.monotonic()-start)*1000
        if i==0:
            warmup_ms = elapsed
            identity = {k:row[k] for k in ("engine","model","revision","name")}
            continue
        if any(row.get(k)!=v for k,v in identity.items()):
            raise ValueError("Engine or model changed during the benchmark")
        samples.append(dict(elapsed_ms=elapsed,**{k:row.get(k) for k in (
            "prompt_tokens","completion_tokens","decode_tokens_s","finish_reason")}))
    timings = sorted(row["elapsed_ms"] for row in samples if not row.get("failed"))
    return dict(**identity,warmup_ms=warmup_ms,samples=samples,failures=repeats-len(timings),
                median_ms=statistics.median(timings) if timings else None,
                p95_ms=timings[math.ceil(len(timings)*.95)-1] if timings else None)
