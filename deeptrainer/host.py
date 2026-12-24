"""Paired single-stage inference client. Exposes model operations only."""
import argparse
import datetime
import hashlib
import http.server
import ipaddress
import os
from pathlib import Path
import re
import secrets
import socket
import ssl
import sys
import tempfile
import threading
import time

from . import models, pipeline
from .common import canonical, file_sha, guard
from .inference import _checked_ids, forward
from .native import core
from .pairing import address

WIRE_LIMIT = 128 << 20


def _digest(value):
    if not isinstance(value,str) or not re.fullmatch("[0-9a-f]{64}",value):
        raise ValueError("Expected SHA256 identifier")
    return value


def _identity(root):
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import ec
    root.mkdir(mode=0o700,parents=True,exist_ok=True)
    if root.is_symlink() or (os.name!="nt" and (root.stat().st_mode & 0o077)):
        raise ValueError("Choose a private client directory accessible only by its owner")
    pem,token = root/"identity.pem",root/"pairing-token.txt"
    if not pem.exists():
        k = ec.generate_private_key(ec.SECP256R1())
        subject = x509.Name([x509.NameAttribute(x509.NameOID.COMMON_NAME,"DeepTrainer inference client")])
        now = datetime.datetime.now(datetime.timezone.utc)
        cert = (x509.CertificateBuilder().subject_name(subject).issuer_name(subject)
                .serial_number(x509.random_serial_number()).public_key(k.public_key())
                .not_valid_before(now-datetime.timedelta(minutes=5))
                .not_valid_after(now+datetime.timedelta(days=365))
                .sign(k,hashes.SHA256()))
        with pem.open("xb") as f:
            f.write(cert.public_bytes(serialization.Encoding.PEM))
            f.write(k.private_bytes(serialization.Encoding.PEM,serialization.PrivateFormat.PKCS8,
                                    serialization.NoEncryption()))
        pem.chmod(0o600)
    if not token.exists():
        with token.open("x",encoding="ascii") as f:
            f.write(secrets.token_urlsafe(32))
        token.chmod(0o600)
    value = token.read_text(encoding="ascii").strip()
    if not re.fullmatch("[A-Za-z0-9_-]{40,128}",value):
        raise ValueError("Invalid local client token")
    cert = x509.load_pem_x509_certificate(pem.read_bytes())
    if cert.not_valid_after_utc < datetime.datetime.now(datetime.timezone.utc):
        raise ValueError("Client certificate expired. Choose a fresh private folder and pair again.")
    tls = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    tls.minimum_version = ssl.TLSVersion.TLSv1_2
    tls.load_cert_chain(str(pem))
    return tls,cert.fingerprint(hashes.SHA256()).hex(),value


def reservation(cfg, tokens, size, final, last_only):
    width = cfg["width"]
    dims = (width,cfg["vocab"],cfg["mlp_width"],cfg["heads"],cfg["max_positions"])
    rows,cols,need = core.relay_reservation(tokens,dims,size,final,last_only)
    # Grouped attention can project into a wider space than the residual frame.
    extra = max(0,cfg["heads"]*cfg.get("head_width",0)-width)
    routing = 4*cfg["num_local_experts"] if cfg.get("family")=="mixtral" else 0
    return rows,cols,need+4*tokens*(32*extra+routing)


class ClientHost:
    def __init__(self,root,memory,disk,*,external_engines=True):
        self.external_engines = external_engines
        self.root = Path(root).absolute()
        self.tls,self.fingerprint,self.token = _identity(self.root)
        self.memory,self.disk = memory,disk
        self.lock = threading.Lock()
        self.active = self.weights = self.cfg = None
        self.requests = 0
        self.last_ms = 0.

    def status(self):
        from .discovery import inventory
        used = sum(f.stat().st_size for f in self.root.glob("*.safetensors"))
        return dict(machine=self.fingerprint[:16],memory=self.memory,active=self.active,
                    disk=self.disk,cache_free=max(0,self.disk-used),
                    inventory=inventory(self.root),
                    requests=self.requests,last_ms=self.last_ms,busy=self.lock.locked())

    def upload(self,key,stream,length):
        target = self.root/(_digest(key)+".safetensors")
        used = sum(f.stat().st_size for f in self.root.glob("*.safetensors") if f != target)
        guard(used+length,self.disk)
        guard(length,self.memory+(32<<20))
        with tempfile.NamedTemporaryFile(dir=self.root,delete=False) as f:
            tmp = Path(f.name)
        try:
            sha = hashlib.sha256()
            with tmp.open("wb") as f:
                left = length
                while left:
                    part = stream.read(min(left,1<<20))
                    if not part:
                        raise ValueError("Interrupted upload")
                    f.write(part)
                    sha.update(part)
                    left -= len(part)
            if sha.hexdigest()!=key:
                raise ValueError("Stage checksum mismatch")
            with tmp.open("rb") as f:
                models._header(f,"stage",length,min(self.memory,32<<20))
            if not target.exists() or file_sha(target)!=key:
                os.replace(tmp,target)
            return dict(sha256=key)
        finally:
            tmp.unlink(missing_ok=True)

    def activate(self,doc):
        from safetensors.torch import load_file
        stage, cfg = doc["stage"],dict(doc["config"])
        key = _digest(stage["sha256"])
        index,count = doc["index"],doc["count"]
        start,stop = stage["start"],stage["stop"]
        shapes = models.execution_shapes(cfg)
        meta = {k:dict(shape=v,dtype="F32") for k,v in shapes.items()}
        reason = models._mapping(cfg,meta)
        if reason:
            raise ValueError(reason)
        core.relay_interval(index,count,start,stop,cfg["layers"])
        groups = pipeline._layers(dict(tensors=meta,config=cfg))
        expected = {k for g in groups[start:stop] for k in g}
        path = models.contained(self.root,key+".safetensors")
        if file_sha(path)!=key:
            raise ValueError("Stored stage checksum mismatch")
        with path.open("rb") as stream:
            catalog = models._header(stream,"stage",path.stat().st_size,min(self.memory,32<<20))
        size = sum(e["bytes"] for e in catalog.values())
        if (set(catalog)!=expected or type(stage["bytes"]) is not int or stage["bytes"]!=size or
                any(v["shape"]!=shapes[k] or v["dtype"]!="F32" for k,v in catalog.items())):
            raise ValueError("Stage does not match the declared architecture")
        guard(size,self.memory)
        active = dict(deployment=_digest(doc["deployment"]),index=index,sha256=key,
                      revision=_digest(doc["revision"]),start=start,stop=stop,bytes=size)
        weights = models.align_tiny(load_file(str(path),device="cpu"),cfg)
        self.cfg,self.weights,self.active = cfg,weights,active
        self.requests,self.last_ms = 0,0.
        return dict(active=active)

    def dispatch(self,path,doc):
        if path=="/v1/probe":
            from . import discovery
            return discovery.dispatch(self,path,doc)
        if path=="/v1/moe":
            from . import moe
            return moe.dispatch(self,path,doc)
        if path=="/v1/engine":
            if not self.external_engines:
                raise ValueError("External engines are disabled on this client")
            from .store import require_direct
            require_direct("External inference engines")
            from . import engines
            return engines.dispatch(self,path,doc)
        active = self.active or {}
        action = core.relay_action(path,self.active is not None,bool(doc.get("recover")),
                                   doc.get("deployment")==active.get("deployment"),
                                   active.get("index",0),doc.get("index"))
        if action=="activate":
            return self.activate(doc)
        if action=="unload":
            self.active = self.weights = self.cfg = None
            return dict(active=None)
        import torch
        start = time.perf_counter()
        cfg,stage = self.cfg,self.active
        ids = _checked_ids(doc["ids"],cfg["vocab"],"pipeline")
        n,w = len(ids),cfg["width"]
        final = stage["stop"]==cfg["layers"]
        last_only = doc.get("last_only",False)
        if type(last_only) is not bool:
            raise ValueError("last_only must be a boolean")
        rows,cols,need = reservation(cfg,n,stage["bytes"],final,last_only)
        guard(need,self.memory)
        raw = doc["incoming"]
        incoming = None
        if stage["start"]:
            if not isinstance(raw,str):
                raise ValueError("Wrong residual size")
            data = core.relay_decode(raw,n,w)
            incoming = torch.frombuffer(data,dtype=torch.float32).view(1,n,w)
        elif raw is not None:
            raise ValueError("Unexpected input to first stage")
        with torch.inference_mode():
            out = forward(self.weights,torch.tensor([ids]),cfg,
                          stage=(stage["start"],stage["stop"]),incoming=incoming)
            if tuple(out.shape)!=(1,n,cols):
                raise ValueError("Wrong pipeline output shape")
            values = out[0].numpy().astype("<f4",copy=False)
            # Bound copies to one row when only the last logits are requested.
            for row in values[:-rows]:
                core.relay_validate(row.tobytes(),1,cols)
            encoded = core.relay_encode(values[-rows:].tobytes(),rows,cols)
        self.last_ms = (time.perf_counter()-start)*1000
        self.requests += 1
        return dict(deployment=stage["deployment"],index=stage["index"],output=encoded,ms=self.last_ms)


class Handler(http.server.BaseHTTPRequestHandler):
    def log_message(self,*args):
        pass

    def reply(self,code,obj):
        payload = canonical(obj)
        self.send_response(code)
        self.send_header("Content-Type","application/json")
        self.send_header("Content-Length",str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def handle_request(self):
        if self.server.stopped.is_set():
            return
        host = self.server.host
        auth = self.headers.get("Authorization","")
        if not secrets.compare_digest(auth.encode("latin1"),("Bearer "+host.token).encode()):
            return self.reply(401,{"error":"Pairing required"})
        if self.command=="GET" and self.path=="/v1/status":
            return self.reply(200,host.status())
        if not host.lock.acquire(False):
            return self.reply(409,{"error":"Client busy"})
        try:
            if self.headers.get("Transfer-Encoding") or len(self.headers.get_all("Content-Length",[]))!=1:
                raise ValueError("One fixed content length required")
            length = int(self.headers["Content-Length"])
            if self.command=="PUT" and self.path.startswith("/v1/stages/"):
                result = host.upload(self.path.removeprefix("/v1/stages/"),self.rfile,length)
            elif self.command=="POST" and self.path in ("/v1/activate","/v1/unload","/v1/forward",
                                                       "/v1/probe","/v1/moe","/v1/engine"):
                guard(length,min(WIRE_LIMIT if self.path=="/v1/forward" else 1<<20,host.memory//3))
                result = host.dispatch(self.path,models._parse(self.rfile.read(length),"request"))
            else:
                return self.reply(404,{"error":"Unknown model operation"})
            self.reply(200,result)
        except (ValueError,KeyError,TypeError,IndexError,RuntimeError,OSError,OverflowError) as e:
            message = str(e)[:180] if isinstance(e,ValueError) and str(host.root) not in str(e) else "Invalid or unavailable stage"
            self.reply(400,{"error":message})
        finally:
            host.lock.release()

    do_GET = do_POST = do_PUT = handle_request


class Server(http.server.ThreadingHTTPServer):
    def server_close(self):
        self.stopped.set()
        super().server_close()
        if "deeptrainer.engines" in sys.modules:
            from . import engines
            engines.shutdown(self.host)

    def __init__(self,host,bind,port):
        self.host = host
        self.stopped = threading.Event()
        self.slots = threading.BoundedSemaphore(8)
        ip = ipaddress.ip_address(bind)
        if ip.version == 6:
            self.address_family = socket.AF_INET6
        super().__init__((str(ip),port),Handler)

    def server_bind(self):
        if self.address_family == socket.AF_INET6:
            self.socket.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 1)
        super().server_bind()

    def process_request(self,sock,address):
        if not self.slots.acquire(False):
            sock.close()
            return
        super().process_request(sock,address)

    def process_request_thread(self,sock,address):
        try:
            sock.settimeout(60)
            with self.host.tls.wrap_socket(sock,server_side=True) as stream:
                self.finish_request(stream,address)
        except (OSError,ssl.SSLError):
            pass
        finally:
            sock.close()
            self.slots.release()


def main(argv):
    parser = argparse.ArgumentParser(description="Run one DeepTrainer inference client")
    parser.add_argument("--host",type=Path,required=True,help="Private client data directory")
    parser.add_argument("--bind",default="127.0.0.1")
    parser.add_argument("--port",type=int,default=8751)
    parser.add_argument("--discoverable",action="store_true",help="Answer local DeepTrainer discovery requests")
    parser.add_argument("--memory-mib",type=int,default=2048)
    parser.add_argument("--disk-mib",type=int,default=8192)
    opt = parser.parse_args(argv)
    if opt.memory_mib<=0 or opt.disk_mib<=0 or sys.byteorder!="little":
        parser.error("Use positive budgets on a little-endian host")
    host = ClientHost(opt.host,opt.memory_mib<<20,opt.disk_mib<<20)
    with Server(host,opt.bind,opt.port) as server:
        responder = None
        if opt.discoverable:
            from .discovery import Responder
            responder = Responder(opt.bind,server.server_port,host.fingerprint)
            responder.start()
        (host.root/"fingerprint.txt").write_text(host.fingerprint,encoding="ascii")
        if sys.stdout:
            print(f"{address(opt.bind,server.server_port)}\nCertificate SHA256 {host.fingerprint}\n"
                  f"Pairing secret in {host.root/'pairing-token.txt'}",flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            if responder:
                responder.close()
    return 0
