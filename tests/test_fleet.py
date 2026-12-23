"""Local transport and orchestration failure cases for paired host control."""
import base64
from contextlib import contextmanager
import hashlib
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import threading
from types import SimpleNamespace

import numpy as np
import pytest

from deeptrainer import fleet, models, pipeline


class Handler(BaseHTTPRequestHandler):
    def log_message(self,*args):
        pass

    def reply(self,body,code=200):
        data = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Length",str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        server = self.server
        server.contacts += 1
        if self.headers.get("Authorization")!="Bearer "+server.token:
            return self.reply({"error":self.headers.get("Authorization")},401)
        self.reply(dict(machine=server.name,memory=1<<30,active=server.active,requests=server.runs,last_ms=1))

    def do_PUT(self):
        data = self.rfile.read(int(self.headers["Content-Length"]))
        self.server.stored = hashlib.sha256(data).hexdigest()
        assert self.path=="/v1/stages/"+self.server.stored
        self.reply({"sha256":self.server.stored},201)

    def do_POST(self):
        s = self.server
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path=="/v1/activate":
            if s.fault=="activation":
                return self.reply({"error":"cannot load"},409)
            assert body["stage"]["sha256"]==s.stored
            s.active = dict(body["stage"],index=body["index"],deployment=body["deployment"],revision=body["revision"])
            self.reply({"ok":True})
        elif self.path=="/v1/unload":
            assert s.active["deployment"]==body["deployment"]
            s.active = None
            self.reply({"ok":True})
        elif self.path=="/v1/forward":
            s.runs += 1
            i = body["index"]
            n = len(body["ids"])
            if i==0:
                assert body["incoming"] is None
                assert "last_only" not in body
                values = np.arange(n*8,dtype="<f4")
            else:
                prior = np.frombuffer(base64.b64decode(body["incoming"]),dtype="<f4")
                np.testing.assert_equal(prior,np.arange(n*8))
                values = np.repeat(prior,2)
                if body.get("last_only"):
                    values = values[-16:]
            if s.fault=="nan":
                values[0] = np.nan
            if s.fault=="truncated":
                values = values[:-1]
            self.reply(dict(deployment=body["deployment"],index=i+(s.fault=="identity"),
                            output=base64.b64encode(values).decode(),ms=1.25))


@contextmanager
def host(name,tls=None):
    server = HTTPServer(("127.0.0.1",0),Handler)
    if tls:
        server.socket = tls.wrap_socket(server.socket,server_side=True)
    server.name, server.token = name,"test-secret-"+name
    server.active = server.stored = server.fault = None
    server.contacts = server.runs = 0
    server.endpoint = dict(url=("https" if tls else "http")+f"://127.0.0.1:{server.server_port}",token=server.token)
    thread = threading.Thread(target=server.serve_forever,args=(.01,),daemon=True)
    thread.start()
    try:
        yield server
    finally:
        server.shutdown()
        thread.join()
        server.server_close()


@pytest.fixture
def pair(tmp_path):
    ctx = SimpleNamespace(work=tmp_path,check=lambda:None,memory=1<<30,disk=1<<30)
    info = models.inspect_model()
    manifest = tmp_path/pipeline.export(info,pipeline.plan(info,2,3,ctx),ctx)
    with host("alpha") as a, host("bravo") as b:
        yield a,b,[a.endpoint,b.endpoint],manifest


def test_relay_and_checked_unload(pair):
    a,b,endpoints,manifest = pair
    updates = []
    reply = fleet.deploy(endpoints,manifest,lambda i,msg:updates.append(i))
    assert reply["deployment"]==hashlib.sha256(manifest.read_bytes()).hexdigest()
    assert reply["upload_bytes"]==[p.stat().st_size for p in sorted(manifest.parent.glob("*.safetensors"))]
    assert set(updates)=={0,1}
    result = fleet.infer(endpoints,manifest,[1,3,7])
    np.testing.assert_equal(result["logits"],np.repeat(np.arange(24),2).reshape(3,16))
    assert result["stages"][0]["input_bytes"]==0
    assert result["stages"][1]["input_bytes"]==96
    assert result["stages"][1]["output_bytes"]==192
    assert result["stages"][1]["input_base64_bytes"]==128
    assert result["stages"][1]["ms"]==1.25
    last = fleet.infer(endpoints,manifest,[1,3,7],last_only=True)
    assert last["logits"]==result["logits"][-1:]
    assert last["stages"][1]["output_bytes"]==64
    with pytest.raises(ValueError,match="not running"):
        fleet.infer(endpoints[::-1],manifest,[1])
    with pytest.raises(ValueError,match="still active"):
        fleet.stop(endpoints,"b"*64)
    assert a.active and b.active
    assert all(not s["active"] for s in fleet.stop(endpoints,reply["deployment"])["machines"])


def test_preflight_partial_rollout_and_recovery(pair):
    a,b,endpoints,manifest = pair
    with pytest.raises(ValueError,match="duplicates"):
        fleet.deploy([a.endpoint,a.endpoint],manifest)
    assert a.stored is None
    b.fault = "activation"
    with pytest.raises(ValueError,match="Client 2 activation failed"):
        fleet.deploy(endpoints,manifest)
    with pytest.raises(ValueError,match="Client 2 is not running"):
        fleet.infer(endpoints,manifest,[2])
    assert a.runs==b.runs==0
    b.fault = None
    fleet.deploy(endpoints,manifest)
    for fault in ("nan","identity","truncated"):
        a.fault = fault
        with pytest.raises(ValueError,match="Client 1 inference failed"):
            fleet.infer(endpoints,manifest,[2])
        assert b.runs==0


def test_corrupt_last_stage_aborts_before_first_upload(pair):
    a,b,endpoints,manifest = pair
    stage = manifest.parent/"stage-02.safetensors"
    data = stage.read_bytes()
    stage.write_bytes(data[:-1]+bytes([data[-1]^1]))
    with pytest.raises(ValueError,match="Stage 2.*checksum"):
        fleet.deploy(endpoints,manifest)
    assert a.stored is b.stored is None


def test_invalid_active_state_is_isolated(pair):
    a,b,endpoints,_ = pair
    b.active = {"start":0,"stop":"invalid"}
    states = fleet.status(endpoints)
    assert states[0]["machine"]=="alpha" and "error" in states[1]


def test_pairing_rejects_unsafe_addresses_and_redacts_errors():
    token = "not-a-real-client-token"
    for url in ("http://server:8080","http://localhost:92","http://127.0.0.1:23/path",
                "https://example.org:5","https://user:password@example.org:6","http://127.0.0.1:0"):
        with pytest.raises(ValueError):
            fleet.validate_endpoint(dict(url=url,token=token))
    with host("local") as client:
        reply = fleet.status([dict(client.endpoint,token=token),client.endpoint])
        assert "401" in reply[0]["error"] and reply[1]["machine"]=="local"
        assert token not in str(reply) and client.token not in str(reply)


def test_certificate_pin_checked_before_sending_credentials(tmp_path):
    from deeptrainer.host import _identity
    context,pin,_ = _identity(tmp_path/"pairing")
    with host("pinned",context) as client:
        state = fleet.status([dict(client.endpoint,fingerprint="0"*64)])[0]
        assert "fingerprint mismatch" in state["error"] and client.contacts==0
        assert fleet.status([dict(client.endpoint,fingerprint=pin)])[0]["machine"]=="pinned"
        assert client.contacts==1


def test_wire_preserves_finite_bits_and_rejects_bad_frames():
    from deeptrainer.native import core
    raw = np.array([0x80000000,1,0x3f800000,0x7f7fffff],dtype="<u4").tobytes()
    wire = base64.b64encode(raw).decode()
    assert core.relay_encode(raw,2,2)==wire
    assert bytes(core.relay_decode(wire,2,2))==raw
    # Four and five raw bytes both encode to eight characters. Check the
    # decoded length before constructing a tensor.
    for bad in ("????????",base64.b64encode(raw[:5]).decode(),wire):
        with pytest.raises(ValueError):
            core.relay_decode(bad,1,1)
    for bits in (0x7f800000,0xff800000,0x7fc00001):
        bad = bits.to_bytes(4,"little")
        with pytest.raises(ValueError,match="Nonfinite"):
            core.relay_encode(bad,1,1)
        with pytest.raises(ValueError,match="Nonfinite"):
            core.relay_decode(base64.b64encode(bad).decode(),1,1)
    with pytest.raises(ValueError,match="overflow"):
        core.relay_frame(128,128,2**63,16,False,False)
    with pytest.raises(ValueError,match="128 MiB"):
        core.relay_frame(128,128,1<<24,16,False,False)


def test_host_rejects_wrong_route_and_exhausted_scratch_before_execution(tmp_path,monkeypatch):
    import torch
    from deeptrainer import host
    from deeptrainer.native import core
    client = host.ClientHost(tmp_path/"admission",1<<20,1<<20)
    client.active = dict(deployment="a"*64,index=1,start=1,stop=2,bytes=2048)
    client.cfg = dict(layers=2,width=8,heads=2,vocab=16,mlp_width=16,max_positions=64)
    raw = np.arange(24,dtype="<f4").tobytes()
    request = dict(deployment=client.active["deployment"],index=1,ids=[1,2,3],last_only=True,
                   incoming=base64.b64encode(raw).decode())
    calls = []
    def forward(weights,tokens,cfg,*,stage,incoming):
        calls.append(stage)
        assert incoming.numpy().tobytes()==raw
        return torch.arange(48,dtype=torch.float32).view(1,3,16)
    monkeypatch.setattr(host,"forward",forward)
    for change in (dict(index=True),dict(index=0),dict(deployment="b"*64),dict(last_only=1),
                   dict(incoming=request["incoming"][:-1])):
        with pytest.raises(ValueError):
            client.dispatch("/v1/forward",dict(request,**change))
    with pytest.raises(ValueError,match="idle"):
        client.dispatch("/v1/activate",{"recover":True})
    with pytest.raises(ValueError,match="active"):
        client.dispatch("/v1/unload",{"deployment":"b"*64})
    with pytest.raises(ValueError,match="overflow"):
        core.relay_reservation(3,(8,16,2**63,2,64),2048,True,True)
    # 2048 weights, 4320 intermediate bytes including all three output rows,
    # 512 for the one-row wire buffers.
    client.memory = 6879
    with pytest.raises(ValueError,match="resource_exhausted"):
        client.dispatch("/v1/forward",request)
    assert not calls and not client.requests
    client.memory += 1
    result = client.dispatch("/v1/forward",request)
    assert calls==[(1,2)] and client.requests==1
    assert base64.b64decode(result["output"])==np.arange(32,48,dtype="<f4").tobytes()
