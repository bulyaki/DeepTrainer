"""Exercise local model admission, native HTTP protocols and paired client privileges."""
import http.server
import json
from pathlib import Path
import socket
import sys
import threading
import time

import pytest

from deeptrainer import engines
from deeptrainer.host import ClientHost, Server


@pytest.fixture
def native():
    requests = []
    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self,*args):
            pass
        def do_GET(self):
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length","0"))) or "{}")
            requests.append((self.path,body))
            data = {
                "/v1/models":{"data":[{"id":"chat"}]},
                "/api/tags":{"models":[{"name":"chat","digest":self.server.revision,"size":1234,
                                       "details":{"family":"qwen2","quantization_level":"Q4_0"}},
                                       {"name":"other:cloud"}]},
                "/api/show":{"capabilities":["completion"]},
                "/api/generate":{"done":True},
                "/api/chat":{"message":{"content":"response"},"done":True,"model":"chat",
                             "prompt_eval_count":4,"eval_count":3,"eval_duration":100000000},
                "/v1/chat/completions":{"choices":[{"message":{"content":"reply"},"finish_reason":"length"}],
                                        "usage":{"prompt_tokens":6,"completion_tokens":2}},
            }[self.path]
            self.send_response(200)
            self.end_headers()
            self.wfile.write(json.dumps(data).encode())
        do_POST = do_GET
    with http.server.ThreadingHTTPServer(("127.0.0.1",0),Handler) as server:
        server.revision = "one"
        thread = threading.Thread(target=server.serve_forever,args=(.02,),daemon=True)
        thread.start()
        try:
            yield server,requests
        finally:
            engines.shutdown()
            server.shutdown()
            thread.join(3)


def test_ollama_tag_pin_and_unload(native):
    server,requests = native
    rows = engines.catalog("ollama",server.server_port)
    assert len(rows)==1 and rows[0]["family"]=="qwen2" and rows[0]["precision"]=="Q4_0"
    engines.approve(dict(name="ollama",engine="ollama",model="chat",port=server.server_port))
    engines.control(None,"start","ollama")
    assert requests[-1][1]["keep_alive"]=="5m"
    msg = [{"role":"user","content":"never store this"}]
    r = engines.generate(None,"ollama",msg,7,.25)
    assert r["text"]=="response" and r["decode_tokens_s"]==30
    assert requests[-1][1]["options"]==dict(num_predict=7,num_ctx=4096,temperature=.25)
    report = engines.benchmark(None,"ollama",msg,repeats=2)
    assert sum(k=="/api/chat" for k,v in requests)==4
    assert report["failures"]==0 and len(report["samples"])==2 and "never store" not in str(report)
    engines.control(None,"stop","ollama")
    assert requests[-1][1]["keep_alive"]==0
    server.revision = "new"
    with pytest.raises(ValueError,match="changed"):
        engines.generate(None,"ollama",msg)
    assert requests[-1][0]!="/api/chat"


@pytest.mark.parametrize("engine",["llama.cpp","mlx"])
def test_client_limits_operations_to_locally_approved_profiles(native,tmp_path,engine):
    server,requests = native
    host = ClientHost(tmp_path/"client",64<<20,64<<20)
    with Server(host,"127.0.0.1",0) as client:
        thread = threading.Thread(target=client.serve_forever,args=(.02,),daemon=True)
        thread.start()
        try:
            endpoint = dict(url=f"https://127.0.0.1:{client.server_port}",token=host.token,fingerprint=host.fingerprint)
            assert not engines.profiles(endpoint)
            engines.approve(dict(name="allowed",engine=engine,model="chat",port=server.server_port),host)
            assert not engines.profiles() and engines.profiles(endpoint)[0]["name"]=="allowed"
            with pytest.raises(ValueError,match="401"):
                engines.profiles(dict(endpoint,token="invalid"))
            with pytest.raises(ValueError):
                engines.control(endpoint,"start","allowed",model="/path")
            with pytest.raises(ValueError):
                engines.control(endpoint,"approve","new",executable=sys.executable)
            with pytest.raises(ValueError):
                engines.control(endpoint,"stop","allowed")
            msg = [{"role":"user","content":"hi"}]
            with pytest.raises(ValueError):
                engines.generate(endpoint,"allowed",msg,max_tokens=-1)
            result = engines.generate(endpoint,"allowed",msg,max_tokens=3)
            assert result["engine"]==engine and result["text"]=="reply" and result["completion_tokens"]==2
            assert requests[-1][1]["model"]=="chat" and requests[-1][1]["max_tokens"]==3
            assert sum(k=="/v1/chat/completions" for k,v in requests)==1
            engines.revoke("allowed",host)
            with pytest.raises(ValueError):
                engines.generate(endpoint,"allowed",msg)
        finally:
            client.shutdown()
            thread.join(3)


def test_rpc_requires_explicit_trust_and_unchanged_model(tmp_path):
    import gguf
    import numpy as np
    path = tmp_path/"llama model.gguf"
    writer = gguf.GGUFWriter(path,"llama")
    writer.add_context_length(8192)
    writer.add_block_count(8)
    writer.add_expert_count(4)
    writer.add_tokenizer_model("llama")
    writer.add_tensor("output.weight",np.zeros((128,128),dtype=np.float16))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    info = engines.inspect_model(path)
    assert info["family"]=="llama" and info["precision"]=="F16" and info["experts"]==4 and info["layers"]==8
    cfg = dict(name="test",engine="llama.cpp",port=19512,model=str(path),executable=sys.executable,
               rpc="127.0.0.1:50052",split="3,1")
    with pytest.raises(ValueError,match="trust"):
        engines.approve(cfg)
    with pytest.raises(ValueError,match="private"):
        engines.approve(dict(cfg,trust_rpc=True,rpc="1.1.1.1:9000"))
    try:
        profile = engines.approve(dict(cfg,trust_rpc=True))
        assert str(tmp_path) not in str(profile)
        assert engines._local["test"].command()[-2:]==["--tensor-split","3,1"]
        with path.open("ab") as f:
            f.write(b"new")
        with pytest.raises(ValueError,match="changed"):
            engines.control(None,"start","test")
        path.write_bytes(path.read_bytes()[:500])
        with pytest.raises(ValueError,match="truncated|Truncated"):
            engines.inspect_model(path)
    finally:
        engines.shutdown()


@pytest.mark.parametrize("family",["qwen3_moe","mistral","llama"])
def test_mlx_shard_index_and_metadata(tmp_path,family):
    from safetensors.numpy import save_file
    import numpy as np
    for shard in ("a","b"):
        save_file({shard:np.zeros((1,2),dtype=np.uint32)},str(tmp_path/f"{shard}.safetensors"))
    cfg = dict(model_type=family,num_hidden_layers=5,num_experts=3,quantization={"bits":4})
    (tmp_path/"config.json").write_text(json.dumps(cfg))
    (tmp_path/"tokenizer.json").write_text("{}")
    index = tmp_path/"model.safetensors.index.json"
    mapping = {"a":"a.safetensors","b":"b.safetensors"}
    index.write_text(json.dumps(dict(weight_map=mapping)))
    info = engines.inspect_model(tmp_path)
    assert info["files"]==2 and info["engines"]==["mlx"] and "4-bit" in info["precision"]
    for invalid in ({"a":"b.safetensors","b":"a.safetensors"},{"a":"../a.safetensors"}):
        index.write_text(json.dumps(dict(weight_map=invalid)))
        with pytest.raises(ValueError):
            engines.inspect_model(tmp_path)


def test_connection_failure():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1",0))
        with pytest.raises(ValueError,match="unavailable"):
            engines.approve(dict(name="absent",engine="mlx",port=sock.getsockname()[1],model="absent"))
    assert engines.profiles()==[]


def test_native_dialog_lifecycle(native):
    from PySide6.QtWidgets import QApplication
    app = QApplication.instance() or QApplication([])
    w = engines.EngineDialog([])
    w.show()
    def wait():
        deadline = time.monotonic()+5
        while w.timer.isActive():
            app.processEvents()
            assert time.monotonic()<deadline
            time.sleep(.01)
        app.processEvents()
    w.managed.setChecked(False)
    w.port.setValue(native[0].server_port)
    w._catalog()
    wait()
    assert w.model.currentText()=="chat"
    w._approve()
    wait()
    assert w.profile.currentData()=="local" and w.tabs.currentIndex()==1
    w._call("generate")
    wait()
    assert w.output.toPlainText()=="reply"
    w._revoke()
    wait()
    assert not w.profile.count()
    w.close()
