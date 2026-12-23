"""Exercise real paired TLS clients with distinct storage and live residuals."""
from contextlib import ExitStack, contextmanager
from pathlib import Path
import os
import threading
from types import SimpleNamespace

import pytest
import torch

from deeptrainer import fleet, models, pipeline
from deeptrainer.inference import forward
from deeptrainer.host import ClientHost,Server


@contextmanager
def client(root):
    host = ClientHost(root, 1024<<20, 1024<<20)
    with Server(host,"127.0.0.1",0) as server:
        thread = threading.Thread(target=server.serve_forever,args=(.05,),daemon=True)
        thread.start()
        try:
            yield dict(url=f"https://127.0.0.1:{server.server_port}",token=host.token,fingerprint=host.fingerprint)
        finally:
            server.shutdown()
            thread.join(3)


@pytest.mark.parametrize("real",[False,True])
def test_remote_pipeline(tmp_path,real):
    path = Path(os.environ["DEEPTRAINER_BUILD_DIR"])/"real"/"143000"
    if real and not path.is_dir():
        pytest.skip("Pinned checkpoint unavailable")
    ctx = SimpleNamespace(work=tmp_path,memory=2<<30,disk=2<<30,check=lambda:None,progress=lambda *_:None)
    info = models.import_model({"model":str(path) if real else ""},ctx)
    plan = pipeline.plan(info,2,4,ctx)
    manifest = tmp_path/pipeline.export(info,plan,ctx)
    with ExitStack() as stack:
        clients = [stack.enter_context(client(tmp_path/f"client{i}")) for i in range(2)]
        assert "error" in fleet.status([dict(clients[0],token="wrong")])[0]
        assert "error" in fleet.status([dict(clients[0],fingerprint="0"*64)])[0]
        assert not list((tmp_path/"client0").glob("*.safetensors"))
        uploaded = fleet.deploy(clients,manifest)
        assert [s["active"]["index"] for s in uploaded["machines"]]==[0,1]
        ids = [1,3,7,9]
        result = fleet.infer(clients,manifest,ids)
        c,w = models.load_model(info["model"])
        expected = forward(w,torch.tensor([ids]),c)[0]
        torch.testing.assert_close(torch.tensor(result["logits"]),expected,rtol=0,atol=0)
        assert result["stages"][1]["input_bytes"]==len(ids)*4*c["width"]
        assert all(s["requests"]==1 for s in fleet.status(clients))
        with pytest.raises(ValueError):
            fleet.infer(clients[::-1],manifest,ids)
        assert all(s["active"] is None for s in fleet.stop(clients,uploaded["deployment"])["machines"])
        with pytest.raises(ValueError):
            fleet.infer(clients,manifest,ids)
