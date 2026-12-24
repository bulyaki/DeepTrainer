"""Exercise the foreground worker through the same TLS controller as the desktop."""
from contextlib import contextmanager
import json
import os
import socket
import subprocess
import sys
import time
from types import SimpleNamespace

import pytest

from deeptrainer import fleet, models, pairing, pipeline

pytestmark = pytest.mark.skipif(os.name != "posix", reason="Homebrew client requires POSIX")


@pytest.fixture
def cli(tmp_path):
    # Run these same checks against the private staged Homebrew executable when supplied.
    staged = os.getenv("DEEPTRAINER_CLIENT_BIN")
    command = [staged] if staged else [sys.executable, "-m", "deeptrainer.client"]
    return command + ["--root", str(tmp_path/"worker")]


def run(cli, *args, expected=0):
    result = subprocess.run([*cli, *args], text=True, capture_output=True, timeout=15)
    assert result.returncode == expected, result.stderr
    return result.stderr if expected else result.stdout


@contextmanager
def serving(cli, endpoint):
    proc = subprocess.Popen([*cli, "serve"], text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    try:
        deadline = time.monotonic() + 15
        while "error" in fleet.status([endpoint])[0]:
            if proc.poll() is not None or time.monotonic() >= deadline:
                pytest.fail("Client did not start")
            time.sleep(.05)
        yield
    finally:
        if proc.poll() is None:
            proc.terminate()
        try:
            log = proc.communicate(timeout=10)[0]
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
            raise
        assert proc.returncode == 0, log
        assert endpoint["token"] not in log and "listening" in log


def test_restart_and_stage_lifecycle(cli, tmp_path):
    import torch
    from deeptrainer.inference import forward

    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = str(sock.getsockname()[1])
    paired = run(cli, "pair", "--port", port, "--memory-mib", "64", "--disk-mib", "128")
    endpoint = pairing.parse_invitation(run(cli, "invite").strip())
    token = endpoint["token"]
    assert token not in paired
    root = tmp_path/"worker"
    assert not root.stat().st_mode & 0o077
    assert all(not item.stat().st_mode & 0o077 for item in root.iterdir())
    assert token not in (root/"client.json").read_text()
    assert not json.loads(run(cli, "status"))["running"]
    ctx = SimpleNamespace(work=tmp_path, memory=1 << 30, disk=1 << 30, check=lambda: None)
    info = models.inspect_model()
    ids = [1, 3, 7]
    manifest = tmp_path/pipeline.export(info, pipeline.placed_plan(info, [], len(ids), ctx), ctx)
    with serving(cli, endpoint):
        assert "401" in fleet.status([dict(endpoint, token="wrong")])[0]["error"]
        assert "Stop" in run(cli, "unpair", expected=2)
        with pytest.raises(ValueError, match="400"):
            fleet._request(endpoint, "POST", "/v1/engine", data={})
        deployment = fleet.deploy([endpoint], manifest)
        result = fleet.infer([endpoint], manifest, ids)
        cfg, weights = models.load_model("")
        expected = forward(weights, torch.tensor([ids]), cfg)[0]
        torch.testing.assert_close(torch.tensor(result["logits"]), expected, rtol=0, atol=0)
        assert fleet.stop([endpoint], deployment["deployment"])["machines"][0]["active"] is None
    with serving(cli, endpoint):
        output = run(cli, "status")
        assert token not in output
        state = json.loads(output)
        assert state["running"] and state["fingerprint"] == endpoint["fingerprint"]
        assert (state["status"]["memory"], state["status"]["disk"]) == (64 << 20, 128 << 20)
        assert state["status"]["active"] is None
    run(cli, "unpair")
    assert not (root/"identity.pem").exists() and not (root/"pairing-token.txt").exists()
    assert "not configured" in run(cli, "serve", expected=2)


def test_private_configuration_required(cli, tmp_path):
    root = tmp_path/"worker"
    assert "not configured" in run(cli, "serve", expected=2)
    assert not root.exists()
    assert "--allow-network" in run(cli, "pair", "--bind", "192.0.2.10", expected=2)
    run(cli, "pair", "--bind", "0.0.0.0", "--allow-network", expected=2)
    run(cli, "pair", "--disk-mib", "0", expected=2)
    assert not (root/"client.json").exists()
    run(cli, "pair")
    settings = root/"client.json"
    cfg = json.loads(settings.read_text())
    for bad in ("{", json.dumps(dict(cfg, port=True)), json.dumps(dict(cfg, bind="192.0.2.10"))):
        settings.write_text(bad)
        run(cli, "serve", expected=2)
    settings.write_text(json.dumps(cfg))
    settings.chmod(0o644)
    assert "insecure" in run(cli, "serve", expected=2)
    settings.chmod(0o600)
    (root/"pairing-token.txt").unlink()
    assert "Missing" in run(cli, "serve", expected=2)
    assert not (root/"pairing-token.txt").exists()
