import http.client
import json
import threading
from types import SimpleNamespace

import pytest

from deeptrainer import models, pipeline, research_controls as controls
from deeptrainer.common import file_sha
from tests.test_network_host import client


@pytest.fixture
def controller():
    instance = controls.Services()
    try:
        yield instance
    finally:
        instance.close()


def test_hub_refuses_invalid_inputs_and_revision_changes(controller, monkeypatch):
    from deeptrainer import hub
    paths = []
    def get(path, check):
        paths.append(path)
        return dict(id="org/model", sha="b" * 40, siblings=[])
    monkeypatch.setattr(hub, "_get", get)
    for operation, params in [
        ("hub.search", dict(minimum="7B", maximum="2B")),
        ("hub.search", dict(minimum="-1")),
        ("hub.search", dict(url="https://example.invalid")),
        ("hub.files", dict(repo="../other", revision="a" * 40)),
        ("hub.files", dict(repo="org/model", revision="main")),
    ]:
        with pytest.raises(ValueError):
            controller.run(operation, params)
    assert paths == []
    with pytest.raises(ValueError, match="revision changed"):
        hub.files("org/model", "a" * 40)
    assert len(paths) == 1


def test_catalog_grants_and_cost_replay(controller):
    public = controls.catalog()
    example = public["placement.solve"]["example"]
    choices = controller.run("placement.solve", example)
    assert choices[0]["order"] == [0]
    example["profiles"][0]["memory"] = 1024
    assert controller.run("placement.solve", example) == []
    assert controls.catalog()["placement.solve"]["example"]["profiles"][0]["memory"] > 1024
    report = controller.run("economics.evaluate", dict(public["economics.evaluate"]["example"], html=True))
    assert report["best"]["scenario"]["is_baseline"]
    assert report["rows"][1]["latency_ms"] < report["rows"][0]["latency_ms"]
    assert "Keep current" in report["html"]
    for key, params in (("engines.approve", {}), ("engines.generate", {"url": "https://example.invalid"}),
                        ("engines.control", {"action": "approve", "name": "unapproved"}),
                        ("sites.history", {"site": "../local"}), ("__dict__", {})):
        with pytest.raises(ValueError):
            controller.run(key, params)
    controller.close()
    with pytest.raises(RuntimeError):
        controller.run("placement.solve", example)


def test_stage_lifecycle_and_predictions(tmp_path, controller, monkeypatch):
    from PySide6.QtCore import QSettings
    store = QSettings(str(tmp_path/"sites.ini"), QSettings.Format.IniFormat)
    monkeypatch.setattr(controls, "_site_settings", lambda:store)
    ctx = SimpleNamespace(work=tmp_path, memory=2<<30, disk=2<<30, check=lambda:None)
    info = models.inspect_model()
    path = tmp_path / pipeline.export(info,pipeline.plan(info,2,4,ctx),ctx)
    with client(tmp_path/"first") as a, client(tmp_path/"second") as b:
        inputs = dict(endpoints=[a,b], deployment=file_sha(path), manifest=str(path))
        with pytest.raises(ValueError):
            controller.run("fleet.deploy", dict(inputs, deployment="0"*64))
        assert all(row["active"] is None for row in controller.run("fleet.status", {"endpoints":[a,b]}))
        result = controller.run("fleet.deploy", inputs)
        assert all(n>0 for n in result["upload_bytes"])
        assert controller.run("fleet.recover", inputs)["upload_bytes"] == [0,0]
        prompt = dict(**inputs, ids=[1,3,7], count=2)
        generated = controller.run("fleet.infer", prompt)
        assert prompt["ids"] == [1,3,7] and len(generated["steps"]) == 2
        assert generated["generated"][0] == generated["steps"][0]["top"][0][0]
        assert generated["steps"][0]["stages"][1]["input_bytes"] == 3 * 4 * info["config"]["width"]
        report = controller.run("placement.measure",dict(inputs, ids=[1,3,7], steps=1, repeats=1))
        assert report["active"]["mismatches"] == 0
        site = controller.run("sites.configure", {"site":"", "name":"Lab", "brand":"Test"})["site"]
        controller.run("sites.record", {"site":site,"report":report})
        assert not controller.run("sites.history", {"site":"local"})
        saved = controller.run("sites.history", {"site":site})[0]
        assert saved["profiles"][0]["machine"] == "Node 1"
        assert saved["measured_ms"] == report["active"]["p50_ms"]
        with pytest.raises(ValueError):
            controller.run("sites.configure", {"site":"local", "name":"LAB"})
        assert controller.run("sites.list", {})[1] == dict(site=site,name="Lab",brand="Test")
        out = tmp_path/"export"
        out.mkdir()
        layout = controller.run("placement.publish",dict(directory=str(out), model="", endpoints=[a,b],
                                                           report=report, index=0))
        assert layout["order"] == report["candidates"][0]["order"]
        assert layout["deployment"] == file_sha(out/"pipeline"/"manifest.json")
        assert all(c["token"] not in json.dumps([result,generated,report,layout]) for c in [a,b])
        controller.run("fleet.stop", dict(endpoints=[a,b], deployment=inputs["deployment"]))
        study = controller.run("experts.study", {"endpoints":[a,b]})
        assert study["live"]["optimized"]["matched"] == study["positions"]


def test_session_owned_servers_and_hidden_credentials(controller, tmp_path):
    host = controller.run("host.start", {"root":str(tmp_path/"client")})
    ep = dict(url=host["url"], fingerprint=host["fingerprint"],
              token=(tmp_path/"client"/"pairing-token.txt").read_text())
    assert ep["token"] not in json.dumps(host)
    assert controller.run("fleet.status", {"endpoints":[ep]})[0]["machine"] == host["status"]["machine"]
    token = "gateway_bearer_credential_32chars"
    state = controller.run("gateway.start", dict(mode="engine", model_name="demo", port=0, token=token))
    assert token not in json.dumps(state) and controller.gateway_token == token
    assert state == controller.run("gateway.status", {})
    addr = state["base_url"].split("/")[2]
    conn = http.client.HTTPConnection(addr, timeout=2)
    try:
        conn.request("GET","/v1/models")
        resp = conn.getresponse()
        assert resp.status == 401
        resp.read()
        conn.request("GET","/v1/models",headers={"Authorization":f"Bearer {token}"})
        assert json.loads(conn.getresponse().read())["data"][0]["id"] == "demo"
    finally:
        conn.close()
    controller.close()
    assert controller.gateway_token is None
    with pytest.raises(OSError):
        http.client.HTTPConnection(addr, timeout=2).connect()
    from deeptrainer import fleet
    assert "error" in fleet.status([ep])[0]


def test_refuse_server_echo_and_unsafe_exception(controller, monkeypatch):
    from deeptrainer import engines
    endpoint = dict(url="https://client.invalid:8751", fingerprint="c"*64, token="private-pairing-token")
    monkeypatch.setattr(engines,"profiles",lambda endpoint: [{"model": "echo " + endpoint["token"]}])
    with pytest.raises(ValueError) as caught:
        controller.run("engines.profiles", {"endpoint":endpoint})
    assert endpoint["token"] not in str(caught.value)
    monkeypatch.setattr(engines,"profiles",lambda _: [{"token":"another secret"}])
    with pytest.raises(ValueError):
        controller.run("engines.profiles", {})
    with pytest.raises(ValueError) as caught:
        controller.run("engines.inspect", {"source":"/example/private/folder"})
    assert "private" not in str(caught.value)


def test_busy_and_cooperative_stop(controller, monkeypatch):
    from deeptrainer import engines
    started = threading.Event()
    def wait_for_cancel(**kwargs):
        started.set()
        assert kwargs["cancel"].wait(3)
        raise InterruptedError
    monkeypatch.setattr(engines, "benchmark", lambda *_args, **kw: wait_for_cancel(**kw))
    result = []
    def run():
        try:
            controller.run("engines.benchmark", {"name":"test","messages":[]})
        except InterruptedError:
            result.append("cancelled")
    thread = threading.Thread(target=run)
    thread.start()
    try:
        assert started.wait(2)
        with pytest.raises(RuntimeError):
            controller.run("engines.discover", {})
        assert controller.progress
    finally:
        controller.cancel()
        thread.join(4)
    assert result == ["cancelled"]
    assert controller.run("gateway.status", {}) == {"running":False}
