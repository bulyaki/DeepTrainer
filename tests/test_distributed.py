import json
import http.client
import os
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace

import pytest
from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QApplication
from deeptrainer import economics, fleet, fleet_ui, gateway, models, pipeline
from tests.test_network_host import client
from tests.test_fleet_ui import until


def request(server,body=None,token=None):
    conn = http.client.HTTPConnection("127.0.0.1",server.port,timeout=12)
    try:
        conn.request("GET" if body is None else "POST", "/v1/models" if body is None else "/v1/chat/completions",
                     None if body is None else json.dumps(body),
                     {"Authorization":"Bearer "+(token if token is not None else server.token),"Content-Type":"application/json"})
        res = conn.getresponse()
        return res.status,res.read()
    finally:
        conn.close()


def test_stream_matches_completion_and_recovery_preserves_live_stage(tmp_path):
    root = Path(os.environ["DEEPTRAINER_BUILD_DIR"])/"real"/"143000"
    if not root.is_dir():
        pytest.skip("Pythia checkpoint unavailable")
    ctx = SimpleNamespace(memory=2<<30,disk=3<<30,check=lambda:None,progress=lambda *_:None,work=tmp_path)
    info = models.import_model({"model":str(root)},ctx)
    manifest = tmp_path/pipeline.export(info,pipeline.plan(info,2,4,ctx),ctx)
    with ExitStack() as stack:
        nodes = [stack.enter_context(client(tmp_path/str(i))) for i in range(2)]
        deployed = fleet.deploy(nodes,manifest)
        key = deployed["deployment"]
        with gateway.GatewayServer(gateway.GatewayConfig("pipeline",0,nodes,str(manifest))) as api:
            assert request(api,token="wrong")[0]==401
            assert json.loads(request(api)[1])["data"][0]["id"] == key
            body = dict(messages=[dict(role="user",content="The cat sat")],model=key,max_tokens=2)
            assert request(api,dict(body,tools=[]))[0]==400
            assert request(api,dict(body,model="other"))[0]==404
            status,data=request(api,body)
            assert status==200 and json.loads(data)["usage"]["completion_tokens"]==2
            expected=json.loads(data)["choices"][0]["message"]["content"]
            status,sse=request(api,dict(body,stream=True))
            assert status==200 and sse.endswith(b"data: [DONE]\n\n")
            chunks=[json.loads(row[6:]) for row in sse.splitlines() if row.startswith(b"data: {")]
            assert expected and "".join(c["choices"][0]["delta"].get("content","") for c in chunks)==expected
            fleet._request(nodes[1],"POST","/v1/unload",data=dict(deployment=key))
            assert request(api,body)[0]==502
            recovered=fleet.deploy(nodes,manifest,recover=key)
            assert recovered["upload_bytes"][0]==0 and recovered["upload_bytes"][1]>0
            assert recovered["machines"][0]["requests"]==4
            with pytest.raises(ValueError,match="Recovery manifest"):
                fleet.deploy(nodes,manifest,recover="a"*64)
            assert request(api,body)[0]==200


def test_pool_pins_first_revision_and_skips_offline(monkeypatch):
    nodes=[dict(id=i) for i in range(3)]
    seen=[]
    ready={0:"a",1:"a",2:"b"}
    def status(node,*_):
        return dict(state="Ready" if node["id"] in ready else "Stopped",
                    engine="mlx",revision=ready.get(node["id"]))
    def generate(node,*_):
        seen.append(node["id"])
        return dict(**status(node),text="OK",model="x",finish_reason="stop")
    monkeypatch.setattr(gateway.engines,"control",status)
    monkeypatch.setattr(gateway.engines,"generate",generate)
    with gateway.GatewayServer(gateway.GatewayConfig("pool",0,nodes,model_name="demo")) as api:
        body=dict(model="demo",messages=[dict(role="user",content="hi")])
        for i in range(3):
            assert request(api,body)[0]==200
        assert seen==[0,1,0]
        ready.clear()
        assert request(api,body)[0]==503


def test_site_isolation_cost_and_safe_report(tmp_path,monkeypatch):
    app=QApplication.instance() or QApplication([])
    settings=QSettings(str(tmp_path/"sites.ini"),QSettings.Format.IniFormat)
    monkeypatch.setattr(fleet_ui,"QSettings",lambda *_:settings)
    monkeypatch.setattr(fleet_ui.QSettings,"Status",QSettings.Status,raising=False)
    w=fleet_ui.FleetWindow()
    w.show()
    w.add_client("https://host:8751","a"*64,"sensitive-key")
    w.save_profiles()
    p=dict(machine="node.private",memory=32<<20,reserve=0,mbps=10,latency_ms=3,ms_per_layer_token=1)
    w.save_measurement(dict(profiles=[p],problem=dict(sizes=[10<<20,10<<20],width=4,vocab=64,tokens=4,
                         steps=2,tied=0,scratch=0,final_scratch=0),revision="d"*64,created="today",active=dict(p50_ms=33.0)))
    w.sites.addItem("Client B","b"*32)
    w.sites.setCurrentIndex(1)
    assert w.clients.rowCount()==0 and not w.ids.text() and not w.deployment
    with pytest.raises(ValueError,match="Benchmark"):
        w.report_dialog()
    w.sites.setCurrentIndex(0)
    assert w.clients.rowCount()==1 and not w.clients.cellWidget(0,2).text()
    record=json.loads(settings.value(w.site_key("measurements")))[0]
    assert "node.private" not in str(record)
    a=economics.EnergyAssumptions(tariff_gbp_per_kwh=0)
    base=economics.make_baseline_scenario(record)
    scenarios=[base,economics.Scenario("Too small",usable_mib=1),
               economics.Scenario("Large",usable_mib=32,capital_gbp=500)]
    rows,best=economics.evaluate_all(record,scenarios,a)
    assert best.scenario.is_baseline and not rows[1].feasible and best.total_cost_gbp==0
    html=economics.render_report_html(dict(record,token="sensitive-key"),dict(name="<b>Client</b>",brand="Example"),rows,a)
    assert "<b>Client" not in html and "Example" in html and "sensitive-key" not in html
    w.tool("report")
    dialog=next(iter(w.dialogs))
    until(lambda:len(dialog._results)>0)
    dialog.close()
    assert not w.dialogs
    w.close()
