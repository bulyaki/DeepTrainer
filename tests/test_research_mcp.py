"""Drive the same research window a local client uses, including explicit operator review."""
import base64
from concurrent.futures import ThreadPoolExecutor
import http.client
import json
import os
from pathlib import Path
import time

os.environ.setdefault("QT_QPA_PLATFORM","offscreen")
import pytest
from PySide6.QtWidgets import QApplication
from deeptrainer.desktop import Window,style
from deeptrainer.workspace import Project, TERMINAL


def wait(predicate,timeout=50):
    deadline=time.monotonic()+timeout
    while not predicate():
        QApplication.processEvents()
        assert time.monotonic()<deadline
        time.sleep(.008)


@pytest.fixture
def panel(tmp_path):
    app=QApplication.instance() or QApplication([])
    style(app)
    w=Window(Project.create(tmp_path/"open","Open"))
    w.show()
    try:
        wait(lambda:bool(w.info))
        d=w.open_research()
        assert d.bridge is None
        d.start_btn.click()
        assert d.bridge and w.mcp_indicator.isVisible()
        yield d
    finally:
        w.close()
        app.processEvents()


def test_live_proposal_approval_analysis_and_scope(panel):
    b=panel.bridge
    def request(payload, auth=None, origin=None):
        headers={"Content-Type":"application/json","Authorization":"Bearer "+(auth or b.token)}
        if origin:
            headers["Origin"]=origin
        def send():
            link=http.client.HTTPConnection("127.0.0.1",b.server_port,timeout=20)
            try:
                link.request("POST","/mcp",json.dumps(payload),headers)
                reply=link.getresponse()
                return reply.status, json.loads(reply.read() or "null")
            finally:
                link.close()
        with ThreadPoolExecutor(1) as pool:
            f=pool.submit(send)
            wait(f.done)
            return f.result()
    def rpc(method,**params):
        status,data=request(dict(jsonrpc="2.0",id=1,method=method,params=params))
        assert status==200
        return data
    def call(name,**kw):
        data=rpc("tools/call",name=name,arguments=kw)
        return data["result"]["structuredContent"]
    assert request({},auth="wrong")[0]==401
    assert request({},origin="https://invalid.example")[0]==403
    assert rpc("initialize",protocolVersion="2025-11-25")["result"]["protocolVersion"]=="2025-11-25"
    assert "submit" in [x["name"] for x in rpc("tools/list")["result"]["tools"]]
    catalog=set(call("catalog")["operations"])
    previous=Path(__file__).with_name("catalog.json")
    assert set(json.loads(previous.read_text(encoding="utf-8"))) <= catalog
    project=panel.window.project
    assert set(project.hello["groups"])<=catalog
    assert project.hello["native"]==project.diagnostics()["native"]
    p=call("propose",operation="jepa_analyze",params={"family":"vjepa2"},fields=["layers","mean_error"])
    assert not p["approved"]
    assert "error" in rpc("tools/call",name="submit",arguments={"plan":p["plan"]})
    wait(lambda:panel.requests.count()>0)
    panel.load_pending()
    assert json.loads(panel.editor.toPlainText())["operation"]=="jepa_analyze"
    panel.allow.click()
    assert call("permissions")["plans"][p["plan"]]["remaining"]==1
    assert request(dict(jsonrpc="2.0",method="tools/call",params=dict(name="submit",arguments={"plan":p["plan"]})))==(202,None)
    j=call("submit",plan=p["plan"])["job"]
    assert "error" in rpc("tools/call",name="submit",arguments={"plan":p["plan"]})
    wait(lambda:panel.window.project.jobs[j]["state"] in TERMINAL)
    assert call("status",job=j)["state"]=="succeeded"
    assert 0<=call("read",job=j,field="mean_error")["value"]<=2
    assert len(call("read",job=j,field="layers",path=[1,"rollout"],offset=3,limit=2)["value"])==2
    for field in ("frames","../project.json"):
        assert "error" in rpc("tools/call",name="read",arguments=dict(job=j,field=field))
    view=b.session.approve("jepa_view",dict(job="$job",mode="prediction_error",frame=1,capture=True),["png"])
    k=call("submit",plan=view,job=j)["job"]
    assert base64.b64decode(call("read",job=k,field="png",limit=65536)["value"]).startswith(b"\x89PNG")
    snapshot=b.session.approve("observatory",dict(job="$job"),["runs"])
    ob=call("submit",plan=snapshot,job=j)["job"]
    assert [v["id"] for v in call("read",job=ob,field="runs")["value"]]==[j]
    panel.stop()
    assert not b.session.active() and not b.runner.is_alive() and not panel.window.mcp_indicator.isVisible()


def test_hub_search_grant_and_pinned_files(panel, monkeypatch):
    from urllib.parse import parse_qs, urlsplit
    from deeptrainer import hub

    paths = []
    revision = "a" * 40
    def get(path, check):
        check()
        paths.append(path)
        if path.startswith("/api/models?"):
            return [dict(id="org/weights", sha=revision, tags=["safetensors", "license:mit"],
                         safetensors={"total": 1_750_000_000})]
        return dict(id="org/weights", sha=revision, siblings=[
            dict(rfilename="models/data #1.safetensors", size=123, lfs={"sha256": "d" * 64})])
    monkeypatch.setattr(hub, "_get", get)
    session = panel.bridge.session
    params = dict(query="demo&sort=likes", minimum="1.5B", maximum="2000M", format="safetensors",
                  license="mit", ungated=True)
    proposal = session.call("propose", dict(operation="hub.search", params=params, fields=["models"]))
    with pytest.raises(PermissionError):
        session.call("submit", {"plan": proposal["plan"]})
    assert not paths
    handle = session.approve("hub.search", params, ["models"])
    job = session.call("submit", {"plan": handle})["job"]
    wait(lambda: session.call("status", {"job": job})["state"] in TERMINAL)
    result = session.call("read", dict(job=job, field="models"))["value"][0]
    assert result["parameters"] == 1_750_000_000 and result["revision"] == revision
    args = parse_qs(urlsplit(paths[0]).query)
    assert args["search"] == [params["query"]] and args["sort"] == ["downloads"]
    assert args["num_parameters"] == ["min:1500000000,max:2000000000"]
    assert args["filter"] == ["safetensors", "license:mit"] and args["gated"] == ["false"]
    with pytest.raises(PermissionError):
        session.call("submit", {"plan": handle})
    with pytest.raises(PermissionError):
        session.call("read", dict(job=job, field="limit"))
    handle = session.approve("hub.files", dict(repo=result["repo"], revision=revision), ["files"])
    job = session.call("submit", {"plan": handle})["job"]
    wait(lambda: session.call("status", {"job": job})["state"] in TERMINAL)
    item = session.call("read", dict(job=job, field="files"))["value"][0]
    assert paths[1] == f"/api/models/org/weights/revision/{revision}?blobs=true"
    assert item["url"].endswith("/models/data%20%231.safetensors") and item["sha256"] == "d" * 64
    browser = panel.window.open_hub()
    browser.models, browser.file_mode = [result], True
    browser.entries = [item,dict(item,name="model_index.json"),dict(item,name="README.md")]
    browser.render()
    browser.grid.selectRow(2)
    assert not browser.plan.isEnabled()
    browser.grid.selectRow(1)
    assert browser.plan.isEnabled()
    browser.plan.click()
    lab = panel.window.lab
    assert lab.op=="library_plan" and not lab.jid
    assert lab.params()==dict(repo="org/weights", revision=revision, entry="model_index.json", authenticated=False)
    assert len(paths)==2


def test_background_action_and_lifetime(panel):
    session=panel.bridge.session
    params=session.catalog()["placement.solve"]["example"]
    handle=session.approve("placement.solve",params,["value"])
    params["profiles"].clear()
    job=session.call("submit",{"plan":handle})["job"]
    wait(lambda:session.call("status",{"job":job})["state"] in TERMINAL)
    assert session.call("status",{"job":job})["state"]=="succeeded"
    assert session.call("read",dict(job=job,field="value"))["value"][0]["latency_ms"]>0
    assert not any("profiles" in str(event) for event in session.audit)
    session.end=time.monotonic()-1
    with pytest.raises(PermissionError):
        session.call("catalog",{})
    wait(lambda:panel.bridge is None)


def test_operator_bounded_patch_sweep_and_trend(panel):
    s=panel.bridge.session
    key=s.approve("jepa_analyze",dict(family="vjepa2"),["mean_error"],vary=True,count=2)
    for bad in ({"images":["external.png"]},{"checkpoint":"other"},{"masked":[-1]},{"masked":[2,2]},
                {"masked":[True]},{"masked":[0.0]},{"masked":list(range(1024))},{"masked":[1024]},
                {"anchor":False},{"clusters":13},{"masked":None}):
        with pytest.raises(PermissionError):
            s.call("submit",dict(plan=key,variation=bad))
    ids=[]
    for mask in ([70,71],[70,71,72,73]):
        ids.append(s.call("submit",dict(plan=key,variation=dict(masked=mask)))["job"])
        wait(lambda:s.call("status",{"job":ids[-1]})["state"]=="succeeded")
    handle=s.approve("jepa_trend",dict(jobs=ids),["rows"])
    jid=s.call("submit",dict(plan=handle))["job"]
    rows=s.call("read",dict(job=jid,field="rows"))["value"]
    assert rows[1]["mask_changed"] and not rows[0]["mask_changed"]
    assert rows[1]["delta"]["mean_error"]==pytest.approx(rows[1]["mean_error"]-rows[0]["mean_error"])
    with pytest.raises(PermissionError):
        s.call("submit",dict(plan=key))


def test_desktop_bound_sources_and_approval_integrity(panel):
    session=panel.bridge.session
    variable=session.approve("studio_view",dict(job="$job",settings={}),["view"])
    fixed=session.approve("project_diagnostics",{},["schema"])
    job=session.call("submit",dict(plan=fixed))["job"]
    for args in (dict(plan=variable),dict(plan=variable,job=job),dict(plan=variable,job="outside")):
        with pytest.raises(PermissionError):
            session.call("submit",args)
    assert session.call("permissions",{})["plans"][variable]["remaining"]==1
    for args in (dict(job=job,field="schema",offset=-1),dict(job=job,field="schema",limit=65537),
                 dict(job=job,field="jobs")):
        with pytest.raises(PermissionError):
            session.call("read",args)
    with pytest.raises(PermissionError):
        session.call("cancel",dict(job=job))
    title=panel.window.project.manifest["title"]
    rename=session.approve("project_title",dict(title="Approved"))
    session.plans[rename]["params"]["title"]="Changed"
    with pytest.raises(PermissionError):
        session.call("submit",dict(plan=rename))
    assert panel.window.project.manifest["title"]==title


def test_research_instruments_and_scoped_figures(panel):
    from deeptrainer.studio import TOOLS,followup
    session = panel.bridge.session
    w = panel.window
    catalog = session.catalog()
    assert set(TOOLS)<=catalog.keys() and "fleet.trace" in catalog
    for op in TOOLS:
        d = w.open_studio(op)
        QApplication.processEvents()
        assert d.params()==catalog[op]["example"], (op,d.params())
        settings = catalog["studio_view"]["controls"][op]
        if op=="cloud":
            d.fill("method","umap")
        if op=="device_trace":
            d.fill("source","pipeline")
        if op=="attribution":
            settings.update(node="L0M",top=3)
        handle = session.approve(op,d.params(),["schema"])
        jid = session.call("submit",dict(plan=handle))["job"]
        wait(lambda:w.seen.get(jid) in TERMINAL)
        assert w.project.jobs[jid]["state"]=="succeeded",w.project.jobs[jid].get("error")
        assert d.displayed_job==jid, (op,w.status.text(),d.status.text())
        with pytest.raises(PermissionError):
            session.call("read",dict(job=jid,field="notes"))
        figure = session.approve("studio_view",dict(job="$job",settings=settings,capture=True),["png","view"])
        view = session.call("submit",dict(plan=figure,job=jid))["job"]
        png = session.call("read",dict(job=view,field="png",limit=2048))
        assert base64.b64decode(png["value"]).startswith(b"\x89PNG") and png["total"]>3500
        assert session.call("read",dict(job=view,field="view"))["value"]
        if op in ("video_study","jepa_train"):
            args = followup(w.project,jid,[0,1,2,3])
            d.lab()
            assert w.jepa.params()["images"]==args["images"]
            assert w.jepa.params()["checkpoint"]==args["checkpoint"]
            if op=="jepa_train":
                d.resume()
                assert d.params()["max_steps"]==2 and d.params()["resume"].endswith("step-000001")
            else:
                from pathlib import Path
                Path(args["images"][0]).write_bytes(b"bad")
                with pytest.raises(ValueError,match="changed"):
                    followup(w.project,jid,[0,1])
        d.close()
    assert not (set(TOOLS)-set(w.studios))


def test_model_lab_scoped_graph_and_figures(panel):
    from deeptrainer.integration_ui import ACTIONS
    w = panel.window
    session = panel.bridge.session
    catalog = session.catalog()
    assert set(ACTIONS) | {"lab_view"} <= catalog.keys()
    lab = w.open_lab()
    for name in ACTIONS:
        lab.configure(name)
        assert lab.params().keys() >= catalog[name]["example"].keys()
    lab.configure("graph_inspect", dict(model="", measurements={"group:blocks.0":3.25}))
    lab.run.click()
    jid = lab.jid
    wait(lambda:w.seen.get(jid) in TERMINAL)
    graph = lab.result.graph
    graph.configure(group="group:blocks",selected="group:blocks.0",metric="measurement")
    assert graph.visible[0]["measurement"] == 3.25
    graph.desc.click()
    assert graph.group == "group:blocks.0"
    graph.up.click()
    assert graph.group == "group:blocks"
    with pytest.raises(ValueError):
        graph.configure(group="group:unknown")
    settings = {"query":"blocks.0","metric":"measurement","selected":"group:blocks.0",
                "camera":{"yaw":40,"pitch":30,"zoom":1.4}}
    handle = session.approve("lab_view",dict(job="$job",settings=settings,capture=True),["view","png"])
    with pytest.raises(PermissionError):
        session.call("submit",dict(plan=handle,job=jid))
    grant = session.approve("examine",dict(job=jid),["revision"])
    session.call("submit",dict(plan=grant))
    figure = session.call("submit",dict(plan=handle,job=jid))["job"]
    displayed = session.call("read",dict(job=figure,field="view"))["value"]
    assert displayed["camera"] == settings["camera"]
    assert displayed["selected"]=="group:blocks.0" and all("blocks.0" in n["id"] for n in displayed["nodes"])
    assert base64.b64decode(session.call("read",dict(job=figure,field="png",limit=65536))["value"]).startswith(b"\x89PNG")
    assert graph.state()["group"]=="group:blocks"
    lab.configure("feature_study",dict(model=""))
    lab.run.click()
    trial = lab.jid
    wait(lambda:w.seen.get(trial) in TERMINAL)
    assert lab.result.jid==trial and lab.result.records[0]["effect"] != 0
    assert not lab.grab().isNull()
    lab.configure("study_export",dict(jobs=[jid,trial]))
    assert set(lab.params()["jobs"]) == {jid,trial}
    lab.configure("separation_study",dict(model=""))
    lab.run.click()
    split = lab.jid
    wait(lambda:w.seen.get(split) in TERMINAL)
    lab.configure("study_compare",dict(jobs=[trial,split]))
    lab.run.click()
    compare = lab.jid
    wait(lambda:w.seen.get(compare) in TERMINAL)
    values = {(r["job"],r["name"]): r["value"] for r in lab.result.data["metrics"]}
    assert values[split,"pipeline.max_tv"] < 1e-5
    assert values[trial,"feature4.effect"] > 1
    assert values[split,"feature4.effect"] is None


def test_role_budget_sweep_and_reproducible_figure(panel):
    panel.stop()
    panel.role.setCurrentText("Observer")
    panel.start()
    observer=panel.bridge.session
    assert "infer" not in observer.catalog()
    with pytest.raises(PermissionError):
        observer.call("propose",dict(operation="infer",params={}))
    panel.stop()
    panel.role.setCurrentText("Researcher")
    panel.runs.setValue(3)
    panel.memory.setValue(512)
    panel.start()
    s=panel.bridge.session
    assert "fleet.deploy" not in s.catalog()
    assert "infer" in s.catalog()
    key=s.approve("infer",dict(ids=[1,3],max_new_tokens=5),["steps"],count=3,
                  alternatives=[{"ids":[1,7]}])
    for invalid in ({"ids":[True,7]}, {"model":"unknown"}, {"ids":[7]}):
        with pytest.raises(PermissionError):
            s.call("submit",dict(plan=key,variation=invalid))
    assert s.call("permissions",{})["limits"]["runs"]==3
    j=s.call("submit",dict(plan=key,variation={"ids":[1,7]}))["job"]
    w=panel.window
    wait(lambda:w.seen.get(j) in TERMINAL)
    assert w.project.jobs[j]["memory"]==512<<20
    assert w.project.jobs[j]["params"]["ids"]==[1,7]
    assert s.call("status",dict(job=j))["state"]=="succeeded"
    denied=s.approve("figure_from_result",dict(job="$job",field="generated"),["layers"])
    with pytest.raises(PermissionError):
        s.call("submit",dict(plan=denied,job=j))
    opts=dict(job="$job",field="steps",path=["*","logits"],clusters=2,
              annotations=[dict(id=1,text="Second prediction")])
    chart=s.approve("figure_from_result",opts,["layers","provenance"])
    f=s.call("submit",dict(plan=chart,job=j))["job"]
    wait(lambda:w.seen.get(f) in TERMINAL)
    data=w.project.result(f)
    assert data["provenance"]["sha256"]==w.project.jobs[j]["sha256"]
    assert data["layers"][0]["vectors"]==[r["logits"] for r in w.project.result(j)["steps"]]
    assert data["annotations"]==opts["annotations"]
    cfg=dict(job="$job",settings=dict(color="cluster",select=[1],rows=True),capture=True)
    capture=s.approve("studio_view",cfg,["png","view"])
    image=s.call("submit",dict(plan=capture,job=f))["job"]
    assert base64.b64decode(s.call("read",dict(job=image,field="png",limit=65536))["value"]).startswith(b"\x89PNG")
    assert s.call("read",dict(job=image,field="view"))["value"]["select"]==[1]
    with pytest.raises(PermissionError):
        s.call("submit",dict(plan=key))
    assert s.call("permissions",{})["limits"]["runs"]==0
    assert any(e["id"]==f for e in s.call("audit",{})["events"])
    panel.stop()
    with pytest.raises(PermissionError):
        s.call("read",dict(job=f,field="layers"))


def test_budget_download_cannot_be_increased_by_caller(panel, tmp_path, monkeypatch):
    from deeptrainer.common import digest
    monkeypatch.setenv("DEEPTRAINER_LIBRARY",str(tmp_path))
    manifest=dict(schema="DEEPTRAINER.library/1",repo="test/model",revision="a"*40,
                  files=[dict(bytes=2<<20)],bytes=2<<20)
    key=digest(manifest)
    (tmp_path/"plans").mkdir()
    (tmp_path/"plans"/(key+".json")).write_text(json.dumps(manifest))
    panel.stop()
    panel.downloads.setValue(1)
    panel.start()
    s=panel.bridge.session
    with pytest.raises(ValueError,match="budget"):
        s.approve("library_download",{"plan":key})
    with pytest.raises(ValueError):
        s.approve("library_inventory",{"root":str(tmp_path)})
    with pytest.raises(ValueError):
        s.approve("fleet.infer",{},alternatives=[dict(endpoints=[])])
    assert s.call("permissions",{})["limits"]["download_bytes"]==1<<20
