"""Offline end-to-end exercise, invoked explicitly by --verify NEW_DIRECTORY [MODEL]."""
import json
from pathlib import Path
import platform
import sys
import time
import traceback
import tempfile
from threading import Thread
from contextlib import ExitStack

from .common import VERSION, atomic_json, fixture
from .workspace import Project, TERMINAL


def exercise(app, folder, model=None):
    from .desktop import Window
    from .store import store_profile
    from .sdk import Client, GrantSession
    from PySide6 import __version__ as qt

    folder.mkdir(parents=True, exist_ok=False)
    project = Project.create(folder/"Étude 01.deeptrainer", "Local research")
    evidence = dict(schema="DEEPTRAINER.exercise/1", version=VERSION, platform=platform.platform(),
                    packaged=bool(getattr(sys, "frozen", False)), python=platform.python_version(),
                    qt=qt, plugin=app.platformName(), checks=[], attempts=[], complete=False)
    output = folder/"exercise.json"
    window = None

    def check(label, condition, value):
        evidence["checks"].append(dict(check=label, passed=bool(condition), observed=value))
        atomic_json(output, evidence)
        if not condition:
            raise ValueError(f"Check failed: {label}")

    def poll(predicate, timeout=90):
        end = time.monotonic() + timeout
        while not predicate():
            app.processEvents()
            time.sleep(.01)
            if time.monotonic() >= end:
                raise TimeoutError(window.status.text())

    def run(op, settings=None, pause=False):
        window.configure(op)
        if window.operation.currentData() != op:
            raise ValueError(f"Missing operation {op}")
        if settings is not None:
            window.set_params(op,settings)
        jid = window.run()
        if not jid:
            raise ValueError(f"{op}: {window.status.text()}")
        if pause:
            poll(lambda:window.seen.get(jid) in TERMINAL | {"paused"})
            check("live breakpoint", project.jobs[jid]["state"] == "paused",project.jobs[jid].get("frame"))
            window.resume()
        poll(lambda:window.seen.get(jid) in TERMINAL)
        job = project.jobs[jid]
        evidence["attempts"].append({k:job.get(k) for k in ("id","operation","digest","state","sha256","error")})
        if job["state"] != "succeeded":
            raise ValueError(f"{op}: {job['error']}")
        return project.result(jid), project.work(jid)

    try:
        window = Window(project)
        window.show()
        poll(lambda:bool(window.info))
        hello = project.hello
        from .native import core,runtime
        check("Native desktop and worker core",hello.get("native")==runtime() and
              core.legal_cuts([1],2) and not core.legal_cuts([1,1],2),runtime())
        check("worker registry",not hello["unavailable"],{"missing":hello["unavailable"],"operations":len(hello["groups"])})
        imported, root = run("create_tiny")
        check("P1 split TINY", imported["parameters"]==1448 and imported["bytes"]==5792 and
              imported["aliases"]=={"output":"tokens"},imported["revision"])
        result, _ = run("infer",{"ids":[1,3,7],"model":str(root/"TINY")})
        expected = fixture("TINY")["expected_float64"]["logits"]
        errors = [(abs(x-y),i,j) for i,(a,b) in enumerate(zip(result["logits"],expected,strict=True))
                  for j,(x,y) in enumerate(zip(a,b,strict=True))]
        check("P1 FP32 logits", len(errors)==48 and max(errors)[0] <= 1e-5,max(errors))
        if store_profile():
            evidence["store"] = store_profile()
            inventory, _ = run("library_inventory", dict(root=str(root / "TINY"), verify=True))
            checked = [item["name"] for item in inventory["models"] if item["status"] == "headers valid"]
            check("Store model library", "model.safetensors.index.json" in checked
                  and len(checked) == 3 and not inventory["truncated"], checked)
        profile,_ = run("profile_forward")
        check("P1 profile",bool(profile),list(profile))
        traced, _ = run("debug",{"model":str(root/"TINY"),"ids":[1,3,7],"max_new_tokens":1,
                    "breakpoints":[{"hook":"blocks.0.output","position":2}],
                    "capture":[{"hook":"blocks.0.attention","heads":[0],"positions":[1,2]}]},True)
        check("P2 capture",traced["trace"]["frames"] == 1,traced["trace"])
        routed,_ = run("route")
        margins = [routed["recipient"]["margin"],routed["patched"]["margin"]]+[
            routed["controls"][k]["eval"]["margin"] for k in ("identity","other_head","reverse")]
        check("P2 ROUTE",margins==[-4,4,-4,-4,-4],margins)
        sweep = hello["examples"]["experiment"]
        partial, start = run("experiment",dict(sweep,run_limit=5))
        full,_ = run("experiment",dict(sweep,resume=str(start/"ledger.json")))
        replayed,_ = run("replay_experiment")
        check("P2 sweep resume and replay",partial["pending_primary"]==7 and full["primary_attempts"]==12
              and replayed["matched"], [partial["pending_primary"],full["attempts"],replayed["matched"]])
        series,_ = run("timeline")
        check("P2 missing checkpoint",series["unknown"]==[30],series["crossings"])
        variant, export = run("export_variant",{"model":"","edits":[{"action":"untie_output"}]})
        edited = str(export/"variant")
        check("P3 edited model",variant["validated"] and (export/"variant/model.safetensors").exists(),variant["sha256"])
        settings = dict(hello["examples"]["train"],model=edited)
        trained,whole = run("train",settings)
        half,first = run("train",dict(settings,max_steps=4))
        resumed,second = run("train",dict(settings,resume=str(first/half["checkpoint"])))
        losses = [v["history"][-1]["loss"] for v in (trained,resumed)]
        # S14-T05 uses the TINY CPU FP32 profile, including the untied output.
        # Compare each parameter independently so a matching aggregate loss
        # cannot conceal a divergent checkpoint.
        from safetensors.numpy import load_file
        from .formats import drift
        reference, actual = [load_file(str(path/"revision"/"model.safetensors")) for path in (whole,second)]
        if actual.keys() != reference.keys():
            raise ValueError("Resume changed the parameter set")
        deltas = {name:drift(actual[name],ref,1e-5,1e-5) for name,ref in reference.items()}
        delta = drift([losses[1]],[losses[0]],1e-5,1e-5)
        count = sum(t.size for t in actual.values())
        check("P3 resume",delta["validated"] and all(v["validated"] for v in deltas.values())
              and count==1576 and resumed["step"]==8,
              dict(losses=losses, loss_difference=delta, elements=count,weights=deltas))
        check("P3 reimport",Client(project).run("import_model",{"model":str(second/"revision")})["parameters"]==1576,1576)
        denied = False
        try:
            GrantSession(project,"offline").call("submit",{"plan":"train"})
        except PermissionError:
            denied = True
        check("P3 disallowed MCP operation",denied,denied)
        profiles,_ = run("capabilities")
        evidence["profiles"] = profiles
        device = "mps" if sys.platform=="darwin" else "cuda"
        if device in profiles["devices"]:
            parity,_ = run("device_parity",{"backend":device})
            check("P3 "+device,parity["golden"]["validated"],parity["golden"])
        pca,_ = run("fit_pca")
        check("P4 covariance",pca["covariance"]==[[4,0],[0,1]],pca["covariance"])
        redundant,_ = run("analyze_redundancy")
        check("P4 redundancy",redundant["has_redundancy"],redundant["compensating_pairs"])
        run("export_circuit")
        replay,_ = run("replay_circuit")
        check("P4 circuit replay",replay["validated"],replay["max_abs_error"])
        run("export_report")
        report,_ = run("replay_report")
        check("P4 null report",report["replay_status"]=="verified" and report["null_result_preserved"],
              [report["replay_status"],report["complete_claim_count"]])
        if model:
            run("import_model",{"model":model})
            channel,_ = run("channel")
            study,_ = run("context_retention_study")
            check("P2 CHANNEL and P4 measured context",len(channel["observations"])==2 and
                  study["evaluation"].startswith("local Pythia"),[channel["delta"],study["evaluation"]])
        # Drive the same controls a user sees, including the second, intervened forward pass.
        if not model:
            run("import_model",{"model":""})
        window.explore_action.trigger()
        explorer = window.explorer
        explorer.stage.setCurrentIndex(5 if model else 1)
        explorer.head.setCurrentIndex(2 if model else 1)
        explorer.buttons.button(1).click()
        poll(lambda:window.visual_job is None)
        baseline = explorer.data
        check("Visual prompt",baseline and baseline["revision"]==window.info["revision"] and
              len(baseline["layers"])==window.info["config"]["layers"],window.status.text())
        explorer.turn_off.click()
        poll(lambda:window.visual_job is None)
        row = explorer.data["predictions"][-1]
        check("Head intervention",row["ablated_p"] is not None and
              row["top"]==baseline["predictions"][-1]["top"],
              [explorer.data["ablate"],row["top"][0]["p"],row["ablated_p"]])
        for i,name in enumerate(explorer.modes):
            explorer.buttons.button(i).click()
            app.processEvents()
            image = window.grab()
            hits = explorer.chart.hits if i else explorer.scene.hits
            check("Explorer "+name,explorer.isVisible() and hits and image.save(str(folder/(name+".png"))),len(hits))
        window.open_planner()
        planner = window.planner
        planner.compare.click()
        poll(lambda:planner.controls.isEnabled())
        check("Placement comparison",planner.report and len(planner.report["candidates"])==4,
              planner.report["recommended"] if planner.report else planner.hint.text())
        planner.grid.selectRow(3)
        app.processEvents()
        planner.grab().save(str(folder/"split.png"))
        planner.export.click()
        poll(lambda:planner.controls.isEnabled())
        check("Stage export",planner.manifest and Path(planner.manifest).is_file(),planner.hint.text())
        planner.pair.click()
        controller = window.fleet
        from PySide6.QtCore import QSettings
        controller.settings = QSettings(str(folder/"exercise.ini"),QSettings.Format.IniFormat)
        from .host import ClientHost,Server
        with ExitStack() as stack:
            # Isolate this exercise from saved computer profiles and never contact a saved address.
            controller.clients.setRowCount(0)
            for i in range(2):
                private = stack.enter_context(tempfile.TemporaryDirectory(dir=folder))
                host = ClientHost(private,2<<30,4<<30)
                server = stack.enter_context(Server(host,"127.0.0.1",0))
                Thread(target=server.serve_forever,args=(.05,),daemon=True).start()
                stack.callback(server.shutdown)
                controller.add_client(f"https://127.0.0.1:{server.server_port}",host.fingerprint,host.token)
            def action(button):
                button.click()
                poll(lambda:not controller.busy)
                controller.monitor.setChecked(False)
            def statuses():
                return [controller.status_table.item(i,1).text() if controller.status_table.item(i,1) else "" for i in range(2)]
            action(controller.deploy)
            check("Paired HTTPS deployment",statuses()==["Serving"]*2,controller.summary.text())
            controller.ids.setText(explorer.prompt.text())
            action(controller.infer)
            expected_id = baseline["predictions"][-1]["top"][0]["id"]
            check("Network prediction",f"Generated IDs   {expected_id}    /" in controller.generated.text()
                  and all(controller.status_table.item(i,4).text()=="1" for i in range(2)),
                  [controller.generated.text(),controller.summary.text()])
            controller.grab().save(str(folder/"network.png"))
            controller.tool("placement")
            layout = next(iter(controller.dialogs))
            if model:
                layout.model.setText(str(model))
            layout.repeats.setValue(2)
            layout.run.click()
            poll(lambda:layout.job is None)
            active = (layout.report or {}).get("active") or {}
            check("Measure deployed stages",active.get("runs")==2 and active["mismatches"]==0,
                  [active.get("p50_ms"),layout.status.text()])
            layout.grab().save(str(folder/"placement.png"))
            layout.close()
            controller.tool("report")
            costs = next(iter(controller.dialogs))
            poll(lambda:bool(costs._results))
            check("Cost comparison",costs._results[0].feasible,costs._results[0].latency_ms)
            costs.grab().save(str(folder/"economics.png"))
            costs.close()
            from . import fleet
            controller.recovery.setChecked(True)
            poll(lambda:not controller.busy)
            fleet._request(controller._endpoints()[1],"POST","/v1/unload",data=dict(deployment=controller.deployment))
            controller.start("refresh",automatic=True)
            poll(lambda:not controller.busy)
            check("Restore idle stage",statuses()==["Serving"]*2 and controller.action=="recover",statuses())
            controller.monitor.setChecked(False)
            action(controller.unload)
            check("Network unload",statuses()==["Idle"]*2,statuses())
            controller.tool("moe")
            experts = next(iter(controller.dialogs))
            experts.run(True)
            poll(lambda:not experts.timer.isActive())
            live = ((experts.report or {}).get("live") or {})
            observed = live.get("optimized",{})
            check("Exact remote experts",observed.get("matched")==24 and observed["same_routes"]
                  and observed["tensor_bytes"]<live["baseline"]["tensor_bytes"],
                  [observed.get("matched"),observed.get("tensor_bytes"),observed.get("max_tv")])
            experts.close()
        # Exercise both the embedded image reader and native PyTorch operations in the bundle.
        lab=window.open_jepa()
        for family in ("ijepa","vjepa2"):
            inputs=[]
            if family=="ijepa":
                inputs=[str(folder/"placement.png")]
            lab.configure(dict(family=family,images=inputs))
            lab.run.click()
            jid=lab.jid
            poll(lambda:lab.jid is None)
            if not jid or project.jobs[jid]["state"]!="succeeded":
                raise ValueError(lab.status.text())
            data=project.result(jid)
            lab.set_view(mode="prediction_error" if family=="vjepa2" else "rollout",
                         frame=data["grid"][0]-1)
            png=lab.capture()
            check(f"{family} patch study", len(png)>2048 and data["demo"] and
                  len(data["layers"])>1 and len(data["cka"])==len(data["layers"]) and
                  (data["mean_error"] is not None)==(family=="vjepa2"),
                  [data["grid"],len(data["masked"]),data["mean_error"]])
            (folder/(family+".png")).write_bytes(png)
        panel=window.open_research()
        panel.start_btn.click()
        session=panel.bridge.session
        operations=session.call("catalog",{})["operations"]
        if store_profile():
            from concurrent.futures import ThreadPoolExecutor
            from http.client import HTTPConnection

            def connect(bridge):
                headers = {"Authorization": "Bearer " + bridge.token, "Content-Type": "application/json"}

                def request(method, **params):
                    conn = HTTPConnection("127.0.0.1", bridge.server_port, timeout=15)
                    try:
                        payload = dict(jsonrpc="2.0", id=1, method=method, params=params)
                        conn.request("POST", "/mcp", json.dumps(payload), headers)
                        response = conn.getresponse()
                        if response.status != 200:
                            raise RuntimeError(f"MCP {method} returned {response.status}")
                        return json.loads(response.read())["result"]
                    finally:
                        conn.close()

                protocol = request("initialize", protocolVersion="2025-11-25")["protocolVersion"]
                catalog = request("tools/call", name="catalog", arguments={})["structuredContent"]
                return protocol, set(catalog["operations"])

            with ThreadPoolExecutor(1) as pool:
                client = pool.submit(connect, panel.bridge)
                poll(client.done, timeout=35)
                protocol, offered = client.result()
            check("Store MCP connection", protocol == "2025-11-25" and offered == set(operations)
                  and "library_inventory" in offered and not any(op.startswith("installer.") for op in offered),
                  dict(protocol=protocol, operations=len(offered)))
        check("MCP desktop coverage", set(hello["groups"])<=set(operations) and
              all(name in operations for name in ("jepa_view","view_capture","placement.solve","experts.study")),
              dict(total=len(operations),workers=len(hello["groups"])))
        handle=session.approve("examine",dict(job=jid),["mean_error"])
        session.call("submit",dict(plan=handle))
        graph=session.approve("observatory",dict(job="$job"),["runs"])
        action=session.call("submit",dict(plan=graph,job=jid))
        study=session.call("read",dict(job=action["job"],field="runs"))["value"]
        check("Scoped run comparison",len(study)==1 and study[0]["id"]==jid and
              len(study[0]["series"]["effective_rank"])==len(data["layers"]),len(study))
        from .studio import TOOLS
        import base64
        controls = session.call("catalog",dict(operation="studio_view"))["controls"]
        for op,(title,_) in TOOLS.items():
            dialog = window.open_studio(op)
            dialog.configure({})
            if op=="cloud":
                dialog.fill("method","umap")
            if op=="device_trace":
                dialog.fill("source","pipeline")
            dialog.run.click()
            run_id = dialog.jid
            if not run_id:
                raise ValueError(f"{op} launch failed. {dialog.status.text()}")
            poll(lambda:window.seen.get(run_id) in TERMINAL)
            if project.jobs[run_id]["state"]!="succeeded" or dialog.displayed_job!=run_id:
                raise ValueError(f"{op} display failed. {dialog.status.text()} {window.status.text()}")
            handle = session.approve("examine",dict(job=run_id),["schema"])
            session.call("submit",dict(plan=handle))
            permission = session.approve("studio_view",dict(job="$job",settings=controls[op],capture=True),["view","png"])
            figure = session.call("submit",dict(plan=permission,job=run_id))["job"]
            state = session.call("read",dict(job=figure,field="view"))["value"]
            page = session.call("read",dict(job=figure,field="png",limit=65536))
            encoded = page["value"]
            while len(encoded)<page["total"]:
                encoded += session.call("read",dict(job=figure,field="png",offset=len(encoded),limit=65536))["value"]
            png = base64.b64decode(encoded,validate=True)
            check(title, state and png.startswith(b"\x89PNG") and len(png)>2048,
                  dict(figure_bytes=len(png),schema=dialog.data["schema"],job=run_id))
            (folder/(op+".png")).write_bytes(png)
            dialog.close()
        from .integration_ui import ACTIONS
        import os
        check("Model Lab catalog",set(ACTIONS) | {"lab_view"} <= set(operations),len(ACTIONS))
        lab = window.open_lab()

        def instrument(name, **params):
            lab.configure(name,params)
            lab.run.click()
            run_id = lab.jid
            if not run_id:
                raise ValueError(lab.status.text())
            poll(lambda:window.seen.get(run_id) in TERMINAL,180)
            if project.jobs[run_id]["state"]!="succeeded" or not lab.result or lab.result.jid!=run_id:
                raise ValueError(f"{name} failed. {lab.status.text()} {window.status.text()}")
            return run_id,lab.result.data

        graph_id,arch = instrument("graph_inspect",model="",measurements={"group:blocks.0":1.75})
        grant = session.approve("examine",dict(job=graph_id),["revision"])
        session.call("submit",dict(plan=grant))
        settings = dict(group="group:blocks",selected="group:blocks.0",metric="measurement")
        grant = session.approve("lab_view",dict(job="$job",settings=settings,capture=True),["view","png"])
        rendered = session.call("submit",dict(plan=grant,job=graph_id))["job"]
        state = session.call("read",dict(job=rendered,field="view"))["value"]
        png = base64.b64decode(session.jobs[rendered]["result"]["png"],validate=True)
        check("3D group and overlay",state["nodes"][0]["measurement"]==1.75 and
              arch["parameters"]==1448 and png.startswith(b"\x89PNG"),len(png))
        (folder/"architecture.png").write_bytes(png)
        one,observed = instrument("feature_study",model="")
        check("Measured patch and control",observed["features"][0]["effect"]!=0 and
              observed["identity_error"]<1e-5,observed["features"][0])
        two,plans = instrument("separation_study",model="")
        check("Functional and exact layouts",plans["selected"] and len(plans["candidates"])>=3,
              plans["selected"])
        _,study = instrument("study_export",jobs=[one,two])
        _,validation = instrument("study_verify",bundle=study["bundle"])
        check("Study integrity",validation["valid"],study["bundle_digest"])
        if os.getenv("DEEPTRAINER_RESEARCH_PYTHON"):
            for backend in ("transformer_lens","nnsight"):
                _,external = instrument("feature_study",model="",backend=backend)
                check(backend+" controlled trial",external["trials"]==observed["trials"],external["version"])
            if model:
                _,generation = instrument("framework_generate",model=str(model),prompt="Hello",max_new_tokens=3)
                check("Local Transformers",len(generation["generated_ids"])==3,generation["generated_ids"])
        lab.close()
        panel.stop()
        check("MCP revocation",not session.active() and panel.bridge is None,session.active())
        window.close()
        reopened = Project.open(project.root)
        try:
            check("offline reopen", reopened.result(evidence["attempts"][1]["id"])["logits"]==result["logits"],len(reopened.jobs))
        finally:
            reopened.close()
        evidence["complete"] = True
    except Exception:
        evidence["error"] = traceback.format_exc()
    finally:
        if window and not project.closed:
            window.close()
        project.close()
        atomic_json(output,evidence)
    return 0 if evidence["complete"] else 1
