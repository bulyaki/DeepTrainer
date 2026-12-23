from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from pathlib import Path
import threading
from types import SimpleNamespace

import pytest

from deeptrainer import studies
from deeptrainer.common import atomic_json, canonical, digest, file_sha
from deeptrainer.workspace import Project, identifier, now


def context(project):
    work = project.root / "runs" / identifier() / "assets"
    work.mkdir(parents=True)
    return SimpleNamespace(work=work, memory=1 << 28, disk=1 << 28, check=lambda: None,
                           progress=lambda *_: None)


def commit(project, operation, params, result):
    jid = identifier()
    job = dict(id=jid, attempt=identifier(), created=now(), operation=operation, params=params,
               digest=digest(dict(operation=operation, params=params)), epoch=identifier(), events=[])
    project.jobs[jid] = job
    project._record(job, "queued")
    project._record(job, "running", message="PrivateName")
    path = project.work(jid) / "result.json"
    atomic_json(path, result)
    project._record(job, "succeeded", result=result, sha256=file_sha(path))
    return jid


@pytest.fixture
def runs(tmp_path):
    project = Project.create(tmp_path / "Portable study", "PrivateName")
    params = dict(seed=7, temperature=.1, prompt="PrivateName", secret="PrivateName",
                  arbitrary=81818181, nested=dict(password="PrivateName"))
    first = commit(project, "infer", params, dict(revision="a"*64, prompt="PrivateName",
                   metrics=dict(quality=.75, latency=dict(value=10, unit="ms"), loss=2.),
                   private=dict(secret=81818181), raw=[81818181]))
    second = commit(project, "infer", dict(params, seed=8), dict(
        metrics=dict(quality=.95, latency=dict(value=1, unit="s"), memory=1024)))
    (project.work(first) / "PrivateName.json").write_text("PrivateName", encoding="utf-8")
    try:
        yield project, [first, second]
    finally:
        project.close()


def submit(project, operation, **params):
    job = project.wait(project.submit(operation, params))
    assert job["state"] == "succeeded", job["error"]
    return project.result(job["id"])


def test_comparison_units_redaction_and_changed_sources(runs):
    project, jobs = runs
    ctx = context(project)
    result = studies.study_compare(dict(jobs=jobs), ctx)
    rows = {r["name"]: r for r in result["metrics"] if r["job"] == jobs[1]}
    assert rows["quality"]["delta"] == pytest.approx(.20)
    assert rows["latency"]["delta"] is None and result["unit_mismatches"]
    assert rows["loss"]["value"] is None and result["missing"]
    assert result["jobs"][0]["revision"] == "a"*64
    assert result["jobs"][0]["seeds"] == [7]
    assert b"PrivateName" not in canonical(result) and b"81818181" not in canonical(result)
    assert studies.study_compare(dict(jobs=jobs, metrics=["quality"]), ctx)["metrics"][1] == rows["quality"]
    with pytest.raises(ValueError):
        studies.study_compare(dict(jobs=["../other"]), ctx)
    with pytest.raises(ValueError):
        studies.study_verify(dict(bundle=str(project.root)), ctx)
    path = project.work(jobs[0]).parent / "job.json"
    job = json.loads(path.read_bytes())
    job["params"]["seed"] = 15
    atomic_json(path, job)
    with pytest.raises(ValueError, match="digest"):
        studies.study_compare(dict(jobs=jobs), ctx)


def test_worker_export_reopen_detects_tampering_and_drift(runs):
    project, jobs = runs
    exported = submit(project, "study_export", jobs=jobs)
    folder = project.root / exported["bundle"]
    for path in folder.rglob("*"):
        if path.is_file():
            assert b"PrivateName" not in path.read_bytes() and b"81818181" not in path.read_bytes()
    manifest = json.loads((folder / "manifest.json").read_bytes())
    assert manifest["revisions"]["models"][jobs[0]] == "a"*64
    assert manifest["seeds"][jobs[1]] == [8]
    project.close()
    with_project = Project.open(project.root)
    try:
        result = submit(with_project, "study_verify", bundle=exported["bundle"])
        assert result["valid"] and not result["drift_detected"] and result["metrics"]
        atomic_json(with_project.work(jobs[1]) / "result.json", {})
        result = submit(with_project, "study_verify", bundle=exported["bundle"])
        assert result["valid"] and result["drift_detected"]
        with pytest.raises(ValueError, match="checksum"):
            studies.study_compare(dict(jobs=jobs), context(with_project))
        atomic_json(folder / "comparison.json", {})
        result = submit(with_project, "study_verify", bundle=exported["bundle"])
        assert not result["valid"] and "comparison.json" in result["failed_files"]
        assert "metrics" not in result
    finally:
        with_project.close()


def test_notebook_executes_in_jupyter(runs, tmp_path, monkeypatch):
    nbformat = pytest.importorskip("nbformat")
    NotebookClient = pytest.importorskip("nbclient").NotebookClient
    pytest.importorskip("ipykernel")
    for key in ("JUPYTER_RUNTIME_DIR", "JUPYTER_CONFIG_DIR", "IPYTHONDIR"):
        monkeypatch.setenv(key, str(tmp_path / key))
    project, jobs = runs
    exported = studies.study_export(dict(jobs=jobs), context(project))
    notebook = project.root / exported["notebook"]
    doc = nbformat.read(notebook, as_version=4)
    nbformat.validate(doc)
    for directory, mode in [(notebook.parent, "bundle_files"), (tmp_path, "embedded")]:
        actual = NotebookClient(doc, timeout=30, kernel_name="python3").execute(cwd=str(directory))
        text = "".join(o.get("text", "") for c in actual.cells for o in c.get("outputs", []))
        assert mode in text and "quality" in text and "0.95" in text and "job=2" in text


def test_otlp_local_preview_destination_binding_and_partial_success(runs, monkeypatch):
    project, jobs = runs
    received = []

    class Collector(BaseHTTPRequestHandler):
        def do_POST(self):
            assert self.path == "/v1/traces"
            received.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(b'{}' if len(received) == 1 else b'{"partialSuccess":{"rejectedSpans":"1"}}')

    with HTTPServer(("127.0.0.1", 0), Collector) as server:
        url = f"http://127.0.0.1:{server.server_port}/v1/traces"
        monkeypatch.setenv("DEEPTRAINER_OTLP_ENDPOINT", url)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            params = dict(jobs=jobs, backend="otlp")
            preview = studies.study_track(params, context(project))
            assert not preview["delivered"] and not received
            for extra in [dict(destination=url), dict(online=True, destination=url + "/elsewhere"),
                          dict(online=True), dict(headers={"Authorization": "Bearer PrivateName"})]:
                with pytest.raises(ValueError):
                    studies.study_track(dict(params, **extra), context(project))
            assert not received
            params.update(online=True, destination=url)
            sent = studies.study_track(params, context(project))
            assert sent["delivered"] and sent["accepted_spans"] == 6
            partial = studies.study_track(params, context(project))
            assert partial["partial_failure"] and not partial["ok"] and not partial["delivered"]
            assert partial["accepted_spans"] == 5
        finally:
            server.shutdown()
            thread.join()
    spans = received[0]["resourceSpans"][0]["scopeSpans"][0]["spans"]
    assert b"PrivateName" not in canonical(received)
    assert spans[0]["traceId"] == jobs[0]
    assert spans[1]["parentSpanId"] == spans[0]["spanId"]
    assert spans[1]["endTimeUnixNano"] == spans[2]["startTimeUnixNano"]


@pytest.mark.parametrize("backend", ["mlflow", "wandb"])
def test_real_offline_trackers(runs, backend, monkeypatch):
    pytest.importorskip(backend)
    project, jobs = runs
    ctx = context(project)
    monkeypatch.setenv("WANDB_MODE", "offline")
    result = studies.study_track(dict(jobs=jobs[:1], backend=backend), ctx)
    assert result["ok"] and result["mode"] == "offline", result
    run = result["runs"][0]
    assert run["metrics_logged"] == 3 and run["params_logged"] == 2 and run["artifacts_logged"] == 1
    if backend == "mlflow":
        monkeypatch.setenv("MLFLOW_ALLOW_FILE_STORE", "true")
        from mlflow.tracking import MlflowClient
        store = MlflowClient(tracking_uri=Path(result["destination"]).as_uri())
        data = store.get_run(run["run_id"]).data
        assert data.metrics["quality"] == .75 and data.params["seed"] == "7"
        assert len(store.list_artifacts(run["run_id"], "sanitized")) == 1
    else:
        offline = list(ctx.work.rglob(f"run-{run['run_id']}.wandb"))
        assert len(offline) == 1 and offline[0].stat().st_size > 0
        assert b"PrivateName" not in offline[0].read_bytes()
