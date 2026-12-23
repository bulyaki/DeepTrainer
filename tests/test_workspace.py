import json
import os
from pathlib import Path
import subprocess
import sys
import time

import pytest

from deeptrainer.common import atomic_json
from deeptrainer.worker import negotiate
from deeptrainer.workspace import Project, TERMINAL


@pytest.fixture
def project(tmp_path):
    p = Project.create(tmp_path / "new", "Model")
    yield p
    p.close()


def until(p, condition, timeout=25):
    end = time.monotonic() + timeout
    while not condition():
        p.poll()
        assert time.monotonic() < end, (p.reason, p.hello, p.jobs)
        time.sleep(.01)


def test_S01_T01(project, tmp_path):
    other = Project.create(tmp_path / "other", "Model")
    assert other.id != project.id
    other.close()
    project.close()
    moved = project.root.rename(tmp_path / "é moved")
    opened = Project.open(moved)
    assert opened.id == project.id and (moved / opened.manifest["owned"][0]).is_dir()
    second = Project.open(moved)
    assert second.read_only
    with pytest.raises(PermissionError):
        second.save(title="conflict")
    second.close()
    opened.close()


def test_S01_T03(project):
    root = project.root
    project.close()
    for stage, title in (("before", "Model"), ("after", "updated")):
        script = """
import os, sys
from deeptrainer.workspace import Project
p = Project.open(sys.argv[1])
replace = os.replace
def interrupt(a,b):
    if b.name == 'project.json':
        if sys.argv[2] == 'after': replace(a,b)
        os._exit(37)
    replace(a,b)
os.replace = interrupt
p.save(title='updated')
"""
        assert subprocess.run([sys.executable, "-c", script, str(root), stage]).returncode == 37
        opened = Project.open(root)
        assert opened.manifest["title"] == title and opened.id == project.id
        opened.close()
    manifest = root / "project.json"
    atomic_json(manifest, {"schema": 99, "id": "future", "unknown": 1})
    before = {x.name: x.read_bytes() for x in root.iterdir() if x.is_file()}
    newer = Project.open(root)
    assert newer.read_only
    newer.close()
    assert before == {x.name: x.read_bytes() for x in root.iterdir() if x.is_file()}


def test_S01_T04(project):
    with pytest.raises(ValueError, match="protocol"):
        negotiate({"protocol": [2,0]}, "delay")
    assert not project.jobs
    jid = project.submit("delay", {"seconds": .02}, "unique")
    assert project.submit("delay", {"seconds": .02}, "unique") == jid
    with pytest.raises(ValueError, match="conflict"):
        project.submit("delay", {}, "unique")
    assert project.wait(jid)["state"] == "succeeded"
    with pytest.raises(ValueError, match="unsupported"):
        project.submit("unknown", {})
    with pytest.raises(ValueError, match="unsupported"):
        negotiate(project.hello, "delay", "cuda")


def test_S01_T05(project):
    jid = project.submit("delay", {"seconds": 30})
    until(project, lambda: project.jobs[jid]["state"] == "running")
    then = time.monotonic()
    project.cancel(jid)
    project.cancel(jid)
    assert project.wait(jid)["state"] == "cancelled"
    print("cooperative cancellation", time.monotonic() - then)
    assert time.monotonic() - then < 2
    project.close()
    session = Project.open(project.root)
    job = session.jobs[jid]
    assert job["state"] == "cancelled" and job["result"] is None
    assert len([e for e in job["events"] if e["type"] in TERMINAL]) == 1
    session.close()


def test_S01_T06(project):
    jid = project.submit("delay", {"seconds": .4})
    until(project, lambda: project.work(jid).exists())
    (project.work(jid) / "result.json").write_text("{")
    project.worker.kill()
    assert project.wait(jid)["state"] == "interrupted"
    with pytest.raises(ValueError, match="committed"):
        project.result(jid)
    retry = project.retry(jid)
    done = project.wait(retry)
    assert done["state"] == "succeeded" and done["parent"] == jid
    assert done["attempt"] != project.jobs[jid]["attempt"]


def test_S01_T07(project, tmp_path, monkeypatch):
    # Install a child-only Python audit hook before multiprocessing bootstrap.
    # Include a ready marker so a missing observer cannot count as zero requests.
    marker = tmp_path / "network.txt"
    (tmp_path/"sitecustomize.py").write_text("""
import os,sys
def audit(event,args):
    if event in ("socket.connect","socket.getaddrinfo","socket.sendto"):
        with open(os.environ["DEEPTRAINER_AUDIT"],"a") as file:
            file.write(event+"\\n")
sys.addaudithook(audit)
with open(os.environ["DEEPTRAINER_AUDIT"],"a") as file:
    file.write("ready\\n")
""")
    monkeypatch.setenv("DEEPTRAINER_AUDIT",str(marker))
    monkeypatch.setenv("PYTHONPATH",str(tmp_path)+os.pathsep+os.environ.get("PYTHONPATH",""))
    project.save(memory=1024)
    with pytest.raises(ValueError, match="resource_exhausted"):
        project.submit("infer", {"ids": [1,3,7]})
    assert not project.worker
    project.save(memory=128 << 20)
    jid = project.submit("infer", {"ids": [1,3,7]})
    job = project.wait(jid)
    assert job["state"] == "succeeded", job
    project.close()
    reopened = Project.open(project.root)
    assert len(reopened.result(jid)["logits"]) == 3
    assert set(marker.read_text().splitlines()) == {"ready"}
    reopened.close()


def test_S17_T05(project, tmp_path):
    external = tmp_path / "weights"
    external.write_bytes(b'external')
    project.save(external={"test":str(external)})
    project.save_view("personal", {"token":"secret", "prompt":"do not share"})
    cache = project.root / "cache"
    cache.mkdir()
    (cache / "weights").symlink_to(external)
    project.clear_cache()
    assert external.read_bytes() == b'external'
    bundle = json.dumps(project.diagnostics())
    assert all(word not in bundle for word in ["secret", "do not share", str(external)])


def test_S17_T06_offline_integrity(tmp_path):
    from deeptrainer.common import file_sha
    from scripts.verify_bundle import verify
    product = tmp_path/"DeepTrainer"
    product.mkdir()
    binary = product/"program"
    binary.write_bytes(b"original")
    manifest = tmp_path/"build.json"
    atomic_json(manifest,dict(product="DeepTrainer",version="0.8.1",source="fixture",verified_signature=False,
                              file_sha256={"program":file_sha(binary)}))
    sha = file_sha(manifest)
    with pytest.raises(ValueError,match="publisher"):
        verify(product,manifest,sha)
    assert verify(product,manifest,sha,developer=True)["files"]==1
    damaged = tmp_path/"staged"/"DeepTrainer"
    damaged.mkdir(parents=True)
    (damaged/"program").write_bytes(b"partial")
    with pytest.raises(ValueError,match="changed"):
        verify(damaged,manifest,sha,developer=True)
    assert binary.read_bytes()==b"original"


def test_S17_T02_restore_and_relink(project,tmp_path):
    from deeptrainer.models import write_tiny
    folder = write_tiny(tmp_path/"External modèle")
    original = project.manifest["memory"]
    project.save(memory=5000000)
    project.restore_previous()
    assert project.manifest["memory"]==original
    job = project.wait(project.submit("import_model",{"model":str(folder)}))
    rev = job["result"]["revision"]
    moved = folder.rename(tmp_path/"New location")
    linked = project.wait(project.submit("relink_model",{"model":str(moved),"revision":rev}))
    assert linked["state"]=="succeeded" and project.manifest["external"][rev]==str(moved)
    assert project.result(job["id"])["model"]==str(folder)
