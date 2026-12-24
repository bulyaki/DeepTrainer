"""Portable, single-writer projects and the nonblocking host side of job control."""
from datetime import datetime, timezone
import json
import multiprocessing
from pathlib import Path
import re
import shutil
import time
import uuid

from filelock import FileLock, Timeout

from .common import VERSION, atomic_json, canonical, digest, file_sha, guard
from .worker import MAX_MESSAGE, PROTOCOL, negotiate, serve

TERMINAL = {"succeeded", "failed", "interrupted", "cancelled"}
# Project records use the DeepTrainer digest namespace and export schemas.
# Leave older journals untouched rather than mixing incompatible run identities.
SCHEMA = 2


def now():
    return datetime.now(timezone.utc).isoformat()


def identifier():
    return uuid.uuid4().hex


def owned(root, rel):
    path = root / rel
    if Path(rel).is_absolute() or ".." in Path(rel).parts or not path.resolve().is_relative_to(root):
        raise ValueError("invalid_bounds: asset outside project")
    return path


def read(path):
    return json.loads(path.read_bytes())


class Project:
    @classmethod
    def create(cls, path, title):
        root = Path(path).resolve()
        root.mkdir(parents=True, exist_ok=True)
        if any(root.iterdir()):
            raise FileExistsError("Choose a new or empty project folder")
        (root / "runs").mkdir()
        atomic_json(root / "project.json", dict(schema=SCHEMA, id=identifier(), title=title,
                    memory=2 << 30, disk=8 << 30, external={}, owned=["runs"], revision=0))
        return cls.open(root)

    @classmethod
    def open(cls, path):
        self = cls()
        self.root = root = Path(path).resolve()
        self.manifest = read(owned(root, "project.json"))
        self.id = self.manifest["id"]
        self.read_only = self.manifest.get("schema") != SCHEMA
        self.jobs, self.views = {}, {}
        self.worker = self.active = self.hello = self.pipe = self.lock = None
        self.reason = ""
        self.closed = False
        if self.read_only:
            self.reason = "Unsupported schema. Original preserved read-only."
            return self
        for ref in self.manifest["owned"]:
            owned(root, ref)
        self.lock = FileLock(str(owned(root, ".writer.lock")))
        try:
            self.lock.acquire(timeout=0)
        except Timeout:
            self.read_only = True
            self.reason = "Another session owns the write lease."
        try:
            ui = owned(root, "workspace.json")
            if ui.exists():
                self.views = read(ui)
            for entry in owned(root, "runs").glob("*/job.json"):
                job = read(owned(root, entry.relative_to(root)))
                if not re.fullmatch("[0-9a-f]{32}", job["id"]) or entry.parent.name != job["id"]:
                    raise ValueError("Invalid job reference")
                self.jobs[job["id"]] = job
            self.jobs = dict(sorted(self.jobs.items(), key=lambda pair: pair[1]["created"]))
            if not self.read_only:
                for job in self.jobs.values():
                    if job["state"] not in TERMINAL:
                        self._record(job, "interrupted", error="worker_loss: previous session ended")
            return self
        except BaseException:
            self.close()
            raise

    def writable(self):
        if self.closed or self.read_only:
            raise PermissionError(self.reason or "Project closed")

    def save(self, **changes):
        self.writable()
        if changes.keys() - {"title", "memory", "disk", "external"}:
            raise ValueError("Unknown or immutable project field")
        for key in ("memory", "disk"):
            if key in changes and (type(changes[key]) is not int or changes[key] <= 0):
                raise ValueError("Budget must be a positive integer")
        updated = dict(self.manifest, **changes, revision=self.manifest["revision"]+1)
        atomic_json(owned(self.root, "previous.json"), self.manifest)
        atomic_json(self.root / "project.json", updated)
        self.manifest = updated

    def restore_previous(self):
        """Swap the last two manifest revisions without touching immutable runs."""
        self.writable()
        previous = read(owned(self.root, "previous.json"))
        if previous["id"] != self.id or previous["schema"] != SCHEMA:
            raise ValueError("Backup belongs to a different project or schema")
        for ref in previous["owned"]:
            owned(self.root, ref)
        self.save(**{key:previous[key] for key in ("title", "disk", "memory", "external")})

    def save_view(self, name, data):
        self.writable()
        views = {**self.views, name: data}
        atomic_json(owned(self.root, "workspace.json"), views)
        self.views = views

    def work(self, job_id):
        if job_id not in self.jobs:
            raise KeyError("Unknown job")
        return owned(self.root, Path("runs") / job_id / "assets")

    def result(self, job_id):
        job = self.jobs[job_id]
        if job["state"] != "succeeded":
            raise ValueError("No committed result")
        path = owned(self.root, Path("runs") / job_id / "assets/result.json")
        if file_sha(path) != job["sha256"]:
            raise ValueError("changed_source: result integrity check failed")
        return read(path)

    def diagnostics(self):
        from .native import runtime
        return {"build": VERSION, "schema": self.manifest["schema"], "native": runtime(),
                "jobs": {state: sum(j["state"] == state for j in self.jobs.values())
                         for state in sorted(TERMINAL)}, "read_only": self.read_only}

    def clear_cache(self):
        self.writable()
        cache = owned(self.root, "cache")
        if cache.is_symlink():
            raise PermissionError("Cache cannot be a link")
        if cache.is_dir():
            shutil.rmtree(cache)

    def start(self):
        self.writable()
        if self.worker is not None:
            return
        mp = multiprocessing.get_context("spawn")
        self.pipe, child = mp.Pipe()
        self.worker = mp.Process(target=serve, args=(child,), daemon=True)
        self.worker.start()
        child.close()
        self.last = time.monotonic()
        self.hello = None

    def _record(self, job, state, **fields):
        if job.get("state") in TERMINAL:
            return
        event = dict(protocol=PROTOCOL, job=job["id"], attempt=job["attempt"],
                     epoch=job["epoch"], seq=len(job["events"])+1, type=state, timestamp=now(),
                     payload={k: v for k,v in fields.items() if k not in ("result", "frame")})
        next_job = dict(job, **fields, state=state, events=job["events"]+[event])
        if state in TERMINAL:
            next_job.pop("pause_id", None)
        atomic_json(owned(self.root, Path("runs") / job["id"] / "job.json"), next_job)
        job.update(next_job)

    def submit(self, operation, params, key=None, *, parent=None, memory_limit=None):
        self.writable()
        if not isinstance(params, dict):
            raise ValueError("Expected a JSON object")
        encoded = canonical(params)
        guard(len(encoded)+2048, MAX_MESSAGE)
        params = json.loads(encoded)
        identity = digest({"operation":operation, "params":params})
        if key is not None:
            for job in self.jobs.values():
                if key == job.get("key"):
                    if identity != job["digest"]:
                        raise ValueError("Idempotency key conflicts with existing request")
                    return job["id"]
        if operation == "cloud" and "provenance" in params:
            from .figures import from_result
            ref = params["provenance"]
            if not isinstance(ref,dict) or params.get("source")!="matrix":
                raise ValueError("Invalid figure source")
            source = from_result(self,ref["job"],ref["field"],ref["path"],{})
            if ref != source["provenance"] or digest(params.get("matrix")) != digest(source["matrix"]):
                raise ValueError("Figure data differs from the saved source")
            parent = ref["job"]
        if operation in ("infer", "debug"):
            from .inference import validate
            validate(params)
        if self.hello:
            negotiate(self.hello, operation)
        memory = self.manifest["memory"]
        if memory_limit is not None:
            if type(memory_limit) is not int or not 0 < memory_limit <= memory:
                raise ValueError("Invalid job memory limit")
            memory = memory_limit
        guard(params.get("bytes", 0) if operation == "delay" else len(encoded), memory)
        if not params.get("model") and operation in ("infer", "debug", "train", "profile"):
            guard(5792, memory)
        self.start()
        jid = identifier()
        job = dict(id=jid, attempt=identifier(), parent=parent, created=now(), operation=operation,
                   params=params, digest=identity, key=key, epoch=None, events=[], result=None,
                   error=None, memory=memory, disk=self.manifest["disk"], version=VERSION)
        self._record(job, "queued")
        self.jobs[jid] = job
        return jid

    def retry(self, jid):
        old = self.jobs[jid]
        if old["state"] not in TERMINAL:
            raise ValueError("Attempt is still active")
        return self.submit(old["operation"], old["params"], parent=jid)

    def _send(self, job, command, **data):
        payload = dict(command=command, epoch=job["epoch"], id=job["id"], **data)
        self.pipe.send_bytes(canonical(payload))

    def cancel(self, jid):
        self.writable()
        job = self.jobs[jid]
        if job["state"] in TERMINAL | {"cancelling"}:
            return
        self._record(job, "cancelling")
        if self.active == jid:
            self._send(job, "cancel")
        else:
            self._record(job, "cancelled")

    def resume(self, jid, mode="resume", *, epoch=None, pause_id=None):
        self.writable()
        job = self.jobs[jid]
        if (self.active != jid or job["state"] != "paused" or not self.hello or
                (epoch is not None and job["epoch"] != epoch) or
                (pause_id is not None and job["pause_id"] != pause_id)):
            raise ValueError("stale_event: select a live pause")
        self._send(job, "resume", mode=mode, pause_id=job["pause_id"])
        self._record(job, "running", pause_id=None)

    def _receive(self, event):
        state = event.pop("state")
        self.last = time.monotonic()
        if state == "hello":
            if event["protocol"][0] != PROTOCOL[0]:
                self._lost("unsupported_operation: protocol mismatch")
                return
            self.hello = event
        elif state != "heartbeat" and self.active and event.pop("id") == self.active:
            job = self.jobs[self.active]
            if event.pop("epoch") != job["epoch"]:
                return
            if state in TERMINAL:
                if state == "succeeded" and event["result"] is None:
                    event["result"] = {"file": "result.json", "bytes": event["size"],
                                       "sha256": event["sha256"]}
                self._record(job, state, **event)
                self.active = None
                if state == "succeeded" and job["operation"] in ("import_model", "relink_model"):
                    result = event["result"]
                    if result.get("revision") and result.get("model"):
                        external = dict(self.manifest["external"])
                        path = Path(result["model"]).resolve()
                        if not path.is_relative_to(self.root):
                            external[result["revision"]] = str(path)
                            self.save(external=external)
            elif job["state"] != "cancelling":
                if state == "progress":
                    job.update(event)
                else:
                    self._record(job, state, **event)

    def poll(self):
        if not self.worker:
            return
        try:
            for _ in range(64):
                if not self.pipe.poll():
                    break
                self._receive(json.loads(self.pipe.recv_bytes(MAX_MESSAGE)))
                if not self.worker:
                    return
            if not self.worker.is_alive() or time.monotonic() - self.last >= (4.5 if self.hello else 20):
                self._lost("worker_loss: heartbeat expired")
                return
            if self.hello and self.active is None:
                for job in self.jobs.values():
                    if job["state"] != "queued":
                        continue
                    try:
                        negotiate(self.hello, job["operation"])
                    except ValueError as exc:
                        self._record(job, "failed", error=str(exc))
                        continue
                    self.active = job["id"]
                    job["epoch"] = self.hello["epoch"]
                    self._send(job, "submit", operation=job["operation"], params=job["params"],
                               memory=job["memory"], disk=job["disk"], work=str(self.work(self.active)))
                    break
        except (EOFError, BrokenPipeError, ConnectionResetError):
            self._lost("worker_loss: execution process disconnected")

    def _lost(self, reason):
        self.reason = reason
        self._stop()
        self.active = None
        for job in self.jobs.values():
            if job["state"] not in TERMINAL:
                self._record(job, "interrupted", error=reason)

    def wait(self, jid, timeout=60):
        end = time.monotonic()+timeout
        while self.jobs[jid]["state"] not in TERMINAL:
            self.poll()
            if time.monotonic() > end:
                raise TimeoutError(jid)
            time.sleep(.01)
        return self.jobs[jid]

    def _stop(self):
        if self.worker:
            self.pipe.close()
            if self.worker.is_alive():
                self.worker.terminate()
            self.worker.join(.3)
            if self.worker.is_alive():
                self.worker.kill()
                self.worker.join(.3)
            self.worker = self.pipe = self.hello = None

    def close(self):
        try:
            if self.worker:
                self._lost("worker_loss: session closed")
        finally:
            if self.lock and self.lock.is_locked:
                self.lock.release()
            self.closed = True
