"""DeepTrainer Python SDK and opt-in local MCP bridge.

Trusted Python callers own their project. A client of the stdio bridge can select
only pre-authorised, immutable local commands. To run a bridge, open a Project,
construct a GrantSession on that host, then call serve(session) explicitly.
"""
import copy
import json
import math
import queue
import sys
import threading
import time
import uuid
from pathlib import Path

from .common import VERSION, atomic_json, canonical, digest, guard
from .native import core

__version__ = VERSION
API_VERSION = "DEEPTRAINER.sdk/1.0"


def plan_id(operation, params):
    return digest({"operation": operation, "params": params})


class Client:
    """Same commands, identity function and journal as the native desktop."""
    def __init__(self, project):
        self.project = project

    @classmethod
    def open(cls, path):
        from .workspace import Project
        return cls(Project.open(path))

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.project.close()

    def submit(self, operation, params, key=None):
        return self.project.submit(operation, params, key=key)

    def status(self, job_id):
        self.project.poll()
        return copy.deepcopy(self.project.jobs[job_id])

    def cancel(self, job_id):
        self.project.cancel(job_id)

    def resume(self, job_id, mode="resume", **identity):
        self.project.resume(job_id, mode, **identity)

    def wait(self, job_id, timeout=60):
        return copy.deepcopy(self.project.wait(job_id, timeout=timeout))

    def run(self, operation, params, timeout=60):
        job = self.wait(self.submit(operation, params), timeout)
        if job["state"] != "succeeded":
            raise RuntimeError(job.get("error") or job["state"])
        return self.project.result(job["id"])

    def models(self):
        records = {}
        for jid, job in self.project.jobs.items():
            if job["operation"] in ("import_model", "create_tiny", "relink_model") and job["state"] == "succeeded":
                result = self.project.result(jid)
                records[result["revision"]] = {"job": jid, "config": result["config"],
                                               "capabilities": result["capabilities"]}
        return records

    def hooks(self, model=""):
        info = self.run("import_model", {"model": model})
        if not info["capabilities"].get("hooks"):
            return []
        from .debugger import inventory
        return sorted(inventory(info["config"]))

    def export(self, job_id, path):
        atomic_json(Path(path), self.project.result(job_id))


def _snapshot(value):
    data = canonical(value)
    guard(len(data), 1 << 20)
    return json.loads(data)


def _summary(result, fields):
    """Never coerce untrusted free text, nested values or arbitrary keys."""
    return {k: v for k, v in result.items() if k in fields and
            type(v) in (float, int) and math.isfinite(v)}


SUMMARY_FIELDS = frozenset({"parameters", "bytes", "margin", "delta", "score", "l2", "cosine", "accuracy",
                            "loss", "perplexity", "attempts", "failures", "primary_count", "control_count"})
LOCAL = frozenset(core.sdk_operations())
TOOLS = {"capabilities": (), "read": ("job",), "plan": ("plan",), "submit": ("plan",),
         "status": ("job",), "cancel": ("job",)}


class GrantSession:
    """A host-created grant tied to one client, one project and one stdio connection.

    Plans are supplied by the approving host, never taken from an MCP request.
    The host chooses exact model paths, training limits and total CPU trials.
    A new session is a new grant. There is no remote grant or renewal method.
    """
    def __init__(self, project, client, *, results=(), plans=(), trials=0, seconds=300,
                 fields=("parameters", "bytes", "margin", "delta", "score"), allow_cancel=False,
                 audit_path=None):
        if not client or not isinstance(client, str) or not project.id:
            raise ValueError("Missing client or project ID")
        if type(trials) is not int or not 0 <= trials < 2**64 or not 0 < seconds <= 86400:
            raise ValueError("Invalid grant bounds")
        self._project = project
        self._project_id = project.id
        self._client = digest(client)
        self.id = uuid.uuid4().hex
        self._remaining = trials
        self._deadline = time.monotonic() + seconds
        self._fields = frozenset(fields)
        self._read = frozenset(results)
        if not self._fields <= SUMMARY_FIELDS or not self._read <= project.jobs.keys():
            raise ValueError("Unknown field or result")
        self._cancel = allow_cancel
        self._own = set()
        self._plans = {}
        self._limits = {k: project.manifest[k] for k in ("memory", "disk")}
        for operation, params in plans:
            args = _snapshot(params)
            if not isinstance(operation, str) or not isinstance(args, dict):
                raise ValueError("Only named local CPU commands may be approved")
            units = core.sdk_units(operation, args)
            self._plans[plan_id(operation, args)] = (operation, args, units)
        self._lock = threading.RLock()
        self._audit_path = Path(audit_path) if audit_path else None
        if self._audit_path and self._audit_path.exists():
            raise FileExistsError("Choose a fresh path for this session audit")
        self._audit = []
        self._revoked = False

    @property
    def audit(self):
        return copy.deepcopy(self._audit)

    def revoke(self):
        with self._lock:
            self._revoked = True

    def _record(self, action, outcome, plan=None, job=None, cost=0, redacted=True):
        self._audit.append({"time": time.time(), "origin": self._client, "grant": self.id,
                            "project": self._project_id, "action": action, "plan": plan, "artifact": job,
                            "cost": cost, "outcome": outcome, "redacted": redacted})
        if self._audit_path:
            atomic_json(self._audit_path, self._audit)

    def _active(self):
        return core.grant_active(self._revoked, time.monotonic(), self._deadline,
                                 self._project.id == self._project_id, self._project.closed,
                                 all(self._project.manifest[k] == v for k, v in self._limits.items()))

    def capabilities(self):
        if not self._active():
            raise PermissionError("Inactive grant")
        names = ["capabilities"]
        if self._read or self._own:
            names.append("read")
        if self._plans:
            names.extend(["plan", "submit", "status"])
            if self._cancel:
                names.append("cancel")
        return {"tools": names, "plans": list(self._plans), "read": sorted(self._read | self._own),
                "remaining": self._remaining, "limits": dict(self._limits), "fields": sorted(self._fields),
                "expires_in": max(0, self._deadline - time.monotonic()), "network": False, "paid": False}

    def call(self, name, args):
        with self._lock:
            approved = None
            job = None
            try:
                if (name not in self.capabilities()["tools"] or not isinstance(args, dict) or
                        set(args) != set(TOOLS[name]) or not all(isinstance(v, str) for v in args.values())):
                    raise PermissionError("Outside scope")
                if name == "capabilities":
                    response = self.capabilities()
                elif name in ("plan", "submit"):
                    if args["plan"] not in self._plans:
                        raise PermissionError("Plan not approved")
                    approved = args["plan"]
                    operation, params, units = self._plans[approved]
                    if name == "plan":
                        response = {"operation": operation, "digest": approved, "cpu_trials": units}
                    else:
                        self._remaining = core.sdk_consume(self._remaining, units,
                                                           plan_id(operation, params), approved)
                        self._record(name, "dispatch", approved)
                        job = self._project.submit(operation, copy.deepcopy(params))
                        self._own.add(job)
                        response = {"job": job, "plan": approved}
                else:
                    owned, readable = args["job"] in self._own, args["job"] in self._read
                    if not core.sdk_job(name, owned, readable, self._cancel):
                        raise PermissionError("Unknown job")
                    job = args["job"]
                    self._project.poll()
                    if name == "cancel":
                        self._project.cancel(job)
                    record = self._project.jobs[job]
                    approved = record["digest"]
                    response = {"job": job, "state": record["state"]}
                    if name == "read" and core.sdk_disclose(self._active(), owned, readable, record["state"]):
                        response["summary"] = _summary(self._project.result(job), self._fields)
                self._record(name, "ok", approved, job)
                return response
            except Exception as exc:
                self._record(name if name in TOOLS else "unknown", "refused", approved, job)
                raise PermissionError("Request refused or unavailable") from exc


class Assistant:
    """One explicit provider, exact numeric disclosure preview and bounded call count.

    The transport is supplied only by trusted Python code. It owns credentials.
    Reconfigure by creating a new assistant with a new grant.
    """
    def __init__(self, session, transport, *, provider, mode="local", calls=1, cost_per_call=0, budget=0):
        if (mode not in ("local", "hosted") or not callable(transport) or not provider or
                type(calls) is not int or calls <= 0 or not math.isfinite(cost_per_call)
                or not math.isfinite(budget) or cost_per_call < 0 or budget < 0):
            raise ValueError("Invalid provider grant")
        self._grant, self._transport = session, transport
        self._provider = digest([provider, mode])
        self._calls, self._price, self._budget = calls, cost_per_call, budget
        self._responses = {}

    def disconnect(self):
        with self._grant._lock:
            self._transport = None

    def preview(self, job, fields):
        record = self._grant.call("read", {"job": job})
        if not fields or not set(fields) <= record.get("summary", {}).keys():
            raise PermissionError("Select available numeric fields")
        outgoing = {k: record["summary"][k] for k in fields}
        return {"outgoing": outgoing, "digest": digest([self._provider, job, outgoing, self._price]),
                "cost": self._price}

    def send(self, job, fields, approved_digest):
        grant = self._grant
        with grant._lock:
            packet = self.preview(job, fields)
            if not isinstance(approved_digest, str):
                raise PermissionError("Disclosure not approved")
            self._calls = core.provider_dispatch(self._calls, bool(self._transport),
                                                 self._price <= self._budget, approved_digest, packet["digest"])
            self._budget -= self._price
            ref = uuid.uuid4().hex
            action = "provider/" + self._provider
            grant._record(action, "dispatch", approved_digest, job, self._price)
            try:
                answer = self._transport(packet["outgoing"])
                if not isinstance(answer, str):
                    raise ValueError("Expected narrative text")
            except Exception:
                grant._record(action, "failed", approved_digest, job)
                raise RuntimeError("Provider failed") from None
            self._responses[ref] = {"id": ref, "kind": "assistant narrative", "text": answer, "job": job}
            grant._record(action, "ok", approved_digest, job)
            return self.replay(ref)

    def replay(self, ref):
        return dict(self._responses[ref])


def _rpc(session, method, params):
    if method == "initialize":
        supported = ("2024-11-05", "2025-03-26", "2025-06-18", "2025-11-25")
        requested = params.get("protocolVersion")
        return {"protocolVersion": requested if requested in supported else supported[-1],
                "serverInfo": {"name": "DeepTrainer", "version": VERSION}, "capabilities": {"tools": {}}}
    if method == "ping":
        return {}
    if method == "tools/list":
        return {"tools": [{"name": name, "inputSchema": {"type": "object", "additionalProperties": False,
                           "properties": {k: {"type": "string"} for k in TOOLS[name]}, "required": list(TOOLS[name])}}
                          for name in session.capabilities()["tools"]]}
    if method == "tools/call":
        if not isinstance(params.get("name"), str) or not set(params) <= {"name", "arguments", "_meta"}:
            raise ValueError("Invalid tool call")
        result = session.call(params["name"], params.get("arguments", {}))
        return {"content": [{"type": "text", "text": json.dumps(result)}]}
    raise KeyError("Unknown method")


def serve(session, source=None, sink=None):
    """Serve one explicit, private MCP stdio connection. Never binds a port."""
    source = source if source is not None else sys.stdin
    sink = sink if sink is not None else sys.stdout
    lines = queue.Queue(maxsize=8)

    def receive():
        try:
            while line := source.readline(65537):
                lines.put(line)
                if len(line) > 65536:
                    break
        finally:
            lines.put(None)

    threading.Thread(target=receive, daemon=True).start()
    while True:
        session._project.poll()
        try:
            line = lines.get(timeout=.025)
        except queue.Empty:
            continue
        if line is None or len(line) > 65536:
            return
        response = {"jsonrpc": "2.0", "id": None}
        try:
            request = json.loads(line)
            if not isinstance(request, dict) or request["jsonrpc"] != "2.0":
                raise ValueError("Invalid request")
            if "id" not in request:
                continue  # notifications must not dispatch actions
            if type(request["id"]) not in (str, int):
                raise ValueError("Invalid id")
            response["id"] = request["id"]
            response["result"] = _rpc(session, request["method"], request.get("params", {}))
        except Exception:
            response["error"] = {"code": -32602, "message": "Unsupported, invalid or unauthorised request"}
        sink.write(json.dumps(response, allow_nan=False) + "\n")
        sink.flush()
