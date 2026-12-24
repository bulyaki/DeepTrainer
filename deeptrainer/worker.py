"""One local execution process per writable workspace, one live attempt per process."""
import importlib
import json
import os
from pathlib import Path
import platform
import queue
import threading
import time
import uuid

from .common import VERSION, atomic_json, canonical, digest, file_sha, guard

MODULES = ("models", "graph", "tensors", "inference", "profiler", "debugger", "context",
           "interventions", "experiments", "comparison", "design", "migration", "training",
           "formats", "features", "circuits", "notebook", "insights", "split", "jepa",
           "cloud", "mechanisms", "device_trace", "jepa_train", "video_study", "action_world",
           "library", "repositories", "architecture_lab", "frameworks", "interpret_lab",
           "serving", "separation", "studies", "plugins")
PROTOCOL = [1, 0]
MAX_MESSAGE = 2 << 20


class Cancelled(Exception):
    pass


def delay(params, ctx):
    seconds = float(params.get("seconds", 30))
    started = time.monotonic()
    guard(params.get("bytes", 0), ctx.memory)
    while (elapsed := time.monotonic() - started) < seconds:
        ctx.progress(elapsed / seconds, "Waiting")
        time.sleep(.05)
    return {"elapsed": elapsed}


def registry():
    operations = {"delay": delay}
    examples, groups, unavailable = {}, {}, {}
    for name in MODULES:
        try:
            module = importlib.import_module("." + name, __package__)
        except ImportError as error:
            unavailable[name] = str(error)
            continue
        for op, fn in getattr(module, "OPERATIONS", {}).items():
            if op in operations:
                raise ValueError(f"Duplicate operation {op}")
            operations[op] = fn
            examples[op] = getattr(module, "EXAMPLES", {}).get(op, {})
            groups[op] = name
    return operations, examples, groups, unavailable


def negotiate(hello, operation, device="cpu", dtype="float32"):
    if hello["protocol"][0] != PROTOCOL[0]:
        raise ValueError("unsupported_operation: worker protocol mismatch")
    if operation not in hello["operations"]:
        raise ValueError(f"unsupported_operation: {operation}")
    if dtype not in hello["devices"].get(device, []):
        raise ValueError(f"unsupported_operation: {dtype} on {device}")
    return hello["limits"]


class Context:
    def __init__(self, request, output):
        self.work = Path(request["work"])
        self.memory, self.disk = request["memory"], request["disk"]
        self.job, self.epoch = request["id"], request["epoch"]
        self.cancelled = threading.Event()
        self.commands = queue.Queue(1)
        self.output = output
        self.last = 0
        self.pause_id = None

    def check(self):
        if self.cancelled.is_set():
            raise Cancelled()

    def emit(self, state, **data):
        message = {"id": self.job, "state": state, "epoch": self.epoch, **data}
        guard(len(canonical(message)), MAX_MESSAGE)
        while True:
            try:
                self.output.put(message, timeout=.05)
                return
            except queue.Full:
                self.check()

    def progress(self, fraction, message):
        self.check()
        now = time.monotonic()
        if now - self.last > .05 or fraction >= 1:
            self.emit("progress", fraction=float(fraction), message=str(message)[:500])
            self.last = now

    def pause(self, frame):
        self.check()
        self.pause_id = uuid.uuid4().hex
        self.emit("paused", frame=frame, pause_id=self.pause_id)
        while True:
            self.check()
            try:
                mode = self.commands.get(timeout=.03)
                self.pause_id = None
                return mode
            except queue.Empty:
                continue


def run_job(ctx, operation, params, name=None):
    try:
        ctx.check()
        ctx.work.mkdir(exist_ok=False)
        from .optional import run
        if params.get("model"):
            from .library_preferences import activate_for_model
            activate_for_model(params["model"])
        result = run(name, operation, params, ctx)
        ctx.check()
        data = canonical(result)
        used = sum(p.stat().st_size for p in ctx.work.rglob("*") if p.is_file())
        guard(len(data) + used, ctx.disk)
        guard(len(data), ctx.memory)
        atomic_json(ctx.work / "result.json", result)
        ctx.check()
        summary = None
        if len(data) > 512*1024 and isinstance(result,dict) and result.get("schema")=="DEEPTRAINER.jepa/1":
            summary = {k:result[k] for k in ("mean_error","final_rank","grid","parameters","revision")}
            summary["layers"] = [{k:r[k] for k in ("layer","effective_rank","cka_final","mean_drift")}
                                 for r in result["layers"]]
        ctx.emit("succeeded", sha256=file_sha(ctx.work / "result.json"),
                 size=len(data), result=result if len(data) <= 512 * 1024 else None,
                 **({"summary":summary} if summary is not None else {}))
    except Cancelled:
        ctx.emit("cancelled")
    except Exception as exc:
        if ctx.cancelled.is_set():
            ctx.emit("cancelled")
        else:
            ctx.emit("failed", error=f"{type(exc).__name__}: {str(exc)[:1500]}")


def serve(connection):
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false",
                      OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    epoch = uuid.uuid4().hex
    operations, examples, groups, unavailable = registry()
    from .native import runtime
    hello = dict(protocol=PROTOCOL, epoch=epoch, build=VERSION, operations=list(operations), native=runtime(),
                 devices={"cpu": ["float32"]}, limits={"message": MAX_MESSAGE, "concurrent": 1},
                 features=["pause", "cancel", "checksummed-results"], host=platform.machine(),
                 examples=examples, groups=groups, unavailable=unavailable)
    connection.send_bytes(canonical({"state": "hello", **hello}))
    output = queue.Queue(32)
    current = None
    heartbeat = 0
    try:
        while True:
            if connection.poll(.015):
                request = json.loads(connection.recv_bytes(MAX_MESSAGE))
                command = request["command"]
                if command == "shutdown":
                    break
                if request["epoch"] != epoch:
                    continue
                if command == "submit" and current is None:
                    current = Context(request, output)
                    current.emit("running")
                    threading.Thread(target=run_job, args=(current, operations[request["operation"]],
                                                          request["params"], request["operation"]), daemon=True).start()
                elif current and request["id"] == current.job:
                    if command == "cancel":
                        current.cancelled.set()
                    if command == "resume" and current.pause_id and current.pause_id == request["pause_id"]:
                        current.commands.put_nowait(request["mode"])
            while not output.empty():
                event = output.get_nowait()
                if event["state"] in {"failed", "cancelled", "succeeded"}:
                    current = None
                connection.send_bytes(canonical(event))
            if time.monotonic() - heartbeat > .4:
                connection.send_bytes(canonical({"state": "heartbeat", "epoch": epoch}))
                heartbeat = time.monotonic()
    except (BrokenPipeError, EOFError, OSError):
        pass
    finally:
        if current:
            current.cancelled.set()
        connection.close()
