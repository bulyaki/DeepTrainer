"""Run approved adapters with a separately provisioned research interpreter."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ADAPTERS = {"framework_capabilities": "frameworks", "framework_generate": "frameworks",
            "framework_diffuse": "frameworks", "feature_study": "interpret_lab", "study_track": "studies"}


def applicable(op, params):
    if op == "feature_study":
        return params.get("backend", "native") != "native"
    if op == "study_track":
        return params.get("backend") in ("mlflow", "wandb")
    return op in ADAPTERS


def run(op, operation, params, ctx):
    from .store import store_profile
    interpreter = None if store_profile() else os.getenv("DEEPTRAINER_RESEARCH_PYTHON")
    if not interpreter or not applicable(op, params):
        return operation(params, ctx)
    if not Path(interpreter).is_absolute() or not Path(interpreter).is_file():
        raise ValueError("Check the absolute interpreter path in DEEPTRAINER_RESEARCH_PYTHON")
    from .native import core
    from .common import canonical, guard
    script = Path(sys._MEIPASS)/"addons/deeptrainer/optional.py" if getattr(sys, "frozen", False) else Path(__file__)
    request = dict(op=op, params=params, work=str(ctx.work.absolute()), disk=ctx.disk,
                   memory=ctx.memory, id=ctx.job, epoch=ctx.epoch, native=core.__file__, owner=os.getpid())
    out = ctx.work/".adapter.json"
    progress = ctx.work/".progress.json"
    ctx.progress(0, "Starting research interpreter")
    env = dict(os.environ, PYINSTALLER_RESET_ENVIRONMENT="1", HF_HUB_OFFLINE="1",
               TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")
    for key in ("DYLD_LIBRARY_PATH", "DYLD_FALLBACK_LIBRARY_PATH", "PYTHONHOME", "PYTHONPATH"):
        env.pop(key, None)
    if sys.platform == "win32" and getattr(sys, "frozen", False):
        import ctypes
        ctypes.windll.kernel32.SetDllDirectoryW(None)
    try:
        child = subprocess.Popen([interpreter, "-I", "-B", str(script)], env=env,
                                 stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                 creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    finally:
        if sys.platform == "win32" and getattr(sys, "frozen", False):
            ctypes.windll.kernel32.SetDllDirectoryW(sys._MEIPASS)
    try:
        child.stdin.write(canonical(request))
        child.stdin.close()
        last = None
        while child.poll() is None:
            ctx.check()
            if progress.is_file():
                item = json.loads(progress.read_bytes())
                if item != last:
                    ctx.progress(*item)
                    last = item
            time.sleep(.08)
        if child.returncode or not out.is_file():
            raise RuntimeError("Research interpreter failed to start or exited unexpectedly. Check its packages and Python ABI.")
        guard(out.stat().st_size, min(ctx.memory, ctx.disk))
        reply = json.loads(out.read_bytes())
        if "error" in reply:
            raise ValueError(reply["error"])
        return reply["result"]
    finally:
        if child.poll() is None:
            child.terminate()
            try:
                child.wait(timeout=3)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()
        for temporary in (out, progress):
            try:
                temporary.unlink(missing_ok=True)
            except PermissionError:
                # A Windows indexer may still hold the file. The private run
                # directory owns it and the worker accounts for its bytes.
                if sys.platform != "win32":
                    raise


def _main():
    import threading
    import psutil
    request = json.load(sys.stdin.buffer)
    # The worker can exit while a research framework is still starting.
    # Watch the actual owner, even when a Windows venv uses a launcher.
    def watch_owner():
        try:
            psutil.Process(request["owner"]).wait()
        except psutil.NoSuchProcess:
            pass
        os._exit(1)
    threading.Thread(target=watch_owner, daemon=True).start()
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from deeptrainer.common import atomic_json
    from deeptrainer.worker import Context
    ctx = Context(request, None)
    def publish_progress(value, note):
        # On Windows an open reader can briefly prevent replacing the previous
        # snapshot. Keep the last progress visible without losing the job.
        path = ctx.work/".progress.json"
        for delay in (0, .01, .04, .1):
            if delay:
                time.sleep(delay)
            try:
                atomic_json(path, [value, str(note)[:500]])
                return
            except PermissionError:
                if sys.platform != "win32" or not path.is_file():
                    raise

    ctx.progress = publish_progress
    try:
        import importlib.util
        spec = importlib.util.spec_from_file_location("_deeptrainer_native", request["native"])
        core = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(core)
        sys.modules[spec.name] = core
        op = request["op"]
        module = importlib.import_module("deeptrainer." + ADAPTERS[op])
        response = {"result": module.OPERATIONS[op](request["params"], ctx)}
    except Exception as exc:
        response = {"error": f"{type(exc).__name__}: {str(exc)[:1200]}"}
    atomic_json(ctx.work/".adapter.json", response)


if __name__ == "__main__":
    _main()
