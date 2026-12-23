"""S17-T04 LARGE benchmark. Run on the interactive native desktop for 60 seconds."""
from __future__ import annotations

import argparse
from collections import OrderedDict
from datetime import datetime, timezone
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
import time

import psutil

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from deeptrainer.common import VERSION, atomic_json, file_sha

RATE, SECONDS, WARMUP, ACTIONS = 20, 60, 10, 100
SIZE, TILE, CACHE_LIMIT = 8192, 64, 128 << 20
CLOCK = time.perf_counter


def peak_rss():
    if sys.platform == "win32":
        return psutil.Process().memory_info().peak_wset
    import resource
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024)


def stream(pipe, outstanding):
    """Generate timestamped worker events independently from the UI's event loop."""
    pipe.send(("ready",))
    start = pipe.recv()
    for i in range(SECONDS * RATE):
        time.sleep(max(0, start + i / RATE - CLOCK()))
        with outstanding.get_lock():
            outstanding.value += 1
        pipe.send(("progress", i, CLOCK()))
    time.sleep(max(0, start + SECONDS - CLOCK()))
    pipe.send(("complete", CLOCK() - start, peak_rss()))
    pipe.close()


def profile():
    def read(*args):
        try:
            return subprocess.check_output(args, stderr=subprocess.DEVNULL, timeout=12,
                                           text=True, errors="replace").strip()
        except (OSError, subprocess.SubprocessError):
            return "unavailable"

    info = dict(os=platform.platform(), machine=platform.machine(), python=platform.python_version(),
                cpu=platform.processor(), ram=psutil.virtual_memory().total)
    if sys.platform == "darwin":
        info.update(os=read("sw_vers"), cpu=read("sysctl", "-n", "machdep.cpu.brand_string"),
                    power=read("pmset", "-g", "custom"), driver="Apple integrated with OS build")
        displays = read("system_profiler", "SPDisplaysDataType", "-json")
        info["gpu"] = [x.get("_name") for x in json.loads(displays)["SPDisplaysDataType"]] if displays.startswith("{") else None
    elif sys.platform == "win32":
        info.update(power=read("powercfg", "/getactivescheme"),
                    gpu_and_driver=read("powershell.exe", "-NoProfile", "-Command",
                        "Get-CimInstance Win32_VideoController | Select-Object Name,DriverVersion | ConvertTo-Json"),
                    cpu=read("powershell.exe", "-NoProfile", "-Command",
                        "(Get-CimInstance Win32_Processor).Name"))
    return info


def matrix(path):
    import numpy as np

    # Materialize the full matrix once before timing. Reopen read-only and demand-page the tiles.
    data = np.memmap(path, dtype="float32", mode="w+", shape=(SIZE, SIZE))
    ramp = np.arange(SIZE, dtype="float32")
    for i in range(SIZE):
        data[i] = (ramp + i) % 256
    data.flush()
    del data
    return np.memmap(path, dtype="float32", mode="r", shape=(SIZE, SIZE))


def run(path, report):
    import numpy as np
    from PySide6 import __version__ as qt_version
    from PySide6.QtCore import QEvent, QObject, QTimer, Qt
    from PySide6.QtGui import QImage, QPixmap
    from PySide6.QtWidgets import QApplication, QWidget, QHBoxLayout, QLabel, QVBoxLayout
    from deeptrainer.canvas import Canvas

    data = matrix(path)
    app = QApplication([])
    window = QWidget()
    window.setWindowTitle("DeepTrainer • LARGE interaction measurement")
    layout = QHBoxLayout(window)
    canvas = Canvas()
    layout.addWidget(canvas, 1)
    column = QVBoxLayout()
    layout.addLayout(column)
    image, progress = QLabel(), QLabel("Warming up")
    column.addWidget(image)
    column.addWidget(progress)
    column.addStretch(1)
    window.resize(1080, 720)
    refs = {f"matrix.{i}": {"shape": [SIZE, SIZE]} for i in range(1000)}
    canvas.load_model(dict(revision="LARGE", fixture="LARGE", config={}, tensors=refs))
    assert canvas.select("blocks.70.op88")
    names = set(x for n in canvas.nodes.values() for x in n["bindings"])
    assert len(canvas.nodes) == 10000 and names == set(refs) and len(canvas.indices) == 200
    report.update(qt=qt_version, platform_plugin=app.platformName(), operations=len(canvas.nodes),
                  tensor_refs=len(names), expanded=sorted(canvas.expanded), exposed_rows=len(canvas.indices),
                  matrix_bytes=path.stat().st_size, tile=[TILE, TILE], tile_cache_limit=CACHE_LIMIT,
                  tile_cache_peak=0, warmup=WARMUP, events=0, peak_queue=0, event_hz=RATE,
                  duration_target=SECONDS, max_event_delay_ms=0, max_ui_tick_interval_ms=0,
                  worker_peak_rss=None, attempts=[], elapsed=None, error=None)
    tiles = OrderedDict()
    def tile(n):
        r, c = (n * 13 % (SIZE // TILE)) * TILE, (n * 17 % (SIZE // TILE)) * TILE
        if (r, c) not in tiles:
            while (len(tiles) + 1) * TILE**2 * 4 > CACHE_LIMIT:
                tiles.popitem(last=False)
            tiles[r, c] = data[r:r+TILE, c:c+TILE].copy()
        tiles.move_to_end((r, c))
        report["tile_cache_peak"] = max(report["tile_cache_peak"], sum(t.nbytes for t in tiles.values()))
        pixels = tiles[r, c].astype(np.uint8)
        frame = QImage(pixels.data, TILE, TILE, TILE, QImage.Format.Format_Grayscale8)
        image.setPixmap(QPixmap.fromImage(frame).scaled(256, 256))

    context = mp.get_context("spawn")
    pipe, child = context.Pipe()
    depth = context.Value("i", 0)
    worker = context.Process(target=stream, args=(child, depth), daemon=True)
    worker.start()
    child.close()

    class Monitor(QObject):
        pending = None
        started = None
        ready = False
        action = -WARMUP
        next_action = CLOCK() + .3
        deadline = CLOCK() + 90
        last_tick = None
        exposed = True

        def eventFilter(self, watched, event):
            if event.type() == QEvent.Type.Paint and self.pending is not None:
                current = self.pending
                # Filter receives Paint before the real viewport. Timestamp on returning
                # to the event loop, after Qt has painted the view into its backing store.
                QTimer.singleShot(0, lambda: self.painted(current))
            return False

        def painted(self, current):
            if self.pending is current:
                current["ms"] = round(1000 * (CLOCK() - current.pop("start")), 4)
                if current["index"] >= 0:
                    report["attempts"].append(current)
                self.pending = None

        def perform(self):
            n = self.action
            action = ("pan", "select", "zoom", "search")[n % 4]
            self.pending = dict(index=n, action=action, start=CLOCK())
            if action == "pan":
                bar = canvas.list.verticalScrollBar()
                bar.setValue((bar.value() + 320) % max(1, bar.maximum()))
            elif action == "select":
                assert canvas.select(f"blocks.70.op{(n*19)%100}")
            elif action == "zoom":
                canvas.zoom(1.25 if n % 8 == 2 else 1.0)
            else:
                target = f"blocks.70.op{(n*11)%100}"
                canvas.search.setText(target)
                canvas.search.returnPressed.emit()
                assert canvas.path == target
            action_end = CLOCK()
            tile(n)
            self.pending["action_ms"] = round(1000*(action_end-self.pending["start"]), 4)
            self.pending["tile_ms"] = round(1000*(CLOCK()-action_end), 4)
            canvas.list.viewport().update()
            self.action += 1
            self.next_action = CLOCK() + .08 if self.action <= 0 else self.started + self.action * SECONDS / ACTIONS

        def tick(self):
            try:
                now = CLOCK()
                if now > self.deadline:
                    raise TimeoutError("Timed out waiting for visible Qt paints or event delivery")
                if self.started is not None:
                    self.exposed &= window.windowHandle().isExposed()
                    gap = (now - self.last_tick) * 1000
                    report["max_ui_tick_interval_ms"] = max(report["max_ui_tick_interval_ms"], gap)
                    self.last_tick = now
                while report["elapsed"] is None and pipe.poll():
                    message = pipe.recv()
                    if message[0] == "ready":
                        self.ready = True
                    elif message[0] == "complete":
                        report["elapsed"], report["worker_peak_rss"] = message[1:]
                    else:
                        with depth.get_lock():
                            report["peak_queue"] = max(report["peak_queue"], depth.value)
                            depth.value -= 1
                        assert message[1] == report["events"]
                        report["events"] += 1
                        delay = (CLOCK() - message[2]) * 1000
                        report["max_event_delay_ms"] = max(report["max_event_delay_ms"], delay)
                        progress.setText(f"Worker • {report['events']} of 1200")
                if self.ready and self.pending is None and now >= self.next_action:
                    if self.action == 0 and self.started is None:
                        self.started = self.last_tick = CLOCK()
                        pipe.send(self.started)
                    if self.action < ACTIONS:
                        self.perform()
                    elif report["elapsed"] is not None:
                        app.quit()
            except Exception as exc:
                report["error"] = f"{type(exc).__name__}: {exc}"
                app.quit()

    monitor = Monitor()
    canvas.list.viewport().installEventFilter(monitor)
    timer = QTimer(window)
    timer.setTimerType(Qt.TimerType.PreciseTimer)
    timer.timeout.connect(monitor.tick)
    tile(0)
    window.show()
    timer.start(10)
    try:
        app.exec()
    finally:
        timer.stop()
        pipe.close()
        worker.join(.5)
        if worker.is_alive():
            worker.terminate()
            worker.join(2)
        report.update(host_peak_rss=peak_rss(), exposed=monitor.exposed,
                      window=[window.width(), window.height()], scale=window.devicePixelRatioF())
        data._mmap.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    external = os.environ.get("DEEPTRAINER_BUILD_DIR")
    if sys.platform == "darwin" and not external:
        parser.error("Set DEEPTRAINER_BUILD_DIR to your build directory")
    report = dict(schema="DEEPTRAINER.LARGE/1", version=VERSION, profile=profile(),
                  utc=datetime.now(timezone.utc).isoformat(),
                  method="Native Canvas command to first viewport paint return. No compositor or panel latency measurement.",
                  files={name: file_sha(ROOT / name) for name in
                         ("deeptrainer/graph.py", "deeptrainer/canvas.py", "scripts/large.py")})
    with tempfile.TemporaryDirectory(prefix="large-", dir=external) as folder:
        run(Path(folder) / "matrix.f32", report)
    timings = sorted(a["ms"] for a in report["attempts"])
    report["worst_ms"] = max(timings, default=None)
    report["p95_ms"] = timings[math.ceil(.95 * ACTIONS) - 1] if len(timings) == ACTIONS else None
    report["native_complete"] = bool(report["platform_plugin"] in ("cocoa", "windows")
        and report["exposed"] and not report["error"] and report["events"] == SECONDS * RATE
        and report["elapsed"] is not None and len(timings) == ACTIONS)
    report["within_interaction_targets"] = (report["p95_ms"] <= 100 and report["worst_ms"] <= 500
        and report["max_ui_tick_interval_ms"] <= 500 and report["tile_cache_peak"] <= CACHE_LIMIT
        if report["native_complete"] else None)
    atomic_json(args.output, report)
    print({key:report[key] for key in ("platform_plugin", "events", "elapsed", "p95_ms", "worst_ms",
                                        "peak_queue", "host_peak_rss", "native_complete",
                                        "within_interaction_targets", "error")}, flush=True)
    return 0 if report["within_interaction_targets"] else 1


if __name__ == "__main__":
    mp.freeze_support()
    raise SystemExit(main())
