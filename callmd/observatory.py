"""Desktop run journal and scoped numerical telemetry for research sessions."""
from collections import Counter, deque
import csv
from datetime import datetime
import math
import re
import time

import psutil
from PySide6.QtCore import Qt, QPointF, QRectF, QSignalBlocker, QTimer, Signal
from PySide6.QtGui import QColor, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import (QAbstractItemView, QDialog, QFileDialog, QHeaderView, QLineEdit,
    QMessageBox, QSizePolicy, QSplitter, QStyledItemDelegate, QTableWidgetItem, QTabWidget,
    QVBoxLayout, QWidget)

from .explorer import button, caption, choices, row
from .model_map import BLUE, GOLD, INK, MUTED, TEAL, TEXT, VIOLET
from .views import populate, table
from .workspace import TERMINAL

COLORS = {"running": BLUE, "succeeded": TEAL, "failed": "#ff8883", "cancelled": MUTED,
          "interrupted": GOLD, "cancelling": GOLD, "queued": "#778ca4", "paused": VIOLET}
PAGE = 100
STEPS = ("loss", "gradient_norm", "lr", "valid_tokens", "tokens_per_second",
         "held_out.loss", "held_out.accuracy", "held_out.perplexity")
SCALARS = ("parameters", "bytes", "accuracy", "margin", "score", "loss", "perplexity",
           "delta", "l2", "cosine", "step", "attempts", "failures", "primary_count",
           "control_count", "max_abs", "mse", "trainable", "variant.loss", "variant.accuracy",
           "variant.perplexity", "baseline.loss", "baseline.accuracy", "baseline.perplexity",
           "stages.prefill.median_ms", "stages.prefill.p95_ms", "memory.weights_bytes",
           "memory.process_rss_delta_bytes", "stages.decode.median_ms", "depth", "patches",
           "final_rank", "frame_count", "mean_error")
DEPTH = ("effective_rank", "cka_final", "mean_drift")
LOSS = re.compile(r"Update (\d+) · loss ([0-9.]+) · gradient ([0-9.]+)")
CENTER = Qt.AlignmentFlag.AlignCenter
LEFT = Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter


def _finite(value):
    return type(value) in (int, float) and -1e100 < value < 1e100 and math.isfinite(value)


def _value(data, field):
    for key in field.split("."):
        if not isinstance(data, dict):
            return None
        data = data.get(key)
    return data if _finite(data) else None


def _seconds(stamp):
    return datetime.fromisoformat(stamp).timestamp()


def _span(value):
    if value is None:
        return "—"
    if 0 < value < 1:
        return f"{1000*value:.0f} ms"
    if value >= 3600:
        return f"{int(value//3600)} h {int(value%3600//60)} min"
    if value >= 60:
        return f"{int(value//60)}m {int(value%60):02d}s"
    return f"{value:.1f} s"


def _fmt(value):
    return "—" if value is None else f"{value:.5g}"


def _series(job, observed):
    result = job.get("result") or {}
    if not isinstance(result, dict) or result.get("file") == "result.json":
        result = job.get("summary",{})
    scalars = {k: v for k in SCALARS if (v := _value(result, k)) is not None}
    series = {}
    if job["operation"] == "train":
        # Committed history has full precision and may only retain the last 100 steps.
        rows = {}
        for _, _, message in observed:
            match = LOSS.fullmatch(message)
            if match:
                step, loss, norm = match.groups()
                rows[int(step)] = {"loss": float(loss), "gradient_norm": float(norm)}
        for rec in result.get("history", []):
            if _value(rec, "step") is not None:
                rows[rec["step"]] = rec
        for step, rec in sorted(rows.items()):
            for k in STEPS:
                value = _value(rec, k)
                if value is not None:
                    series.setdefault(k, []).append([step, value])
    if job["operation"] == "jepa_analyze":
        for layer in result.get("layers", []):
            index = _value(layer, "layer")
            if index is not None:
                for k in DEPTH:
                    if (y := _value(layer, k)) is not None:
                        series.setdefault(k, []).append([index, y])
    if job["operation"] == "timeline":
        for point in result.get("points", []):
            step, score = _value(point, "step"), _value(point, "score")
            if step is not None and score is not None:
                series.setdefault("score", []).append([step, score])
    for name, values in series.items():
        scalars["last." + name] = values[-1][1]
    return scalars, series


def _record(job, now, observed=()):
    created = _seconds(job["created"])
    state = job["state"]
    events = [[max(0., _seconds(e["timestamp"])-created), e["type"]] for e in job["events"]]
    elapsed = events[-1][0] if events and state in TERMINAL else max(0., now-created)
    intervals = Counter()
    for i, (start, kind) in enumerate(events):
        end = events[i+1][0] if i+1 < len(events) else elapsed
        if kind not in TERMINAL:
            intervals[kind] += max(0., end-start)
    metrics, series = _series(job, observed)
    metrics.update(elapsed_s=elapsed, queued_s=intervals["queued"], running_s=intervals["running"],
                   paused_s=intervals["paused"])
    fraction = 1. if state == "succeeded" else _value(job, "fraction")
    if fraction is not None and not 0 <= fraction <= 1:
        fraction = None
    samples = [[s, f] for s, f, _ in observed if f is not None]
    if samples:
        series["progress_pct"] = [[s, f*100] for s, f in samples]
    eta = None
    if state == "running" and fraction and fraction < 1 and events:
        # Only extrapolate recent points after the last resume or stage reset.
        recent = []
        for t, f in reversed(samples):
            if t < events[-1][0] or elapsed-t > 12 or (recent and f > recent[-1][1]):
                break
            recent.append((t, f))
        if len(recent) >= 2:
            t1, f1 = recent[0]
            t0, f0 = recent[-1]
            if t1-t0 >= .5 and elapsed-t1 <= 4 and f1 > f0:
                eta = (1-f1) * (t1-t0) / (f1-f0)
                if not _finite(eta):
                    eta = None
    return dict(id=job["id"], operation=job["operation"], parent=job.get("parent"),
                created=created, state=state, fraction=fraction, eta_s=eta,
                events=events, metrics=metrics, series=series)


class _Timeline(QStyledItemDelegate):
    """Time in queue, running and paused use the same absolute axis across rows."""
    start = 0
    span = 1

    def paint(self, p, option, index):
        super().paint(p, option, index)
        data = index.data(Qt.ItemDataRole.UserRole)
        if not data:
            return
        created, elapsed, events, state = data
        rect = QRectF(option.rect.adjusted(8, 0, -9, 0))
        unit = rect.width()/self.span
        x = rect.left() + (created-self.start)*unit
        y = rect.center().y()
        p.save()
        p.setClipRect(option.rect)
        p.fillRect(QRectF(rect.left(), y-1, rect.width(), 2), QColor("#32475d"))
        for i, (t, kind) in enumerate(events):
            end = events[i+1][0] if i+1 < len(events) else elapsed
            if end > t:
                p.fillRect(QRectF(x+unit*t, y-4, max(1., (end-t)*unit), 8),
                           QColor(COLORS.get(kind, MUTED)))
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(COLORS.get(state, MUTED)))
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.drawEllipse(QPointF(x+elapsed*unit, y), 5, 5)
        p.restore()


class _Plot(QWidget):
    """Points are exposed as label/value pairs as well as hover targets."""
    picked = Signal(str)

    def __init__(self, title=""):
        super().__init__()
        self.title = title
        self.lines = []
        self.hits = []
        self.cursor = None
        self.setAccessibleName(title or "Run metric chart")
        self.setMinimumHeight(82 if title else 145)
        self.setMouseTracking(True)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

    def show_lines(self, lines, label, unit=""):
        self.lines, self.label, self.unit = lines, label, unit
        self.hits = []
        self.setAccessibleDescription(label)
        self.update()

    def leaveEvent(self, event):
        self.cursor = None
        self.update()

    def mouseMoveEvent(self, event):
        self.cursor = event.position()
        self.update()

    def mousePressEvent(self, event):
        if self.hits and event.button() == Qt.MouseButton.LeftButton:
            hit = min(self.hits, key=lambda v:(event.position()-v[0]).manhattanLength())
            if hit[2]:
                self.picked.emit(hit[2])

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.fillRect(self.rect(), QColor(INK))
        small = bool(self.title)
        width, height = self.width(), self.height()
        p.setPen(QColor(MUTED))
        if small:
            p.drawText(QRectF(13, 6, width-26, 21), LEFT, self.title)
            p.setPen(QColor(TEXT))
            font = p.font()
            font.setPixelSize(18)
            font.setBold(True)
            p.setFont(font)
            p.drawText(QRectF(13, 26, width-26, 24), LEFT, self.label)
        points = [v for _, _, values in self.lines for v in values]
        if not points:
            if not small:
                p.drawText(self.rect(), CENTER, self.label)
            return
        left = 12 if small else 82
        top = 54 if small else 23
        w = max(1, width-left-(12 if small else 30))
        h = max(1, height-top-(9 if small else 36))
        low, high = min(y for x,y,_ in points), max(y for x,y,_ in points)
        first, last = min(x for x,y,_ in points), max(x for x,y,_ in points)
        if not small:
            for ratio in (0., .5, 1.):
                y = top+h*ratio
                p.setPen(QColor("#26374a"))
                p.drawLine(QPointF(left, y), QPointF(left+w, y))
                if high != low or ratio == .5:
                    p.setPen(QColor(MUTED))
                    p.drawText(QRectF(9, y-11, left-14, 22), LEFT, f"{high-ratio*(high-low):.4g}")
            p.setPen(QColor(MUTED))
            p.drawText(QRectF(left, top+h+7, w, 22), CENTER, self.unit)
            if first < last:
                p.drawText(QRectF(left, top+h+7, 68, 22), LEFT, _fmt(first))
                p.drawText(QRectF(left+w-68, top+h+7, 68, 22),
                           Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, _fmt(last))
        self.hits = []
        for name, color, values in self.lines:
            coords = []
            for x, y, key in values:
                point = QPointF(left+w*((x-first)/(last-first) if first != last else .5),
                                top+h*((high-y)/(high-low) if high != low else .5))
                coords.append(point)
                self.hits.append((point, f"{name}   ·   {_fmt(x)}  →  {_fmt(y)}", key))
            if not coords:
                continue
            p.setPen(QPen(QColor(color), 1.7 if small else 2.2))
            p.drawPolyline(QPolygonF(coords))
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(color))
            dots = coords if len(coords) <= 120 and not small else coords[-1:]
            for xy in dots:
                p.drawEllipse(xy, 3., 3.)
        if self.cursor is not None and not small:
            xy, caption_text, _ = min(self.hits, key=lambda v:(self.cursor-v[0]).manhattanLength())
            p.setBrush(QColor(TEXT))
            p.drawEllipse(xy, 4., 4.)
            tw = p.fontMetrics().horizontalAdvance(caption_text)+22
            rect = QRectF(min(width-tw-5, max(5., xy.x()-tw/2)),
                          xy.y()+9 if xy.y()<42 else xy.y()-35, tw, 27)
            p.setBrush(QColor("#34475d"))
            p.drawRoundedRect(rect, 4, 4)
            p.setPen(QColor(TEXT))
            p.drawText(rect, CENTER, caption_text)


class Observatory(QDialog):
    """Read the desktop project without competing for the worker's IPC stream.

    select_job, compare_to, set_filter, set_metric and snapshot are Qt-thread
    controls. Pass an explicit set of approved jobs to snapshot for scoped reads.
    """

    def __init__(self, project, parent, select, cancel):
        super().__init__(parent)
        self.project, self._select, self._cancel = project, select, cancel
        self.selected = self.reference = None
        self._data, self._observed = {}, {}
        self._page, self._rows = 0, []
        self._process = None
        self._samples = deque(maxlen=120)
        self._stamp = 0.
        self._last_detail = None
        self.setWindowTitle("DeepTrainer   /   Run Observatory")
        self.resize(1170, 817)
        self.setMinimumSize(920, 655)
        self.setStyleSheet("""
            QSplitter::handle { background:#26374a; margin:2px }
            QTableView { outline:none }
            QTableView::item {padding-left:4px}
        """)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(18, 15, 18, 14)
        outer.setSpacing(9)
        header = row(outer, 15)
        caption(header, "Run Observatory", TEXT, 21, True)
        self.totals = caption(header)
        header.addStretch()
        button(header, "Export CSV…", lambda:self._save("csv"))
        button(header, "Save image…", lambda:self._save("png"))

        stats = row(outer, 9)
        self.cpu, self.ram = _Plot("Worker CPU  ·  100% per core"), _Plot("Worker memory  ·  resident")
        self.progress = _Plot("Selected run  ·  progress")
        for plot in (self.progress, self.cpu, self.ram):
            plot.setFixedHeight(86)
            stats.addWidget(plot)
        self.cpu.setToolTip("One second samples while this window is open. Includes all worker threads.")
        self.ram.setToolTip("Resident memory of the current worker process. Excludes the desktop and GPU.")
        self.progress.setToolTip("Observed while open. ETA uses recent uninterrupted progress and expires after a stall.")

        controls = row(outer)
        self.find = QLineEdit()
        self.find.setAccessibleName("Filter by operation or run ID")
        self.find.setPlaceholderText("Find an operation or run ID")
        self.find.setClearButtonEnabled(True)
        controls.addWidget(self.find, 1)
        self.state = choices(controls, "Filter by run status")
        self.state.setMinimumContentsLength(11)
        self.state.addItem("All states", "all")
        for key in COLORS:
            self.state.addItem(key.capitalize(), key)
        self.state.currentIndexChanged.connect(self._filter_changed)
        self.find.textChanged.connect(self._filter_changed)
        self.page = caption(controls)
        self.previous = button(controls, "Newer", lambda:self._turn(-1))
        self.next = button(controls, "Older", lambda:self._turn(1))
        self.jump = button(controls, "Inspect run", self._jump)
        self.stop = button(controls, "Cancel run", self._stop)
        splitter = QSplitter(Qt.Orientation.Vertical)
        outer.addWidget(splitter, 1)
        self.runs = table("Run timeline. Select a row, then Inspect run for its full result.")
        self.runs.setColumnCount(6)
        self.runs.setHorizontalHeaderLabels(["Queued UTC", "Operation", "Status", "Elapsed", "Progress", "Timeline"])
        self.runs.horizontalHeader().setDefaultAlignment(LEFT)
        for i, width in enumerate((110, 170, 109, 93, 90)):
            self.runs.setColumnWidth(i, width)
        self.runs.horizontalHeader().setSectionResizeMode(5, QHeaderView.ResizeMode.Stretch)
        self.runs.verticalHeader().hide()
        self.runs.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.runs.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.runs.setShowGrid(False)
        self.runs.setMinimumHeight(115)
        self.timeline = _Timeline(self.runs)
        self.runs.setItemDelegateForColumn(5, self.timeline)
        self.runs.currentCellChanged.connect(self._choose)
        self.runs.cellActivated.connect(lambda *_:self._jump())
        splitter.addWidget(self.runs)

        detail = QWidget()
        splitter.addWidget(detail)
        splitter.setChildrenCollapsible(False)
        split = QVBoxLayout(detail)
        split.setContentsMargins(0, 2, 0, 0)
        split.setSpacing(7)
        legend = row(split, 13)
        for key in ("queued", "running", "paused", "succeeded", "failed"):
            caption(legend, "●  "+key.capitalize(), COLORS[key], 12)
        legend.addStretch()
        self.axis = caption(legend, "", MUTED, 12)
        selection = row(split)
        self.selected_label = caption(selection, "", TEAL, 14, True)
        selection.addStretch()
        self.pin = button(selection, "Pin as reference", self._pin)
        self.ref_label = caption(selection, "", VIOLET, 13, True)
        self.clear = button(selection, "Clear", lambda:self.compare_to(None))
        self.detail = caption(split)
        self.detail.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.detail.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)

        lower = QSplitter(Qt.Orientation.Horizontal)
        lower.setChildrenCollapsible(False)
        split.addWidget(lower, 1)
        plot_panel = QWidget()
        panel = QVBoxLayout(plot_panel)
        panel.setContentsMargins(0, 0, 6, 0)
        chart_options = row(panel)
        self.metric_box = choices(chart_options, "Chart metric")
        self.metric_box.setMinimumContentsLength(17)
        self.metric_box.currentIndexChanged.connect(self._plot)
        self.chart_scope = caption(chart_options)
        chart_options.addStretch()
        self.chart = _Plot()
        self.chart.picked.connect(self.select_job)
        panel.addWidget(self.chart, 1)
        self.plot_info = caption(panel, "", MUTED, 12)
        self.plot_info.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        lower.addWidget(plot_panel)
        tabs = QTabWidget()
        self.events, self.metrics, self.points = table("Run journal"), table("Run comparison"), table("Chart values")
        for name, grid in [("Compare", self.metrics), ("Events", self.events), ("Points", self.points)]:
            grid.verticalHeader().hide()
            grid.horizontalHeader().setDefaultAlignment(LEFT)
            grid.setShowGrid(False)
            grid.horizontalHeader().setStretchLastSection(True)
            grid.setMinimumHeight(108)
            tabs.addTab(grid, name)
        lower.addWidget(tabs)
        lower.setSizes([595, 505])
        splitter.setSizes([243, 347])
        self.timer = QTimer(self)
        self.timer.setInterval(300)
        self.timer.timeout.connect(self.refresh)
        self.refresh()

    def showEvent(self, event):
        super().showEvent(event)
        self.refresh()
        self.timer.start()

    def hideEvent(self, event):
        self.timer.stop()
        self._process = None
        self._samples.clear()
        self._stamp = 0.
        super().hideEvent(event)

    def _sample(self, now):
        if now-self._stamp < 1:
            return
        self._stamp = now
        pid = getattr(self.project.worker, "pid", None)
        try:
            if not pid:
                self._process = None
                self._samples.clear()
            else:
                if self._process is None or self._process.pid != pid:
                    self._samples.clear()
                    self._process = psutil.Process(pid)
                    self._process.cpu_percent()
                with self._process.oneshot():
                    cpu = self._process.cpu_percent() if self._samples else None
                    ram = self._process.memory_info().rss / (1<<20)
                self._samples.append({"time":now, "cpu_pct":cpu, "rss_mib":ram})
        except (psutil.Error, OSError):
            self._process = None
            self._samples.clear()
        for plot, key, unit, color in ((self.cpu, "cpu_pct", "%", TEAL), (self.ram, "rss_mib", " MiB", VIOLET)):
            values = [(r["time"], r[key], None) for r in self._samples if r[key] is not None]
            label = f"{values[-1][1]:,.1f}{unit}" if values else ("Sampling…" if self._samples else "Unavailable")
            plot.show_lines([("", color, values)], label)

    def _observe(self, job, now):
        jid = job["id"]
        if jid in self._data and self._data[jid]["state"] in TERMINAL:
            return
        buf = self._observed.get(jid)
        if job["state"] not in TERMINAL and ("fraction" in job or "message" in job):
            fraction = _value(job, "fraction")
            message = job.get("message", "")
            if not buf or buf[-1][1:] != (fraction, message):
                if buf is None:
                    buf = self._observed[jid] = deque(maxlen=240)
                buf.append((max(0., now-_seconds(job["created"])), fraction, message))
        self._data[jid] = _record(job, now, buf or ())

    def refresh(self):
        """Collect state from the existing journal. The desktop still owns project.poll()."""
        if self.project.closed:
            self.close()
            return
        stamp = time.time()
        self._sample(stamp)
        dirty = len(self._data) != len(self.project.jobs)
        for job in self.project.jobs.values():
            if job["id"] not in self._data or self._data[job["id"]]["state"] not in TERMINAL:
                self._observe(job, stamp)
                dirty = True
        if dirty or self._last_detail is None:
            self._render()

    def set_filter(self, text="", state="all"):
        """Filter by operation or run ID plus an optional journal state."""
        i = self.state.findData(state)
        if i < 0 or not isinstance(text, str):
            raise ValueError("Unknown run filter")
        with QSignalBlocker(self.find), QSignalBlocker(self.state):
            self.find.setText(text)
            self.state.setCurrentIndex(i)
        self._filter_changed()

    def _filter_changed(self):
        self._page = 0
        self._render()

    def _turn(self, count):
        self._page += count
        self._render()

    def _matching(self):
        text = self.find.text().strip().casefold()
        state = self.state.currentData()
        return [k for k, d in reversed(self._data.items()) if (state=="all" or d["state"] == state)
                and (text in d["operation"].casefold() or text in k)]

    def select_job(self, jid):
        """Reveal a job, resetting filters if it was hidden."""
        if jid not in self.project.jobs:
            raise KeyError("Unknown job")
        self.refresh()
        self.selected = jid
        matches = self._matching()
        if jid not in matches:
            self.set_filter()
            matches = self._matching()
        self._page = matches.index(jid)//PAGE
        self.selected = jid
        self._render()
        self.runs.scrollToItem(self.runs.item(self._rows.index(jid), 0))

    def compare_to(self, jid):
        """Pin a baseline run. None clears the comparison."""
        if jid is not None and jid not in self.project.jobs:
            raise KeyError("Unknown comparison run")
        self.refresh()
        self.reference = jid
        self._render()

    def set_metric(self, key):
        """Select a curve or a metric over the current page of runs."""
        i = self.metric_box.findData(key)
        if i < 0:
            raise ValueError("Unknown chart metric")
        self.metric_box.setCurrentIndex(i)

    def _choose(self, index, *_):
        if 0 <= index < len(self._rows):
            self.selected = self._rows[index]
            self._details()

    def _jump(self):
        if self.selected:
            self._select(self.selected)

    def _stop(self):
        if self.selected and self.stop.isEnabled():
            self._cancel(self.selected)
            self.refresh()

    def _pin(self):
        if self.selected:
            self.compare_to(self.selected)

    def _render(self):
        rows = self._matching()
        total = len(rows)
        all_states = Counter(d["state"] for d in self._data.values())
        self.totals.setText(f"{len(self._data)} runs    ·    {all_states['succeeded']} succeeded    ·    "
                            f"{all_states['queued']} queued    ·    {all_states['failed'] + all_states['interrupted']} failed or interrupted")
        self._page = max(0, min(self._page, (total-1)//PAGE))
        start = self._page*PAGE
        self._rows = rows[start:start+PAGE]
        self.previous.setEnabled(start>0)
        self.next.setEnabled(start+PAGE<total)
        self.page.setText(f"{start+1}–{start+len(self._rows)} of {total}" if total else "No matching runs")
        if self.selected not in self._rows:
            self.selected = self.project.active if self.project.active in self._rows else next(iter(self._rows),None)
        visible = [self._data[k] for k in self._rows]
        self.timeline.start = min((d["created"] for d in visible), default=0)
        end = max((d["created"]+d["metrics"]["elapsed_s"] for d in visible), default=0)
        self.timeline.span = max(.001, end-self.timeline.start)
        self.axis.setText(f"Shared time range   ·   {_span(self.timeline.span)}   ·   end dot shows current state"
                          if visible else "Submit a job to begin")
        with QSignalBlocker(self.runs):
            self.runs.setRowCount(len(visible))
            for index, d in enumerate(visible):
                job = self.project.jobs[d["id"]]
                elapsed, f = d["metrics"]["elapsed_s"], d["fraction"]
                values = (job["created"][11:19], d["operation"] + ("  ↻" if d["parent"] else ""),
                          d["state"].capitalize(), _span(elapsed), f"{f:.1%}" if f is not None else "—", "")
                tip = f"{d['operation']}  ·  {job['created']}\n{d['id']}"
                if d["parent"]:
                    tip += "\nRetry of "+d["parent"]
                for col, value in enumerate(values):
                    item = self.runs.item(index,col)
                    if item is None:
                        item = QTableWidgetItem()
                        self.runs.setItem(index,col,item)
                    item.setText(value)
                    item.setToolTip(tip)
                    if col == 2:
                        item.setForeground(QColor(COLORS.get(d["state"], MUTED)))
                    if col == 5:
                        item.setData(Qt.ItemDataRole.UserRole, [d["created"], elapsed, d["events"], d["state"]])
            if self.selected:
                target = self._rows.index(self.selected)
                if self.runs.currentRow() != target:
                    self.runs.setCurrentCell(target, 0)
        self.runs.viewport().update()
        self._details()

    def _details(self):
        a = self._data.get(self.selected)
        b = self._data.get(self.reference)
        self.jump.setEnabled(bool(a))
        self.pin.setEnabled(bool(a))
        self.clear.setEnabled(bool(b))
        self.stop.setEnabled(bool(a and not self.project.read_only and a["state"] in {"queued","running","paused"}))
        self.ref_label.setText(f"B  ·  {b['operation']}  {b['id'][:7]}" if b else "Choose a baseline")
        self.selected_label.setText(f"A  ·  {a['operation']}  {a['id'][:7]}" if a else "No run selected")
        if not a:
            self.progress.show_lines([], "—")
            self.detail.setText("Select a run to see its journal, measurements and elapsed time.")
            self.events.setRowCount(0)
            self.metrics.setRowCount(0)
            self.points.setRowCount(0)
            self.metric_box.clear()
            self.chart.show_lines([], "No samples to display")
            self.plot_info.clear()
            self.chart_scope.clear()
            self._last_detail = ()
            return
        job = self.project.jobs[self.selected]
        f, eta = a["fraction"], a["eta_s"]
        label = f"{f:.1%}" if f is not None else a["state"].capitalize()
        if f is not None and a["state"] != "running":
            label += "  ·  "+a["state"].capitalize()
        elif eta is not None:
            label += f"  ·  ~{_span(eta)} left"
        self.progress.show_lines([("", BLUE, [(x,y,None) for x,y in a["series"].get("progress_pct", [])])], label)
        note = job.get("error") or job.get("message") or a["state"].capitalize()
        if a["parent"]:
            note = f"Retry of {a['parent'][:7]}    ·    "+note
        if isinstance(job.get("result"), dict):
            if job["result"].get("status"):
                note += "    ·    "+str(job["result"]["status"])
            if job["result"].get("file") == "result.json":
                note += "    ·    Large result stored on disk. Inspect run to open."
        self.detail.setText(note.replace("\n", " "))
        self.detail.setToolTip(note)
        observed = self._observed.get(self.selected, ())
        event_key = (self.selected,len(a["events"]),observed[-1][0] if observed else None)
        if event_key != self._last_detail:
            rows = [(s, state.capitalize(), job.get("error") if state in {"failed","interrupted"} else "Journal")
                    for s,state in a["events"]]
            rows.extend((s, f"{f:.1%}" if f is not None else "Sample", msg) for s,f,msg in observed)
            populate(self.events, ["Elapsed s","State","Detail"], sorted(rows, key=lambda r:r[0]))
            self.events.scrollToBottom()
        self._last_detail = event_key
        measures = list(a["metrics"])
        if b:
            measures.extend(k for k in b["metrics"] if k not in measures)
        rows = []
        for k in measures:
            av, bv = a["metrics"].get(k), b["metrics"].get(k) if b else None
            delta = av-bv if av is not None and bv is not None else None
            rows.append([k, _fmt(av), _fmt(bv), f"{delta:+.5g}" if delta is not None else "—"])
        self._grid(self.metrics, ["Measure", "A", "B", "A − B"], rows)
        curves = list(a["series"])
        if b:
            curves.extend(k for k in b["series"] if k not in curves)
        keys = ["curve:"+k for k in curves]+["runs:"+k for k in measures]
        old = self.metric_box.currentData()
        if keys != [self.metric_box.itemData(i) for i in range(self.metric_box.count())]:
            with QSignalBlocker(self.metric_box):
                self.metric_box.clear()
                for key in keys:
                    self.metric_box.addItem(key.split(":",1)[1].replace("_", " "), key)
                default = "curve:loss" if "loss" in a["series"] else "runs:elapsed_s"
                if old in keys and (not curves or old != "runs:elapsed_s"):
                    default = old
                self.metric_box.setCurrentIndex(keys.index(default) if default in keys else 0)
        self._plot()

    @staticmethod
    def _grid(grid, headers, rows):
        if grid.rowCount() != len(rows) or grid.columnCount() != len(headers):
            populate(grid, headers, rows)
        else:
            for i, row_data in enumerate(rows):
                for j, value in enumerate(row_data):
                    item = grid.item(i,j)
                    if item.text() != str(value):
                        item.setText(str(value))
                        item.setToolTip(str(value))

    def _plot(self):
        key = self.metric_box.currentData()
        if not self.selected or not key:
            return
        scope, name = key.split(":", 1)
        lines = []
        rows = []
        if scope == "curve":
            unit = "Layer" if name in DEPTH else "Seconds since queue" if name == "progress_pct" else "Step"
            for k, label, color in ((self.selected, "A", TEAL), (self.reference, "B", VIOLET)):
                if k and name in self._data[k]["series"]:
                    steps = self._data[k]["series"][name]
                    lines.append((label, color, [(x, y, None) for x,y in steps]))
                    rows.extend((label, _fmt(x), _fmt(y)) for x,y in steps)
            self.chart_scope.setText("Selected curves")
            if name in DEPTH:
                info = "Measured by encoder depth  ·  layer 0 is the patch embedding"
            elif name=="progress_pct":
                info = "Progress sampled while open  ·  latest 240 readings"
            else:
                info = "Recorded steps  ·  training results retain up to 100 final steps"
            headers = ["Run", unit, "Value"]
        else:
            unit = "Run order"
            values = []
            for i, k in enumerate(reversed(self._rows), 1):
                d = self._data[k]
                if name in d["metrics"]:
                    y = d["metrics"][name]
                    values.append((i,y,k))
                    rows.append((i,d["operation"],d["id"][:7],_fmt(y)))
            lines.append((name, BLUE, values))
            self.chart_scope.setText("Visible runs")
            headers = ["Order","Operation","Run","Value"]
            info = "Oldest first  ·  click a point to inspect  ·  unavailable values omitted"
        self.chart.show_lines(lines, name, unit)
        self.plot_info.setText(info)
        self._grid(self.points, headers, rows)

    def snapshot(self, allowed=None):
        """Copy one page of journal timings, scalar metrics and sampled curves.

        Project inputs, free-form messages and failure details never leave the UI.
        An explicit job scope also removes process samples and unrelated references.
        """
        self.refresh()
        ids = self._rows if allowed is None else [k for k in self._rows if k in allowed]
        ref = self.reference if allowed is None or self.reference in allowed else None
        keys = list(ids)
        if ref and ref not in keys:
            keys.append(ref)
        records = []
        for k in keys:
            d = self._data[k]
            records.append({**d, "parent": d["parent"] if d["parent"] in keys else None,
                            "events":[list(e) for e in d["events"]], "metrics":dict(d["metrics"]),
                            "series":{s:[list(e) for e in pts] for s,pts in d["series"].items()}})
        selected = self.selected if self.selected in ids else None
        delta = {}
        if ref and selected:
            a, b = self._data[selected]["metrics"], self._data[ref]["metrics"]
            delta = {k:a[k]-b[k] for k in a.keys() & b.keys()}
        return {"runs":records, "selected":selected, "reference":ref, "delta":delta,
                "metric":self.metric_box.currentData() if selected else None,
                "worker":[dict(s) for s in self._samples] if allowed is None else []}

    def export_csv(self, path):
        """Export visible attempt metrics, retained steps and journal durations."""
        with open(path, "w", encoding="utf-8", newline="") as stream:
            out = csv.writer(stream)
            out.writerow(["job", "operation", "state", "kind", "coordinate", "measure", "value"])
            for d in self.snapshot()["runs"]:
                op = d["operation"]
                if not re.fullmatch(r"[a-zA-Z0-9_.]+",op):
                    op = "'"+op
                key = [d["id"],op,d["state"]]
                for name, val in d["metrics"].items():
                    out.writerow(key+["scalar","",name,val])
                for elapsed, state in d["events"]:
                    out.writerow(key+["event",elapsed,"elapsed_s",state])
                for name, pairs in d["series"].items():
                    for x, y in pairs:
                        unit = "layer" if name in DEPTH else "elapsed_s" if name=="progress_pct" else "step"
                        out.writerow(key+[unit,x,name,y])

    def _save(self, kind):
        path = QFileDialog.getSaveFileName(self, "Export visible runs", "runs."+kind,
                                            f"{kind.upper()} (*.{kind})")[0]
        if path:
            try:
                if kind=="csv":
                    self.export_csv(path)
                elif not self.grab().save(path,"PNG"):
                    raise OSError("Could not write the image")
            except OSError as exc:
                QMessageBox.warning(self, "Export failed", str(exc))
