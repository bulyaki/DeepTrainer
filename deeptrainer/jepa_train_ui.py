"""Interactive checkpoint curves and visibility map for I-JEPA training."""
from PySide6.QtCore import QPointF, QRectF, QSignalBlocker, Qt, Signal
from PySide6.QtGui import QColor, QPainter, QPen
from PySide6.QtWidgets import QComboBox, QVBoxLayout, QWidget

from .jepa_ui import _text, label, row, slider, RIGHT, CENTER
from .model_map import BLUE, GOLD, INK, MUTED, TEAL, TEXT, VIOLET, shade


_METRICS = {
    "loss": ("Training loss", TEAL, "Smooth L1 on a new context and target mask at each step."),
    "validation_loss": ("Validation loss", GOLD, "Fixed masks on held-out images after each update."),
    "diversity": ("Patch diversity", VIOLET, "Mean feature spread across visible validation patches. Values near zero suggest collapse."),
    "gradient_norm": ("Total gradient", BLUE, "Encoder and predictor L2 norm before clipping to 1."),
    "encoder_gradient": ("Encoder gradient", TEAL, "L2 norm over unfrozen encoder parameters before clipping."),
    "ema_delta": ("Teacher update", GOLD, "Distance moved by the teacher after this encoder update."),
}


def control_example():
    return {"step": 1, "metric": "loss"}


class _Curves(QWidget):
    picked = Signal(int)

    def __init__(self):
        super().__init__()
        self.data, self.step, self.metric_key, self.areas = None, 1, "loss", []
        self.setMinimumSize(470, 300)
        self.setAccessibleName("I-JEPA loss and representation development by checkpoint")
        self.setToolTip("Select a step on either curve to inspect its target patch mask.")

    def mousePressEvent(self, event):
        if self.data:
            for box in self.areas:
                if box.contains(event.position()):
                    x = (event.position().x()-box.left()) / box.width()
                    self.picked.emit(1+round(x*(self.data["steps"]-1)))
                    return

    def paintEvent(self, event):
        self.areas = []
        with QPainter(self) as painter:
            painter.fillRect(self.rect(), QColor(INK))
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            if not self.data:
                _text(painter, QRectF(self.rect()), "Run a training study to compare checkpoints.", MUTED, CENTER)
                return
            w, h = self.width(), self.height()
            side = min(205, w*.3)
            self._curve(painter, QRectF(10, 4, w-side-23, h*.5-6), ("loss", "validation_loss"))
            diagnostic = "diversity" if self.metric_key in ("loss", "validation_loss") else self.metric_key
            self._curve(painter, QRectF(10, h*.5+3, w-side-23, h*.5-6), (diagnostic,))
            current = self.data["history"][self.step-1]
            edge = min(side-18, h-151)
            x, y = w-side+(side-edge)/2, 42
            _text(painter, QRectF(w-side, 8, side, 24), "Training mask", TEXT, CENTER, 13, True)
            dim = self.data["grid"][1]
            tile = edge / dim
            mask = set(current["masked"])
            for i in range(dim**2):
                box = QRectF(x+i%dim*tile, y+i//dim*tile, tile, tile).adjusted(.4, .4, -.4, -.4)
                painter.fillRect(box, QColor(GOLD if i in mask else "#246458"))
            for i, (text, color) in enumerate(((f"{len(mask)} targets", GOLD),
                    (f"{dim**2-len(mask)} visible", TEAL), (f"Image {current['image']+1}", MUTED),
                    (f"Step {self.step} / {self.data['steps']}", TEXT))):
                _text(painter, QRectF(w-side, y+edge+7+i*22, side, 20), text, color, CENTER, 12, i==3)

    def _curve(self, p, box, keys):
        history = self.data["history"]
        selected = history[self.step-1]
        area = box.adjusted(59, 43, -16, -22)
        self.areas.append(area)
        vals = [row[k] for row in history for k in keys]
        lo, hi = min(vals), max(vals)
        margin = max((hi-lo)*.12, abs(hi)*.005, 1e-7)
        lo, hi = max(0., lo-margin), hi+margin
        def x(i):
            return area.left()+area.width()*(i/(len(history)-1) if len(history)>1 else .5)
        for i in range(3):
            y = area.top()+i*area.height()/2
            p.setPen(QPen(QColor("#26374a"), 1))
            p.drawLine(QPointF(area.left(), y), QPointF(area.right(), y))
            value = hi-(hi-lo)*i/2
            _text(p, QRectF(box.left()-7, y-8, 61, 16), f"{value:.4g}", MUTED, RIGHT, 10)
        for i in sorted(set((0, len(history)-1, (len(history)-1)//2))):
            _text(p, QRectF(x(i)-27, area.bottom()+4, 54, 16), str(i+1), MUTED, CENTER, 11)
        p.setPen(QPen(shade(TEXT, 120), 1, Qt.PenStyle.DashLine))
        p.drawLine(QPointF(x(self.step-1), area.top()), QPointF(x(self.step-1), area.bottom()))
        for lane, key in enumerate(keys):
            title, color, _ = _METRICS[key]
            width = box.width()/len(keys)
            rect = QRectF(box.left()+lane*width, box.top(), width, 19)
            _text(p, rect, title, color, size=12, bold=True)
            _text(p, rect.translated(0, 16), f"{selected[key]:.6g}", TEXT, size=12)
            points = [QPointF(x(i), area.bottom()-area.height()*(r[key]-lo)/(hi-lo))
                      for i, r in enumerate(history)]
            p.setPen(QPen(QColor(color), 2.4 if key == self.metric_key else 1.7))
            for a, b in zip(points, points[1:]):
                p.drawLine(a, b)
            p.setBrush(QColor(color))
            p.drawEllipse(points[self.step-1], 3.5, 3.5)


class Plot(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.data = None
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        self.header = label(outer, "Context encoder   →   predictor   →   teacher target", TEXT, 14, True, True)
        line = row(outer)
        self.metric_box = QComboBox()
        self.metric_box.setAccessibleName("Selected training metric")
        for k, (title, _, _) in _METRICS.items():
            self.metric_box.addItem(title, k)
        line.addWidget(self.metric_box)
        self.step = slider(line, "Training checkpoint", 1, 1)
        self.step.setMinimum(1)
        self.number = label(line, "–", TEAL, 13, True)
        self.curves = _Curves()
        outer.addWidget(self.curves, 1)
        self.detail = label(outer, "", TEXT, 13, True, True)
        self.note = label(outer, "", MUTED, 12, False, True)
        self.step.valueChanged.connect(self._display)
        self.metric_box.currentIndexChanged.connect(self._display)
        self.curves.picked.connect(self.step.setValue)

    def load(self, data):
        if data.get("schema") != "DEEPTRAINER.ijepa-training/1" or not data.get("history"):
            raise ValueError("Expected a completed I-JEPA training run")
        self.data = self.curves.data = data
        self.header.setText(f"{'Demo initializer' if data['demo_encoder'] else 'Local encoder'}    /    "
                            f"{data['trained_parameters']:,} trained    /    {data['frozen_parameters']:,} frozen    /    "
                            f"{data['plan']['optimizer'].upper()} at {data['plan']['lr']:.4g}")
        with QSignalBlocker(self.step):
            self.step.setRange(1, data["steps"])
            self.step.setValue(data["steps"])
        self._display()

    def _display(self):
        if self.data is None:
            return
        key, step = self.metric_box.currentData(), self.step.value()
        current = self.data["history"][step-1]
        self.curves.metric_key, self.curves.step = key, step
        self.curves.update()
        self.number.setText(f"{step} / {self.data['steps']}")
        kind = "Earlier run" if step <= self.data["resumed_from"] else "Saved"
        related = "ema_delta" if key == "diversity" else "diversity"
        self.detail.setText(f"{kind}   ·   {current['checkpoint']}   /   {_METRICS[key][0]} {current[key]:.6g}"
                            f"   /   {_METRICS[related][0]} {current[related]:.5g}")
        self.note.setText(_METRICS[key][2] + "  Gold squares mark patches excluded from the context encoder.")

    def control(self, settings):
        if self.data is None or not isinstance(settings, dict) or settings.keys() - {"step", "metric"}:
            raise ValueError("Load a run and use step or metric")
        step = settings.get("step", self.step.value())
        metric = settings.get("metric", self.metric_box.currentData())
        if type(step) is not int or not 1 <= step <= self.data["steps"] or type(metric) is not str or metric not in _METRICS:
            raise ValueError("Unknown checkpoint or metric")
        self.metric_box.setCurrentIndex(self.metric_box.findData(metric))
        self.step.setValue(step)
        record = self.data["history"][step-1]
        return dict(step=step, metric=metric, value=record[metric], checkpoint=record["checkpoint"],
                    in_current_run=step > self.data["resumed_from"])
