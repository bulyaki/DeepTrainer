"""Scrub a committed rollout without rerunning inference."""
from PySide6.QtCore import QByteArray, QPointF, QRectF, QSignalBlocker, QTimer, Qt
from PySide6.QtGui import QColor, QImage, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import (QComboBox, QHBoxLayout, QLabel, QPushButton, QSlider,
                               QVBoxLayout, QWidget)

from .model_map import BLUE, GOLD, INK, MUTED, TEAL, TEXT, VIOLET, shade
from .views import populate, table


def control_example():
    return dict(sequence=0, step=1)


def _values(values):
    return "   ".join(f"{v:+.4f}" for v in values)


class _Canvas(QWidget):
    def __init__(self, plot):
        super().__init__()
        self.plot = plot
        self.hits = []
        self.setMinimumSize(285, 166)
        self.setAccessibleName("Candidate trajectories and goal error. Select a sequence and step above.")

    def mousePressEvent(self, event):
        if self.hits:
            distance, i, step = min(((event.position()-p).manhattanLength(), i, j)
                                    for p, i, j in self.hits)
            if distance < 20:
                self.plot.control(dict(sequence=i, step=step))

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.fillRect(self.rect(), QColor(INK))
        self.hits = []
        data = self.plot.data
        if not data:
            p.setPen(QColor(MUTED))
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "Compare actions to plot their predicted costs")
            return
        current, step = self.plot.state["sequence"], self.plot.state["step"]
        rows, h = data["candidates"], data["horizon"]
        ac = data["mode"] == "vjepa2-ac"
        left = min(self.width()*.45, self.height() * (1.5 if ac else 1.15))
        height = self.height()-59.
        side = min(left-35., height)
        cost = QRectF(left+43., 30., self.width()-left-62., height)
        xy = QRectF((left-side)/2., 30.+(height-side)/2., side, side)

        def label(x, y, text, color=TEXT):
            p.setPen(QColor(color))
            p.drawText(QPointF(x, y), text)

        if ac:
            label(12, 19, "Observed  →  Goal")
            tile = min(height, (left-24)/2.)
            for i, image in enumerate(self.plot.images):
                p.drawImage(QRectF(8+i*(tile+6), 30, tile, tile), image)
            if height > tile+48:
                w = (2*tile+6)/16
                z = (height-tile-21)/16
                for j, error in enumerate(rows[current]["steps"][step]["residual"]):
                    t = min(1., error/self.plot.error_max)
                    p.fillRect(QRectF(8+j%16*w, 43+tile+j//16*z, w, z),
                               QColor.fromRgbF(.13+.84*t,.19+.42*t,.37-.18*t))
                label(8, self.height()-10, f"Patch MAE  0 – {self.plot.error_max:.3f}", GOLD)
            else:
                label(8, self.height()-10, "Goal shown for scoring", MUTED)
        else:
            label(10, 19, "Predicted position")
            p.setPen(QPen(shade(MUTED, 65), .8))
            for i in range(5):
                p.drawLine(xy.topLeft()+QPointF(i*side/4, 0), xy.bottomLeft()+QPointF(i*side/4, 0))
                p.drawLine(xy.topLeft()+QPointF(0, i*side/4), xy.topRight()+QPointF(0, i*side/4))
            label(xy.left(), self.height()-9, "Image XY  ·  0–1", MUTED)
            goal = xy.topLeft()+QPointF(*(a*side for a in data["goal"]))
            p.setPen(QPen(QColor(GOLD), 2.))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawEllipse(goal, 9, 9)
            label(min(goal.x()+9, xy.right()-32), max(39., goal.y()-9), "Goal", GOLD)

        def time_x(j):
            return cost.left()+j/h*cost.width()

        label(cost.left(), 19, "Goal MAE   ↓")
        if cost.width() > 273:
            label(cost.left()+106, 19, "● Selected", TEAL)
            label(cost.left()+192, 19, "● No action", VIOLET)
        for j in range(5):
            y = cost.bottom()-cost.height()*j/4
            p.setPen(QPen(shade(MUTED, 65), .8))
            p.drawLine(QPointF(cost.left(), y), QPointF(cost.right(), y))
            tick = self.plot.floor+self.plot.span*j/4
            label(cost.left()-47, y+4, f"{tick:.4f}", MUTED)
        p.setPen(QPen(shade(TEXT, 145), 1., Qt.PenStyle.DashLine))
        p.drawLine(QPointF(time_x(step), cost.top()), QPointF(time_x(step), cost.bottom()))
        for j in sorted(set(range(h+1)) if h*29 < cost.width() else {0, h, step}):
            label(time_x(j)-4, self.height()-9, str(j), TEAL if j == step else MUTED)
        for i in sorted(range(len(rows)), key=lambda k: (k == current, k == data["winner"], k == 0)):
            active = i == current
            color = TEAL if active else GOLD if i == data["winner"] else VIOLET if i == 0 else BLUE
            line = shade(color, 255 if active or i in (0, data["winner"]) else 83)
            paths = [[QPointF(time_x(j), cost.bottom()-(s["cost"]-self.plot.floor)/self.plot.span*cost.height())
                      for j, s in enumerate(rows[i]["steps"])]]
            if not ac:
                paths.append([xy.topLeft()+QPointF(*(v*side for v in s["pose"])) for s in rows[i]["steps"]])
            for path in paths:
                p.setPen(QPen(line, 2.6 if active else 1.3))
                p.setBrush(Qt.BrushStyle.NoBrush)
                p.drawPolyline(QPolygonF(path))
                self.hits.extend((pt, i, j) for j, pt in enumerate(path))
                p.setBrush(line)
                p.drawEllipse(path[step if active else -1], 4 if active else 2, 4 if active else 2)


class Plot(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.data = None
        self.state = {}
        self.images = []
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.summary = QLabel("Simulation only")
        self.summary.setWordWrap(True)
        layout.addWidget(self.summary)
        bar = QHBoxLayout()
        self.sequence = QComboBox()
        self.sequence.setAccessibleName("Candidate sequence")
        self.play = QPushButton("Replay")
        self.step = QSlider(Qt.Orientation.Horizontal)
        self.step.setAccessibleName("Predicted step, zero is observed")
        self.counter = QLabel()
        for widget in (self.sequence, self.play, self.step, self.counter):
            bar.addWidget(widget)
        layout.addLayout(bar)
        self.canvas = _Canvas(self)
        layout.addWidget(self.canvas, 2)
        self.detail = QLabel()
        self.detail.setWordWrap(True)
        self.detail.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        layout.addWidget(self.detail)
        self.values = table("Step costs and scaled actions for this sequence")
        self.values.setMinimumHeight(74)
        self.values.setMaximumHeight(185)
        layout.addWidget(self.values, 1)
        self.timer = QTimer(self)
        self.timer.setInterval(550)
        self.timer.timeout.connect(self._advance)
        self.play.clicked.connect(self._toggle)
        self.sequence.currentIndexChanged.connect(lambda i: self.control(dict(sequence=i)))
        self.step.valueChanged.connect(lambda j: self.control(dict(step=j)))
        self.values.cellClicked.connect(lambda row, _: self.control(dict(step=row)))
        self.setEnabled(False)

    def load(self, data):
        self._stop()
        self.data = data
        self.images = [QImage.fromData(QByteArray.fromBase64(png.encode("ascii")), "PNG")
                       for png in data["previews"]]
        costs = [s["cost"] for row in data["candidates"] for s in row["steps"]]
        margin = max(.0001, .07*(max(costs)-min(costs)))
        self.floor = max(0., min(costs)-margin)
        self.span = max(costs)+margin-self.floor
        self.error_max = max(1e-8, max(max(s["residual"]) for row in data["candidates"] for s in row["steps"]))
        self.state = {}
        with QSignalBlocker(self.sequence), QSignalBlocker(self.step):
            self.sequence.clear()
            for i, row in enumerate(data["candidates"]):
                mark = "★ " if i == data["winner"] else ""
                self.sequence.addItem(f"{mark}{row['name']}   {row['terminal']:.5f}")
            self.step.setRange(0, data["horizon"])
        model = data["model"]
        best = data["candidates"][data["winner"]]
        self.summary.setText(f"{model['predictor']}   ·   {model['training']}\n"
                             f"Best   {best['name']}   {best['terminal']:.6f}     |     "
                             f"No action   {data['candidates'][0]['terminal']:.6f}     |     Simulation only")
        self.setEnabled(True)
        self.control(dict(sequence=data["winner"], step=data["horizon"]))

    def _stop(self):
        self.timer.stop()
        self.play.setText("Replay")

    def hideEvent(self, event):
        self._stop()
        super().hideEvent(event)

    def _toggle(self):
        if self.timer.isActive():
            self._stop()
        else:
            self.control(dict(step=0, replay=True))

    def _advance(self):
        j = self.state["step"]+1
        if j <= self.data["horizon"]:
            self.control(dict(step=j, replay=j < self.data["horizon"]))
        else:
            self._stop()

    def control(self, settings):
        if not self.data or not isinstance(settings, dict) or settings.keys()-{"sequence", "step", "replay"}:
            raise ValueError("Load a rollout and choose sequence, step or replay")
        i, j = (settings.get(k, self.state.get(k, 0)) for k in ("sequence", "step"))
        replay = settings.get("replay", False)
        if (type(i) is not int or not 0 <= i < len(self.data["candidates"]) or
                type(j) is not int or not 0 <= j <= self.data["horizon"] or type(replay) is not bool):
            raise ValueError("Choose a valid candidate and step")
        if replay and j == self.data["horizon"]:
            j = 0
        row = self.data["candidates"][i]
        model = self.data["model"]
        if self.state.get("sequence") != i:
            populate(self.values, ["Step", "Goal MAE", "Cosine", "Drift", *model["axes"]],
                     [[n, s["cost"], s["cosine"], s["drift"], *(row["actions"][n-1] if n else [])]
                      for n, s in enumerate(row["steps"])])
        self.state = dict(sequence=i, step=j)
        step = row["steps"][j]
        action = row["actions"][j-1] if j else None
        with QSignalBlocker(self.sequence), QSignalBlocker(self.step):
            self.sequence.setCurrentIndex(i)
            self.step.setValue(j)
        self.values.selectRow(j)
        self.values.scrollToItem(self.values.item(j, 0))
        self.counter.setText(f"{j} / {self.data['horizon']}")
        self.detail.setText(f"Step {j}  ·  MAE {step['cost']:.6f}  ·  Horizon mean {row['mean_cost']:.6f}"
                            f"  ·  Action scale {self.data['scale']:g}\n"
                            f"Position   {_values(step['pose'])}   ·   {model['units']}")
        if replay:
            self.play.setText("Pause")
            self.timer.start()
        else:
            self._stop()
        self.canvas.update()
        return dict(**self.state, replay=replay, winner=self.data["winner"], action=action,
                    terminal=row["terminal"], mean_cost=row["mean_cost"], measurement=step)
