"""Read-only numeric and evidence views. Rendering never changes a measurement."""
import json
import math

from PySide6.QtCore import Qt, QPointF
from PySide6.QtGui import QColor, QPainter, QPen, QPainterPath
from PySide6.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QTableWidget,
    QTableWidgetItem, QHeaderView, QPlainTextEdit, QLabel, QComboBox, QDoubleSpinBox,
    QCheckBox, QStackedWidget, QAbstractItemView, QSplitter, QPushButton)


def pretty(value):
    return json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False)


def display(value):
    if value is None:
        return "Missing"
    if type(value) is float:
        return f"{value:.6g}"
    return str(value)


def finite(value):
    return type(value) in (float, int) and math.isfinite(value)


def table(label):
    widget = QTableWidget()
    widget.setAccessibleName(label)
    widget.setAlternatingRowColors(True)
    widget.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
    widget.verticalHeader().setDefaultSectionSize(28)
    widget.horizontalHeader().setMinimumSectionSize(58)
    return widget


def populate(widget, headers, rows):
    widget.setUpdatesEnabled(False)
    widget.clear()
    widget.setColumnCount(len(headers))
    widget.setHorizontalHeaderLabels(headers)
    widget.setRowCount(len(rows))
    for i, row in enumerate(rows):
        for j, value in enumerate(row):
            item = QTableWidgetItem(display(value))
            item.setToolTip(str(value))
            widget.setItem(i, j, item)
    widget.resizeColumnsToContents()
    for col in range(len(headers)):
        widget.setColumnWidth(col, min(420, widget.columnWidth(col)+12))
    widget.setUpdatesEnabled(True)


class Plot(QWidget):
    def __init__(self):
        super().__init__()
        self.values = []
        self.setMinimumHeight(120)

    def paintEvent(self, event):
        if not self.values:
            return
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.fillRect(self.rect(), QColor("#101820"))
        x, y, w, h = 14, 28, self.width()-28, self.height()-58
        p.setPen(QColor("#b0c3d5"))
        p.drawText(x, 18, display(self.high))
        p.drawText(x, self.height()-10, display(self.low))
        if self.histogram:
            counts = [0]*24
            for v in self.values:
                if finite(v):
                    counts[min(23, max(0, int(24*(v-self.low)/(self.high-self.low))))] += 1
            for i, n in enumerate(counts):
                height = round(n*h/max(1, max(counts)))
                p.fillRect(x+int(i*w/24), y+h-height, max(1,int(w/24)-2), height, QColor("#5ad2bd"))
        else:
            path = QPainterPath()
            gap = True
            for i, v in enumerate(self.values):
                if not finite(v):
                    gap = True
                    continue
                t = max(0, min(1, (v-self.low)/(self.high-self.low)))
                point = QPointF(x+w*i/max(1,len(self.values)-1), y+h*(1-t))
                (path.moveTo if gap else path.lineTo)(point)
                gap = False
            p.setPen(QPen(QColor("#5ad2bd"), 1.8))
            p.drawPath(path)
        p.end()


class Matrix(QWidget):
    def __init__(self):
        super().__init__()
        box = QVBoxLayout(self)
        self.title = QLabel("Select a tensor or run a prediction.")
        self.title.setWordWrap(True)
        box.addWidget(self.title)
        controls = QHBoxLayout()
        self.mode = QComboBox()
        self.mode.addItems(["Heatmap", "Table", "Line", "Histogram"])
        self.mode.setAccessibleName("Render mode")
        controls.addWidget(self.mode)
        self.limits = []
        for label, value in [("Min", -1), ("Max", 1)]:
            control = QDoubleSpinBox()
            control.setRange(-1e12, 1e12)
            control.setDecimals(5)
            control.setValue(value)
            control.setAccessibleName(label)
            control.editingFinished.connect(self.draw)
            self.limits.append(control)
            controls.addWidget(control)
        self.symmetric = QCheckBox("± Zero")
        self.symmetric.setChecked(True)
        self.symmetric.toggled.connect(self.draw)
        controls.addWidget(self.symmetric)
        fit = QPushButton("Fit")
        fit.clicked.connect(self.fit)
        controls.addWidget(fit)
        box.addLayout(controls)
        self.stack = QStackedWidget()
        self.grid = table("Numeric tensor cells")
        self.plot = Plot()
        self.stack.addWidget(self.grid)
        self.stack.addWidget(self.plot)
        box.addWidget(self.stack, 1)
        self.summary = QLabel()
        self.summary.setWordWrap(True)
        box.addWidget(self.summary)
        self.rows = []
        self.mode.currentIndexChanged.connect(self.draw)

    def load(self, title, rows, row=0, column=0):
        if not rows:
            return
        if not isinstance(rows[0], list):
            rows = [rows]
        self.rows = [line[:64] for line in rows[:64]]
        self.offset = (row, column)
        self.title.setText(title)
        self.fit()

    def fit(self):
        extremes = [abs(v) for line in self.rows for v in line if finite(v)]
        bound = max(max(extremes, default=1), .00001)
        self.limits[0].setValue(-bound)
        self.limits[1].setValue(bound)
        self.draw()

    def draw(self):
        if not self.rows:
            return
        lo, hi = [control.value() for control in self.limits]
        if self.symmetric.isChecked():
            hi = max(abs(lo), abs(hi))
            lo = -hi
        if hi <= lo:
            self.summary.setText("Maximum must exceed minimum.")
            return
        values = [v for line in self.rows for v in line]
        valid = [v for v in values if finite(v)]
        clipped = sum(not lo <= v <= hi for v in valid)
        mean = display(sum(valid)/len(valid)) if valid else "Unavailable"
        self.summary.setText(f"Visible tile   ·   {len(valid)} finite   ·   {len(values)-len(valid)} missing or nonfinite"
                             f"   ·   {clipped} clipped   ·   mean {mean}")
        mode = self.mode.currentText()
        if mode in ("Line", "Histogram"):
            self.plot.values, self.plot.low, self.plot.high = values, lo, hi
            self.plot.histogram = mode == "Histogram"
            self.stack.setCurrentWidget(self.plot)
            self.plot.update()
            return
        self.stack.setCurrentWidget(self.grid)
        r, c = self.offset
        populate(self.grid, [str(c+i) for i in range(len(self.rows[0]))], self.rows)
        self.grid.setVerticalHeaderLabels([str(r+i) for i in range(len(self.rows))])
        for i, line in enumerate(self.rows):
            for j, value in enumerate(line):
                cell = self.grid.item(i,j)
                cell.setToolTip(f"[{r+i}, {c+j}]  {display(value) if not finite(value) else repr(value)}")
                if mode == "Heatmap" and finite(value):
                    t = min(1,max(0,(value-lo)/(hi-lo)))
                    strength = abs(2*t-1)
                    end = (20,116,113) if t >= .5 else (136,64,61)
                    rgb = [round(a+(b-a)*strength) for a,b in zip((29,39,52), end)]
                    cell.setBackground(QColor(*rgb))
                    cell.setForeground(QColor("#ffffff"))
                    if value < lo or value > hi:
                        cell.setText(("↓ " if value < lo else "↑ ") + display(value))


class Evidence(QWidget):
    def __init__(self):
        super().__init__()
        layout = QVBoxLayout(self)
        self.title = QLabel("Run an operation to record evidence.")
        self.title.setWordWrap(True)
        layout.addWidget(self.title)
        split = QSplitter(Qt.Orientation.Vertical)
        self.summary = table("Recorded measurements")
        self.raw = QPlainTextEdit()
        self.raw.setReadOnly(True)
        self.raw.setAccessibleName("Evidence JSON")
        split.addWidget(self.summary)
        split.addWidget(self.raw)
        layout.addWidget(split)
        self.raw.setMaximumBlockCount(12000)

    def show_data(self, title, result):
        self.title.setTextFormat(Qt.TextFormat.PlainText)
        self.title.setText(title)
        rows = []
        if isinstance(result, dict):
            for key, value in result.items():
                if not isinstance(value, (dict,list)):
                    rows.append((key, value))
            for key, value in result.items():
                if isinstance(value, (list,dict)):
                    rows.append((key, f"{len(value)} items"))
        populate(self.summary, ["Measurement", "Value"], rows)
        text = pretty(result)
        if len(text) > 160000:
            text = text[:160000] + "\n… Preview limited. Open the run folder for the complete record."
        self.raw.setPlainText(text)
