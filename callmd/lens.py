"""Linked token, readout and intervention charts for the desktop."""
from PySide6.QtCore import Qt, QRectF, QPointF, Signal
from PySide6.QtGui import QColor, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import (QAbstractItemView, QDialog, QDialogButtonBox,
                               QLabel, QTableWidget, QTableWidgetItem, QVBoxLayout)

from .charts import PatternChart
from .model_map import BLUE, GOLD, INK, MUTED, TEAL, TEXT, VIOLET, shade

COLORS = (GOLD, TEAL, VIOLET, BLUE, "#fc93b2")


def token(label):
    return label.replace(" ", "·").replace("\n", "↵").replace("\t", "⇥").replace("\r", "␍")


def _effects(data):
    return {(e["layer"], e["head"]): e for e in data.get("effects", [])}


def readings(mode, data, layer, head, pos):
    """Numeric alternatives for the selected query, including omitted links."""
    pred = data["predictions"][pos]
    if mode == "flow":
        weights = data["layers"][layer]["attention"][head][pos]
        return (["Position", "Token", "ID", "Attention (%)"],
                [[i+1, token(data["labels"][i]), data["ids"][i], f"{100*p:.4f}"]
                 for i, p in enumerate(weights[:pos+1])])
    if mode == "lens":
        labels = [f"{token(t['label'])} [{t['id']}] (%)" for t in pred["top"]]
        return (["Layer", "Top guess", "ID", "Top (%)", *labels],
                [[i+1, token(r["label"]), r["id"], f"{100*r['p']:.8g}",
                  *(f"{100*p:.8g}" for p in r["candidates"])]
                 for i, r in enumerate(block["lens"][pos] for block in data["layers"])])
    baseline = pred["top"][0]["p"]
    cells = _effects(data)
    rows = []
    for i, block in enumerate(data["layers"]):
        for j in range(len(block["attention"])):
            result = cells.get((i, j))
            stats = ["Untested", "—", "—", "—"]
            if result:
                p = result["p"][pos]
                stats = [f"{100*p:.8g}", f"{100*(p-baseline):+.8g}",
                         result["winner"][pos], f"{result['tv'][pos]:.8g}"]
            rows.append([i+1, j+1, f"{100*baseline:.8g}", *stats])
    return ["Layer", "Head", "Baseline (%)", "After (%)", "Change (pp)", "New top ID", "Total variation"], rows


class LensChart(PatternChart):
    depth = Signal(int)
    comparison = Signal(int, int)
    views = ("flow", "lens", "effects")

    def __init__(self):
        super().__init__()
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

    def values(self):
        if not self.data or self.mode not in self.views:
            return
        dialog = QDialog(self)
        dialog.setWindowTitle("Measurement details")
        layout = QVBoxLayout(dialog)
        best = self.data["predictions"][self.pos]["top"][0]
        summary = QLabel(f"Position {self.pos+1}   /   Layer {self.layer+1}   /   Head {self.head+1}   /   "
                         f"Final choice “{token(best['label'])}” [{best['id']}] at {best['p']:.6%}\n"
                         f"Revision {self.data['revision']}\nInput IDs  " + " ".join(map(str, self.data["ids"])))
        summary.setTextFormat(Qt.TextFormat.PlainText)
        summary.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        summary.setWordWrap(True)
        layout.addWidget(summary)
        headers, rows = readings(self.mode, self.data, self.layer, self.head, self.pos)
        table = QTableWidget(len(rows), len(headers))
        table.setAccessibleName("Measurements at selected position")
        table.setHorizontalHeaderLabels(headers)
        table.verticalHeader().hide()
        table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        for i, row in enumerate(rows):
            for j, value in enumerate(row):
                table.setItem(i, j, QTableWidgetItem(str(value)))
        table.resizeColumnsToContents()
        table.setCurrentCell({"flow": self.pos, "lens": self.layer,
            "effects": self.layer * len(self.data["layers"][0]["attention"]) + self.head}[self.mode], 0)
        layout.addWidget(table)
        close = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        close.rejected.connect(dialog.reject)
        layout.addWidget(close)
        dialog.resize(840, 480)
        dialog.exec()

    def mousePressEvent(self, event):
        if self.mode not in self.views:
            super().mousePressEvent(event)
            return
        if event.button() == Qt.MouseButton.LeftButton and self.data:
            index, _ = self.hit(event.position())
            if index >= 0:
                if self.mode == "lens":
                    self.depth.emit(index)
                elif self.mode == "effects":
                    self.comparison.emit(*divmod(index, len(self.block["attention"])))
                else:
                    self.picked.emit(index)

    def keyPressEvent(self, event):
        dx, dy = {Qt.Key.Key_Left: (-1, 0), Qt.Key.Key_Right: (1, 0),
                  Qt.Key.Key_Up: (0, -1), Qt.Key.Key_Down: (0, 1)}.get(event.key(), (0, 0))
        if not self.data or not (dx or dy) or self.mode not in self.views:
            super().keyPressEvent(event)
            return
        clamp = lambda i, seq: max(0, min(i, len(seq)-1))
        if self.mode == "flow":
            self.picked.emit(clamp(self.pos + dx + dy, self.data["ids"]))
        elif self.mode == "lens":
            self.depth.emit(clamp(self.layer + dx + dy, self.data["layers"]))
        else:
            self.comparison.emit(clamp(self.layer + dy, self.data["layers"]),
                                 clamp(self.head + dx, self.block["attention"]))

    def paintEvent(self, event):
        if self.mode not in self.views or not self.data:
            super().paintEvent(event)
            return
        p = QPainter(self)
        try:
            p.setRenderHint(QPainter.RenderHint.Antialiasing)
            p.fillRect(self.rect(), QColor(INK))
            self.hits.clear()
            self.block = self.data["layers"][self.layer]
            self.pred = self.data["predictions"][self.pos]
            self.labels = [token(s) for s in self.data["labels"]]
            if self.mode == "flow":
                self.flow(p)
            elif self.mode == "lens":
                self.lens(p)
            else:
                self.effects(p)
            if self.hasFocus():
                p.setBrush(Qt.BrushStyle.NoBrush)
                p.setPen(QPen(QColor(BLUE), 2))
                p.drawRect(self.rect().adjusted(1, 1, -1, -1))
        finally:
            p.end()

    def heading(self, p, title, desc):
        self.text(p, QRectF(22, 13, self.width()-44, 30), title, TEXT, 19, True, True)
        self.text(p, QRectF(22, 43, self.width()-44, 22), desc, MUTED, 13, False, True)

    def flow(self, p):
        self.heading(p, "What feeds this token?",
                     f"Layer {self.layer+1}   /   Head {self.head+1}     •     Width at the right shows attention weight.")
        weights = self.block["attention"][self.head][self.pos][:self.pos+1]
        ordered = sorted(enumerate(weights), key=lambda pair: -pair[1])
        rows = [(i, f"{i+1}    {self.labels[i]}", value) for i, value in ordered[:6]]
        if len(ordered) > 6:
            rows.append((-1, f"Other {len(ordered)-6}", sum(v for _, v in ordered[6:])))
        w, h = self.width(), self.height()
        top, available = 99, h-155
        step = min(68, available/len(rows))
        center = top + available/2
        a, b = 194, w-158
        span = min(136, .55*available)
        y = center-span/2
        self.text(p, QRectF(23, 72, 164, 20), "CONTEXT", MUTED, 11, True, True)
        self.text(p, QRectF(b, 72, 142, 20), "READ BY", MUTED, 11, True)
        for k, (i, label, value) in enumerate(rows):
            cy = center + step * (k-(len(rows)-1)/2)
            color = MUTED if i < 0 else GOLD if i == self.pos else TEAL
            rect = QRectF(19, cy-step*.42, a-19, .84*step)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(shade(color, 27))
            p.drawRoundedRect(rect, 6, 6)
            self.text(p, rect.adjusted(10, 0, -66, 0), label, TEXT, 13, True, True)
            self.text(p, QRectF(a-69, rect.y(), 69, rect.height()), f"{value:.1%}", color, 12, True)
            if i >= 0:
                self.hits.append((rect, i, f"Position {i+1}   ·   {value:.5%}"))
            # Left endpoints stay within their row. The merged end is linear in weight.
            dy = min(step*.37, value*span/2)
            mid = (a+b)/2
            path = QPainterPath(QPointF(a, cy-dy))
            path.cubicTo(mid, cy-dy, mid, y, b, y)
            y += span*value
            path.lineTo(b, y)
            path.cubicTo(mid, y, mid, cy+dy, a, cy+dy)
            path.closeSubpath()
            p.fillPath(path, shade(color, 170 if k == 0 else 94))
        p.setBrush(shade(GOLD, 28))
        p.setPen(QPen(shade(GOLD, 155), 1))
        p.drawRoundedRect(QRectF(b, center-span/2-1, 136, span+2), 6, 6)
        self.text(p, QRectF(b, center-30, 136, 20), f"POSITION {self.pos+1}", GOLD, 11, True)
        self.text(p, QRectF(b+6, center-5, 124, 28), self.labels[self.pos], TEXT, 18, True)
        footer = "Six strongest links and their remainder" if len(ordered)>6 else "All available links"
        self.text(p, QRectF(22, h-39, w-44, 22), footer+"   /   Future tokens excluded", MUTED, 12, False, True)

    def lens(self, p):
        self.heading(p, "When does the answer emerge?",
                     "Each line tracks one of the final five guesses through the model.")
        w, h = self.width(), self.height()
        rows = [l["lens"][self.pos] for l in self.data["layers"]]
        maximum = max(max(r["candidates"]) for r in rows) or 1.
        left, top, right, bottom = 75, 121, w-47, h-100
        for i, item in enumerate(self.pred["top"]):
            x = 22 + i * (w-44)/5
            self.text(p, QRectF(x, 74, (w-44)/5-4, 22), "●  "+token(item["label"]), COLORS[i], 13, True, True)
        for j in range(5):
            y = bottom - (bottom-top)*j/4
            p.setPen(QPen(QColor("#29394e"), 1))
            p.drawLine(QPointF(left, y), QPointF(right, y))
            self.text(p, QRectF(4, y-10, left-8, 20), f"{100*maximum*j/4:.3g}%", MUTED, 11)
        step = (right-left) / max(1, len(rows)-1)
        xs = [left + i*step for i in range(len(rows))] if len(rows)>1 else [(left+right)/2]
        p.setPen(QPen(shade(TEXT, 140), 1.5, Qt.PenStyle.DashLine))
        p.drawLine(QPointF(xs[self.layer], top-12), QPointF(xs[self.layer], bottom+7))
        for i, (x, r) in enumerate(zip(xs, rows)):
            hovered = i == self.layer
            color = TEXT if hovered else MUTED
            if step >= 43 or hovered:
                self.text(p, QRectF(x-28, bottom+8, 56, 20), f"L{i+1}", color, 12, hovered)
                width = min(84, step-2) if step >= 43 else 62
                self.text(p, QRectF(x-width/2, bottom+30, width, 21), token(r["label"]), color, 13, True)
            self.hits.append((QRectF(x-step/2, top-12, step, bottom-top+67), i,
                              f"Layer {i+1}   ·   {token(r['label'])}   {r['p']:.6%}"))
        for i in reversed(range(len(self.pred["top"]))):
            color = QColor(COLORS[i])
            points = [QPointF(x, bottom-(bottom-top)*r["candidates"][i]/maximum) for x, r in zip(xs, rows)]
            p.setPen(QPen(color, 3 if i == 0 else 1.65))
            p.setBrush(Qt.BrushStyle.NoBrush)
            for first, second in zip(points, points[1:]):
                p.drawLine(first, second)
            p.setBrush(color)
            p.setPen(QPen(QColor(INK), 1.3))
            for j, q in enumerate(points):
                radius = 6 if j == self.layer else 3.6
                p.drawEllipse(q, radius, radius)
        self.text(p, QRectF(22, h-39, w-44, 22), "Below each layer    /    Top token at that depth", MUTED, 12, False, True)

    def effects(self, p):
        self.heading(p, "Which heads change the prediction?",
                     "One head disabled per run   /   Change in percentage points (pp)")
        cells = _effects(self.data)
        baseline = self.pred["top"][0]["p"]
        delta = {k: 100*(r["p"][self.pos]-baseline) for k, r in cells.items()}
        peak = max(map(abs, delta.values()), default=0)
        w, h = self.width(), self.height()
        layers, heads = len(self.data["layers"]), len(self.block["attention"])
        # A bounded viewport follows the keyboard or combo box selection.
        n, m = min(10, layers), min(10, heads)
        start_l = min(layers-n, max(0, self.layer-n//2))
        start_h = min(heads-m, max(0, self.head-m//2))
        dx, dy = min(134, (w-116)/m), min(78, (h-181)/n)
        x0, y0 = (w+57-dx*m)/2, (h+32-dy*n)/2
        for col in range(m):
            j = start_h + col
            self.text(p, QRectF(x0+col*dx, y0-31, dx, 23), f"H{j+1}", TEXT if j == self.head else MUTED, 12, True)
        for row in range(n):
            i = start_l + row
            self.text(p, QRectF(x0-75, y0+row*dy, 70, dy), f"Layer {i+1}", TEXT if i == self.layer else MUTED, 12, True)
            for col in range(m):
                j = start_h + col
                value = delta.get((i, j))
                rect = QRectF(x0+col*dx, y0+row*dy, dx, dy).adjusted(2, 2, -2, -2)
                selected = (i, j) == (self.layer, self.head)
                fill, title, note = QColor("#172332"), "—", "Untested"
                if value is not None:
                    alpha = 35 + int(200 * abs(value)/peak) if peak else 35
                    fill = shade(TEAL if value>0 else VIOLET if value<0 else MUTED, alpha)
                    title = f"{value:+.2g}" if value else "0"
                    note = f"{value:+.6g} pp"
                p.setPen(QPen(QColor(TEXT), 2) if selected else Qt.PenStyle.NoPen)
                p.setBrush(fill)
                p.drawRoundedRect(rect, 5, 5)
                if rect.height() > 15:
                    self.text(p, rect, title, INK if fill.alpha()>159 and value is not None else TEXT, 11 if dx<74 else 13, True)
                self.hits.append((rect, i*heads+j, f"Layer {i+1}   ·   Head {j+1}   ·   {note}"))
        self.text(p, QRectF(22, h-54, 155, 22), "●  Lower", VIOLET, 12, True, True)
        self.text(p, QRectF(116, h-54, 155, 22), "●  Higher", TEAL, 12, True, True)
        self.text(p, QRectF(212, h-54, w-232, 22), f"±{peak:.4g} pp   /   — Untested", MUTED, 12, False, True)
        self.text(p, QRectF(22, h-31, w-44, 21),
                  f"{len(cells)} of {layers*heads} heads tested    /    Showing {n} layers × {m} heads", MUTED, 12, False, True)
