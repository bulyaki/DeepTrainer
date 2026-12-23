"""Linked spatial, temporal and layer views for a committed JEPA measurement."""
from pathlib import Path
import re

from PySide6.QtCore import QByteArray, QBuffer, QIODevice, QPointF, QRectF, QSignalBlocker, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QImage, QLinearGradient, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import (QAbstractItemView, QComboBox, QDialog, QFileDialog, QHBoxLayout,
    QLabel, QLineEdit, QProgressBar, QPushButton, QScrollArea, QSizePolicy, QSlider, QSpinBox,
    QStackedWidget, QTabWidget, QToolTip, QVBoxLayout, QWidget)

from .charts import ATTN_RAMP, CHANGE_RAMP, _sample_ramp
from .common import atomic_json
from .model_map import BLUE, GOLD, INK, MUTED, TEAL, TEXT, VIOLET, shade
from .views import display as number, finite, populate, table


MODES = {
    "attention": ("Direct attention", "Weight from the measured anchor, averaged across heads in this layer."),
    "rollout": ("Attention rollout", "Attention propagated through earlier layers with residual links. This estimates paths, not causality."),
    "similarity": ("Patch similarity", "Cosine similarity to the measured anchor. Similar patches point in a similar feature direction."),
    "norm": ("Feature strength", "Length of each patch representation. Large values alone do not indicate importance."),
    "drift": ("Layer change", "Cosine distance from the preceding layer. Larger values mean a greater change in direction."),
    "context_shift": ("Mask effect", "Change in visible patch vectors when gold targets are withheld. Target locations have no context vector."),
    "pca": ("PCA colors", "Three principal components mapped to red, green and blue. Compare colors within this layer only."),
    "clusters": ("Patch groups", "Colors group similar patch features in this layer. Group IDs can change across layers."),
    "prediction_error": ("Prediction error", "Final predictor versus full target embedding. Larger cosine distance means a worse prediction. Visible patches are excluded."),
}
PALETTE = (TEAL, VIOLET, GOLD, BLUE, "#f08daf", "#beea79", "#ee7856", "#6394fc",
           "#e9a4f8", "#b69d76", "#57a288", "#fcfc9e")
CENTER = Qt.AlignmentFlag.AlignCenter
LEFT = Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter
RIGHT = Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter


def label(box, text="", color=TEXT, size=13, bold=False, wrap=False):
    w = QLabel(text)
    w.setTextFormat(Qt.TextFormat.PlainText)
    w.setWordWrap(wrap)
    w.setStyleSheet(f"color:{color};font-size:{size}px;font-weight:{650 if bold else 400};background:transparent")
    box.addWidget(w)
    return w


def row(box):
    layout = QHBoxLayout()
    layout.setSpacing(8)
    box.addLayout(layout)
    return layout


def button(box, text, fn):
    w = QPushButton(text)
    w.setAutoDefault(False)
    w.clicked.connect(lambda: fn())
    box.addWidget(w)
    return w


def slider(box, name, end, value):
    w = QSlider(Qt.Orientation.Horizontal)
    w.setAccessibleName(name)
    w.setRange(0, end)
    w.setValue(value)
    box.addWidget(w, 1)
    return w


def spin(box, name, lo, hi, v):
    w = QSpinBox()
    w.setAccessibleName(name)
    w.setRange(lo, hi)
    w.setValue(v)
    box.addWidget(w)
    return w


def _text(p, rect, text, color=TEXT, align=LEFT, size=12, bold=False):
    font = p.font()
    font.setPixelSize(size)
    font.setBold(bold)
    p.setFont(font)
    p.setPen(QColor(color))
    p.drawText(rect, align, str(text))


def _point(rect, rows, cols, x, y):
    if not rect.contains(x, y):
        return None
    return (min(rows-1, int((y-rect.y())*rows/rect.height())),
            min(cols-1, int((x-rect.x())*cols/rect.width())))


def _code(value):
    if isinstance(value, list):
        return "RGB " + " / ".join(str(round(v)) for v in value)
    return number(value) if value is not None else "excluded"


class PatchMaps(QWidget):
    """One hit grid shared by source and transformed patches."""
    selected = Signal(int, bool)
    inspected = Signal(str)

    def __init__(self):
        super().__init__()
        self.data = None
        self.maps = []
        self.setMinimumSize(465, 272)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setAccessibleName("Patch maps. Arrows move, Enter sets the next anchor and Space toggles a target.")

    def load(self, result):
        self.data = result
        self.images = []
        for frame in result["frames"]:
            image = QImage.fromData(QByteArray.fromBase64(frame.encode("ascii")), "PNG")
            if image.isNull():
                raise ValueError("The measured frame preview could not be read")
            self.images.append(image)
        self.targets = set(result["masked"])
        self.rows, self.cols = result["grid"][1:]
        self.area = self.rows * self.cols

    def show_slice(self, mode, layer, frame, patch, opacity, anchor, mask):
        self.mode, self.layer, self.frame = mode, layer, frame
        self.patch, self.opacity = patch, opacity / 100
        self.next_anchor, self.pending = anchor, set(mask)
        self.start = frame * self.area
        self.values = (self.data[mode] if mode == "prediction_error"
                       else self.data["layers"][layer][mode])
        # One numeric scale covers all frames at the current depth.
        self.ramp = CHANGE_RAMP if mode in ("drift", "context_shift", "prediction_error") else ATTN_RAMP
        valid = [v for v in self.values if finite(v)]
        self.lo, self.hi = min(valid, default=0.), max(valid, default=0.)
        self.update()

    def _color(self, value):
        if value is None:
            return None
        if self.mode == "pca":
            return QColor(*(round(x) for x in value))
        if self.mode == "clusters":
            return QColor(PALETTE[int(value) % len(PALETTE)])
        return _sample_ramp((value-self.lo)/(self.hi-self.lo) if self.hi > self.lo else .5, self.ramp)

    def _map(self, p, rect, overlay):
        p.drawImage(rect, self.images[self.frame])
        cw, ch = rect.width()/self.cols, rect.height()/self.rows
        for i in range(self.area):
            index = self.start + i
            y, x = divmod(i, self.cols)
            tile = QRectF(rect.x()+cw*x, rect.y()+ch*y, cw, ch)
            if overlay:
                color = self._color(self.values[index])
                if color is None:
                    p.fillRect(tile, shade(INK, 208))
                    p.setPen(QPen(shade(MUTED, 120), 1))
                    p.drawLine(tile.bottomLeft(), tile.topRight())
                else:
                    color.setAlphaF(self.opacity)
                    p.fillRect(tile, color)
            elif index in self.targets:
                p.fillRect(tile, shade(GOLD, 100))
            p.setPen(QPen(shade("#ffffff", 45), .6))
            p.drawRect(tile)
            if not overlay and index in self.targets:
                p.setPen(QPen(QColor(GOLD), 1.6))
                p.drawRect(tile.adjusted(1,1,-1,-1))
            if not overlay and index == self.data["anchor"]:
                p.setPen(QPen(QColor(INK), 4))
                p.drawEllipse(tile.center(), cw*.21, ch*.21)
                p.setPen(QPen(QColor(TEAL), 2))
                p.drawEllipse(tile.center(), cw*.21, ch*.21)
            if overlay and index in self.pending:
                p.setPen(QPen(QColor(GOLD), 2, Qt.PenStyle.DashLine))
                p.drawRect(tile.adjusted(1,1,-1,-1))
            if not overlay and index == self.next_anchor and index != self.data["anchor"]:
                p.setPen(QPen(QColor(TEAL), 2, Qt.PenStyle.DashLine))
                p.drawRect(tile.adjusted(1,1,-1,-1))
            if index == self.patch:
                for color, width in ((INK, 4), ("#ffffff", 2)):
                    p.setPen(QPen(QColor(color), width))
                    p.drawRect(tile.adjusted(2,2,-2,-2))

    def _scale(self, p, rect):
        x, y, w = rect.left(), rect.bottom()+9, rect.width()
        if self.mode == "pca":
            for i, color in enumerate(("#ff8888", "#79e794", "#79b3ff")):
                _text(p, QRectF(x+i*w/3, y, w/3, 18), f"PC {i+1}", color, CENTER, 12, True)
        elif self.mode == "clusters":
            groups = sorted(set(self.values))
            for i, group in enumerate(groups):
                tw = w/len(groups)
                p.fillRect(QRectF(x+i*tw, y+1, tw-2, 18), QColor(PALETTE[group % len(PALETTE)]))
                _text(p, QRectF(x+i*tw, y+1, tw-2, 18), group, INK, CENTER, 11, True)
        elif self.lo == self.hi:
            _text(p, QRectF(x,y,w,18), f"Constant  {self.lo:.5g}", MUTED, CENTER)
        else:
            gradient = QLinearGradient(x,y,x+w,y)
            for t, color in self.ramp:
                gradient.setColorAt(t, color)
            p.fillRect(QRectF(x,y,w,6), gradient)
            for v, align in [(self.lo,LEFT), (self.hi,RIGHT)]:
                _text(p, QRectF(x,y+7,w,16), f"{v:.4g}", MUTED, align)

    def paintEvent(self, _event):
        if self.data is None:
            return
        with QPainter(self) as p:
            p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
            p.fillRect(self.rect(), QColor(INK))
            side = min((self.width()-44)/2, self.height()-77)
            y = (self.height()-side)/2-4
            self.maps = [QRectF(self.width()/2-9-side, y, side, side),
                         QRectF(self.width()/2+9, y, side, side)]
            for part, rect in enumerate(self.maps):
                title = MODES[self.mode][0] if part else "Source & measured mask"
                _text(p, QRectF(rect.x(),y-28,side,20), title, TEXT, LEFT, 14, True)
                self._map(p, rect, part)
            r = self.maps[0]
            _text(p, QRectF(r.x(),r.bottom()+7,side,18), f"○  Anchor {self.data['anchor']}", TEAL)
            count = len(self.targets)
            _text(p, QRectF(r.x(),r.bottom()+7,side,18), f"{count} target{'s' if count!=1 else ''}", GOLD, RIGHT)
            self._scale(p, self.maps[1])
            if self.hasFocus():
                p.setPen(QPen(QColor(TEAL), 1))
                p.drawRect(self.rect().adjusted(0,0,-1,-1))

    def hit(self, pos):
        for i, rect in enumerate(self.maps):
            cell = _point(rect,self.rows,self.cols,pos.x(),pos.y())
            if cell is not None:
                return self.start + cell[0]*self.cols + cell[1], bool(i)
        return None, False

    def reading(self, index):
        y, x = divmod(index % self.area, self.cols)
        role = "target" if index in self.targets else "visible"
        return f"Patch {index}   ·   row {y}, col {x}   ·   {role}   ·   {_code(self.values[index])}"

    def mouseMoveEvent(self, event):
        index, _ = self.hit(event.position())
        self.inspected.emit(self.reading(self.patch if index is None else index))

    def leaveEvent(self, _event):
        if self.data is not None:
            self.inspected.emit(self.reading(self.patch))

    def mousePressEvent(self, event):
        index, target = self.hit(event.position())
        if index is not None and event.button() == Qt.MouseButton.LeftButton:
            self.selected.emit(index, target)

    def keyPressEvent(self, event):
        if self.data is not None:
            key = event.key()
            if key in (Qt.Key.Key_Return, Qt.Key.Key_Enter, Qt.Key.Key_Space):
                self.selected.emit(self.patch, key == Qt.Key.Key_Space)
                return
            step = {Qt.Key.Key_Left:-1, Qt.Key.Key_Right:1,
                    Qt.Key.Key_Up:-self.cols, Qt.Key.Key_Down:self.cols}.get(key)
            if step:
                self.patch = max(self.start, min(self.start+self.area-1, self.patch+step))
                self.inspected.emit(self.reading(self.patch))
                self.update()
                return
        super().keyPressEvent(event)


class DepthView(QWidget):
    depth = Signal(int)
    time = Signal(int)

    def __init__(self):
        super().__init__()
        self.data = None
        self.setMinimumSize(270, 322)
        self.setMouseTracking(True)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setAccessibleName("Layer alignment, mean change and similarity across depth")
        self.plots = []

    def curve(self, p, rect, name, values, selected, color, callback):
        finite_vals = [v for v in values if finite(v)]
        top = max(finite_vals, default=1.) or 1.
        low = min(0., min(finite_vals, default=0.))
        _text(p, rect, name, MUTED, LEFT)
        _text(p, rect, number(values[selected]), color, RIGHT, 13, True)
        r = rect.translated(0,21).adjusted(0,0,0,26)
        self.plots.append((r, values, callback, name))
        x = lambda i: r.x()+i*r.width()/max(1,len(values)-1)
        y = lambda v: r.bottom()-(v-low)/(top-low)*r.height()
        p.fillRect(r, shade(color, 12))
        p.setPen(QPen(shade(color,100),1))
        p.drawLine(r.bottomLeft(),r.bottomRight())
        p.drawLine(QPointF(x(selected),r.top()),QPointF(x(selected),r.bottom()))
        path = QPainterPath()
        gap = True
        for i,v in enumerate(values):
            if finite(v):
                (path.moveTo if gap else path.lineTo)(x(i),y(v))
            gap = not finite(v)
        p.setPen(QPen(QColor(color),1.8))
        p.drawPath(path)
        if finite(values[selected]):
            p.setBrush(QColor(color))
            p.drawEllipse(QPointF(x(selected),y(values[selected])),3.,3.)
            p.setBrush(Qt.BrushStyle.NoBrush)

    def paintEvent(self, _event):
        if not self.data:
            return
        with QPainter(self) as p:
            p.fillRect(self.rect(), QColor(INK))
            self.plots.clear()
            p.setRenderHint(QPainter.RenderHint.Antialiasing)
            layers, cka = self.data["layers"], self.data["cka"]
            width = self.width()-28
            w = QRectF(14, 8, width, 17)
            self.curve(p,w,"CKA to final layer",[l["cka_final"] for l in layers],self.layer,TEAL,self.depth)
            self.curve(p,w.translated(0,69),"Mean layer change",[l["mean_drift"] for l in layers],self.layer,VIOLET,self.depth)
            multi = len(self.data["temporal"])>1
            if multi:
                self.curve(p,w.translated(0,138),"Temporal change",self.data["temporal"],self.frame,GOLD,self.time)
            y = 220 if multi else 151
            _text(p,QRectF(14,y,width,17),"Layer pairs   /   linear CKA",TEXT,LEFT,13,True)
            side = min(width-22, self.height()-y-51)
            r = self.square = QRectF((self.width()-side)/2, y+24, side, side)
            n = len(cka)
            values = [v for line in cka for v in line if finite(v)]
            lo, hi = min(values, default=0.), max(values, default=0.)
            p.setRenderHint(QPainter.RenderHint.Antialiasing, False)
            k = side/n
            for i, line in enumerate(cka):
                for j, v in enumerate(line):
                    c = (_sample_ramp((v-lo)/(hi-lo) if hi>lo else .5, ATTN_RAMP)
                         if finite(v) else QColor("#364552"))
                    p.fillRect(QRectF(r.x()+j*k, r.y()+i*k, k, k), c)
            p.setPen(QPen(QColor(GOLD), 1.5))
            p.drawRect(QRectF(r.x(),r.y()+k*self.layer,side,k))
            legend = f"{lo:.5g} dark  →  {hi:.5g} light" if hi>lo else f"Constant {lo:.5g}"
            _text(p,QRectF(10,r.bottom()+4,self.width()-20,18),f"Layers 0–{n-1}   ·   {legend}",MUTED,CENTER,11)

    def _inspect(self, event, select):
        if not self.plots:
            return
        pos = event.position()
        for r, values, callback, name in self.plots:
            if r.contains(pos):
                i = round((pos.x()-r.x())/r.width()*(len(values)-1))
                if select:
                    callback.emit(i)
                else:
                    unit = "Tubelet" if name=="Temporal change" else "Layer"
                    QToolTip.showText(event.globalPosition().toPoint(),
                                      f"{unit} {i}   ·   {name}  {number(values[i])}",self)
                return
        n = len(self.data["layers"])
        hit = _point(self.square,n,n,pos.x(),pos.y())
        if not hit:
            QToolTip.hideText()
        elif select:
            self.depth.emit(hit[0])
        else:
            i,j = hit
            QToolTip.showText(event.globalPosition().toPoint(),
                              f"Layers {i} and {j}   ·   CKA  {number(self.data['cka'][i][j])}",self)

    def mouseMoveEvent(self, event):
        self._inspect(event, False)

    def mousePressEvent(self, event):
        if event.button()==Qt.MouseButton.LeftButton:
            self._inspect(event, True)


class JepaDialog(QDialog):
    def __init__(self, parent, submit, cancel):
        super().__init__(parent)
        self.submit, self.cancel = submit, cancel
        self.jid = self.data = None
        self.mask, self.images = set(), []
        self.setWindowTitle("DeepTrainer   /   JEPA research lab")
        self.resize(1180, 814)
        self.setStyleSheet("""
            #lab {background:#14202e}
            #figure {background:#101925;border:1px solid #304156;border-radius:8px}
            #welcome {background:#101925;border:1px solid #304156;border-radius:8px}
            QPushButton:disabled {color:#7891a7}
            QPushButton#primary:disabled {background:#243a49;color:#8093a5}
        """)
        self.clock = QTimer(self, interval=600)
        self.clock.timeout.connect(self._advance)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        layer = QVBoxLayout(self)
        layer.setContentsMargins(0,0,0,0)
        layer.addWidget(scroll)
        body = QWidget()
        body.setObjectName("lab")
        body.setMinimumWidth(965)
        scroll.setWidget(body)
        box = QVBoxLayout(body)
        box.setContentsMargins(18,15,18,15)
        box.setSpacing(9)
        head = row(box)
        label(head,"JEPA research lab",TEXT,22,True)
        head.addStretch()
        self.trends = button(head,"Compare checkpoints…",self._trends)
        self.values = button(head,"View values…",self._table)
        self.save = button(head,"Save figure…",lambda:self._save(False))
        self.export = button(head,"Export JSON…",lambda:self._save(True))
        self.controls = QWidget()
        box.addWidget(self.controls)
        controls = QVBoxLayout(self.controls)
        controls.setContentsMargins(0,0,0,0)
        model = row(controls)
        self.family = QComboBox()
        self.family.setAccessibleName("Encoder family")
        self.family.addItem("I-JEPA  ·  image", "ijepa")
        self.family.addItem("V-JEPA 2  ·  video", "vjepa2")
        model.addWidget(self.family)
        self.path = QLineEdit()
        self.path.setAccessibleName("Local checkpoint directory")
        self.path.setPlaceholderText("Built-in untrained example   /   or choose a local SafeTensors folder")
        self.path.setClearButtonEnabled(True)
        model.addWidget(self.path,1)
        button(model,"Checkpoint…",self._browse)
        self.run = button(model,"Analyze",self._run)
        self.run.setObjectName("primary")
        source = row(controls)
        self.browse = button(source,"Choose image…",self._media)
        self.current = label(source,"Example input",MUTED)
        self.current.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        source.setStretchFactor(self.current,1)
        self.clear = button(source,"Reset input",lambda:self._set_images([]))
        label(source,"Groups",MUTED)
        self.clusters = spin(source,"Patch clusters",2,12,4)
        label(source,"Anchor",MUTED)
        self.anchor = spin(source,"Next anchor",0,999999,0)
        self.targets = button(source,"Automatic mask",self._clear_mask)
        self.last = button(source,"Hide last tubelet",self._last)
        self.last.hide()
        self.path.textChanged.connect(self._changed)
        self.family.currentIndexChanged.connect(self._switched)
        self.anchor.valueChanged.connect(self._redraw)
        state = row(box)
        self.status = label(state,"Choose a model family and analyze the example, or select a local checkpoint and input.",MUTED,13,False,True)
        state.setStretchFactor(self.status,1)
        self.stop = button(state,"Cancel",self._cancel)
        self.progress = QProgressBar()
        self.progress.setRange(0,1000)
        self.progress.setTextVisible(False)
        box.addWidget(self.progress)
        self.phases = QWidget()
        phase_bar = QHBoxLayout(self.phases)
        phase_bar.setContentsMargins(0,0,0,0)
        self.steps = [label(phase_bar,text) for text in
                      ("1   Prepare frames","2   Encode full input","3   Encode visible context","4   Compare features")]
        box.addWidget(self.phases)
        self.stack = QStackedWidget()
        box.addWidget(self.stack,1)
        intro = QWidget()
        intro.setObjectName("welcome")
        self.stack.addWidget(intro)
        welcome = QVBoxLayout(intro)
        welcome.setContentsMargins(48,28,48,28)
        welcome.addStretch()
        label(welcome,"RESEARCH QUESTION",TEAL,12,True)
        label(welcome,"What changes when part of the scene is hidden?",TEXT,23,True,True)
        welcome.addSpacing(16)
        for title,detail in [
            ("1    Trace a patch", "Select a patch to see where it attends and which parts of the scene have similar features."),
            ("2    Withhold context", "Choose targets and compare visible representations with and without the hidden patches."),
            ("3    Test a prediction", "With V-JEPA 2, measure how well the predictor estimates missing features over time.")]:
            label(welcome,title,TEXT,15,True)
            label(welcome,detail,MUTED,14,False,True)
            welcome.addSpacing(12)
        label(welcome,"The examples use untrained weights to demonstrate the measurements. Load a trained checkpoint to study learned behavior.",GOLD,13,False,True)
        welcome.addStretch()
        self.figure = QWidget()
        self.figure.setObjectName("figure")
        self.stack.addWidget(self.figure)
        self._make_figure()
        self._busy(False)
        self.clear.setEnabled(False)

    def _make_figure(self):
        layout = QVBoxLayout(self.figure)
        layout.setContentsMargins(13,11,13,11)
        layout.setSpacing(8)
        header = row(layout)
        self.title = label(header,"",TEAL,14,True)
        self.title.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        header.setStretchFactor(self.title,1)
        self.details = label(header,"",MUTED)
        area = row(layout)
        layout.setStretchFactor(area,1)
        left = QVBoxLayout()
        area.addLayout(left, 5)
        mode = row(left)
        self.mode = QComboBox()
        self.mode.setAccessibleName("Measurement")
        self.mode.currentIndexChanged.connect(self._redraw)
        mode.addWidget(self.mode)
        self.readout = label(mode,"",TEXT,13,True)
        mode.setStretchFactor(self.readout,1)
        self.readout.setAlignment(RIGHT)
        self.maps = PatchMaps()
        self.maps.selected.connect(self._select)
        self.maps.inspected.connect(self.readout.setText)
        left.addWidget(self.maps,1)
        self.hint = label(left,"",MUTED,13,False,True)
        scrub = row(left)
        self.layer_text = label(scrub,"Layer",TEAL,13,True)
        self.layer_text.setMinimumWidth(100)
        self.layer = slider(scrub,"Depth",0,0)
        self.layer.valueChanged.connect(self._redraw)
        label(scrub,"Overlay",MUTED)
        self.opacity = slider(scrub,"Overlay strength",100,82)
        self.opacity.setMaximumWidth(104)
        self.opacity.valueChanged.connect(self._redraw)
        self.transport = QWidget()
        left.addWidget(self.transport)
        timeline = QHBoxLayout(self.transport)
        timeline.setContentsMargins(0,0,0,0)
        self.frame_text = label(timeline,"Tubelet",GOLD,13,True)
        self.frame_text.setMinimumWidth(100)
        self.frame = slider(timeline,"Tubelet",0,0)
        self.frame.valueChanged.connect(self._redraw)
        self.play = button(timeline,"Play",self._toggle)
        self.plots = DepthView()
        self.plots.depth.connect(self.layer.setValue)
        self.plots.time.connect(self.frame.setValue)
        area.addWidget(self.plots,2)
        self.summary = label(layout,"",TEXT,13,True,True)
        self.help = label(layout,"",MUTED,12,False,True)

    def _browse(self):
        folder = QFileDialog.getExistingDirectory(self,"Choose a JEPA checkpoint",self.path.text())
        if folder:
            self.path.setText(folder)

    def _media(self):
        filters = "Images (*.png *.jpg *.jpeg *.bmp *.webp *.tif *.tiff *.ppm);;All files (*)"
        if self.family.currentData()=="ijepa":
            path,_ = QFileDialog.getOpenFileName(self,"Choose an image","",filters)
            files = [path] if path else []
        else:
            files,_ = QFileDialog.getOpenFileNames(self,"Choose 2–16 frames in filename order","",filters)
            files.sort(key=lambda path:[int(v) if i%2 else v.casefold()
                                       for i,v in enumerate(re.split(r"(\d+)",path))])
        if files:
            self._set_images(files)

    def _set_images(self, files):
        self.images = list(files)
        self.clear.setEnabled(bool(files))
        self.current.setText(("Example input" if not files else Path(files[0]).name if len(files)==1
                              else f"{len(files)} frames   ·   {Path(files[0]).name} → {Path(files[-1]).name}"))
        self.current.setToolTip("\n".join(files))
        self._changed()

    def _switched(self):
        self.path.clear()
        self._set_images([])
        self.browse.setText("Choose frames…" if self.family.currentData()=="vjepa2" else "Choose image…")

    def _changed(self):
        self.anchor.setValue(0)
        self.mask.clear()
        self._redraw()
        if self.data:
            self.status.setText("Input changed. The figure and exports still show the previous measurement.")

    def _clear_mask(self):
        self.mask.clear()
        self._redraw()

    def _last(self):
        total = self.maps.area * len(self.maps.images)
        self.mask = set(range(total-self.maps.area,total))
        self._redraw()

    def _select(self, index, target):
        self.maps.patch = index
        if self.jid is None:
            if target:
                self.mask.symmetric_difference_update({index})
            else:
                self.anchor.setValue(index)
        self._redraw()

    def configure(self, params):
        if self.jid is not None:
            raise ValueError("Wait for the current measurement")
        family = self.family.findData(params.get("family","ijepa"))
        anchor, groups = params.get("anchor",0), params.get("clusters",4)
        targets = params.get("masked",[])
        if family<0 or type(groups)!=int or not 2<=groups<=12 or type(anchor)!=int or not 0<=anchor<=999999:
            raise ValueError("Invalid family, anchor or group count")
        if not isinstance(targets,list) or any(type(i)!=int or i<0 for i in targets):
            raise ValueError("Expected a list of nonnegative target IDs")
        self.family.setCurrentIndex(family)
        self.path.setText(params.get("checkpoint",""))
        self._set_images(params.get("images",[]))
        self.clusters.setValue(groups)
        self.anchor.setValue(anchor)
        self.mask = set(targets)
        self._redraw()

    def params(self):
        return dict(family=self.family.currentData(), checkpoint=self.path.text().strip(),
                    images=list(self.images), anchor=self.anchor.value(),
                    masked=sorted(self.mask), clusters=self.clusters.value())

    def _busy(self, busy):
        self.controls.setEnabled(not busy)
        self.trends.setEnabled(not busy and self.data is not None and hasattr(self.parent(),"project"))
        self.stop.setVisible(busy)
        self.stop.setEnabled(busy)
        self.progress.setVisible(busy)
        self.phases.setVisible(busy)
        if busy:
            self._stage(0)
        for control in (self.save,self.values,self.export):
            control.setEnabled(self.data is not None)

    def _stage(self, fraction):
        for i, (step, begin) in enumerate(zip(self.steps,[.01,.04,.37,.78])):
            color = TEAL if fraction >= begin else MUTED
            css = f"color:{color};border-top:2px solid {color};padding-top:3px;font-size:12px"
            if step.styleSheet()!=css:
                step.setStyleSheet(css)

    def _run(self):
        if self.jid is not None:
            return
        try:
            if self.images and self.family.currentData()=="vjepa2" and (
                    len(self.images)%2 or len(self.images)>16):
                raise ValueError("Select an even number of frames from 2 to 16.")
            self._pause()
            job = self.submit(self.params())
            if not job:
                raise ValueError("The request could not be submitted. Check the project status.")
            self.jid = job
            self._busy(True)
            self.progress.setValue(0)
            self.status.setText("Waiting for the worker…")
        except Exception as error:
            self.status.setText(str(error))

    def _cancel(self):
        if self.jid is not None:
            try:
                self.cancel(self.jid)
                self.stop.setEnabled(False)
                self.status.setText("Cancelling…")
            except Exception as error:
                self.status.setText(str(error))

    def update_job(self, job):
        if self.jid is None or job["id"] != self.jid:
            return
        state = job["state"]
        if state in {"failed","cancelled","interrupted","succeeded"}:
            self.jid = None
            self._busy(False)
            if state=="succeeded":
                result = job.get("result") or {}
                if "layers" in result:
                    self.display(result)
                else:
                    self.status.setText("Loading saved measurements…")
            else:
                self.status.setText(job.get("error") or state.capitalize())
            return
        fraction = max(0.,min(1.,job.get("fraction",0.)))
        self.progress.setValue(round(1000*fraction))
        self._stage(fraction)
        message = "Cancelling…" if state=="cancelling" else job.get("message",state.capitalize())
        self.status.setText(f"{fraction:.0%}   ·   {message}")

    def display(self, result):
        self._pause()
        self.jid = None
        t,h,w = result["grid"]
        if t != len(result["frames"]) or not result["layers"]:
            raise ValueError("Missing JEPA frames or layers")
        self.maps.load(result)
        self.data = self.plots.data = result
        self.maps.patch = result["anchor"]
        self.mask = set(result["masked"])
        with QSignalBlocker(self.anchor), QSignalBlocker(self.layer), QSignalBlocker(self.frame), QSignalBlocker(self.mode):
            self.anchor.setValue(result["anchor"])
            self.layer.setRange(0,len(result["layers"])-1)
            self.layer.setValue(self.layer.maximum())
            self.frame.setRange(0,t-1)
            self.frame.setValue(result["anchor"]//(w*h))
            self.mode.clear()
            for key,(title,_) in MODES.items():
                if key!="prediction_error" or result.get(key) is not None:
                    self.mode.addItem(title,key)
            self.mode.setCurrentIndex(self.mode.findData("pca"))
        self.transport.setVisible(t>1)
        self.title.setText(result["name"] + ("   /   generated input" if result.get("generated_input") else ""))
        self.title.setToolTip(result["revision"])
        self.details.setText(f"{result['parameters']:,} parameters   ·   {t} × {h} × {w} patches   ·   {result['revision'][:10]}")
        notes = result["notes"]
        self.status.setText(notes[0] if notes else "Measurement complete.")
        self.status.setToolTip("\n".join(notes))
        self.help.setText("Next run   ·   Choose an anchor on the left and toggle targets on the right. "
                          "Arrow keys inspect patches, Enter sets the anchor and Space toggles a target. Indices start at zero.")
        self.stack.setCurrentWidget(self.figure)
        self._busy(False)
        self._redraw()

    def view_state(self):
        if self.data is None:
            raise ValueError("Open a completed analysis first")
        return dict(mode=self.mode.currentData(), layer=self.layer.value(), frame=self.frame.value(),
                    patch=self.maps.patch, opacity=self.opacity.value())

    def set_view(self, mode=None, layer=None, frame=None, patch=None, opacity=None):
        view = self.view_state()
        if mode is not None and (not isinstance(mode,str) or self.mode.findData(mode)<0):
            raise ValueError("Measurement is unavailable")
        count = len(self.maps.images)*self.maps.area
        for key,value,limit in (("layer",layer,self.layer.maximum()),("frame",frame,self.frame.maximum()),
                                ("patch",patch,count-1),("opacity",opacity,100)):
            if value is not None and (type(value)!=int or not 0<=value<=limit):
                raise ValueError(f"{key} must be between 0 and {limit}")
        if patch is not None:
            if frame is not None and frame != patch//self.maps.area:
                raise ValueError("Patch belongs to a different tubelet")
            frame = patch//self.maps.area
        with QSignalBlocker(self.layer), QSignalBlocker(self.frame), QSignalBlocker(self.mode), QSignalBlocker(self.opacity):
            self.mode.setCurrentIndex(self.mode.findData(mode if mode is not None else view["mode"]))
            self.layer.setValue(layer if layer is not None else view["layer"])
            self.frame.setValue(frame if frame is not None else view["frame"])
            self.opacity.setValue(opacity if opacity is not None else view["opacity"])
        if patch is not None:
            self.maps.patch = patch
        self._redraw()
        return self.view_state()

    def _redraw(self):
        self.targets.setText(f"Reset mask ({len(self.mask)})" if self.mask else "Automatic mask")
        if self.data is None:
            return
        view = self.view_state()
        i, t, key = view["layer"], view["frame"], view["mode"]
        layer = self.data["layers"][i]
        self.plots.layer, self.plots.frame = i,t
        self.plots.update()
        self.layer_text.setText(f"Layer {i} / {self.layer.maximum()}")
        self.frame_text.setText(f"Tubelet {t} / {self.frame.maximum()}")
        self.last.setVisible(self.family.currentData()=="vjepa2" and self.frame.maximum()>0)
        patch = t*self.maps.area + view["patch"]%self.maps.area
        self.maps.show_slice(key,i,t,patch,view["opacity"],self.anchor.value(),self.mask)
        self.readout.setText(self.maps.reading(patch))
        hint = MODES[key][1]
        if not i and key in ("attention","rollout","drift"):
            hint = "Embedding baseline. Attention and rollout are identities and drift is zero by definition."
        self.hint.setText(hint)
        error = self.data.get("mean_error")
        note = f"Mean prediction error  {number(error)}" if error is not None else "Encoder only   ·   no predictor score"
        self.summary.setText(f"Effective rank  {number(layer['effective_rank'])}      /      {note}")

    def _pause(self):
        self.clock.stop()
        self.play.setText("Play")

    def _toggle(self):
        if self.clock.isActive():
            self._pause()
        else:
            self.clock.start()
            self.play.setText("Pause")

    def _advance(self):
        self.frame.setValue((self.frame.value()+1)%(self.frame.maximum()+1))

    def hideEvent(self, event):
        self._pause()
        super().hideEvent(event)

    def capture(self):
        if self.data is None:
            raise ValueError("Open a completed analysis first")
        data = QByteArray()
        buf = QBuffer(data)
        buf.open(QIODevice.OpenModeFlag.WriteOnly)
        if not self.figure.grab().save(buf,"PNG"):
            raise OSError("Figure could not be rendered")
        return bytes(data)

    def _save(self, json_report):
        self._pause()
        name, fmt = ("analysis.json","JSON (*.json)") if json_report else ("figure.png","PNG (*.png)")
        path,_ = QFileDialog.getSaveFileName(self,"Save measurement",name,fmt)
        if not path:
            return
        try:
            if json_report:
                atomic_json(path,self.data)
            else:
                Path(path).write_bytes(self.capture())
        except Exception as error:
            self.status.setText(str(error))

    def _table(self):
        self._pause()
        d = QDialog(self)
        d.setWindowTitle("JEPA measurements")
        d.resize(990,530)
        box = QVBoxLayout(d)
        data = self.data
        t = self.frame.value()
        layer = self.layer.value()
        label(box,f"Tubelet {t}   /   Layer {layer}   /   Measured anchor {data['anchor']}   ·   Missing means excluded or unavailable.")
        label(box,"  ".join(data["notes"]),MUTED,12,False,True)
        tabs = QTabWidget()
        box.addWidget(tabs,1)
        def add(name, titles, rows):
            widget = table(name)
            widget.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
            populate(widget,titles,rows)
            tabs.addTab(widget,name)
            return widget
        area = self.maps.area
        fields = [k for k in MODES if k!="prediction_error"]
        err = data.get("prediction_error")
        patches = add("Patches",["ID","Role",*(MODES[k][0] for k in fields),"Prediction error"],[
            [i, "Target" if i in self.maps.targets else "Visible", *(data["layers"][layer][k][i] for k in fields),
             None if err is None else err[i]] for i in range(t*area,(t+1)*area)])
        patches.selectRow(self.maps.patch%area)
        add("Layers",["Layer","Effective rank","CKA vs final","Mean change"],
            [[r[k] for k in ("layer","effective_rank","cka_final","mean_drift")] for r in data["layers"]])
        add("Layer pairs",["Layer",*(str(i) for i in range(len(data["cka"])))],
            [[i,*line] for i,line in enumerate(data["cka"])])
        add("Time",["Tubelet","Mean change"],list(enumerate(data["temporal"])))
        button(box,"Close",d.accept)
        d.exec()
        d.deleteLater()

    def _trends(self):
        from .jepa_trend import TrendDialog
        dialog = TrendDialog(self)
        dialog.exec()
        dialog.deleteLater()
