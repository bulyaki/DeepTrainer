"""Orbitable projection, point inspector and linked original-space neighborhoods."""
import colorsys
import csv
from html import escape
import math

from PySide6.QtCore import Qt, QPointF, QSignalBlocker, QRectF
from PySide6.QtGui import QColor, QPainter, QPen, QPolygonF, QRadialGradient
from PySide6.QtWidgets import (QAbstractItemView, QComboBox, QFileDialog, QHBoxLayout, QLabel,
    QLineEdit, QMessageBox, QPushButton, QSplitter, QTableWidgetItem, QToolTip, QVBoxLayout, QWidget)

from .views import table

_PALETTE = ["#58dec0","#ffbd6b","#8caeff","#f688aa","#a8df78","#c699f8","#73d4fe","#f18965"]
_CAMERA = dict(yaw=-.48,pitch=.29,zoom=1.,pan=[0.,0.])
_COLORS = {"group":"Group", "cluster":"K-means", "position":"Position", "recall":"Neighbor recall"}


def control_example():
    return dict(**_CAMERA, filter="", group="", color="group", select=[0], rows=True)


def _number(x, lo, hi):
    if type(x) not in (int,float) or not lo <= x <= hi:
        raise ValueError(f"Expected a number between {lo} and {hi}")
    return x


def _pair(x, lo, hi):
    if not isinstance(x,list) or len(x)!=2:
        raise ValueError("Expected a coordinate pair")
    return [_number(v,lo,hi) for v in x]


def _label(value):
    return value.replace("\n","↵").replace("\t","⇥") if value.strip() else value.replace(" ","·").replace("\n","↵")


class _Canvas(QWidget):
    def __init__(self, plot):
        super().__init__()
        self.plot = plot
        self.setAccessibleName("3D cloud. Arrows orbit, Shift and arrows pan, plus or minus zoom, Home resets.")
        self.setMinimumSize(240,205)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setMouseTracking(True)
        self.mode = self.hover = None
        self.path = []

    def point(self, x,y,z):
        state = self.plot.state
        yaw, pitch = state["yaw"], state["pitch"]
        u,v = x*math.cos(yaw)+z*math.sin(yaw), z*math.cos(yaw)-x*math.sin(yaw)
        y,z = y*math.cos(pitch)-v*math.sin(pitch), v*math.cos(pitch)+y*math.sin(pitch)
        scale = .405 * min(self.width(),self.height()) * state["zoom"] / (1-z*.18)
        px, py = state["pan"]
        return QPointF((.5+px)*self.width()+scale*u, (.5+py)*self.height()-scale*y), z

    def projected(self):
        p = self.plot
        return {i:self.point(*p.normalized[i]) for i in p.visible}

    def paintEvent(self, _event):
        a = QPainter(self)
        a.setRenderHint(QPainter.RenderHint.Antialiasing)
        gradient = QRadialGradient(self.rect().center(), max(self.width(), self.height())*.65)
        gradient.setColorAt(0, QColor("#192c40"))
        gradient.setColorAt(1, QColor("#0b121e"))
        a.fillRect(self.rect(),gradient)
        p = self.plot
        if not p.data:
            a.setPen(QColor("#90a5bf"))
            a.drawText(self.rect(),Qt.AlignmentFlag.AlignCenter,"Project a checkpoint or a labeled matrix")
            return
        a.setPen(QPen(QColor("#293c50"),.8))
        for i in range(-4,5):
            a.drawLine(self.point(i/4,-.76,-1)[0], self.point(i/4,-.76,1)[0])
            a.drawLine(self.point(-1,-.76,i/4)[0], self.point(1,-.76,i/4)[0])
        for axis, name in enumerate("XYZ"):
            coords = [0.,0.,0.]
            coords[axis] = 1.04
            end = self.point(*coords)[0]
            a.setPen(QPen(QColor("#466078"),1.,Qt.PenStyle.DashLine))
            a.drawLine(self.point(*[-v for v in coords])[0],end)
            a.setPen(QColor("#95a9be"))
            a.drawText(end+QPointF(5,-4), name)
        points = self.projected()
        chosen = set(p.state["select"])
        first = p.index[p.state["select"][0]] if chosen else None
        adjacent = set()
        if first in points:
            a.setPen(QPen(QColor(162,227,245,135),1.2,Qt.PenStyle.DashLine))
            for neighbor in p.layer["nearest"][first]:
                j = p.index[neighbor]
                if j in points:
                    a.drawLine(points[first][0],points[j][0])
                    adjacent.add(j)
        ids = p.data["ids"]
        for i in sorted(points,key=lambda j:points[j][1]):
            q,z = points[i]
            highlight = ids[i] in chosen or i==self.hover
            r = (6 if len(points)<64 else 4 if len(points)<300 else 3) + .9*z
            c = p.color(i)
            if highlight or i in adjacent:
                a.setPen(QPen(QColor("#ffffff" if highlight else "#9fd2e7"),2 if highlight else 1))
                a.setBrush(Qt.BrushStyle.NoBrush)
                a.drawEllipse(q,r+3,r+3)
            a.setPen(Qt.PenStyle.NoPen)
            a.setBrush(c)
            a.drawEllipse(q,r,r)
        for note in p.data.get("annotations",[]):
            i = p.index[note["id"]]
            if i in points:
                q = points[i][0]
                rect = a.fontMetrics().boundingRect(note["text"]).adjusted(-5,-3,5,3)
                rect.moveBottomLeft((q+QPointF(7,-6)).toPoint())
                rect.moveLeft(max(0,min(rect.x(),self.width()-rect.width())))
                rect.moveTop(max(0,min(rect.y(),self.height()-rect.height())))
                a.fillRect(rect,QColor("#142636"))
                a.setPen(QColor("#ffe799"))
                a.drawText(rect,Qt.AlignmentFlag.AlignCenter,note["text"])
        for i in {first,self.hover}:
            if i in points:
                text = f"#{ids[i]}  {_label(p.data['labels'][i])}"
                text = a.fontMetrics().elidedText(text,Qt.TextElideMode.ElideRight,self.width()//2)
                w = a.fontMetrics().horizontalAdvance(text)+16
                q = points[i][0]
                rect = QRectF(max(3,min(self.width()-w-3,q.x()+11)),max(3,min(self.height()-27,q.y()-26)),w,23)
                a.setPen(QPen(p.color(i),1))
                a.setBrush(QColor("#101721"))
                a.drawRoundedRect(rect,4,4)
                a.setPen(QColor("white"))
                a.drawText(rect,Qt.AlignmentFlag.AlignCenter,text)
        if self.path:
            a.setPen(QPen(QColor("#67e1c5"),1.5))
            a.setBrush(QColor(97,220,188,40))
            a.drawPolygon(QPolygonF(self.path))
        if not points:
            a.setPen(QColor("#d4e2ef"))
            a.drawText(self.rect(),Qt.AlignmentFlag.AlignCenter,"No points match this filter")
        a.setPen(QColor("#9ab3c8"))
        a.drawText(12,20,f"{len(points)} visible  ·  {len(chosen)} selected")
        a.drawText(12,self.height()-12,f"{p.state['zoom']:.2f}×  ·  {p.data['method'].upper()}   /   {p.data['metric']}")
        if p.state["color"]=="group" and len(p.colors)<=6 and self.width()>=455:
            x = self.width()-14
            for name,color in reversed(list(p.colors.items())):
                text = a.fontMetrics().elidedText(name,Qt.TextElideMode.ElideRight,98)
                x -= a.fontMetrics().horizontalAdvance(text)
                if x<202:
                    break
                a.setPen(color)
                a.drawText(x,20,text)
                a.setBrush(color)
                a.drawEllipse(QPointF(x-9,15),3.5,3.5)
                x -= 31

    def hit(self, point):
        candidates = [((q-point).manhattanLength(),-z,i) for i,(q,z) in self.projected().items()]
        best = min(candidates, default=(100,0,None))
        return best[2] if best[0] < 13 else None

    def mousePressEvent(self,e):
        if not self.plot.data:
            return
        self.origin = self.last = e.position()
        self.mode = "pan" if e.button()!=Qt.MouseButton.LeftButton else (
            "lasso" if self.plot.lasso.isChecked() or e.modifiers()&Qt.KeyboardModifier.ShiftModifier else "orbit")
        self.path = [self.last] if self.mode=="lasso" else []

    def mouseMoveEvent(self,e):
        if not self.plot.data:
            return
        q = e.position()
        if self.mode:
            diff = q - self.last
            self.last = q
            if self.mode=="lasso":
                if len(self.path)<2048:
                    self.path.append(q)
            else:
                self.move_camera(diff.x(),diff.y(),self.mode=="pan")
        else:
            self.hover = self.hit(q)
            if self.hover is not None:
                QToolTip.showText(e.globalPosition().toPoint(),"<pre>"+escape(self.plot.detail(self.hover))+"</pre>",self)
        self.update()

    def leaveEvent(self, event):
        self.hover = None
        self.update()

    def mouseReleaseEvent(self,e):
        if not self.mode:
            return
        p = self.plot
        if self.mode=="lasso" and len(self.path)>=3:
            p.control({"lasso":[[max(0,min(1,v.x()/self.width())),max(0,min(1,v.y()/self.height()))] for v in self.path]})
        elif self.mode!="pan" and (e.position()-self.origin).manhattanLength()<5:
            hit = self.hit(e.position())
            selection = p.state["select"][:] if e.modifiers() & (Qt.KeyboardModifier.ControlModifier|Qt.KeyboardModifier.MetaModifier) else []
            if hit is not None:
                i = p.data["ids"][hit]
                selection.remove(i) if i in selection else selection.append(i)
            p.control({"select":selection})
        self.path = []
        self.mode = None
        self.update()

    def move_camera(self, dx, dy, pan):
        s = self.plot.state
        if pan:
            s["pan"] = [max(-3,min(3,v+d)) for v,d in zip(s["pan"],(dx/self.width(),dy/self.height()))]
        else:
            s.update(yaw=math.remainder(s["yaw"]+.009*dx,2*math.pi),
                     pitch=max(-1.55,min(1.55,s["pitch"]+.009*dy)))
        self.update()

    def zoom(self, factor):
        s = self.plot.state
        s["zoom"] = min(16., max(.15,s["zoom"]*factor))
        self.update()

    def wheelEvent(self,e):
        self.zoom(1.16**max(-10,min(10,e.angleDelta().y()/120)))
        e.accept()

    def keyPressEvent(self,e):
        k = Qt.Key
        move = {k.Key_Left:(-16,0), k.Key_Right:(16,0), k.Key_Up:(0,-16), k.Key_Down:(0,16)}
        if self.plot.data and e.key() in move:
            self.move_camera(*move[e.key()],bool(e.modifiers()&Qt.KeyboardModifier.ShiftModifier))
        elif self.plot.data and e.key()==k.Key_Home:
            self.plot.control({"reset":True})
        elif self.plot.data and e.key() in (k.Key_Plus,k.Key_Equal,k.Key_Minus):
            self.zoom(1.2 if e.key()!=k.Key_Minus else 1/1.2)
        else:
            super().keyPressEvent(e)


class Plot(QWidget):
    def __init__(self,parent=None):
        super().__init__(parent)
        self.data = None
        self.state = dict(**_CAMERA,filter="",group="",select=[],color="group")
        self.visible = []
        root = QVBoxLayout(self)
        root.setContentsMargins(0,0,0,0)
        bar = QHBoxLayout()
        root.addLayout(bar)
        self.search = QLineEdit()
        self.search.setMaxLength(128)
        self.search.setMinimumWidth(75)
        self.search.setPlaceholderText("Find label or #ID")
        self.search.setAccessibleName("Filter cloud labels")
        bar.addWidget(self.search,1)
        self.selectors = {}
        for key in ("depth","group","color"):
            combo = QComboBox()
            combo.setAccessibleName(key.capitalize())
            combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
            combo.setMinimumContentsLength(8)
            self.selectors[key] = combo
            bar.addWidget(combo)
            combo.currentIndexChanged.connect(lambda i,k=key,c=combo:self.control({k:c.itemData(i)}) if self.data and i>=0 else None)
        self.lasso = QPushButton("Lasso")
        self.lasso.setCheckable(True)
        bar.addWidget(self.lasso)
        reset = QPushButton("Reset")
        bar.addWidget(reset)
        reset.clicked.connect(lambda:self.control({"reset":True}) if self.data else None)
        self.search.textChanged.connect(lambda text:self.control({"filter":text}) if self.data else None)
        self.summary = self.caption(root)
        self.summary.setStyleSheet("font-weight:600;color:#78dfce")
        split = QSplitter(Qt.Orientation.Horizontal)
        root.addWidget(split,1)
        self.canvas = _Canvas(self)
        split.addWidget(self.canvas)
        panel = QWidget()
        side = QVBoxLayout(panel)
        side.setContentsMargins(6,0,0,0)
        self.info = self.caption(side)
        self.table = table("Cloud rows. Select rows to inspect or export their original vectors")
        self.table.verticalHeader().hide()
        self.table.horizontalHeader().setMinimumSectionSize(34)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.table.setMinimumWidth(168)
        self.table.setColumnCount(4)
        self.table.setHorizontalHeaderLabels(["ID","Label","Group","Recall"])
        self.table.itemSelectionChanged.connect(self._selected)
        side.addWidget(self.table,2)
        self.nearest = table("Original-space nearest neighbors. Activate a row to select it")
        self.nearest.verticalHeader().hide()
        self.nearest.horizontalHeader().setMinimumSectionSize(34)
        self.nearest.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.nearest.setMinimumWidth(160)
        self.nearest.setColumnCount(3)
        self.nearest.setHorizontalHeaderLabels(["ID","Neighbor","Distance"])
        self.nearest.cellActivated.connect(lambda i,j:self.control({"select":[int(self.nearest.item(i,0).text())]}))
        side.addWidget(self.nearest,1)
        self.export = QPushButton("Export selected rows…")
        self.export.clicked.connect(self._export)
        self.export.setEnabled(False)
        side.addWidget(self.export)
        split.addWidget(panel)
        split.setSizes([630,300])
        split.setStretchFactor(0,2)
        self.caption(root).setText("Drag to orbit  ·  Right drag to pan  ·  Wheel to zoom  ·  Shift drag to lasso  ·  Dashes join original neighbors. Plot distances can mislead.")

    @staticmethod
    def caption(layout):
        label = QLabel()
        label.setTextFormat(Qt.TextFormat.PlainText)
        label.setWordWrap(True)
        layout.addWidget(label)
        return label

    def load(self, data):
        previous = self.data
        self.data = data
        self.index = {i:j for j,i in enumerate(data["ids"])}
        self.depths = {r["depth"]:r for r in data["layers"]}
        groups = list(dict.fromkeys(data["groups"]))
        self.colors = {k:QColor(_PALETTE[i%len(_PALETTE)]) for i,k in enumerate(groups)}
        keep = previous and (previous["input_id"],previous["revision"])==(data["input_id"],data["revision"])
        selected = [i for i in self.state["select"] if i in self.index] if keep else []
        self.state = dict(**_CAMERA,filter="",group="",color="group",select=selected or data["ids"][:1],
                          depth=next(iter(self.depths)))
        self.canvas.hover = self.canvas.mode = None
        for key, items in (("depth",[(f"Depth {k}",k) for k in self.depths]),
                           ("color",[(label,k) for k,label in _COLORS.items() if k!="cluster" or data.get("clusters")]),
                           ("group",[("All groups","")]+[(k,k) for k in groups])):
            c = self.selectors[key]
            with QSignalBlocker(c):
                c.clear()
                for label,k in items:
                    c.addItem(label,k)
        self._refresh(True)

    def color(self,i):
        mode = self.state["color"]
        if mode=="cluster":
            index = self.layer["clusters"][i]
            return QColor.fromHsvF((index*.61803399)%1.,.59,.97)
        if mode=="group":
            return self.colors[self.data["groups"][i]]
        f = self.layer["recall"][i] if mode=="recall" else self.data["ids"][i]/(self.data["source_count"]-1)
        return QColor.fromRgbF(*colorsys.hsv_to_rgb((.01+.46*f) if mode=="recall" else (.7-.65*f),.58,.98))

    def detail(self,i):
        xyz = ", ".join(f"{v:.4g}" for v in self.layer["xyz"][i])
        return f"#{self.data['ids'][i]}   {_label(self.data['labels'][i])[:36]}\nXYZ   {xyz}   ·   recall {self.layer['recall'][i]:.0%}"

    def _refresh(self, rebuild):
        d,s = self.data,self.state
        self.layer = self.depths[s["depth"]]
        with QSignalBlocker(self.search):
            self.search.setText(s["filter"])
        for key,c in self.selectors.items():
            with QSignalBlocker(c):
                c.setCurrentIndex(c.findData(s[key]))
        if rebuild:
            center = [sum(axis)/len(axis) for axis in zip(*self.layer["xyz"])]
            relative = [[v-c for v,c in zip(row,center)] for row in self.layer["xyz"]]
            radius = max(math.hypot(*xyz) for xyz in relative) or 1.
            self.normalized = [[v/radius for v in row] for row in relative]
            match = s["filter"].casefold()
            self.visible = [i for i,(g,name,j) in enumerate(zip(d["groups"],d["labels"],d["ids"]))
                            if (not s["group"] or s["group"]==g) and
                            (not match or match in name.casefold() or match == f"#{j}")]
            self.canvas.hover = None
        selected = set(s["select"])
        with QSignalBlocker(self.table):
            if rebuild:
                self.table.setRowCount(len(self.visible))
            self.table.clearSelection()
            for r,i in enumerate(self.visible):
                j = d["ids"][i]
                if rebuild:
                    for col,value in enumerate([j,_label(d["labels"][i]),d["groups"][i],f"{self.layer['recall'][i]:.0%}"]):
                        self.table.setItem(r,col,QTableWidgetItem(str(value)))
                    self.table.item(r,0).setForeground(self.color(i))
                if j in selected:
                    for c in range(4):
                        self.table.item(r,c).setSelected(True)
                    if j==s["select"][0]:
                        self.table.scrollToItem(self.table.item(r,0))
            if rebuild:
                self._columns(self.table)
        self.export.setEnabled(bool(selected))
        self.nearest.setRowCount(0)
        if selected:
            i = self.index[s["select"][0]]
            self.info.setText(self.detail(i))
            nearest = self.layer["nearest"][i]
            self.nearest.setRowCount(len(nearest))
            for row,(j,dist) in enumerate(zip(nearest,self.layer["distances"][i])):
                for col,v in enumerate([j,_label(d["labels"][self.index[j]]),f"{dist:.5g}"]):
                    self.nearest.setItem(row,col,QTableWidgetItem(str(v)))
            self._columns(self.nearest)
        else:
            self.info.setText("Select a point or table row to see coordinates and original neighbors.")
        explained = self.layer["explained"]
        variance = f"   ·   {sum(explained):.1%} variance" if explained else ""
        if "clusters" in self.layer:
            variance += f"   ·   {self.layer['effective_clusters']} clusters   ·   MI {self.layer['mutual_information_nats']:.3g} nats"
        self.summary.setText(f"{d['name']}   /   {d['count']} × {d['dimensions']} → 3D   ·   "
                             f"Top-{d['neighbors']} recall {self.layer['preservation']:.1%}{variance}")
        self.canvas.update()

    @staticmethod
    def _columns(t):
        t.resizeColumnsToContents()
        for i in range(t.columnCount()):
            t.setColumnWidth(i,min(138,t.columnWidth(i)))

    def _selected(self):
        if self.data:
            ids = [self.data["ids"][self.visible[m.row()]] for m in self.table.selectionModel().selectedRows()]
            self.control({"select":ids})

    def _selection_rows(self):
        for j in self.state["select"]:
            i = self.index[j]
            yield dict(id=j,label=self.data["labels"][i],group=self.data["groups"][i],
                       **{key:self.layer[key][i] for key in ("xyz","recall","nearest","distances","vectors")})

    def _export(self):
        path,_ = QFileDialog.getSaveFileName(self,"Save selected rows","points.csv","CSV (*.csv)")
        if path:
            try:
                with open(path,"w",encoding="utf-8",newline="") as stream:
                    writer = csv.writer(stream)
                    writer.writerow(["id","label","group","depth","x","y","z","recall"]+
                                    [f"d{i}" for i in range(self.data["dimensions"])])
                    for r in self._selection_rows():
                        texts = ["'"+v if v.lstrip().startswith(("=","+","-","@")) else v for v in (r["label"],r["group"])]
                        writer.writerow([r["id"],*texts,self.state["depth"],*r["xyz"],r["recall"],*r["vectors"]])
            except OSError as exc:
                QMessageBox.warning(self,"Export failed",str(exc))

    def control(self, settings):
        """IDs refer to source rows. Lasso and pan use normalized viewport coordinates."""
        if not self.data:
            raise ValueError("Run a projection first")
        if not isinstance(settings,dict) or settings.keys()-self.state.keys()-{"reset","rows","lasso"}:
            raise ValueError("Unsupported cloud control")
        for key in ("reset","rows"):
            if type(settings.get(key,False)) is not bool:
                raise ValueError("Expected a boolean")
        s = dict(self.state)
        if settings.get("reset"):
            s.update(_CAMERA,filter="",group="")
        s.update({k:v for k,v in settings.items() if k in s})
        if (type(s["depth"]) is not int or s["depth"] not in self.depths or not isinstance(s["color"],str)
                or s["color"] not in _COLORS or (s["color"]=="cluster" and not self.data.get("clusters")) or not isinstance(s["group"],str)
                or not isinstance(s["filter"],str) or len(s["filter"])>128 or s["group"] and s["group"] not in self.colors
                or not isinstance(s["select"],list) or any(type(i) is not int or i not in self.index for i in s["select"])
                or len(set(s["select"]))!=len(s["select"])):
            raise ValueError("Invalid cloud filter, depth or point IDs")
        _number(s["zoom"],.15,16)
        _number(s["yaw"],-2*math.pi,2*math.pi)
        _number(s["pitch"],-1.55,1.55)
        s["pan"] = _pair(s["pan"],-3,3)
        s["select"] = s["select"][:]
        polygon = settings.get("lasso")
        if "lasso" in settings:
            if not isinstance(polygon,list) or not 3 <= len(polygon) <= 2048 or "select" in settings:
                raise ValueError("Supply one polygon with at least three points")
            poly = QPolygonF([QPointF(x*self.canvas.width(),y*self.canvas.height())
                              for x,y in (_pair(v,0,1) for v in polygon)])
        rebuild = any(s[k]!=self.state[k] for k in ("color","filter","group","depth"))
        self.state = s
        self._refresh(rebuild)
        if polygon:
            s["select"] = [self.data["ids"][i] for i,(q,_) in self.canvas.projected().items()
                           if poly.containsPoint(q,Qt.FillRule.OddEvenFill)]
            self._refresh(False)
        result = dict(s,pan=s["pan"][:],select=s["select"][:],visible=[self.data["ids"][i] for i in self.visible],
                      preservation=self.layer["preservation"])
        if settings.get("rows"):
            result["rows"] = list(self._selection_rows())
        return result
