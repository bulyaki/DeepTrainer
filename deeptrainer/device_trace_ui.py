"""Linked event lanes, controller replay and sortable inclusive costs."""
from collections import defaultdict
import math
import time

from PySide6.QtCore import (Qt, QAbstractTableModel, QModelIndex, QPointF, QRectF,
                            QSignalBlocker, QSortFilterProxyModel, QTimer)
from PySide6.QtGui import QColor, QPainter, QPen
from PySide6.QtWidgets import (QAbstractItemView, QHeaderView, QLineEdit, QSlider, QTableView,
                               QTabWidget, QVBoxLayout, QWidget)

from .explorer import button, caption, choices, row
from .model_map import BLUE, GOLD, INK, MUTED, TEAL, TEXT, VIOLET, shade

COLORS = {"cpu":TEAL, "kernel":VIOLET, "transfer":GOLD, "other":BLUE, "stage":TEAL}
DISPLAY, SORT = Qt.ItemDataRole.DisplayRole, Qt.ItemDataRole.UserRole
CENTER = Qt.AlignmentFlag.AlignCenter
LEFT = Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter


def control_example():
    return {"event":0, "speed":.005, "playing":False, "zoom":1., "filter":""}


def _ms(x):
    return f"{x:.4g} ms"


class _Rows(QAbstractTableModel):
    def __init__(self,parent,headers):
        super().__init__(parent)
        self.headers = headers
        self.rows = []

    def replace(self, rows):
        self.beginResetModel()
        self.rows = rows
        self.endResetModel()

    def rowCount(self,parent=QModelIndex()):
        return 0 if parent.isValid() else len(self.rows)

    def columnCount(self,parent=QModelIndex()):
        return 0 if parent.isValid() else len(self.headers)

    def headerData(self,section,orientation,role=DISPLAY):
        if role==DISPLAY and orientation==Qt.Orientation.Horizontal:
            return self.headers[section]

    def data(self,index,role=DISPLAY):
        if index.isValid() and role in (SORT,DISPLAY,Qt.ItemDataRole.ToolTipRole):
            x = self.rows[index.row()][index.column()]
            if role==SORT:
                return x
            return "—" if x is None else f"{x:.6g}" if isinstance(x,float) else str(x)


class _Grid(QTableView):
    def __init__(self,headers,pick,sort_column):
        super().__init__()
        self.setAccessibleName("Trace measurements by "+headers[0].lower())
        self.raw = _Rows(self,headers)
        self.proxy = QSortFilterProxyModel(self)
        self.proxy.setSourceModel(self.raw)
        self.proxy.setSortRole(SORT)
        self.setModel(self.proxy)
        self.verticalHeader().hide()
        self.verticalHeader().setDefaultSectionSize(25)
        self.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.setAlternatingRowColors(True)
        self.setShowGrid(False)
        self.setSortingEnabled(True)
        self.setColumnWidth(0,215)
        self.horizontalHeader().setSectionResizeMode(0,QHeaderView.ResizeMode.Stretch)
        self.horizontalHeader().setMinimumSectionSize(85)
        self.sortByColumn(sort_column,Qt.SortOrder.DescendingOrder if sort_column else Qt.SortOrder.AscendingOrder)
        self.selectionModel().currentRowChanged.connect(
            lambda index,old: pick(self.raw.rows[self.proxy.mapToSource(index).row()][-1]) if index.isValid() else None)

    def highlight(self,index):
        with QSignalBlocker(self.selectionModel()):
            if index is None:
                self.clearSelection()
                self.setCurrentIndex(QModelIndex())
            else:
                self.setCurrentIndex(self.proxy.mapFromSource(self.raw.index(index,0)))


class _Canvas(QWidget):
    def __init__(self, plot):
        super().__init__()
        self.plot = plot
        self.setAccessibleName("Trace lanes. Select an event below for exact values.")
        self.setMouseTracking(True)
        self.rects = []
        self.groups = {}
        self.setMinimumHeight(145)

    def rebuild(self):
        self.groups = defaultdict(list)
        for event in self.plot.visible:
            self.groups[event["lane"]].append(event)
        self.update()

    def paintEvent(self,event):
        v = self.plot
        self.rects = []
        p = QPainter(self)
        p.fillRect(self.rect(),QColor(INK))
        if not v.data or not v.visible:
            p.setPen(QColor(MUTED))
            p.drawText(self.rect(),CENTER,"No matching events" if v.data else "Capture a workload or import a Chrome trace")
            return
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        font = p.font()
        font.setPixelSize(12)
        p.setFont(font)
        top = self._nodes(p) if v.network else 3
        left, w = min(165,self.width()*.22), self.width()-min(165,self.width()*.22)-30
        span = max(.0000001, v.data["duration_ms"])/v.zoom
        start = max(0., min(v.pos-span/2,v.data["duration_ms"]-span))
        def x(t):
            return left+(t-start)*w/span
        p.setPen(QColor(MUTED))
        p.drawText(QRectF(12,top,left-16,22),LEFT,"Controller  /  ms" if v.network else "Trace time  /  ms")
        for i in range(6):
            xx = left+i*w/5
            p.setPen(QColor("#28394c"))
            p.drawLine(QPointF(xx,top+24),QPointF(xx,self.height()-9))
            p.setPen(QColor(MUTED))
            p.drawText(QRectF(xx-36,top,72,22),CENTER,f"{start+i*span/5:.5g}")
        top += 25
        selected = v.active
        capacity = max(1,int((self.height()-top-8)/24))
        lanes = list(self.groups)
        if len(lanes)>capacity:
            focus = lanes.index(selected["lane"]) if selected else 0
            offset = max(0,min(focus-capacity//2,len(lanes)-capacity))
            lanes = lanes[offset:offset+capacity]
        height = min(72,(self.height()-top-8)/len(lanes))
        for i,lane in enumerate(lanes):
            y = top+i*height
            p.setPen(QColor(TEXT if selected and lane==selected["lane"] else MUTED))
            title = p.fontMetrics().elidedText(lane,Qt.TextElideMode.ElideMiddle,int(left-21))
            p.drawText(QRectF(12,y,left-18,height),LEFT,title)
            p.fillRect(QRectF(left,y+3,w,height-6),QColor("#19283b"))
            # Pack nested operators into sublanes rather than erasing the parent.
            ends,packed = [],[]
            for r in self.groups[lane]:
                a,b = r["start_ms"],r["start_ms"]+r["duration_ms"]
                if b<start or a>start+span:
                    continue
                j = next((j for j,t in enumerate(ends) if t<=a),len(ends))
                if j==len(ends) and j<8:
                    ends.append(b)
                else:
                    j = min(7,j)
                    ends[j] = b
                packed.append((r,j,a,b))
            line = (height-7)/max(1,len(ends))
            for r,j,a,b in packed:
                xx = max(left,x(a))
                rect = QRectF(xx,y+4+line*j,max(1,min(x(b),left+w)-xx),max(1,line-1))
                self.rects.append((rect,r))
                color = COLORS[r["kind"]]
                if v.network:
                    color = TEAL if r["stage"]%2 else VIOLET
                p.fillRect(rect,shade(color,245 if r==selected else 173))
                if line>=16 and rect.width()>33:
                    p.setPen(QColor(INK))
                    text = f"#{r['step']}" if v.network else r["name"]
                    p.drawText(rect.adjusted(4,0,-2,0),LEFT,p.fontMetrics().elidedText(
                        text,Qt.TextElideMode.ElideRight,int(rect.width()-6)))
        p.setPen(QPen(QColor(TEXT),1.6))
        p.setBrush(Qt.BrushStyle.NoBrush)
        for rect,r in self.rects:
            if r==selected:
                p.drawRect(rect)
                break
        p.setPen(QPen(QColor(GOLD),1.6))
        p.drawLine(QPointF(x(v.pos),top-2),QPointF(x(v.pos),self.height()-6))

    def _nodes(self,p):
        v = self.plot
        active = v.active
        total = v.data["stages"]
        width = (self.width()-24)/(total+1)
        y = 42.
        for i in range(total+1):
            xx = 12+i*width
            current = active and (i==active["stage"] or i==0)
            color = TEAL if i%2 else VIOLET if i else BLUE
            rect = QRectF(xx+4,9,width-9,65)
            p.setPen(QPen(QColor(color if current else "#375067"),1.4))
            p.setBrush(shade(color,48 if current else 14))
            p.drawRoundedRect(rect,7,7)
            p.setPen(QColor(color))
            p.drawText(rect.adjusted(0,1,0,-27),CENTER,"Controller" if not i else f"Stage {i}")
            p.setPen(QColor(TEXT))
            if not i:
                text = f"Step {active['step']}" if active else "Between calls"
            else:
                text = _ms(v.stage_cost[i])
                if width>146:
                    text += " total"
            p.drawText(rect.adjusted(0,25,0,0),CENTER,text)
            if i:
                path = (12+width/2,xx+width/2)
                p.setPen(QPen(QColor(GOLD if current else "#34475c"),1.5))
                p.drawLine(QPointF(path[1],74),QPointF(path[1],84))
        p.setPen(QPen(QColor("#47617a"),1.6))
        p.drawLine(QPointF(12+width/2,74),QPointF(12+width/2,84))
        p.drawLine(QPointF(12+width/2,84),QPointF(self.width()-12-width/2,84))
        if active:
            a = 12+width/2
            b = a+width*active["stage"]
            p.setPen(QPen(QColor(GOLD),2))
            p.drawLine(QPointF(a,84),QPointF(b,84))
            fraction = (v.pos-active["start_ms"])/max(1e-8,active["duration_ms"])
            p.setBrush(QColor(GOLD))
            p.drawEllipse(QPointF(a+(b-a)*(1-abs(2*fraction-1)),84),4.,4.)
        return 94

    def mouseMoveEvent(self,event):
        r = self._hit(event.position())
        self.setToolTip(f"{r['name']}  ·  {_ms(r['start_ms'])}  +  {_ms(r['duration_ms'])}" if r else "")

    def _hit(self,pos):
        return next((r for rect,r in reversed(self.rects) if rect.contains(pos)),None)

    def mousePressEvent(self,event):
        r = self._hit(event.position())
        if r:
            self.plot.select_event(r["event"])


class Plot(QWidget):
    """Control settings use original zero-based event IDs and relative milliseconds."""
    def __init__(self,parent=None):
        super().__init__(parent)
        self.data = self.active = None
        self.visible = []
        self.network = False
        self.zoom, self.speed, self.pos = 1., .005, 0.
        self.timer = QTimer(self)
        self.timer.setInterval(33)
        self.timer.timeout.connect(self._advance)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0,0,0,0)
        outer.setSpacing(6)
        self.summary = caption(outer,"",TEAL,14,True,True)
        band = row(outer)
        self.search = QLineEdit()
        self.search.setPlaceholderText("Filter by name, activity or lane")
        self.search.setAccessibleName("Event filter")
        self.search.setClearButtonEnabled(True)
        self.search.textChanged.connect(self._filter)
        band.addWidget(self.search,1)
        self.play = button(band,"Play",self._toggle)
        self.speeds = choices(band,"Playback speed")
        for speed in (.0001,.001,.005,.01,.05,.1,.5,1.,2.,4.,8.):
            self.speeds.addItem(f"{speed:g}×",speed)
        self.speeds.setCurrentIndex(self.speeds.findData(self.speed))
        self.speeds.currentIndexChanged.connect(self._speed)
        button(band,"−",lambda:self.control({"zoom":max(1,self.zoom/2)})).setToolTip("Zoom out")
        self.scale = caption(band,"1×")
        button(band,"+",lambda:self.control({"zoom":min(1024,self.zoom*2)})).setToolTip("Zoom in")
        self.canvas = _Canvas(self)
        outer.addWidget(self.canvas,4)
        scrub = row(outer)
        self.seek = QSlider(Qt.Orientation.Horizontal)
        self.seek.setAccessibleName("Trace position")
        self.seek.setRange(0,100000)
        self.seek.valueChanged.connect(self._scrub)
        scrub.addWidget(self.seek,1)
        self.cursor = caption(scrub)
        self.detail = caption(outer,"",TEXT,13,False,True)
        tabs = QTabWidget()
        self.grid = _Grid(["Activity","Start ms","Time ms","Lane","Type","Bytes","Event"],self.select_event,1)
        self.grid.sortByColumn(1,Qt.SortOrder.AscendingOrder)
        self.grid.setColumnWidth(3,164)
        self.costs = _Grid(["Activity","Calls","Sum ms","Max ms","Longest ID"],self.select_event,2)
        tabs.addTab(self.grid,"Events")
        tabs.addTab(self.costs,"Inclusive costs")
        tabs.setMinimumHeight(123)
        outer.addWidget(tabs,4)
        self.notes = caption(outer,"",MUTED,12,False,True)
        self.setEnabled(False)

    def load(self,data):
        if not isinstance(data,dict) or data.get("schema")!="DEEPTRAINER.trace/1" or not data.get("events"):
            raise ValueError("Expected a recorded device trace")
        self._pause()
        self.data = data
        self.network = data["source"] in ("paired","pipeline")
        self.stage_cost = defaultdict(float)
        if self.network:
            for r in data["events"]:
                self.stage_cost[r["stage"]] += r["duration_ms"]
            peak = max(self.stage_cost,key=self.stage_cost.get)
            extra = f"Peak {data['peak_bytes']:,} B / request    ·    Slowest total S{peak}"
        else:
            extra = f"{data['kernels']:,} GPU kernels" if data["kernels"] else "GPU time unknown"
        self.pos,self.zoom = 0.,1.
        self.scale.setText("1×")
        self.canvas.setMinimumHeight(189 if self.network else 145)
        self.summary.setText(f"{data['backend']}    ·    {len(data['events']):,} events    ·    "
                             f"Covered {_ms(data['covered_ms'])}    ·    Sum {_ms(data['summed_ms'])}    ·    {extra}")
        self.notes.setText("  ".join(data["notes"]))
        with QSignalBlocker(self.search):
            self.search.clear()
        self.setEnabled(True)
        self._filter()
        self.select_event(0)

    def _toggle(self):
        if self.timer.isActive():
            self._pause()
        elif self.data:
            if self.pos>=self.data["duration_ms"]:
                self._move(0.)
            self.tick = time.monotonic()
            self.play.setText("Pause")
            self.timer.start()

    def _pause(self):
        self.timer.stop()
        self.play.setText("Play")

    def hideEvent(self,event):
        self._pause()
        super().hideEvent(event)

    def _speed(self):
        self.speed = self.speeds.currentData()

    def _advance(self):
        now = time.monotonic()
        end = self.data["duration_ms"]
        self._move(min(end,self.pos+1000*self.speed*(now-self.tick)))
        self.tick = now
        if self.pos>=end:
            self._pause()

    def _scrub(self):
        if self.data:
            self._pause()
            self._move(self.seek.value()*self.data["duration_ms"]/100000)

    def _filter(self):
        if not self.data:
            return
        self._pause()
        keyword = self.search.text().casefold().strip()
        self.visible = [r for r in self.data["events"] if not keyword or any(
            keyword in r[k].casefold() for k in ("name","kind","category","lane"))]
        self.indices = {r["event"]:i for i,r in enumerate(self.visible)}
        costs = defaultdict(list)
        values = []
        for r in self.visible:
            values.append([r["name"],r["start_ms"],r["duration_ms"],r["lane"],r["kind"],r["bytes"],r["event"]])
            costs[r["name"]].append(r)
        self.grid.raw.replace(values)
        self.costs.raw.replace([[name,len(items),sum(r["duration_ms"] for r in items),
                                 max(r["duration_ms"] for r in items),
                                 max(items,key=lambda r:r["duration_ms"])["event"]] for name,items in costs.items()])
        self.canvas.rebuild()
        self._move(self.pos)
        if not self.active and self.visible and keyword:
            self.select_event(self.visible[0]["event"])

    def _move(self,pos,event=None):
        self.pos = pos
        duration = self.data["duration_ms"]
        with QSignalBlocker(self.seek):
            self.seek.setValue(round(100000*pos/duration) if duration else 0)
        self.cursor.setText(f"{_ms(pos)}  /  {_ms(duration)}")
        if event is None:
            event = min((r for r in self.visible if r["start_ms"]<=pos<r["start_ms"]+r["duration_ms"]),
                        key=lambda r:r["duration_ms"], default=None)
        self.active = event
        self.grid.highlight(None if event is None else self.indices[event["event"]])
        if event:
            r = event
            if self.network:
                other = max((e for e in self.data["events"] if e["step"]==r["step"]),key=lambda e:e["duration_ms"])
                text = (f"{r['name']}   ·   Compute {_ms(r['compute_ms'])}   ·   Relay {_ms(r['overhead_ms'])}   ·   "
                        f"In {r['input_bytes']:,} B   /   Out {r['output_bytes']:,} B   ·   Slowest this step S{other['stage']}")
            else:
                text = f"{r['name']}   ·   {r['category']}   ·   {r['lane']}   ·   {_ms(r['duration_ms'])}"
        else:
            text = ("End of trace" if pos>=duration else "Between activities") if self.visible else "No matching activities"
        self.detail.setText(text)
        self.canvas.update()

    def select_event(self,index):
        if index not in self.indices:
            raise ValueError("Event is missing or hidden by the filter")
        self._pause()
        event = self.data["events"][index]
        self._move(event["start_ms"]+event["duration_ms"]/2,event)

    def control(self,settings):
        if not self.data:
            raise ValueError("Load a trace first")
        if not isinstance(settings,dict) or settings.keys()-{"filter","event","seek_ms","speed","playing","zoom"}:
            raise ValueError("Unknown trace controls")
        filt = settings.get("filter",self.search.text())
        speed = settings.get("speed",self.speed)
        zoom = settings.get("zoom",self.zoom)
        pos = settings.get("seek_ms",self.pos)
        index = settings.get("event")
        if (not isinstance(filt,str) or len(filt)>200 or
                any(type(x) not in (int,float) or not math.isfinite(x) for x in [speed,zoom,pos]) or
                not .0001<=speed<=8 or not 1<=zoom<=1024 or not 0<=pos<=self.data["duration_ms"] or
                type(settings.get("playing",False)) is not bool):
            raise ValueError("Invalid trace filter, playback rate, zoom or time")
        if "event" in settings:
            if type(index) is not int or not 0<=index<len(self.data["events"]) or "seek_ms" in settings:
                raise ValueError("Select an event or seek to one time")
            r = self.data["events"][index]
            if not any(filt.strip().casefold() in r[k].casefold() for k in ("name","kind","category","lane")):
                raise ValueError("Selected event is hidden by the filter")
        self.search.setText(filt)
        if speed!=self.speed:
            i = self.speeds.findData(float(speed))
            if i<0:
                i = self.speeds.count()
                self.speeds.addItem(f"{speed:g}×",float(speed))
            self.speeds.setCurrentIndex(i)
        self.zoom = zoom
        self.scale.setText(f"{zoom:g}×")
        if index is not None:
            self.select_event(index)
        elif "seek_ms" in settings:
            self._pause()
            self._move(pos)
        if "playing" in settings and settings["playing"]!=self.timer.isActive():
            self._toggle()
        self.canvas.update()
        return dict(filter=filt,visible=len(self.visible),event=self.active["event"] if self.active else None,
                    seek_ms=self.pos, speed=self.speed,zoom=self.zoom,playing=self.timer.isActive(),
                    stage=self.active.get("stage") if self.active else None,
                    step=self.active.get("step") if self.active else None)
