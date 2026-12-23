"""Paired discovery and held-out effects with a linked trial sequence."""
from PySide6.QtCore import Qt, QRectF, QPointF, QSignalBlocker, Signal
from PySide6.QtGui import QColor, QPainter, QPen
from PySide6.QtWidgets import QWidget, QVBoxLayout, QTabWidget, QAbstractItemView

from .model_map import INK, TEAL, GOLD, MUTED, TEXT, shade
from .jepa_ui import _text, label, CENTER, RIGHT
from .views import table, populate


def control_example():
    return dict(rank=1)


class Effects(QWidget):
    picked = Signal(int)

    def __init__(self):
        super().__init__()
        self.setMinimumSize(510,215)
        self.data = None
        self.keys = []

    def mousePressEvent(self,event):
        for area, rank in self.keys:
            if area.contains(event.position()):
                self.picked.emit(rank)
                return

    def paintEvent(self,event):
        if not self.data:
            return
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.fillRect(self.rect(),QColor(INK))
        w,h = self.width(),self.height()
        _text(p,QRectF(12,4,104,22),"●   Discovery",TEAL)
        _text(p,QRectF(118,4,240,22),"●   Validation   /   95% bootstrap",GOLD)
        _text(p,QRectF(w-188,4,174,22),"Loss in logit margin",MUTED,RIGHT)
        all_rows = self.data["candidates"]
        capacity = max(1,(h-110)//25)
        start = max(0,min(self.rank-1-capacity//2,len(all_rows)-capacity))
        rows = all_rows[start:start+capacity]
        scale = max(1e-9,max(abs(x) for r in rows for x in [r["discovery"],r["validation"] or 0,*(r["interval"] or [])]))
        mid = w/2-10
        def x(v):
            return mid+v/scale*(mid-114)
        def line(x0,y0,x1,y1,color,width=1):
            p.setPen(QPen(QColor(color),width))
            p.drawLine(QPointF(x0,y0),QPointF(x1,y1))
        self.keys = []
        pitch = min(46,(h-101)/len(rows))
        for i,r in enumerate(rows):
            y = 45+pitch*i
            area = QRectF(6,y-12,w-12,25)
            self.keys.append((area,r["rank"]))
            if r["rank"]==self.rank:
                p.fillRect(area,shade(TEAL,25))
            _text(p,QRectF(13,y-10,94,20),f"{r['rank']:02d}    {r['component']}",TEXT)
            _text(p,QRectF(w-124,y-10,110,20),r["status"],MUTED,RIGHT)
            line(mid,y-12,mid,y+13,MUTED)
            for k,c,off in (("discovery",TEAL,-4),("validation",GOLD,4)):
                if r[k] is None:
                    continue
                if k=="validation":
                    lo,hi = r["interval"]
                    line(x(lo),y+off,x(hi),y+off,c,2)
                else:
                    line(mid,y+off,x(r[k]),y+off,c)
                p.setBrush(QColor(c))
                p.drawEllipse(QPointF(x(r[k]),y+off),3.4,3.4)
        for value in (-scale,0,scale):
            _text(p,QRectF(x(value)-52,35+pitch*len(rows),104,18),f"{value:.3g}",MUTED,CENTER,11)
        values = [t for t in self.data["trace"] if t["component"]==all_rows[self.rank-1]["component"]]
        peak = max(1e-9,max(abs(t["effect"]) for t in values))
        _text(p,QRectF(12,h-47,108,22),"Trial effects",TEXT)
        _text(p,QRectF(12,h-27,108,20),f"±{peak:.3g}",MUTED)
        line(114,h-28,w-12,h-28,MUTED)
        gap = (w-127)/len(values)
        for i,t in enumerate(values):
            xx = 115+(i+.5)*gap
            line(xx,h-28,xx,h-28-22*t["effect"]/peak,TEAL if t["phase"]=="discovery" else GOLD,min(11,gap*.7))
        p.end()


class Plot(QWidget):
    def __init__(self,parent=None):
        super().__init__(parent)
        box = QVBoxLayout(self)
        box.setContentsMargins(0,0,0,0)
        self.summary = label(box,"",TEAL,14,True,True)
        self.graph = Effects()
        self.graph.picked.connect(lambda rank:self.control(dict(rank=rank)))
        box.addWidget(self.graph,3)
        self.detail = label(box,"",TEXT,13,True,True)
        tabs = QTabWidget()
        self.ranks = table("Discovery rank and independent tests")
        self.trials = table("Individual forward passes for selected candidate")
        for t,name in ((self.ranks,"Ranked hypotheses"),(self.trials,"Selected trials")):
            t.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
            t.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
            t.verticalHeader().hide()
            tabs.addTab(t,name)
        self.tabs = tabs
        self.ranks.currentCellChanged.connect(lambda i,*_: self.control({"rank":i+1}) if i>=0 else None)
        box.addWidget(tabs,2)
        label(box,"Rank and direction were fixed before validation. Adjusted p uses a directional sign test with Bonferroni correction. Small samples and correlated inputs limit interpretation.",MUTED,12,False,True)

    def load(self,data):
        self.graph.data = data
        self.graph.rank = 1
        self.summary.setText(f"{data['supported']} supported of {len(data['shortlist'])} tested    ·    "
                             f"{data['discovery_count']} discovery  /  {data['validation_count']} held out    ·    "
                             f"{data['evaluations']} of {data['budget']} passes")
        with QSignalBlocker(self.ranks):
            populate(self.ranks,["Rank","Component","Discovery","Validation","Lower","Upper","p","Adjusted p","Result"],
                     [[r["rank"],r["component"],r["discovery"],r["validation"],*(r["interval"] or [None,None]),r["p"],r["adjusted"],r["status"]]
                      for r in data["candidates"]])
        self.control(dict(rank=1,tab="rank"))

    def control(self,settings):
        if not isinstance(settings,dict) or settings.keys()-{"rank","tab"}:
            raise ValueError("Choose rank and tab")
        rank = settings.get("rank",self.graph.rank)
        tab = settings.get("tab",("rank","trials")[self.tabs.currentIndex()])
        if type(rank)!=int or not 1<=rank<=len(self.graph.data["candidates"]) or tab not in ("rank","trials"):
            raise ValueError("Invalid hypothesis rank or tab")
        self.graph.rank = rank
        r = self.graph.data["candidates"][rank-1]
        self.graph.update()
        with QSignalBlocker(self.ranks):
            self.ranks.selectRow(rank-1)
        self.detail.setText(r.get("hypothesis","Outside the frozen shortlist.")+"   ·   "+r["status"])
        trials = [t for t in self.graph.data["trace"] if t["component"]==r["component"]]
        populate(self.trials,["Phase","Input","Pass","Baseline","Control","Ablated","Effect"],
                 [[t[k] for k in ("phase","example","pass_number","baseline","control","ablated","effect")] for t in trials])
        self.tabs.setCurrentIndex(int(tab=="trials"))
        return dict(rank=rank,tab=tab,candidate=r,trials=trials)
