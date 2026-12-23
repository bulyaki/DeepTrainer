"""Prompt-scale charts, with a common position selection and inspectable cell values."""
import math
from PySide6.QtCore import Qt, QRectF, QPointF, Signal
from PySide6.QtGui import QColor, QLinearGradient, QPainter, QPen, QFont
from PySide6.QtWidgets import QWidget
from .model_map import INK, TEXT, MUTED, TEAL, VIOLET, GOLD, shade

ACCENT_TEAL = QColor("#57e2c3")
ACCENT_VIOLET = QColor("#b29bff")
ACCENT_AMBER = QColor("#f8bb68")

CLUSTER_COLORS: tuple[QColor, QColor, QColor] = (
    ACCENT_TEAL,
    ACCENT_VIOLET,
    ACCENT_AMBER,
)

ATTN_RAMP: tuple[tuple[float, QColor], ...] = (
    (0.00, QColor("#122136")),
    (0.24, QColor("#174669")),
    (0.50, QColor("#20838b")),
    (0.76, ACCENT_TEAL),
    (1.00, QColor("#e8fff9")),
)

CHANGE_RAMP: tuple[tuple[float, QColor], ...] = (
    (0.00, QColor("#141e33")),
    (0.24, QColor("#372b68")),
    (0.50, QColor("#735bc2")),
    (0.75, ACCENT_VIOLET),
    (0.92, ACCENT_AMBER),
    (1.00, QColor("#fff1d2")),
)


def _sample_ramp(t: float, stops: tuple[tuple[float, QColor], ...]) -> QColor:
    u = max(0.0, min(1.0, t))
    for idx in range(len(stops) - 1):
        p0, c0 = stops[idx]
        p1, c1 = stops[idx + 1]
        if u <= p1 or idx == len(stops) - 2:
            span = max(1e-9, p1 - p0)
            frac = max(0.0, min(1.0, (u - p0) / span))
            r = round(c0.red() + (c1.red() - c0.red()) * frac)
            g = round(c0.green() + (c1.green() - c0.green()) * frac)
            b = round(c0.blue() + (c1.blue() - c0.blue()) * frac)
            return QColor(r, g, b)
    return stops[-1][1]


def _luminance(color: QColor) -> float:
    return 0.2126 * color.redF() + 0.7152 * color.greenF() + 0.0722 * color.blueF()


class PatternChart(QWidget):
    picked = Signal(int)

    def __init__(self):
        super().__init__()
        self.setMinimumSize(540,390)
        self.setMouseTracking(True)
        self.setAccessibleName("Prompt patterns. Choose a token in the prediction menu to explore it.")
        self.hits = []
        self.data = None
        self.focused = False

    def display(self,mode,data,layer,head,pos):
        self.mode,self.data,self.layer,self.head,self.pos = mode,data,layer,head,pos
        self.hits.clear()
        self.update()

    def hit(self,p):
        return next(((idx,desc) for rect,idx,desc in reversed(self.hits) if rect.contains(p)),(-1,""))

    def mouseMoveEvent(self,e):
        index,desc = self.hit(e.position())
        self.setToolTip(desc)
        self.setCursor(Qt.CursorShape.PointingHandCursor if index>=0 else Qt.CursorShape.ArrowCursor)

    def mousePressEvent(self,e):
        index,_ = self.hit(e.position())
        if index>=0 and e.button()==Qt.MouseButton.LeftButton:
            self.picked.emit(index)

    def text(self,p,rect,txt,color=TEXT,size=13,bold=False,left=False):
        font = QFont(self.font())
        font.setPixelSize(size)
        font.setBold(bold)
        p.setFont(font)
        p.setPen(QColor(color))
        align = (Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter) if left else Qt.AlignmentFlag.AlignCenter
        p.drawText(rect,align,p.fontMetrics().elidedText(txt,Qt.TextElideMode.ElideRight,max(1,int(rect.width()))))

    def paintEvent(self,event):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.fillRect(self.rect(),QColor(INK))
        self.hits.clear()
        if not self.data:
            self.text(p,QRectF(self.rect()),"Waiting for prompt measurements…",MUTED)
            return
        self.labels = [s.replace(" ","·").replace("\n","↵") for s in self.data["labels"]]
        self.block = self.data["layers"][self.layer]
        title,desc = {
            "attention": ("Where each token looks", "Read across a row. Blank cells are future positions the model cannot use."),
            "changes": ("How much each layer changes a token","Read down a column to follow one token from input to output."),
            "similarity": ("Which tokens look alike to this layer?", "Color shows a group. The line joins the selected token to its closest direction.")
        }[self.mode]
        self.text(p,QRectF(22,13,self.width()-44,30),title,TEXT,19,True,True)
        self.text(p,QRectF(22,43,self.width()-44,22),desc,MUTED,13,False,True)
        if self.mode=="similarity":
            self.scatter(p)
        else:
            self.heatmap(p)

    def heatmap(self,p):
        attention = self.mode=="attention"
        matrix = self.block["attention"][self.head] if attention else [l["change"] for l in self.data["layers"]]
        n,m = len(self.labels),len(matrix)
        maximum = 1. if attention else max(map(max,matrix))
        ramp = ATTN_RAMP if attention else CHANGE_RAMP
        w,h = self.width(),self.height()
        dx,dy = min((w-149)/n,112.),min((h-185)/m,85.)
        x0,y0 = (w+83-dx*n)/2,(h-30-dy*m)/2
        for r,values in enumerate(matrix):
            y = y0+r*dy
            title = f"{r+1}  {self.labels[r]}" if attention else f"Layer {r+1}"
            self.text(p,QRectF(x0-103,y,96,dy),title,TEAL if attention and r==self.pos else TEXT,
                      max(8,min(13,int(dy-1))),r==self.pos and attention)
            for c,val in enumerate(values):
                if attention and c>r:
                    continue
                rect = QRectF(x0+c*dx,y,dx,dy).adjusted(1,1,-1,-1)
                fill = _sample_ramp(math.sqrt(val/maximum) if maximum else 0,ramp)
                p.setBrush(fill)
                p.setPen(Qt.PenStyle.NoPen)
                p.drawRoundedRect(rect,min(5,dy*.15),min(5,dy*.15))
                if dx>=43 and dy>=17:
                    value = f"{val:.0%}" if attention else f"{val:.2g}"
                    self.text(p,rect,value,INK if _luminance(fill)>.56 else TEXT,11 if dx<58 else 13,True)
                label = f"Position {r+1} → {c+1}   ·   {val:.5%}" if attention else f"Layer {r+1}   ·   Position {c+1}   ·   RMS {val:.6g}"
                self.hits.append((rect,r if attention else c,label))
        for c,text in enumerate(self.labels):
            x = x0+c*dx
            self.text(p,QRectF(x,y0+m*dy+5,dx,19),str(c+1),MUTED,11)
            self.text(p,QRectF(x,y0+m*dy+23,dx,20),text,TEXT,12,True)
        mark = (QRectF(x0,y0+self.pos*dy,n*dx,dy) if attention else QRectF(x0+self.pos*dx,y0,dx,m*dy))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.setPen(QPen(QColor("#ffffff"),2))
        p.drawRoundedRect(mark.adjusted(-1,-1,1,1),5,5)
        ramp_rect = QRectF(25,h-39,144,10)
        gradient = QLinearGradient(ramp_rect.topLeft(),ramp_rect.topRight())
        for t,c in ramp:
            gradient.setColorAt(t,c)
        p.fillRect(ramp_rect,gradient)
        scale = "0 to 100% attention" if attention else f"0 to {maximum:.4g} RMS change"
        self.text(p,QRectF(184,h-48,w-195,26),scale+"   ·   square root scale",MUTED,12,False,True)

    def scatter(self,p):
        pts = self.block["points"]
        w,h = self.width(),self.height()
        plot = QRectF(58,88,w-98,h-165)
        near = self.block["nearest"][self.pos]
        other = near["index"] if near else -1
        visible = set(range(len(pts)))
        if self.focused:
            # Magnify a neighbourhood without moving coincident points or refitting PCA.
            visible = set(sorted(visible,key=lambda i:math.dist(pts[i],pts[self.pos]))[:6])
            visible.add(self.pos)
            if near:
                visible.add(other)
        axes = [[pts[i][k] for i in visible] for k in (0,1)]
        mid = [(max(a)+min(a))/2 for a in axes]
        span = [max(a)-min(a) for a in axes]
        scale = [size/value if value>1e-10 else 1 for size,value in zip((plot.width()-104,plot.height()-62),span)]
        center = plot.center()
        for i in range(9):
            p.setPen(QPen(QColor("#3d5872" if i==4 else "#1e3043"),1))
            x,y = plot.left()+plot.width()*i/8,plot.top()+plot.height()*i/8
            p.drawLine(QPointF(x,plot.top()),QPointF(x,plot.bottom()))
            p.drawLine(QPointF(plot.left(),y),QPointF(plot.right(),y))
            if i%2==0:
                self.text(p,QRectF(x-33,plot.bottom()+2,66,19),f"{mid[0]+(x-center.x())/scale[0]:.3g}",MUTED,11)
                self.text(p,QRectF(2,y-9,53,18),f"{mid[1]-(y-center.y())/scale[1]:.3g}",MUTED,11)
        self.text(p,QRectF(3,plot.top()-29,50,20),"PC 2",MUTED,11)
        self.text(p,QRectF(plot.right()-44,plot.bottom()+20,50,20),"PC 1",MUTED,11)
        xy = [center+QPointF((x-mid[0])*scale[0],-(y-mid[1])*scale[1]) for x,y in pts]
        visible = {i for i,q in enumerate(xy) if plot.contains(q)}
        if near:
            p.setPen(QPen(QColor(TEXT),1.7,Qt.PenStyle.DashLine))
            p.drawLine(xy[self.pos],xy[other])
        # Overlapping points retain their true projection. The token menu selects any occurrence.
        order = sorted(visible,key=lambda i:(i==self.pos,i==other),reverse=True)
        used = [QRectF(q.x()-9,q.y()-9,18,18) for q in xy]
        for i in order:
            q = xy[i]
            text = f"{i+1}   {self.labels[i]}"
            width = min(115,22+len(text)*7)
            for x,y in ((10,-11),(-width-10,-11),(-width/2,-34),(-width/2,11),(12,12),(-width-12,12)):
                rect = QRectF(q.x()+x,q.y()+y,width,22)
                if plot.contains(rect) and not any(rect.intersects(r) for r in used):
                    used.append(rect)
                    p.fillRect(rect,QColor(INK))
                    self.text(p,rect,text,TEXT if i in (self.pos,other) else MUTED,12,i==self.pos)
                    self.hits.append((rect,i,f"Position {i+1}"))
                    break
        for i in reversed(order):
            q = xy[i]
            k = self.block["clusters"][i]
            color = CLUSTER_COLORS[k]
            p.setPen(QPen(QColor(TEXT if i==self.pos else INK),2))
            p.setBrush(color)
            p.drawEllipse(q,8,8)
            if i==self.pos:
                p.setPen(QPen(shade(color,185),2))
                p.setBrush(Qt.BrushStyle.NoBrush)
                p.drawEllipse(q,13,13)
            self.hits.append((QRectF(q.x()-9,q.y()-9,18,18),i,
                              f"Position {i+1}   ·   Group {k+1}   ·   ({pts[i][0]:.4g}, {pts[i][1]:.4g})"))
        for k in sorted(set(self.block["clusters"])):
            self.text(p,QRectF(16+k*92,h-43,90,22),f"●  Group {k+1}",CLUSTER_COLORS[k],12,True)
        self.text(p,QRectF(w-238,h-43,218,22),f"PCA   /   {len(visible)} of {len(pts)} positions visible",MUTED,12)
