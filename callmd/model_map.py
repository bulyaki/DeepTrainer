"""Orthographic model diagram. Geometry is schematic, counts and bindings come from the adapter."""
import math
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import (QColor, QPainter, QPolygonF, QLinearGradient, QPen,
                           QRadialGradient, QFont)
from PySide6.QtWidgets import QWidget
from .graph import from_info

TEAL, VIOLET, BLUE, GOLD = "#57e2c3", "#b29bff", "#66baff", "#ffc175"
INK, TEXT, MUTED = "#0d1622", "#e6eff9", "#9eb3cc"
KINDS = {"tokens": ("Embedding", BLUE), "attention": ("Attention", TEAL),
         "hidden": ("Feed-forward", VIOLET), "logits": ("Prediction", GOLD)}


def stages(info):
    nodes = from_info(info, 1)
    if "opaque" in nodes:
        return []
    result = []
    def add(path, keys, layer=None):
        bindings = list(dict.fromkeys(name for k in keys for name in nodes[k]["bindings"]))
        size = sum(info["tensors"][k]["elements"] for k in bindings)
        kind = path.split(".")[-1]
        name, color = KINDS[kind]
        result.append(dict(path=path, name=name, color=color, layer=layer, kind=kind,
                           bindings=bindings, size=size))
    add("tokens", ["tokens"] + (["positions"] if "positions" in nodes else []))
    for i in range(info["config"]["layers"]):
        p = f"blocks.{i}."
        add(p+"attention", [p+k for k in ("q","k","v","o","norm1")], i)
        add(p+"hidden", [p+k for k in ("up","down","norm2")], i)
    add("logits", ["logits","final_norm"])
    return result


def shade(color, alpha):
    c = QColor(color)
    c.setAlpha(alpha)
    return c


class ModelMap(QWidget):
    picked = Signal(int)
    headPicked = Signal(int)
    def __init__(self):
        super().__init__()
        self.parts = []
        self.hits = []
        self.changes = []
        self.head = 0
        self.start = None
        self.hover = -1
        self.setMinimumSize(560, 400)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setAccessibleName("3D model. Drag or use arrow keys to rotate. Home resets. Choose a stage in the stage list.")
        self.reset()

    def reset(self):
        self.yaw, self.pitch, self.zoom = -.49, .29, 1.
        self.update()

    def load(self, info):
        self.parts = stages(info) if info else []
        self.cfg = info.get("config", {})
        self.changes = []
        self.hits = []
        self.hover = -1
        self.selected = 0
        self.reset()

    def hit(self, point):
        for polygon, index, head in reversed(self.hits):
            if polygon.containsPoint(point, Qt.FillRule.OddEvenFill):
                return index
        return -1

    def mousePressEvent(self, e):
        if e.button() == Qt.MouseButton.LeftButton:
            self.start = e.position(), self.yaw, self.pitch

    def mouseMoveEvent(self, e):
        if self.start:
            point, yaw, pitch = self.start
            d = e.position()-point
            self.yaw = yaw+d.x()*.009
            self.pitch = min(.95, max(-.85, pitch+d.y()*.007))
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
        else:
            self.hover = self.hit(e.position())
            self.setCursor(Qt.CursorShape.PointingHandCursor if self.hover >= 0 else Qt.CursorShape.OpenHandCursor)
        self.update()

    def leaveEvent(self, e):
        self.hover = -1
        self.update()

    def mouseReleaseEvent(self, e):
        if self.start and (self.start[0]-e.position()).manhattanLength()<5:
            for poly,i,head in reversed(self.hits):
                if poly.containsPoint(e.position(),Qt.FillRule.OddEvenFill):
                    self.picked.emit(i)
                    if head is not None:
                        self.headPicked.emit(head)
                    break
        self.start = None
        self.unsetCursor()

    def keyPressEvent(self, e):
        key = Qt.Key
        if e.key() == key.Key_Home:
            self.reset()
        elif e.key() in (key.Key_Left, key.Key_Right):
            self.yaw += .14 if e.key()==key.Key_Right else -.14
        elif e.key() in (key.Key_Up, key.Key_Down):
            self.pitch = max(-.85,min(.95,self.pitch+(.07 if e.key()==key.Key_Down else -.07)))
        elif e.key() in (key.Key_Plus,key.Key_Minus):
            self.magnify(1 if e.key()==key.Key_Plus else -1)
        else:
            return super().keyPressEvent(e)
        self.update()

    def magnify(self, steps):
        self.zoom = min(2.5, max(.55, self.zoom*1.12**steps))
        self.update()

    def wheelEvent(self, e):
        self.magnify(e.angleDelta().y()/120)
        e.accept()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        w, h = self.width(), self.height()
        backdrop = QRadialGradient(w*.5,h*.47,max(w,h)*.62)
        backdrop.setColorAt(0, QColor("#1a3046"))
        backdrop.setColorAt(1, QColor(INK))
        painter.fillRect(self.rect(),backdrop)
        painter.setPen(QPen(QColor("#263a4d"),1.5))
        for y in range(12,h,24):
            for x in range(12,w,24):
                painter.drawPoint(x,y)
        if not self.parts:
            painter.setPen(QColor(MUTED))
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter,
                             "No mapped model" if self.cfg else "Opening model…")
            return
        cfg = self.cfg
        n = cfg["layers"]
        parallel = cfg.get("parallel",False)
        focus = self.parts[self.selected]["layer"]
        first = max(0,min((focus if focus is not None else (n-1 if self.selected else 0))-3,n-7))
        count = min(n,7)
        # Use layer-local world coordinates. Camera depth sorts every exposed face.
        cy, sy = math.cos(self.yaw), math.sin(self.yaw)
        cp, sp = math.cos(self.pitch), math.sin(self.pitch)
        step = (h-80)/(count+1)
        unit = min((w-280)/4.2, step*(1.05 if parallel else .88),145)
        gap = step/unit
        def project(x,y,z):
            depth = x*sy+z*cy
            return QPointF(w/2 + (x*cy-z*sy)*unit*self.zoom,
                           h/2 + (y*cp+depth*sp)*unit*self.zoom)
        def height(r):
            return (r-(count+1)/2)*gap
        def line(a,b,color,width=1):
            painter.setPen(QPen(QColor(color),width))
            painter.drawLine(a,b)

        tiers = [(0,0.,height(0),2.45)]
        for r in range(count):
            i, y = 1+2*(first+r), height(r+1)
            dy = 0 if parallel else .19*gap
            tiers += [(i,-1.07,y-dy,1.56),(i+1,1.07,y+dy,1.56)]
        tiers.append((len(self.parts)-1,0.,height(count+1),2.45))
        self.hits = []
        faces = []
        def box(index,x,y,z,dx,dy,dz,head):
            color = self.parts[index]["color"]
            # Draw the three planes facing the camera, with their own lighting.
            for axis, normal in enumerate((sy*cp, -sp, cy*cp)):
                if abs(normal)<.001:
                    continue
                def corner(a,b):
                    vals = [a,b]
                    vals.insert(axis,1 if normal>0 else -1)
                    return [v+s*t/2 for v,s,t in zip((x,y,z),(dx,dy,dz),vals)]
                pts = [corner(a,b) for a,b in ((-1,-1),(1,-1),(1,1),(-1,1))]
                depth = sum((a*sy+c*cy)*cp-b*sp for a,b,c in pts)/4
                faces.append((depth,index,axis,QPolygonF([project(*pt) for pt in pts]),color,head))
        def flow(a,b,c):
            line(a,b,shade(c,155),1.7)
            v = b-a
            length = math.hypot(v.x(),v.y())
            if length<12:
                return
            v /= length
            side = QPointF(-v.y(),v.x())
            tip = (a+b)*.5+v*3
            for d in (-1,1):
                line(tip,tip-v*5+side*(d*3),c,1.6)
        # Residual stream continues through each layer. Branches read from and add to it.
        line(project(0,height(0),0),project(0,height(count+1),0),"#7997b4",2)
        flow(project(0,height(0),0),project(0,height(1)-gap*.47,0),BLUE)
        flow(project(0,height(count)+gap*.47,0),project(0,height(count+1),0),GOLD)
        for r in range(count):
            y = height(r+1)
            upper = project(0,y-gap*.47,0)
            lower = project(0,y+gap*.47,0)
            line(upper,lower,"#83a1bc",2)
            a = project(-1.07,tiers[1+2*r][2],0)
            b = project(1.07,tiers[2+2*r][2],0)
            flow(upper,a,TEAL)
            flow(b,lower,VIOLET)
            if parallel:
                flow(upper,b,VIOLET)
                flow(a,lower,TEAL)
            else:
                flow(a,b,"#d0e6fa")
            for pt in (upper,lower):
                painter.setPen(QPen(QColor("#b7cce3"),1.4))
                painter.setBrush(QColor("#20384e"))
                painter.drawEllipse(pt,3.5,3.5)
        for i,x,y,width in tiers:
            kind = self.parts[i]["kind"]
            if kind=="attention":
                cols, rows = min(cfg["heads"],32), 1
            elif kind=="hidden":
                cols, rows = 1, 4
            else:
                cols, rows = 9, 2
            for u in range(cols):
                for v in range(rows):
                    box(i,x+width*((u+.5)/cols-.5),y,.85*((v+.5)/rows-.5),
                        width/cols*.92,.235 if 0<i<len(self.parts)-1 else .14,.85/rows*.9,
                        u if kind=="attention" and cols==cfg["heads"] else None)
        for depth,i,axis,poly,color,head in sorted(faces,key=lambda f:f[0]):
            lit = i in (self.selected,self.hover)
            grad = QLinearGradient(poly[0],poly[2])
            base = QColor(color)
            lum = (192,111,154)[axis] if lit else (284,142,206)[axis]
            grad.setColorAt(0,base.darker(lum))
            grad.setColorAt(1,base.darker(lum+48))
            painter.setBrush(grad)
            painter.setPen(QPen(shade(color,245 if lit else 160),1.55 if lit else .95))
            if i==self.selected and head==self.head:
                painter.setPen(QPen(QColor("#d4fff6"),1.6))
                painter.setBrush(base.darker(lum-20))
            painter.drawPolygon(poly)
            self.hits.append((poly,i,head))
        # Keep annotations upright as the scene rotates.
        for i,x,y,width in tiers:
            part = self.parts[i]
            p = project(x,y,0)
            left = (x<0)==(cy>=0) if x else i==0
            color = part["color"]
            lit = i in (self.selected,self.hover)
            ly = max(26., min(h-26.,h/2+y*unit))
            rect = QRectF(18 if left else w-165,ly-23,147,46)
            edge = QPointF(rect.right() if left else rect.left(),ly)
            line(edge,p+QPointF((-1 if left else 1)*unit*width*.36*self.zoom,0),shade(color,190 if lit else 75))
            painter.setPen(QPen(shade(color,230 if lit else 65),1.3))
            painter.setBrush(QColor("#20364a" if lit else "#111f30"))
            painter.drawRoundedRect(rect,7,7)
            painter.setPen(QColor(color))
            font = QFont(self.font())
            font.setPixelSize(13)
            font.setBold(True)
            painter.setFont(font)
            layer = part["layer"]
            title = part["name"] if layer is None else f"{layer+1:02}   {part['name']}"
            painter.drawText(rect.adjusted(10,3,0,-21),Qt.AlignmentFlag.AlignVCenter,title)
            font.setPixelSize(12)
            font.setBold(False)
            painter.setFont(font)
            painter.setPen(QColor(TEXT if lit else MUTED))
            detail = {"attention":f"{cfg['heads']} heads", "hidden":f"{cfg['mlp_width']:,} features",
                      "tokens":f"{cfg['width']:,} dimensions", "logits":f"{cfg['vocab']:,} choices"}[part["kind"]]
            painter.drawText(rect.adjusted(10,21,0,-3),Qt.AlignmentFlag.AlignVCenter, detail)
            if self.changes and layer is not None and part["kind"]=="hidden":
                peak = max(self.changes)
                fraction = self.changes[layer]/peak if peak else 0
                painter.fillRect(QRectF(rect.left()+7,rect.bottom()-3,133*fraction,3),QColor(GOLD))
            self.hits.append((QPolygonF(rect),i,None))
