"""Video timeline, reference crop selection and measured appearance changes."""
from PySide6.QtCore import QByteArray, QPointF, QRectF, QSignalBlocker, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPen
from PySide6.QtWidgets import QCheckBox, QHBoxLayout, QLabel, QPushButton, QSlider, QVBoxLayout, QWidget

from .model_map import BLUE, GOLD, INK, MUTED, TEAL, TEXT, VIOLET, shade
from .video_study import rectangle


def control_example():
    return {"frame":0,"trail":True}


def _fit(rect, w, h):
    scale = min(rect.width()/w,rect.height()/h)
    out = QRectF(0,0,w*scale,h*scale)
    out.moveCenter(rect.center())
    return out


def _label(p, rect, text, color=TEXT, align=Qt.AlignmentFlag.AlignLeft, bold=False):
    font = p.font()
    font.setBold(bold)
    font.setPixelSize(12)
    p.setFont(font)
    p.setPen(QColor(color))
    p.drawText(rect, align|Qt.AlignmentFlag.AlignVCenter, str(text))


def _tint(point):
    return TEAL if point["x"] is not None else GOLD


class _Timeline(QWidget):
    def __init__(self, owner):
        super().__init__(owner)
        self.owner = owner
        self.start = self.drag = None
        self.reference = QRectF()
        self.strip = []
        self.ranges = []
        self.setMinimumSize(560,376)
        self.setAccessibleName("Reference region, sampled frame, strip and feature trajectories")
        self.setMouseTracking(True)

    def _boxes(self, p, rect, index, reference):
        data = self.owner.data
        record = data["trajectory"][index]
        p.drawImage(rect,self.owner.images[index])
        sx,sy = rect.width()/data["width"],rect.height()/data["height"]
        w,h = data["box"][2:]
        if not reference and self.owner.trail.isChecked():
            prev = None
            for point in data["trajectory"][:index+1]:
                if point["x"] is None:
                    prev = None
                    continue
                pos = QPointF(rect.x()+(point["x"]+w/2)*sx,rect.y()+(point["y"]+h/2)*sy)
                if prev is not None:
                    p.setPen(QPen(shade(INK,210),5))
                    p.drawLine(prev,pos)
                    p.setPen(QPen(QColor(TEAL),2))
                    p.drawLine(prev,pos)
                p.setPen(QPen(QColor(TEXT),2))
                p.drawEllipse(pos,2,2)
                prev = pos
        if record["x"] is not None:
            measured = QRectF(rect.x()+record["x"]*sx,rect.y()+record["y"]*sy,w*sx,h*sy)
            for color,weight in ((INK,4),(TEAL,2)):
                p.setPen(QPen(QColor(color),weight))
                p.drawRect(measured)
        else:
            shade_rect = QRectF(rect.x(),rect.bottom()-27,rect.width(),27)
            p.fillRect(shade_rect,shade(INK,215))
            _label(p,shade_rect,"No reliable match",GOLD,Qt.AlignmentFlag.AlignCenter,True)
        if reference:
            if self.drag is not None:
                pending = self.drag
            elif self.owner.roi != data["roi"]:
                x,y,w,h = self.owner.roi
                pending = QRectF(rect.x()+x*rect.width(),rect.y()+y*rect.height(),w*rect.width(),h*rect.height())
            else:
                return
            p.fillRect(pending,shade(GOLD,50))
            p.setPen(QPen(QColor(GOLD),2,Qt.PenStyle.DashLine))
            p.drawRect(pending)

    def _chart(self,p,rect,key,title,color):
        data = self.owner.data["trajectory"]
        value = data[self.owner.frame][key]
        caption = "—" if value is None else (f"{value:.2f} px" if key=="step_pixels" else f"{value:.2%}")
        band = rect.adjusted(0,0,0,19-rect.height())
        _label(p,band,title,MUTED)
        _label(p,band,caption,color,Qt.AlignmentFlag.AlignRight,True)
        plot = rect.adjusted(3,25,-3,-8)
        self.ranges.append(plot)
        p.fillRect(plot,shade(color,14))
        maximum = 1. if key=="confidence" else max((r[key] or 0 for r in data),default=1.) or 1.
        p.setPen(QPen(shade(color,100),1))
        p.drawLine(plot.bottomLeft(),plot.bottomRight())
        prev = None
        for i,r in enumerate(data):
            x = plot.x()+plot.width()*i/(len(data)-1)
            if i==self.owner.frame:
                p.setPen(QPen(shade(TEXT,160),1))
                p.drawLine(QPointF(x,plot.y()),QPointF(x,plot.bottom()))
            if r[key] is None:
                prev = None
                continue
            point = QPointF(x,plot.bottom()-plot.height()*r[key]/maximum)
            p.setPen(QPen(QColor(color),1.7))
            if prev is not None:
                p.drawLine(prev,point)
            p.setBrush(QColor(TEXT if i==self.owner.frame else color))
            radius = 3.4 if i==self.owner.frame else 1.7
            p.drawEllipse(point,radius,radius)
            p.setBrush(Qt.BrushStyle.NoBrush)
            prev = point

    def paintEvent(self, _):
        host = self.owner
        data = host.data
        self.strip.clear()
        self.ranges.clear()
        with QPainter(self) as p:
            p.fillRect(self.rect(),QColor(INK))
            if not data:
                _label(p,QRectF(self.rect()),"Run the study to sample frames and track a region.",MUTED,Qt.AlignmentFlag.AlignCenter)
                return
            p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
            p.setRenderHint(QPainter.RenderHint.Antialiasing)
            width,height = self.width()-24,self.height()
            sample = host.frame
            points = data["trajectory"]
            frame = points[sample]
            left = QRectF(12,7,(width-12)/2,20)
            right = left.translated(left.width()+12,0)
            _label(p,left,"Reference   /   drag a new region here",TEXT,bold=True)
            _label(p,right,f"Frame {frame['frame']}   ·   {frame['seconds']:.3f} s",TEXT,bold=True)
            _label(p,right,frame["status"].capitalize(),_tint(frame),Qt.AlignmentFlag.AlignRight,True)
            chart_h = max(85,min(117,height*.2))
            strip_h = min(93,max(60,height*.17))
            main_h = height-75-chart_h-strip_h
            for i,head in enumerate((left,right)):
                box = _fit(QRectF(head.x(),33,head.width(),main_h),data["width"],data["height"])
                if not i:
                    self.reference = box
                self._boxes(p,box,sample if i else 0,not i)
            y = 42+main_h
            caption = QRectF(12,y,width,18)
            _label(p,caption,"Ordered samples   /   Shift-click to change the lab selection",MUTED)
            _label(p,caption,f"{len(host.selected)} selected",TEAL,Qt.AlignmentFlag.AlignRight)
            cell = min(width/len(points),strip_h*1.8)
            offset = 12+(width-len(points)*cell)/2
            for i,(r,img) in enumerate(zip(points,host.images)):
                tile = QRectF(offset+i*cell+3,y+23,cell-6,strip_h-6)
                self.strip.append(tile)
                p.drawImage(_fit(tile.adjusted(0,0,0,-16),img.width(),img.height()),img)
                cap = QRectF(tile.x(),tile.bottom()-16,tile.width(),16)
                p.fillRect(cap,shade(TEAL if i in host.selected else MUTED,42))
                _label(p,cap,("✓ " if i in host.selected else "")+str(r["frame"]),_tint(r),Qt.AlignmentFlag.AlignCenter)
                if i==sample or r["x"] is None:
                    p.setPen(QPen(QColor(TEXT if i==sample else GOLD),1.5))
                    p.drawRect(tile)
            for j,(key,title,color) in enumerate([
                    ("confidence","Confidence",TEAL),("step_pixels","Motion",BLUE),
                    ("rgb_rmse","Match error",GOLD),("frame_change","Frame change",VIOLET)]):
                rect = QRectF(12+width*j/4,height-chart_h,width/4-17,chart_h)
                self._chart(p,rect,key,title,color)

    def mousePressEvent(self, event):
        if not self.owner.data or event.button()!=Qt.MouseButton.LeftButton:
            return
        pos = event.position()
        if self.reference.contains(pos):
            self.owner.pause()
            self.start = pos
            return
        for i,rect in enumerate(self.strip):
            if rect.contains(pos):
                if event.modifiers() & Qt.KeyboardModifier.ShiftModifier:
                    self.owner.toggle(i)
                else:
                    self.owner.control({"frame":i})
                return
        for rect in self.ranges:
            if rect.contains(pos):
                self.owner.control({"frame":round((pos.x()-rect.x())/rect.width()*(len(self.strip)-1))})
                return

    def mouseMoveEvent(self,event):
        if self.start is not None:
            self.drag = QRectF(self.start,event.position()).normalized().intersected(self.reference)
            self.update()
        else:
            self.setCursor(Qt.CursorShape.CrossCursor if self.reference.contains(event.position())
                           else Qt.CursorShape.ArrowCursor)

    def mouseReleaseEvent(self,event):
        if self.start is None:
            return
        box = QRectF(self.start,event.position()).normalized().intersected(self.reference)
        self.start = self.drag = None
        r = self.reference
        roi = [(box.x()-r.x())/r.width(),(box.y()-r.y())/r.height(),box.width()/r.width(),box.height()/r.height()]
        try:
            self.owner.control({"roi":roi})
        except ValueError as error:
            self.owner.hint.setText(str(error))
        self.update()


class Plot(QWidget):
    configure = Signal(dict)

    def __init__(self,parent=None):
        super().__init__(parent)
        self.data = None
        self.selected = []
        self.images = []
        self.roi = []
        self.frame = 0
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0,0,0,0)
        self.view = _Timeline(self)
        layout.addWidget(self.view,1)
        controls = QHBoxLayout()
        layout.addLayout(controls)
        self.play = QPushButton("Play")
        self.play.setAutoDefault(False)
        controls.addWidget(self.play)
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setAccessibleName("Sample index")
        controls.addWidget(self.slider,1)
        self.trail = QCheckBox("Trail")
        self.trail.setChecked(True)
        controls.addWidget(self.trail)
        self.choose = QCheckBox("Include in lab")
        controls.addWidget(self.choose)
        self.hint = QLabel()
        self.hint.setTextFormat(Qt.TextFormat.PlainText)
        self.hint.setWordWrap(True)
        layout.addWidget(self.hint)
        self.clock = QTimer(self,interval=380)
        self.clock.timeout.connect(lambda:self.slider.setValue((self.frame+1)%len(self.images)))
        self.play.clicked.connect(self._play)
        self.trail.toggled.connect(self.view.update)
        self.slider.valueChanged.connect(self._jump)
        self.choose.clicked.connect(lambda:self.toggle(self.frame))
        self.setEnabled(False)

    def pause(self):
        self.clock.stop()
        self.play.setText("Play")

    def _play(self):
        if self.clock.isActive():
            self.pause()
        else:
            self.clock.start()
            self.play.setText("Pause")

    def hideEvent(self,event):
        self.pause()
        super().hideEvent(event)

    def load(self,data):
        self.pause()
        images = [QImage.fromData(QByteArray.fromBase64(s.encode("ascii")),"PNG") for s in data["previews"]]
        if not 2<=len(images)==len(data["trajectory"])<=16 or any(im.isNull() for im in images):
            raise ValueError("Invalid video previews")
        self.images,self.data = images,data
        self.view.start = self.view.drag = None
        self.selected = list(range(min(4,len(images))))
        self.roi = list(data["roi"])
        with QSignalBlocker(self.slider):
            self.slider.setRange(0,len(images)-1)
            self.slider.setValue(0)
        self._jump(0)
        self.setEnabled(True)

    def _jump(self,index):
        self.frame = index
        self.choose.setChecked(index in self.selected)
        data = self.data
        r = data["trajectory"][index]
        pos = "no reliable location" if r["x"] is None else f"x {r['x']}, y {r['y']}"
        message = ("New region outlined in gold. Run again to measure it." if self.roi!=data["roi"]
                   else "Confidence measures RGB match and uniqueness. Identity is uncertain.")
        if len(self.selected)<2 or len(self.selected)%2:
            message = "Select an even number of samples for V-JEPA."
        decoder = "FFmpeg available" if data["decoder_available"] else "Install FFmpeg 7+ and ffprobe for local files"
        self.hint.setText(f"{decoder}   ·   {data['width']} × {data['height']}   ·   {pos}   ·   {message}")
        self.view.update()

    def toggle(self,i):
        self.control({"selected":sorted(set(self.selected) ^ {i})})

    def control(self,settings):
        if not self.data:
            raise ValueError("Load a video study first")
        if not isinstance(settings,dict) or set(settings)-{"frame","trail","roi","selected"}:
            raise ValueError("Unknown video view parameter")
        frame = settings.get("frame",self.frame)
        trail = settings.get("trail",self.trail.isChecked())
        selected = settings.get("selected",self.selected)
        roi = settings.get("roi",self.roi)
        if roi==[]:
            roi = self.data["roi"]
        rectangle(roi,self.data["width"],self.data["height"])
        if type(frame)!=int or not 0<=frame<len(self.images) or type(trail)!=bool:
            raise ValueError("Select a valid sample index and trail setting")
        if (not isinstance(selected,list) or any(type(i)!=int or not 0<=i<len(self.images) for i in selected)
                or selected!=sorted(set(selected))):
            raise ValueError("Use unique sample indices in increasing order")
        if settings:
            self.pause()
        self.selected,self.roi = list(selected),list(roi)
        self.trail.setChecked(trail)
        with QSignalBlocker(self.slider):
            self.slider.setValue(frame)
        self._jump(frame)
        if "roi" in settings:
            self.configure.emit({"roi":list(roi)})
        return dict(frame=frame,trail=trail,selected=list(selected),roi=list(roi))
