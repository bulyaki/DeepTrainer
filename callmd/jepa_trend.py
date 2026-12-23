"""Compare compatible JEPA jobs in the supplied order without repeating inference."""
import csv
import io
from pathlib import Path
from queue import Empty, SimpleQueue
from statistics import fmean
from threading import Event, Thread

from PySide6.QtCore import QPointF, QRectF, QSignalBlocker, QTimer, Qt, Signal
from PySide6.QtGui import QColor, QPainter, QPen
from PySide6.QtWidgets import QAbstractItemView, QDialog, QFileDialog, QTableWidgetItem, QVBoxLayout, QWidget

from .jepa_ui import _text, button, label, row, spin
from .model_map import BLUE, GOLD, INK, MUTED, TEAL, TEXT, VIOLET, shade
from .views import display, finite, table

METRICS = {
    "effective_rank": ("Effective rank", TEAL),
    "mean_drift": ("Mean layer change", VIOLET),
    "mean_error": ("Final prediction error", GOLD),
    "context_shift": ("Mean mask effect", BLUE)
}


def _identity(data):
    return data["family"], data["grid"], data["input_sha256"]


def _summary(data):
    """Keep only per-layer statistics while scanning a large history."""
    compact = {k:data[k] for k in ("family","grid","input_sha256","masked","anchor","revision","mean_error")}
    compact["layers"] = []
    for layer in data["layers"]:
        change = [x for x in layer["context_shift"] if finite(x)]
        compact["layers"].append(dict(effective_rank=layer["effective_rank"], mean_drift=layer["mean_drift"],
                                      context_shift=fmean(change) if change else None))
    return compact


def trend(reports, layer=None):
    if not 2<=len(reports)<=64:
        raise ValueError("Select 2–64 completed JEPA runs")
    return _compare({job:_summary(data) for job,data in reports.items()}, layer)


def _compare(reports, layer=None):
    first = next(iter(reports.values()))
    family, grid, checksum = _identity(first)
    if not checksum or any(_identity(data)!=_identity(first) for data in reports.values()):
        raise ValueError("Runs must share the encoder family, patch grid and RGB input digest")
    depth = min(len(data["layers"]) for data in reports.values())-1
    layer = depth if layer is None else layer
    if type(layer) != int or not 0<=layer<=depth:
        raise ValueError(f"Choose a common layer between 0 and {depth}")
    rows = []
    for job,data in reports.items():
        values = dict(data["layers"][layer], mean_error=data["mean_error"])
        change = {k: v-rows[0][k] if rows and finite(v) and finite(rows[0][k])
                  else 0. if not rows and finite(v) else None for k,v in values.items()}
        rows.append(dict(job=job, revision=data["revision"], targets=len(data["masked"]),
                         mask_changed=sorted(data["masked"])!=sorted(first["masked"]),
                         anchor_changed=data["anchor"]!=first["anchor"], delta=change, **values))
    notes = ["Deltas use the first selected run. Prediction error always uses the final predictor.",
             "Run order alone cannot establish training progress. Verify checkpoint provenance."]
    if any(item["mask_changed"] for item in rows):
        notes.append("Masks differ. Mask effect and prediction error use different patches.")
    if any(item["anchor_changed"] for item in rows):
        notes.append("Anchors differ. Interpret patch attention separately.")
    return dict(family=family, grid=grid, input_sha256=checksum, layer=layer, rows=rows, notes=notes)


def csv_text(summary):
    output = io.StringIO(newline="")
    writer = csv.writer(output)
    writer.writerow(["job","revision","family","grid","input_sha256","layer","targets","mask_changed",
                     "anchor_changed", *METRICS, *("delta_"+k for k in METRICS)])
    for r in summary["rows"]:
        values = [r["job"],r["revision"],summary["family"],"x".join(map(str,summary["grid"])),
                  summary["input_sha256"],summary["layer"],r["targets"],r["mask_changed"],r["anchor_changed"],
                  *(r[k] for k in METRICS),*(r["delta"][k] for k in METRICS)]
        writer.writerow(["'"+v if isinstance(v,str) and v.lstrip().startswith(("=","+","-","@")) else v
                         for v in values])
    return output.getvalue()


def _scan(project, jobs, reference, stop, results):
    matches = {}
    failed = 0
    for job in jobs:
        if stop.is_set():
            return
        try:
            data = project.result(job)
            if _identity(data)==reference:
                matches[job] = _summary(data)
                if len(matches)==64:
                    break
        except (OSError, ValueError, KeyError, TypeError, IndexError):
            failed += 1
    results.put((dict(reversed(list(matches.items()))),failed))


class Trajectories(QWidget):
    picked = Signal(int)

    def __init__(self):
        super().__init__()
        self.rows, self.rects, self.index = [], [], 0
        self.setMinimumHeight(210)
        self.setAccessibleName("Selected measurements in chronological order")

    def paintEvent(self, event):
        self.rects.clear()
        with QPainter(self) as p:
            p.fillRect(self.rect(),QColor(INK))
            if not self.rows:
                _text(p,QRectF(self.rect()),"Select at least two compatible runs.",MUTED,Qt.AlignmentFlag.AlignCenter)
                return
            p.setRenderHint(QPainter.RenderHint.Antialiasing)
            w,h = self.width()/2,self.height()/2
            for index,(key,(title,color)) in enumerate(METRICS.items()):
                area = QRectF(index%2*w,index//2*h,w,h).adjusted(16,8,-16,-10)
                v = self.rows[self.index][key]
                _text(p,QRectF(area.x(),area.y(),area.width(),18),title,TEXT,size=13,bold=True)
                _text(p,QRectF(area.x(),area.y(),area.width(),18),display(v),color,
                      Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,13,True)
                plot = area.adjusted(54,26,-5,-5)
                valid = [r[key] for r in self.rows if finite(r[key])]
                if not valid:
                    _text(p,plot,"No measurement available",MUTED,Qt.AlignmentFlag.AlignCenter)
                    continue
                self.rects.append(plot)
                lo,hi = min(valid),max(valid)
                if lo==hi:
                    margin = max(hi*.1,.001)
                    lo,hi = max(0.,lo-margin),hi+margin
                for y,val in ((plot.y(),hi),(plot.bottom(),lo)):
                    p.setPen(QPen(shade(color,60),1))
                    p.drawLine(QPointF(plot.x(),y),QPointF(plot.right(),y))
                    _text(p,QRectF(area.x(),y-8,54,16),f"{val:.3g}",MUTED,size=11)
                prev = None
                for i,r in enumerate(self.rows):
                    x = plot.x()+plot.width()*i/(len(self.rows)-1)
                    if i==self.index:
                        p.setPen(QPen(shade("#ffffff",130),1))
                        p.drawLine(QPointF(x,plot.y()),QPointF(x,plot.bottom()))
                    if not finite(r[key]):
                        prev = None
                        continue
                    pt = QPointF(x,plot.bottom()-plot.height()*(r[key]-lo)/(hi-lo))
                    p.setPen(QPen(QColor(color),2))
                    if prev is not None:
                        p.drawLine(prev,pt)
                    radius = 4. if i==self.index else 2.
                    p.setBrush(QColor(TEXT if i==self.index else color))
                    p.drawEllipse(pt,radius,radius)
                    prev = pt

    def mousePressEvent(self, event):
        for rect in self.rects:
            if rect.contains(event.position()):
                self.picked.emit(round((event.position().x()-rect.x())/rect.width()*(len(self.rows)-1)))
                return


class TrendDialog(QDialog):
    def __init__(self, lab):
        super().__init__(lab)
        self.lab = lab
        self.window = lab.parent()
        self.project = self.window.project
        self.setWindowTitle("DeepTrainer   /   Compare JEPA checkpoints")
        self.resize(1110,710)
        self.summary = None
        self.reports = {}
        outer = QVBoxLayout(self)
        controls = row(outer)
        label(controls,"Checkpoint progression",TEXT,20,True)
        controls.addStretch()
        label(controls,"Layer",MUTED)
        self.depth = spin(controls,"Common comparison layer",0,0,0)
        self.open_run = button(controls,"Open run",self._open)
        self.save = button(controls,"Export CSV…",self._export)
        self.status = label(outer,"Checking compatible runs in the current project…",TEAL,13,False,True)
        self.chart = Trajectories()
        outer.addWidget(self.chart,4)
        self.jobs = table("Compatible JEPA runs, checked rows enter the comparison")
        self.jobs.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.jobs.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.jobs.setMinimumHeight(125)
        outer.addWidget(self.jobs,3)
        headers = ["Use","Completed run","Revision","Differences","Targets",*(v[0] for v in METRICS.values())]
        self.jobs.setColumnCount(len(headers))
        self.jobs.setHorizontalHeaderLabels(headers)
        self.notes = label(outer,"",MUTED,12,False,True)
        self.pending = SimpleQueue()
        self.cancel = Event()
        self.timer = QTimer(self,interval=60)
        self.timer.timeout.connect(self._receive)
        self.finished.connect(lambda *_:self.cancel.set())
        self.finished.connect(lambda *_:self.timer.stop())
        self.depth.valueChanged.connect(self._refresh)
        self.jobs.itemChanged.connect(self._refresh)
        self.jobs.currentCellChanged.connect(self._highlight)
        self.chart.picked.connect(lambda i:self.jobs.selectRow(self.included[i]))
        self.open_run.setEnabled(False)
        self.save.setEnabled(False)
        self.depth.setEnabled(False)
        jobs = [k for k,j in reversed(self.project.jobs.items())
                if j["operation"]=="jepa_analyze" and j["state"]=="succeeded"]
        Thread(target=_scan,args=(self.project,jobs,_identity(lab.data),self.cancel,self.pending),
               daemon=True).start()
        self.timer.start()

    def _receive(self):
        try:
            self.reports,failed = self.pending.get_nowait()
        except Empty:
            return
        self.timer.stop()
        self.status.setText(f"{len(self.reports)} same-input runs   ·   Up to 64 most recent, oldest first. "
                            "Check runs to compare. Parentheses show changes from the first checked run."
                            + (f"   ·   Skipped {failed} unreadable runs." if failed else ""))
        if not self.reports:
            return
        with QSignalBlocker(self.jobs), QSignalBlocker(self.depth):
            self.jobs.setRowCount(len(self.reports))
            for i,(job,data) in enumerate(self.reports.items()):
                check = QTableWidgetItem()
                check.setCheckState(Qt.CheckState.Checked)
                self.jobs.setItem(i,0,check)
                for col,value in [(1,job[:10]),(2,data["revision"][:12])]:
                    item = QTableWidgetItem(value)
                    item.setToolTip(job if col==1 else data["revision"])
                    self.jobs.setItem(i,col,item)
            self.depth.setRange(0,min(len(d["layers"]) for d in self.reports.values())-1)
            self.depth.setValue(min(self.depth.maximum(),self.lab.layer.value()))
        self.depth.setEnabled(True)
        self.jobs.selectRow(0)
        self._refresh()

    def _refresh(self):
        with QSignalBlocker(self.jobs), QSignalBlocker(self.depth):
            self.included = [i for i in range(self.jobs.rowCount())
                             if self.jobs.item(i,0).checkState()==Qt.CheckState.Checked]
            keys = list(self.reports)
            selected = {keys[i]:self.reports[keys[i]] for i in self.included}
            self.depth.setMaximum(min((len(d["layers"]) for d in selected.values()),default=1)-1)
            self.summary = _compare(selected,self.depth.value()) if len(selected)>1 else None
            self.chart.rows = self.summary["rows"] if self.summary else []
            for i in range(len(keys)):
                for col in range(3,self.jobs.columnCount()):
                    self.jobs.takeItem(i,col)
            for i,r in zip(self.included,self.chart.rows):
                diff = ", ".join(k for k in ("mask","anchor") if r[k+"_changed"])
                flag = QTableWidgetItem(diff or "—")
                if diff:
                    flag.setForeground(QColor(GOLD))
                self.jobs.setItem(i,3,flag)
                self.jobs.setItem(i,4,QTableWidgetItem(str(r["targets"])))
                for j,k in enumerate(METRICS,5):
                    delta = r["delta"][k]
                    suffix = f" ({delta:+.4g})" if delta is not None else ""
                    item = QTableWidgetItem(display(r[k])+suffix)
                    item.setToolTip(str(r[k]))
                    self.jobs.setItem(i,j,item)
            self.jobs.resizeColumnsToContents()
            self.notes.setText(" ".join(self.summary["notes"]) if self.summary else
                               "Analyze another checkpoint on the same input, or repeat this run with a different mask.")
            self.save.setEnabled(bool(self.summary))
            self._highlight()

    def _highlight(self):
        current = self.jobs.currentRow()
        self.open_run.setEnabled(current>=0 and self.lab.jid is None)
        selected = getattr(self,"included",[])
        self.chart.index = selected.index(current) if current in selected else 0
        self.chart.update()

    def _open(self):
        if self.window.project is not self.project or self.lab.jid is not None:
            self.status.setText("Return to the original project and finish the active analysis first.")
            return
        self.window.show_job(list(self.reports)[self.jobs.currentRow()])
        self.accept()

    def _export(self):
        path,_ = QFileDialog.getSaveFileName(self,"Export checkpoint comparison","jepa.csv","CSV (*.csv)")
        if path:
            try:
                Path(path).write_text(csv_text(self.summary),encoding="utf-8",newline="")
            except OSError as error:
                self.status.setText(str(error))
