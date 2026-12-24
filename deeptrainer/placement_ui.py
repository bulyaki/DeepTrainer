"""Cancellable benchmark and deployment preview for paired CPU clients."""
from multiprocessing import get_context

from PySide6.QtCore import Qt, Signal, QTimer, QRectF
from PySide6.QtGui import QColor, QPainter
from PySide6.QtWidgets import (QAbstractItemView, QCheckBox, QDialog, QFileDialog, QLineEdit,
    QSpinBox, QVBoxLayout, QWidget)

from . import placement
from .common import atomic_json
from .explorer import button, caption, row
from .model_map import TEAL, GOLD, MUTED, TEXT
from .split_ui import size
from .views import populate, table


def _task(pipe, action, args):
    def check():
        if pipe.poll():
            raise InterruptedError("Stopped. No further requests will be sent.")

    try:
        if action == "measure":
            result = placement.measure(*args, check=check, progress=lambda msg:pipe.send(("status",msg)))
        else:
            _,result = placement.publish(*args,check=check)
        check()
        pipe.send((action,result))
    except Exception as exc:
        pipe.send(("error",str(exc)[:500]))
    finally:
        pipe.close()


def _number(x):
    return "—" if x is None else f"{x:,.2f}"


class _Flow(QWidget):
    """Stage service times on a shared horizontal scale, in relay order."""
    def __init__(self):
        super().__init__()
        self.setAccessibleName("Stage times. Teal is measured compute. Gold is estimated link time.")
        self.setMinimumHeight(90)
        self.items = []

    def paintEvent(self,event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.fillRect(self.rect(),QColor("#101721"))
        center = Qt.AlignmentFlag.AlignCenter
        painter.setPen(QColor(MUTED))
        if not self.items:
            painter.drawText(self.rect(),center,"Choose a layout to trace the path of each prediction.")
            return
        span = self.width()/len(self.items)
        max_time = max(c+t for _,_,c,t in self.items)
        for j,(index,layers,compute,link) in enumerate(self.items):
            x = j*span
            painter.setPen(QColor(TEXT))
            painter.drawText(QRectF(x,5,span,19),center,f"PC {index+1}  ·  {layers}")
            painter.setPen(QColor(TEAL))
            painter.drawText(QRectF(x,26,span,18),center,f"{compute:.2f} ms")
            bar = (span-28)/max_time
            painter.fillRect(QRectF(x+14,50,span-28,6),QColor("#293c50"))
            painter.fillRect(QRectF(x+14,50,bar*compute,6),QColor(TEAL))
            painter.fillRect(QRectF(x+14+bar*compute,50,bar*link,6),QColor(GOLD))
            painter.setPen(QColor(GOLD))
            painter.drawText(QRectF(x,62,span,18),center,f"{link:.2f} ms")
            if j+1 < len(self.items):
                painter.drawText(QRectF(x+span-11,37,22,29),center,"→")


class PlacementDialog(QDialog):
    ready = Signal(list,str)
    measured = Signal(dict)

    def __init__(self,endpoints,manifest,parent=None):
        super().__init__(parent)
        self.setWindowTitle("DeepTrainer   /   Benchmark and plan")
        self.resize(1160,825)
        self.endpoints = [dict(e) for e in endpoints]
        self.manifest = manifest
        self.report = self.job = None
        self.timer = QTimer(self)
        self.timer.timeout.connect(self._poll)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(18,14,18,14)
        outer.setSpacing(7)
        heading = row(outer)
        caption(heading,"Benchmark & plan",TEAL,20,True)
        heading.addStretch()
        caption(heading,f"{len(endpoints)} paired  ·  CPU FP32  ·  Full-prefix decoding")
        source = row(outer)
        caption(source,"Original model")
        self.model = QLineEdit()
        self.model.setAccessibleName("Original model directory")
        self.model.setPlaceholderText("Built-in TINY  ·  For Pythia, select the original SafeTensors folder")
        source.addWidget(self.model,1)
        self.browse = button(source,"Choose folder…",self._choose)
        opts = row(outer)
        caption(opts,"Token IDs")
        self.ids = QLineEdit("1 3 7")
        self.ids.setAccessibleName("Input token IDs")
        self.ids.setMaxLength(2048)
        opts.addWidget(self.ids,1)

        def number(title,low,high,initial):
            caption(opts,title)
            spin = QSpinBox()
            spin.setAccessibleName(title)
            spin.setRange(low,high)
            spin.setValue(initial)
            opts.addWidget(spin)
            return spin

        self.steps = number("New tokens",1,32,3)
        self.repeats = number("Runs",1,20,3)
        self.reserve = number("Extra reserve (MiB)",0,1048576,0)
        self.run = button(opts,"Measure",self._measure)
        self.run.setObjectName("primary")
        self.stop = button(opts,"Stop",self._stop)
        self.stop.setEnabled(False)
        self.status = caption(outer,"Load a matching deployment to compare it with a local reference. "
                              "Idle clients use a matrix benchmark to estimate speed.",wrap=True)
        caption(outer,"Observed workload   /   One warm-up excluded from timing. Failures include warm-up.",TEXT,13,True)
        self.results = table("Measured baseline and deployed inference times")
        self.results.setMinimumHeight(95)
        outer.addWidget(self.results,1)
        self.calibration = table("Measured links and per-computer calibration")
        self.calibration.setMinimumHeight(94)
        outer.addWidget(self.calibration,1)
        caption(outer,"Estimated alternatives   /   Ranked by total latency. The rate ceiling assumes concurrent streams.",TEXT,13,True)
        self.choices = table("Estimated computer orders and layer boundaries")
        self.choices.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.choices.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.choices.setMinimumHeight(108)
        self.choices.currentCellChanged.connect(self._select)
        outer.addWidget(self.choices,2)
        flow_header = row(outer)
        self.legend = caption(flow_header,"Stage times  ·  Teal shows compute and gold shows estimated link time.")
        flow_header.addStretch()
        self.observed = QCheckBox("Show deployed path")
        self.observed.setEnabled(False)
        self.observed.toggled.connect(self._select)
        flow_header.addWidget(self.observed)
        self.flow = _Flow()
        outer.addWidget(self.flow)
        self.detail = caption(outer,"",TEXT,12,False,True)
        foot = row(outer)
        caption(foot,"Export to a fresh folder, review in Network inference, then choose Deploy stages.",wrap=True)
        foot.addStretch()
        self.save = button(foot,"Save summary…",self._save)
        self.export = button(foot,"Export && stage…",self._export)
        self.save.setEnabled(False)
        self.export.setEnabled(False)
        self.inputs = [self.model,self.browse,self.ids,self.steps,self.repeats,self.reserve,self.run]
        for w in (self.model,self.ids):
            w.textChanged.connect(self._changed)
        for w in (self.steps,self.repeats,self.reserve):
            w.valueChanged.connect(self._changed)
        for t in (self.results,self.calibration,self.choices):
            t.horizontalHeader().setStretchLastSection(True)

    def _changed(self):
        if self.report:
            self.report = None
            self.export.setEnabled(False)
            self.save.setEnabled(False)
            self.status.setText("Inputs changed. Measure again to update the comparison.")
            for t in (self.calibration,self.results,self.choices):
                t.clearContents()
                t.setRowCount(0)
            self.flow.items = []
            self.observed.setChecked(False)
            self.observed.setEnabled(False)
            self.flow.update()
            self.detail.clear()

    def _choose(self):
        folder = QFileDialog.getExistingDirectory(self,"Original mapped model directory")
        if folder:
            self.model.setText(folder)

    def _measure(self):
        try:
            ids = [int(x) for x in self.ids.text().replace(","," ").split()]
        except ValueError:
            self.status.setText("Use integer IDs separated by spaces.")
            return
        self._changed()
        self._start("measure",(self.endpoints,self.manifest,self.model.text().strip(),ids,
                             self.steps.value(),self.repeats.value(),self.reserve.value()<<20))

    def _export(self):
        folder = QFileDialog.getExistingDirectory(self,"Choose a destination without a pipeline subfolder")
        if folder:
            self.selection = self.choices.currentRow()
            self._start("export",(folder,self.model.text().strip(),self.endpoints,self.report,self.selection))

    def _save(self):
        path,_ = QFileDialog.getSaveFileName(self,"Save measurements","benchmark.json","JSON (*.json)")
        if path:
            try:
                atomic_json(path,self.report)
                self.status.setText("Saved the measured profiles, workload digest and estimates.")
            except OSError as exc:
                self.status.setText(str(exc))

    def _start(self,action,args):
        ctx = get_context("spawn")
        # App Sandbox permits an inherited pipe but denies the named semaphores
        # used by multiprocessing.Queue and Event. Only the parent sends stop.
        try:
            self.pipe, child = ctx.Pipe()
        except OSError as exc:
            self.status.setText(str(exc))
            return
        try:
            self.job = ctx.Process(target=_task,args=(child,action,args),daemon=True)
            self.job.start()
        except (ValueError, OSError, RuntimeError) as exc:
            self.job = None
            self.pipe.close()
            self.status.setText(str(exc))
            return
        finally:
            child.close()
        self.status.setText("Starting measurement…" if action=="measure" else "Validating and exporting weights…")
        self.stop.setEnabled(True)
        self.timer.start(60)
        for w in self.inputs+[self.save,self.export,self.choices]:
            w.setEnabled(False)

    def _stop(self):
        if self.job:
            self.stop.setEnabled(False)
            try:
                self.pipe.send_bytes(b"stop")
            except OSError:
                # The worker may have already sent its terminal response.
                pass
            self.status.setText("Stopping at the next request or model boundary…")

    def reject(self):
        if self.job:
            self._stop()
        else:
            super().reject()

    def _poll(self):
        try:
            if not self.pipe.poll():
                return
            action,data = self.pipe.recv()
        except (EOFError, OSError):
            action,data = "error","Worker exited before publishing the result."
        if action=="status":
            self.status.setText(data)
            return
        self.timer.stop()
        self.job.join(.1)
        self.job = None
        self.pipe.close()
        self.stop.setEnabled(False)
        for w in self.inputs+[self.choices]:
            w.setEnabled(True)
        if action=="export":
            order = self.report["candidates"][self.selection]["order"]
            self.ready.emit([self.endpoints[i] for i in order],data)
            self.accept()
            return
        if action=="measure":
            self._display(data)
            self.measured.emit(data)
        else:
            self.status.setText(data)
        self.save.setEnabled(bool(self.report))
        self.export.setEnabled(bool(self.report and self.report["candidates"]))

    def _display(self,data):
        self.report = data
        self.status.setText("  ".join(data["notes"]) or
                            "Compared the same token IDs locally and on the deployment. Select an estimate below.")
        rows = []
        active = data["active"] or {}
        for name,s in (("Local",data["baseline"]),("Deployed",active)):
            if s:
                rows.append([name,s["runs"],s["failures"],s["mismatches"],_number(s.get("load_ms")),
                             _number(s["first_ms"]),_number(s["decode_tps"]),_number(s["p50_ms"]),
                             _number(s["p95_ms"]),_number(s.get("estimate_ms")),s["wire_bytes"]])
        populate(self.results,["Path","Runs","Failed","Mismatches","Load ms","First ms","Decode t/s",
                               "P50 ms","P95 ms","Fit ms","Tensor B"],rows)
        observed = {s["machine"]:s for s in active.get("stages",[])}
        populate(self.calibration,["PC","Identity","Budget","One way ms","Mbit/s","GFLOP/s","Workload ms",
                                   "Tensor B","ms/layer/token","Speed source"],
                 [[i+1,p["machine"],size(p["memory"]),_number(p["latency_ms"]),_number(p["mbps"]),
                   _number(p["gflops"]),_number(observed.get(p["machine"],{}).get("ms")),
                   observed.get(p["machine"],{}).get("wire_bytes"),f'{p["ms_per_layer_token"]:.4g}',p["calibration"]]
                  for i,p in enumerate(data["profiles"])])
        self.choices.blockSignals(True)
        populate(self.choices,["Rank","PC order","Cut after","Total ms","Ceiling t/s","Tensor B","Bottleneck","Min free"],
                 [[i+1," → ".join(str(k+1) for k in c["order"]),", ".join(map(str,c["cuts"])) or "—",
                   _number(c["latency_ms"]),_number(c["throughput_tps"]),c["wire_bytes"],
                   f'PC {c["bottleneck"]+1}',size(min(s["free_bytes"] for s in c["stages"]))]
                  for i,c in enumerate(data["candidates"])])
        self.choices.blockSignals(False)
        self.observed.setEnabled(bool(active.get("stages")))
        if data["candidates"]:
            self.choices.setCurrentCell(0,0)
            self._select()

    def _select(self,*_):
        if not self.report:
            return
        if self.observed.isChecked():
            active = self.report["active"]
            cuts = [0,*active["cuts"],len(self.report["problem"]["sizes"])]
            self.flow.items = [(i,f"L{cuts[i]+1}–{cuts[i+1]}",s["ms"],max(0.,s["elapsed_ms"]-s["ms"]))
                               for i,s in enumerate(active["stages"])]
            self.flow.update()
            self.flow.setAccessibleName("Measured stage compute and transport overhead")
            self.legend.setText("Deployed  ·  Teal shows median compute and gold shows round-trip overhead.")
            self.detail.setText("    •    ".join(f'PC {i+1}   {s["elapsed_ms"]:.2f} ms round trip   {size(s["wire_bytes"])}'
                                               for i,s in enumerate(active["stages"])))
            return
        self.legend.setText("Selected estimate  ·  Teal shows compute and gold shows link time.")
        self.flow.setAccessibleName("Estimated stage compute and link times")
        if self.choices.currentRow() < 0:
            self.flow.items = []
            self.flow.update()
            self.detail.clear()
            return
        candidate = self.report["candidates"][self.choices.currentRow()]
        self.flow.items = []
        detail = []
        for i,s in zip(candidate["order"],candidate["stages"]):
            layers = f'L{s["start"]+1}–{s["stop"]}'
            self.flow.items.append((i,layers,s["compute_ms"],s["link_ms"]))
            detail.append(f'PC {i+1}  {layers}   {size(s["free_bytes"])} free')
        self.flow.update()
        self.detail.setText("     •     ".join(detail) +
                            f'     •     Status preflight adds {candidate["preflight_ms"]:.2f} ms.')
