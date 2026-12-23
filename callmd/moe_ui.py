"""Inspect a real Mixtral routing trace and compare two exact placements."""
from pathlib import Path
from queue import Empty,Queue
from threading import Event,Thread

from PySide6.QtCore import QTimer,Qt
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (QCheckBox,QDialog,QFileDialog,QHBoxLayout,QHeaderView,QLabel,QLineEdit,
    QPushButton,QSpinBox,QSplitter,QTabWidget,QVBoxLayout)

from . import moe,moe_model
from .common import atomic_json
from .views import populate,table


def _work(queue,options,stop):
    try:
        data = moe.study(**options,cancel=stop)
        queue.put((data,""))
    except Exception as exc:
        message = str(exc)
        for endpoint in options["endpoints"]:
            if endpoint.get("token"):
                message = message.replace(endpoint["token"],"[private]")
        queue.put((None,message[:500]))


def _bytes(n):
    return f"{n:,} B" if n<1024 else (f"{n/1024:.2f} KiB" if n<1048576 else f"{n/1048576:.2f} MiB")


def _nodes(values):
    return "  ·  ".join(f"C{i+1}" for i in values)


class MoeDialog(QDialog):
    def __init__(self,endpoints,parent=None):
        super().__init__(parent)
        self.setWindowTitle("DeepTrainer   /   Expert placement")
        self.resize(1120,810)
        self.endpoints = [dict(e) for e in endpoints]
        self.events = Queue()
        self.cancel = Event()
        self.report = None
        self.timer = QTimer(self,interval=65)
        self.timer.timeout.connect(self._drain)
        self.finished.connect(lambda *_:self.cancel.set())
        outer = QVBoxLayout(self)
        outer.setContentsMargins(18,14,18,14)
        outer.setSpacing(8)

        def line():
            box = QHBoxLayout()
            outer.addLayout(box)
            return box
        def label(box,text):
            t = QLabel(text)
            t.setTextFormat(Qt.TextFormat.PlainText)
            box.addWidget(t)
            return t
        def entry(box,name,value=""):
            e = QLineEdit(value)
            e.setAccessibleName(name)
            box.addWidget(e,1)
            return e
        def spin(box,name,low,high,default):
            label(box,name)
            control = QSpinBox()
            control.setRange(low,high)
            control.setValue(default)
            control.setAccessibleName(name)
            box.addWidget(control)
            return control
        def button(box,text,fn):
            action = QPushButton(text)
            action.setAutoDefault(False)
            action.clicked.connect(lambda:fn())
            box.addWidget(action)
            return action

        top = line()
        label(top,"Expert placement").setStyleSheet("font-size:21px; font-weight:650")
        top.addStretch()
        label(top,f"{len(endpoints)} clients selected  ·  shared layers stay on the controller")
        self.map_path = ""
        self.map_button = button(top,"Use saved map…",self._choose_map)
        self.save = button(top,"Export report and map…",self._export)
        self.save.setEnabled(False)
        row = line()
        label(row,"Checkpoint")
        self.path = entry(row,"Mixtral SafeTensors directory")
        self.path.setPlaceholderText("Built-in untrained Mixtral   /   or select a local checkpoint up to 512 MiB FP32")
        browse = button(row,"Browse…",self._choose)
        row = line()
        self.text = QCheckBox("Text")
        self.text.setToolTip("Select a local Mixtral checkpoint with tokenizer.json to use text instead of token IDs")
        row.addWidget(self.text)
        label(row,"Calibration")
        self.train = entry(row,"Calibration token IDs"," ".join(map(str,moe_model.CALIBRATION)))
        label(row,"Held-out")
        self.test = entry(row,"Held-out token IDs"," ".join(map(str,moe_model.VALIDATION)))
        row = line()
        self.nodes = spin(row,"Computers",2,8,max(2,len(endpoints)))
        self.replicas = spin(row,"Extra copies",0,64,2)
        self.limit = spin(row,"Slots per client",0,2048,0)
        self.limit.setSpecialValueText("Auto")
        self.limit.setToolTip("Each slot holds one layer's expert. Live comparisons also check client memory.")
        row.addStretch()
        self.local = button(row,"Compare locally",lambda:self.run(False))
        self.live = button(row,"Deploy and compare",lambda:self.run(True))
        self.stop = button(row,"Cancel",self.cancel.set)
        self.stop.setEnabled(False)
        self.live.setToolTip("Uploads both assignments to idle paired clients. Weights remain in their private caches.")
        self.inputs = [self.text,self.map_button,self.path,browse,self.train,self.test,self.nodes,self.replicas,self.limit,self.local]
        self.status = label(outer,"Compare locally to replay routing. Pair idle clients for live measurements. "
                            "Deployment caches both sets of expert weights on those clients.")
        self.status.setWordWrap(True)
        self.summary = label(outer,"")
        self.summary.setWordWrap(True)
        self.summary.setStyleSheet("font-size:16px; font-weight:600; color:#74e8cb")
        self.compare = table("Held-out comparison")
        self.compare.setFixedHeight(99)
        self.compare.verticalHeader().hide()
        outer.addWidget(self.compare)
        self.layer_row = line()
        self.layer = spin(self.layer_row,"Layer",1,1,1)
        self.caption = label(self.layer_row,"")
        self.layer_row.addStretch()
        self.tabs = QTabWidget()
        outer.addWidget(self.tabs,1)
        split = QSplitter()
        self.matrix = table("Gate co-activation by expert pair")
        self.matrix.verticalHeader().setDefaultSectionSize(33)
        self.matrix.horizontalHeader().setMinimumSectionSize(40)
        self.owners = table("Ownership, demand and replicas")
        split.addWidget(self.matrix)
        split.addWidget(self.owners)
        split.setSizes([520,500])
        self.tabs.addTab(split,"Co-activation and placement")
        self.paths = table("Held-out route and destinations")
        self.tabs.addTab(self.paths,"Token paths")
        self.loads = table("Host load across all layers")
        self.tabs.addTab(self.loads,"Client load")
        self.network = table("Observed remote computations")
        self.tabs.addTab(self.network,"Live inference")
        self.note = label(outer,"")
        self.note.setWordWrap(True)
        self.layer.valueChanged.connect(self._layer)
        self.tabs.currentChanged.connect(self._note)
        self.matrix.currentCellChanged.connect(self._pair)
        self.nodes.valueChanged.connect(self._buttons)
        self.text.toggled.connect(self._text_mode)
        for widget in (self.path,self.train,self.test):
            widget.textChanged.connect(self._changed)
        for widget in (self.nodes,self.replicas,self.limit):
            widget.valueChanged.connect(self._changed)
        self._buttons()

    def _text_mode(self,enabled):
        for entry,ids in zip((self.train,self.test),(moe_model.CALIBRATION,moe_model.VALIDATION)):
            if enabled:
                entry.setProperty("storedIDs",entry.text())
                entry.setText(entry.property("storedText") or "")
                entry.setPlaceholderText("Enter a short text prompt")
                entry.setAccessibleName("Calibration text" if entry is self.train else "Held-out text")
            else:
                entry.setProperty("storedText",entry.text())
                entry.setText(entry.property("storedIDs") or " ".join(map(str,ids)))
                entry.setPlaceholderText("Token IDs")
                entry.setAccessibleName("Calibration token IDs" if entry is self.train else "Held-out token IDs")

    def _changed(self,*_):
        if self.report:
            self.status.setText("Inputs changed. Display and export still refer to the last completed comparison.")

    def _buttons(self,*_):
        busy = self.timer.isActive()
        for control in self.inputs:
            control.setEnabled(not busy)
        self.save.setEnabled(bool(self.report) and not busy)
        self.live.setEnabled(not busy and self.nodes.value()==len(self.endpoints))
        self.stop.setEnabled(busy)

    def _choose(self):
        path = QFileDialog.getExistingDirectory(self,"Choose a Mixtral SafeTensors directory")
        if path:
            self.path.setText(path)

    def _choose_map(self):
        if self.map_path:
            self.map_path = ""
        else:
            self.map_path = QFileDialog.getOpenFileName(self,"Reuse an expert placement","","JSON (*.json)")[0]
        self.map_button.setText("Clear saved map" if self.map_path else "Use saved map…")
        self.map_button.setToolTip(self.map_path)
        self.status.setText("Use the same checkpoint, calibration and client count. Edit held-out IDs to validate the map."
                            if self.map_path else "The next run will optimize a fresh placement.")

    def _export(self):
        path = QFileDialog.getSaveFileName(self,"Export placement and trace","experts.json","JSON (*.json)")[0]
        if path:
            try:
                atomic_json(Path(path),self.report)
                self.status.setText("Saved layout, workload digests, routing trace and comparison.")
            except OSError as exc:
                self.status.setText(str(exc))

    def run(self,live=False):
        if self.timer.isActive():
            return
        try:
            if self.text.isChecked():
                train,test = self.train.text(),self.test.text()
            else:
                train,test = [[int(i) for i in e.text().replace(","," ").split()] for e in (self.train,self.test)]
        except ValueError:
            self.status.setText("Use space-separated integer token IDs.")
            return
        cap = self.limit.value()
        n = self.nodes.value()
        options = dict(path=self.path.text().strip(),calibration=train,validation=test,
                       nodes=n,replicas=self.replicas.value(),capacity=[cap]*n if cap else None,
                       endpoints=self.endpoints if live else [],map_path=self.map_path)
        self.cancel.clear()
        self.timer.start()
        self._buttons()
        self.status.setText("Evaluating gates, placing experts and comparing both layouts…")
        Thread(target=_work,args=(self.events,options,self.cancel),daemon=True).start()

    def _drain(self):
        try:
            report,error = self.events.get_nowait()
        except Empty:
            return
        self.timer.stop()
        if report:
            self.report = report
            self._render()
        else:
            self.status.setText((error or "Stopped.")+(" Results below are from the preceding run." if self.report else ""))
        self._buttons()

    def _render(self):
        r = self.report
        live = r["live"]
        origin = "Saved map" if r["reused_map"] else "New map"
        self.status.setText(f"{origin}  ·  {r['source']}  ·  {r['revision'][:12]}  ·  {r['positions']} held-out positions  ·  "
                            f"{r['layers']} layers  ·  top {r['top_k']} of {r['experts']} experts per token")
        baseline = (live or r)["baseline"]["tensor_bytes"]
        optimized = (live or r)["optimized"]["tensor_bytes"]
        mode = "Measured on clients" if live else "Local route replay"
        self.summary.setText(f"{mode}     {_bytes(baseline)}  →  {_bytes(optimized)}    "
                             f"{(optimized/baseline-1):+.1%} hidden-state traffic    ·    "
                             f"{sum(r['optimized']['slots'])-sum(r['baseline']['slots'])} extra copies")
        comparison,network = [],[]
        for key,title in (("baseline","Sequential"),("optimized","Co-placed")):
            m = r[key]
            observed = live[key] if live else None
            source = observed or m
            comparison.append([title,_bytes(source["tensor_bytes"]),source["messages"],
                _bytes(m["peak_bytes"]),max(m["load"]),
                _bytes(observed["body_bytes"]) if live else "—",
                f"{observed['elapsed_ms']:.2f} ms" if live else "—",
                f"{observed['matched']}/{r['positions']}" if live else "—",
                f"{observed['max_tv']:.3g}" if live else "—"])
            if observed:
                for b in observed["batches"]:
                    network.append([title,b["layer"]+1,f"C{b['node']+1}",b["tensor_bytes"],
                                    b["body_bytes"],f"{b['ms']:.3f}"])
        populate(self.compare,["Placement","Tensors","Messages","Peak weights","Peak calls",
                 "JSON bodies","Inference","Top 1","Max TV"],comparison)
        self.compare.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        populate(self.network,["Placement","Layer","Client","Tensor B","Body B","Client ms"],network)
        loads = []
        for i in range(r["nodes"]):
            b,o = r["baseline"],r["optimized"]
            loads.append([f"C{i+1}",b["load"][i],o["load"][i],b["visits"][i],o["visits"][i],
                         o["slots"][i],_bytes(o["slots"][i]*r["expert_bytes"])])
        populate(self.loads,["Client","Calls before","Calls after","Visits before","Visits after",
                             "Slots used","Expert weights"],loads)
        self.layer.setMaximum(r["layers"])
        self._layer()
        self._note()

    def _layer(self,*_):
        r = self.report
        if not r:
            return
        l = self.layer.value()-1
        matrix = r["affinity"][l]["matrix"]
        labels = [f"E{i+1}" for i in range(len(matrix))]
        self.matrix.blockSignals(True)
        populate(self.matrix,labels,[[f"{v:.2f}" if v else "·" for v in row] for row in matrix])
        self.matrix.setVerticalHeaderLabels(labels)
        peak = max((v for i,row in enumerate(matrix) for j,v in enumerate(row) if i!=j),default=1) or 1
        for i,row in enumerate(matrix):
            self.matrix.setColumnWidth(i,54)
            for j,v in enumerate(row):
                item = self.matrix.item(i,j)
                item.setToolTip(f"E{i+1} × E{j+1}   {v:.7g}")
                item.setBackground(QColor("#34445b") if i==j else
                                   QColor(15,round(33+96*v/peak),round(46+63*v/peak)))
        self.matrix.blockSignals(False)
        populate(self.owners,["Expert","Hits","Original","Owner","Copies"],[
            [labels[i],r["affinity"][l]["hits"][i],_nodes(r["baseline_layout"][l][i]),
             _nodes(row[:1]),_nodes(row[1:]) or "—"] for i,row in enumerate(r["layout"][l])])
        self.owners.verticalHeader().hide()
        populate(self.paths,["Position","Selected experts and gates","Before","After","Destinations"],[
            [i+1,"    ".join(f"E{e+1}  {g:.4f}" for e,g in row),
             _nodes(r["baseline"]["paths"][l][i]),_nodes(r["optimized"]["paths"][l][i]),
             len(set(r["optimized"]["paths"][l][i]))] for i,row in enumerate(r["validation"][l])])
        self.paths.verticalHeader().hide()
        _,i,j = max((v,i,j) for i,row in enumerate(matrix) for j,v in enumerate(row) if i<j)
        self.matrix.setCurrentCell(i,j)
        self._pair(i,j)

    def _pair(self,i,j,*_):
        if self.report and i>=0 and j>=0:
            item = self.report["affinity"][self.layer.value()-1]["matrix"][i][j]
            self.caption.setText(f"E{i+1} × E{j+1}    {item:.5g}   ·   "+
                                 ("total gate weight" if i==j else "sum of gate products"))
            self.owners.selectRow(i)

    def _note(self,*_):
        if not self.report:
            return
        live = self.report["live"]
        i = self.tabs.currentIndex()
        self.layer.setEnabled(i<=1)
        self.caption.setVisible(i==0)
        message = [
            "Select a cell to inspect calibration affinity. Brighter pairs were routed together more strongly. "
            "The diagonal shows total gate weight. Each copy uses one extra slot.",
            "Held-out reference gates remain intact. The controller sends a hidden vector once to each destination "
            "and adds the returned weighted outputs. Positions, layers and computers are numbered from one.",
            "Calls count expert evaluations. Visits count distinct client destinations per token and layer. "
            "Storage excludes shared controller weights and working memory.",
            "Live runs compare every position with unsplit FP32 logits. Max TV is the largest total variation "
            "between prediction distributions. Body sizes exclude headers and weight uploads." if live else
            "Pair one idle client per computer, then choose Deploy and compare to measure outputs and traffic."
        ][i]
        if live and any(not m["same_routes"] or m["matched"]!=m["positions"] for m in live.values()):
            message = "Routing or top-choice mismatch. Inspect numerical drift before using this layout. "+message
        self.note.setText(message)
