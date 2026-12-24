"""Desktop controller for an explicitly paired set of pipeline hosts."""
import hashlib
import heapq
import json
import math
from pathlib import Path
from queue import Empty, Queue
from threading import Event, Thread
import time

from PySide6.QtCore import QSettings, QTimer, Qt
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (QCheckBox, QDialog, QFileDialog, QHeaderView, QHBoxLayout,
    QLabel, QLineEdit, QPushButton, QSpinBox, QTableWidgetItem, QVBoxLayout)

from . import fleet
from .sites import SiteControls
from .views import table

PROFILE_KEY = "pipeline/clients-v1"
TEAL, GOLD, MUTED = "#70e3ca", "#ffc175", "#9db5ca"


def _size(n):
    for unit in ("B", "KiB", "MiB", "GiB"):
        if n < 1024 or unit == "GiB":
            return f"{n:.3g} {unit}" if unit != "B" else f"{n} B"
        n /= 1024


def _work(events, cancel, action, endpoints, path, deployment, ids, count):
    """No Qt objects cross the thread boundary. Only small summaries return."""
    def progress(i, message):
        if cancel.is_set():
            raise InterruptedError("Stopped before the next request. Refresh to check each host.")
        events.put(("progress", f"Computer {i+1}   /   {message}"))

    try:
        if action != "refresh":
            with Path(path).open("rb") as stream:
                manifest = stream.read((1<<20)+1)
                current = hashlib.sha256(manifest).hexdigest()
            if current != deployment:
                raise ValueError("Manifest changed. Select it again before continuing.")
        if action == "refresh":
            events.put(("status", fleet.status(endpoints)))
        elif action=="recover":
            result = fleet.deploy(endpoints,path,progress,recover=deployment)
            events.put(("status",result["machines"]))
        elif action in ("deploy", "unload"):
            result = (fleet.deploy(endpoints, path, progress) if action=="deploy"
                      else fleet.stop(endpoints, deployment))
            if result["deployment"] != deployment:
                raise ValueError("Deployment changed. Check the active stages on each client.")
            if action=="deploy" and "upload_bytes" in result:
                events.put(("transfer",result["upload_bytes"]))
            events.put(("status", result["machines"]))
        elif action in ("infer","trace"):
            codec = None
            if isinstance(ids,str):
                from .models import contained
                from tokenizers import Tokenizer
                doc = json.loads(manifest)
                local = contained(Path(path).resolve().parent,"tokenizer.json")
                with local.open("rb") as f:
                    buf = f.read((32<<20)+1)
                if len(buf)>32<<20 or hashlib.sha256(buf).hexdigest()!=doc["tokenizer_sha256"]:
                    raise ValueError("Tokenizer does not match this pipeline.")
                codec = Tokenizer.from_buffer(buf)
                codec.no_truncation()
                codec.no_padding()
                ids = codec.encode(ids).ids
                if not ids or len(ids)+count-1>min(128,doc["config"]["max_positions"]):
                    raise ValueError("Use a nonempty prompt and shorten it to fit the context.")
            if action=="trace":
                from .device_trace import paired
                report = paired(dict(manifest=path,endpoints=endpoints,deployment=deployment,
                                     ids=ids,steps=count),progress)
                status = fleet.status(endpoints)
                if cancel.is_set():
                    raise InterruptedError("Trace cancelled.")
                events.put(("status",status))
                events.put(("trace",report))
                events.put(("done",action))
                return
            elapsed = 0.
            output = []
            for i in range(count):
                if cancel.is_set():
                    raise InterruptedError("Stopped between tokens.")
                result = fleet.infer(endpoints,path,ids,progress,last_only=True)
                if result["deployment"] != deployment:
                    raise ValueError("Pipeline changed. Select the manifest again.")
                scores = result["logits"][-1]
                best = heapq.nlargest(5, range(len(scores)), key=scores.__getitem__)
                winner = best[0]
                normalizer = math.fsum(math.exp(v-scores[winner]) for v in scores)
                ranked = [(k, math.exp(scores[k]-scores[winner])/normalizer) for k in best]
                output.append(winner)
                ids.append(winner)
                elapsed += result["elapsed_ms"]
                decoded = codec.decode(output,skip_special_tokens=False) if codec else ""
                events.put(("token", (list(output), ranked, result["stages"], elapsed,decoded)))
            events.put(("status", fleet.status(endpoints)))
        events.put(("done", action))
    except Exception as exc:
        message = str(exc)
        for entry in endpoints:
            message = message.replace(entry["token"], "[redacted]")
        events.put(("error", message[:750]))


class FleetWindow(SiteControls,QDialog):
    """Ordered client profiles, stage activation, monitoring and greedy decoding."""
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("DeepTrainer   /   Network inference")
        self.resize(1120,800)
        self.setMinimumSize(820,625)
        self.settings = QSettings("DeepTrainer", "Network")
        self.busy = False
        self.plan = {}
        self.deployment = None
        self.events = Queue()
        self.cancel = Event()
        outer = QVBoxLayout(self)
        outer.setContentsMargins(18,14,18,14)
        outer.setSpacing(9)

        def line():
            box = QHBoxLayout()
            outer.addLayout(box)
            return box

        def label(box, text, color=MUTED):
            control = QLabel(text)
            control.setTextFormat(Qt.TextFormat.PlainText)
            control.setStyleSheet(f"color:{color}")
            box.addWidget(control)
            return control

        def button(box, text, callback):
            control = QPushButton(text)
            control.setAutoDefault(False)
            control.clicked.connect(lambda:callback())
            box.addWidget(control)
            return control

        top = line()
        label(top, "Network inference", TEAL).setStyleSheet("font-size:21px;font-weight:650")
        top.addStretch()
        self.health = label(top, "Monitoring off")
        self.monitor = QCheckBox("Monitor every 5 s")
        self.monitor.toggled.connect(self._monitor)
        top.addWidget(self.monitor)
        self.refresh = button(top,"Refresh",lambda:self.start("refresh"))
        self.site_controls(line(),button,label)
        self.recovery = QCheckBox("Auto-recover")
        self.recovery.setToolTip("Restore idle stages of the last successful deployment after a client restarts. Three attempts maximum.")
        self.recovery.setEnabled(False)
        self.recovery.toggled.connect(self._arm)
        top.insertWidget(top.indexOf(self.monitor),self.recovery)
        info = label(outer, "On each computer, open Network → Host on this computer and start the client. "
                     "Pair its private invitation or enter the HTTPS address, verified fingerprint and token. "
                     "Tokens stay in memory for this session.")
        info.setWordWrap(True)
        file_row = line()
        label(file_row,"Pipeline")
        self.path = QLineEdit()
        self.path.setAccessibleName("Exported pipeline manifest path")
        self.path.setPlaceholderText("Select the manifest.json produced by the split planner")
        self.path.textEdited.connect(self._edited_path)
        self.path.editingFinished.connect(self._load)
        file_row.addWidget(self.path,1)
        self.browse = button(file_row,"Browse…",self.choose)
        edit = line()
        self.description = label(edit,"One row per computer, in the order inference visits them.", TEAL)
        edit.addStretch()
        self.pair = button(edit,"Pair invitation…",self.pair_invitation)
        self.tools.append(self.pair)
        self.add = button(edit,"Add computer",self.add_client)
        self.remove = button(edit,"Remove selected",self.remove_client)
        self.save = button(edit,"Save addresses",self.save_profiles)
        self.clients = self._table("Paired clients in pipeline order",
                                   ("Host address","SHA-256 fingerprint","Session token","Assigned layers"), 3)
        self.clients.verticalHeader().setDefaultSectionSize(36)
        self.clients.setSelectionBehavior(self.clients.SelectionBehavior.SelectRows)
        self.clients.setSelectionMode(self.clients.SelectionMode.SingleSelection)
        self.clients.setColumnWidth(3,156)
        self.clients.setMinimumHeight(118)
        outer.addWidget(self.clients,2)
        actions = line()
        label(actions,"LIVE STATUS",TEAL)
        self.checked = label(actions,"No requests yet")
        actions.addStretch()
        self.unload = button(actions,"Unload pipeline",lambda:self.start("unload"))
        self.deploy = button(actions,"Deploy stages",lambda:self.start("deploy"))
        self.deploy.setObjectName("primary")
        self.status_table = self._table("Live host status and most recent inference",
            ("Computer","State","Layers","Weights","Requests","Last run","Host time","Round trip","Sent back","RAM limit"),2)
        for i in range(2,10):
            self.status_table.setColumnWidth(i,90)
        self.status_table.setColumnWidth(2,65)
        self.status_table.setMinimumHeight(105)
        self.status_table.setWordWrap(False)
        outer.addWidget(self.status_table,2)
        form = line()
        self.text = QCheckBox("Text")
        self.text.setVisible(False)
        form.addWidget(self.text)
        self.mode_label = label(form,"Token IDs",TEAL)
        self.ids = QLineEdit("1 3 7")
        self.ids.setMaxLength(4096)
        self.text.toggled.connect(self.input_mode)
        self.ids.setAccessibleName("Prompt token IDs")
        self.ids.setPlaceholderText("Numbers separated by spaces")
        self.ids.returnPressed.connect(lambda:self.start("infer"))
        form.addWidget(self.ids,1)
        label(form,"New tokens")
        self.count = QSpinBox()
        self.count.setAccessibleName("New tokens to generate")
        self.count.setRange(1,32)
        form.addWidget(self.count)
        self.infer = button(form,"Run inference",lambda:self.start("infer"))
        self.trace = button(form,"Trace",lambda:self.start("trace"))
        self.trace.setToolTip("Record 1–16 generated tokens on two or more deployed stages and replay the measured timeline.")
        self.cancel_button = button(form,"Stop run",self.cancel.set)
        self.cancel_button.setToolTip("Stop at the next stage or token boundary.")
        self.cancel_button.setEnabled(False)
        self.generated = label(outer,"",TEAL)
        self.generated.setMinimumHeight(24)
        self.generated.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.generated.setWordWrap(True)
        self.ranking = label(outer,"")
        self.ranking.setWordWrap(True)
        self.summary = label(outer,"Choose Refresh to check the clients. Nothing connects on opening.")
        self.summary.setWordWrap(True)
        self.summary.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.poll = QTimer(self)
        self.poll.setSingleShot(True)
        self.poll.timeout.connect(lambda:self.start("refresh",automatic=True))
        self.drain = QTimer(self)
        self.drain.timeout.connect(self._drain)
        self.restore_addresses()

    def _arm(self,on):
        self.retries = 0
        if on:
            self.monitor.setChecked(True)

    def _unbind(self):
        self.bound = None
        self.recovery.setChecked(False)
        self.recovery.setEnabled(False)

    def _retry(self):
        if not self.recovery.isChecked() or not self.monitor.isChecked() or self.busy or self.dialogs:
            return
        if self.retries>=3:
            self.recovery.setChecked(False)
            self._notice("Recovery stopped after three attempts. Review the clients and deploy again.",True)
            return
        self.retries += 1
        self._notice(f"Restoring idle stages · attempt {self.retries} of 3")
        self.start("recover",automatic=True)

    def _table(self,name,headers,stretched):
        widget = table(name)
        widget.setColumnCount(len(headers))
        widget.setHorizontalHeaderLabels(headers)
        for i in range(stretched):
            widget.horizontalHeader().setSectionResizeMode(i,QHeaderView.ResizeMode.Stretch)
        return widget

    def _notice(self,message,error=False):
        self.summary.setText(message)
        self.summary.setStyleSheet(f"color:{GOLD if error else MUTED}")

    def input_mode(self,on):
        self.mode_label.setText("Prompt" if on else "Token IDs")
        self.ids.setAccessibleName(self.mode_label.text())
        self.ids.setText("The cat sat on the mat and the dog sat on the" if on else "1 3 7")
        self.ids.setPlaceholderText("Enter text" if on else "Numbers separated by spaces")

    def choose(self):
        path,_ = QFileDialog.getOpenFileName(self,"Open exported pipeline","","Pipeline manifest (*.json)")
        if path:
            self.set_manifest(path)

    def set_manifest(self,path):
        if self.busy:
            self._notice("Wait for the current operation, then select the exported manifest.",True)
            return
        self.path.setText(str(path))
        self._load()

    def _edited_path(self):
        self.plan = {}
        self.deployment = None
        self._reset()

    def _load(self):
        self._edited_path()
        if not self.path.text().strip():
            return
        try:
            path = Path(self.path.text().strip())
            if not path.is_file():
                raise ValueError("Choose an exported manifest.json file")
            with path.open("rb") as stream:
                raw = stream.read(2**20+1)
            if len(raw)>2**20:
                raise ValueError("Manifest too large")
            data = json.loads(raw)
            if data["schema"]!="DEEPTRAINER.pipeline/1" or not 1<=len(data["stages"])<=8:
                raise ValueError("Expected a DeepTrainer pipeline with one to eight stages")
            cfg = data["config"]
            if not all(type(cfg[k]) is int and cfg[k]>0 for k in ("vocab","max_positions","layers")):
                raise ValueError("Invalid model dimensions")
            for stage in data["stages"]:
                if not all(type(stage[k]) is int for k in ("start","stop","bytes")):
                    raise ValueError("Invalid stage dimensions")
            self.plan = data
            self.text.setVisible(bool(data.get("tokenizer_sha256")))
            self.text.setChecked(bool(data.get("tokenizer_sha256")))
            self.deployment = hashlib.sha256(raw).hexdigest()
            while self.clients.rowCount()<len(data["stages"]):
                self.add_client()
            self._layout()
            self._notice("Deploy sends each weight file to its assigned computer and activates the pipeline.")
        except (OSError,ValueError,KeyError,TypeError) as exc:
            self._notice(f"Cannot load the pipeline. {exc}",True)

    def _layout(self):
        size = self.clients.rowCount()
        self.add.setEnabled(size<8)
        self.remove.setEnabled(bool(size))
        stages = self.plan.get("stages",[])
        if stages:
            self.description.setText(f"{len(stages)} stages   /   {self.plan['config']['layers']} layers   /   {self.deployment[:10]}")
        else:
            self.description.setText("One row per computer, in pipeline order.")
        for i in range(size):
            if i<len(stages):
                stage = stages[i]
                label = f"{stage['start']+1}–{stage['stop']}   ·   {_size(stage['bytes'])}"
            else:
                label = "Unassigned"
            self.clients.setItem(i,3,QTableWidgetItem(label))
        self.status_table.setRowCount(size)
        self.trace.setEnabled(not self.busy and len(stages)>=2 and callable(getattr(self.parent(),"open_studio",None)))

    def add_client(self,url="",fingerprint="",token=""):
        index = self.clients.rowCount()
        if index>=8:
            return
        self.clients.insertRow(index)
        for col,(value,name,hint) in enumerate(((url,"Host address","https://host:8751"),
                  (fingerprint,"SHA-256 fingerprint","Certificate fingerprint"),(token,"Session token","Paste private token"))):
            field = QLineEdit(value)
            field.setAccessibleName(f"Computer {index+1} {name}")
            field.setPlaceholderText(hint)
            if col==2:
                field.setEchoMode(QLineEdit.EchoMode.Password)
            self.clients.setCellWidget(index,col,field)
            field.textEdited.connect(self._reset)
        secret = self.clients.cellWidget(index,2)
        for col in (0,1):
            self.clients.cellWidget(index,col).textEdited.connect(secret.clear)
        self.clients.selectRow(index)
        self._reset()

    def remove_client(self):
        index = self.clients.currentRow()
        if index>=0:
            self.clients.removeRow(index)
            self._reset()
        else:
            self._notice("Select the row number of a computer first.",True)

    def _reset(self):
        self._unbind()
        self.deploy.setText("Deploy stages")
        self.monitor.setChecked(False)
        self.status_table.clearContents()
        self.health.setText("Monitoring off")
        self.checked.setText("No requests yet")
        self.generated.setText("Greedy decoding runs the whole prefix on each step.")
        self.ranking.clear()
        self._layout()

    def _endpoints(self,profiles=False):
        entries = []
        for i in range(self.clients.rowCount()):
            url,pin,token = [self.clients.cellWidget(i,col).text().strip() for col in range(3)]
            entry = dict(url=url,fingerprint=pin,token="unsaved" if profiles else token)
            try:
                fleet.validate_endpoint(entry)
                if not pin:
                    raise ValueError("Use HTTPS and verify the full certificate fingerprint")
            except ValueError as exc:
                raise ValueError(f"Computer {i+1} · {exc}") from exc
            if profiles:
                del entry["token"]
            entries.append(entry)
        return entries

    def save_profiles(self):
        try:
            profiles = self._endpoints(profiles=True)
            self.settings.setValue(self.profile_key(),json.dumps(profiles))
            self.settings.sync()
            if self.settings.status()!=QSettings.Status.NoError:
                raise ValueError("Cannot save to local settings")
            self._notice(f"Saved {len(profiles)} addresses and fingerprints. Tokens remain in memory only.")
        except ValueError as exc:
            self._notice(str(exc),True)

    def _monitor(self,on):
        if on and self.isVisible() and not self.busy:
            self.start("refresh")
        elif not on:
            self.recovery.setChecked(False)
            self.poll.stop()

    def hideEvent(self,event):
        if self.busy and self.action=="trace":
            self.cancel.set()
        for dialog in tuple(self.dialogs):
            dialog.close()
        self.monitor.setChecked(False)
        self.poll.stop()
        super().hideEvent(event)

    def _lock(self,on):
        self.busy = on
        for control in (*self.tools,self.clients,self.path,self.browse,self.add,self.remove,self.save,
                        self.deploy,self.unload,self.infer,self.trace,self.ids,self.text,self.count,self.refresh):
            control.setEnabled(not on)
        self.cancel_button.setEnabled(on and self.action in ("infer","trace"))
        if not on:
            self._layout()

    def start(self,action,automatic=False):
        if self.busy or not self.isVisible():
            return
        self.poll.stop()
        ids = []
        try:
            entries = self._endpoints()
            if not entries:
                raise ValueError("Add a computer and enter its connection details first.")
            if action in ("deploy","unload"):
                self._unbind()
            if action=="recover" and self.bound!=(self.deployment,entries):
                self._unbind()
                raise ValueError("Clients changed. Deploy explicitly to enable recovery.")
            if action!="refresh":
                if not self.plan or len(self.plan["stages"])!=len(entries):
                    raise ValueError("Select a manifest and enter exactly one computer per stage.")
            if action=="trace" and (self.count.value()>16 or len(entries)<2):
                raise ValueError("Trace requires two or more stages and at most 16 new tokens.")
            if action in ("infer","trace") and self.text.isChecked():
                ids = self.ids.text()
                self.generated.clear()
                self.ranking.clear()
            elif action in ("infer","trace"):
                cfg = self.plan["config"]
                ids = [int(s) for s in self.ids.text().replace(","," ").split()]
                if not ids or any(not 0<=key<cfg["vocab"] for key in ids):
                    raise ValueError(f"Use token IDs between 0 and {cfg['vocab']-1}.")
                if len(ids)+self.count.value()-1>min(cfg["max_positions"],128):
                    raise ValueError("Shorten the prompt or reduce the generation count to fit the context.")
                self.generated.clear()
                self.ranking.clear()
        except (OSError,ValueError) as exc:
            self.monitor.setChecked(False)
            self._notice(str(exc),True)
            return
        self.transferred = 0
        self._needs_recovery = False
        self.action = action
        self.automatic = automatic
        self._lock(True)
        self.cancel.clear()
        if not automatic:
            self._notice({"refresh":"Checking clients…","deploy":"Checking stage files…",
                          "unload":"Unloading matching stages…","infer":"Running the pipeline…",
                          "trace":"Recording the deployed pipeline…"}[action])
            self.monitor.setChecked(True)
        self.drain.start(50)
        Thread(target=_work, args=(self.events,self.cancel,action,entries,self.path.text().strip(),
                                    self.deployment,ids,self.count.value()),daemon=True).start()

    def _status(self,rows):
        connected = 0
        for i,row in enumerate(rows):
            active = row.get("active") or {}
            error = row.get("error")
            if not error:
                connected += 1
            expected = self.plan.get("stages",[])
            matches = (i<len(expected) and active.get("deployment")==self.deployment and active.get("index")==i
                       and all(active.get(k)==expected[i].get(k) for k in ("start","stop","sha256")))
            state = error or ("Busy" if row.get("busy") else "Idle" if not active else "Serving" if matches else "Other stage")
            machine = str(row.get("machine","—"))
            cells = [machine,state,
                f"{active['start']+1}–{active['stop']}" if active else "—",
                _size(active.get("bytes",0)) if active else "—",str(row.get("requests","—")),
                f"{row['last_ms']:.2f} ms" if row.get("last_ms") is not None else "—"]
            for j,value in enumerate(cells):
                item = QTableWidgetItem(value)
                if j==1:
                    item.setForeground(QColor(GOLD if error or (active and not matches) else TEAL))
                item.setToolTip("Host " + machine + "\n" + str(state) + "\n" + str(active.get("deployment","")))
                self.status_table.setItem(i,j,item)
            self.status_table.setItem(i,9,QTableWidgetItem(_size(row["memory"]) if "memory" in row else "—"))
            if not active or not matches:
                for j in (6,7,8):
                    self.status_table.setItem(i,j,QTableWidgetItem("—"))
        self.health.setText(f"{connected} of {len(rows)} connected")
        self.health.setStyleSheet(f"color:{TEAL if connected==len(rows) else GOLD}")
        self.checked.setText("Checked "+time.strftime("%H:%M:%S"))

    def _drain(self):
        while True:
            try:
                kind,value = self.events.get_nowait()
            except Empty:
                return
            if kind=="progress":
                self._notice(value)
            elif kind=="transfer":
                self.transferred = sum(value)
            elif kind=="status":
                self._status(value)
                if self.recovery.isChecked() and self.action=="refresh" and all("error" not in r and not r.get("busy") for r in value):
                    if any(r["active"] and (r["active"]["deployment"]!=self.deployment or r["active"]["index"]!=i)
                           for i,r in enumerate(value)):
                        self._unbind()
                        self._notice("Another deployment is active. Recovery disabled.",True)
                    elif any(not r["active"] for r in value):
                        self._needs_recovery = True
                    else:
                        self.retries = 0
            elif kind=="trace":
                if self.isVisible() and not self.cancel.is_set():
                    self.generated.setText("Generated IDs   "+"  ".join(map(str,value["generated"])))
                    self.parent().open_studio("device_trace").display_external(value)
            elif kind=="token":
                output,ranked,stages,elapsed,decoded = value
                prefix = f"Completion   “{decoded}”    /    " if decoded else ""
                self.generated.setText(prefix+f"Generated IDs   {'  '.join(map(str,output))}    /    {elapsed:.1f} ms total")
                self.ranking.setText("Last prediction     "+"      ".join(f"ID {key}   {p:.2%}" for key,p in ranked))
                for stage in stages:
                    for j,key in enumerate(("ms","elapsed_ms"),6):
                        self.status_table.setItem(stage["index"],j,QTableWidgetItem(f"{stage[key]:.2f} ms"))
                    transfer = QTableWidgetItem(_size(stage["output_base64_bytes"]))
                    transfer.setToolTip(f"Activation input   {_size(stage.get('input_bytes',0))}\n"
                                        f"Raw output   {_size(stage.get('output_bytes',0))}")
                    self.status_table.setItem(stage["index"],8,transfer)
            else:
                self.drain.stop()
                self._lock(False)
                if kind=="done" and self.action in ("deploy","recover"):
                    self.deploy.setText("Deploy stages")
                    self.bound = (self.deployment,self._endpoints())
                    self.recovery.setEnabled(True)
                    self.retries = 0
                    if self.action=="recover":
                        self._notice("Recovered the idle stages. All computers are serving.")
                if kind=="error":
                    if self.action=="deploy":
                        self.deploy.setText("Retry deployment")
                    self._notice(value,True)
                    self.health.setText("Refresh to verify status")
                elif not self.automatic:
                    self._notice({"refresh":"Client check complete. See each row for details.",
                        "deploy":f"All stages are active. Uploaded {_size(self.transferred)}. Enter token IDs to run inference.",
                        "unload":"Matching stages unloaded.",
                        "trace":"Trace cancelled." if self.cancel.is_set() else "Trace complete. Inspect each request in the replay.",
                        "infer":"Last token per stage. Round trip includes compute and transport. Sent back counts the encoded output without headers."}[value])
                if self.monitor.isChecked() and self.isVisible():
                    if self._needs_recovery:
                        self._retry()
                    if not self.busy:
                        self.poll.start(5000*(2**self.retries))
                return
