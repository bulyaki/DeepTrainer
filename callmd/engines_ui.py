"""Session-scoped approval and control of local or paired model engines."""
import json
from queue import Queue, Empty
from threading import Event, Thread

from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDialog, QFileDialog, QFormLayout,
    QHBoxLayout, QLabel, QLineEdit, QPlainTextEdit, QPushButton, QSpinBox, QTabWidget,
    QVBoxLayout, QWidget)

from . import engines


def _label(text):
    w = QLabel(text)
    w.setTextFormat(Qt.TextFormat.PlainText)
    w.setWordWrap(True)
    return w


def _button(box,text,action,primary=False):
    button = QPushButton(text)
    button.setAutoDefault(False)
    if primary:
        button.setObjectName("primary")
    button.clicked.connect(lambda:action())
    box.addWidget(button)
    return button


def _row(parent):
    row = QHBoxLayout()
    parent.addLayout(row)
    return row


def _spin(hi,value):
    w = QSpinBox()
    w.setRange(1,hi)
    w.setValue(value)
    return w


class EngineDialog(QDialog):
    def __init__(self,endpoints,parent=None,host=None):
        super().__init__(parent)
        self.host = host
        self.endpoints = [None]+([] if host is not None else [dict(e) for e in endpoints])
        self.setWindowTitle("DeepTrainer   /   Native engines")
        self.resize(845,690)
        outer = QVBoxLayout(self)
        title = _label("Native engines" if host is None else "Client engine approvals")
        title.setStyleSheet("font-size:21px;font-weight:650;color:#70e3ca")
        outer.addWidget(title)
        outer.addWidget(_label(
            "Approved profiles can be started, queried and stopped by paired controllers until this client stops. "
            "Choose only trusted software and models." if host else
            "Each request runs on the selected computer. Managed llama.cpp profiles can also split a GGUF across trusted workers. "
            "Profiles stay in this session until revoked or the application exits."))
        self.tabs = QTabWidget()
        outer.addWidget(self.tabs)
        page = QWidget()
        self.tabs.addTab(page,"1   Approve on this computer")
        layout = QVBoxLayout(page)
        form = QFormLayout()
        layout.addLayout(form)
        self.name = QLineEdit("local")
        form.addRow("Profile name",self.name)
        self.kind = QComboBox()
        self.kind.addItems(list(engines.BINARIES))
        self.managed = QCheckBox("Launch and manage this server")
        self.managed.setChecked(True)
        self.port = _spin(65535,8080)
        row = QHBoxLayout()
        row.addWidget(self.kind)
        row.addWidget(_label("127.0.0.1 port"))
        row.addWidget(self.port)
        row.addWidget(self.managed)
        form.addRow("Engine",row)
        self.exe = QLineEdit()
        row = QHBoxLayout()
        row.addWidget(self.exe)
        self.select_bin = _button(row,"Choose executable…",self._binary)
        form.addRow("Executable",row)
        self.model = QComboBox()
        self.model.setEditable(True)
        self.model.setMinimumContentsLength(18)
        self.model.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        row = QHBoxLayout()
        row.addWidget(self.model,1)
        self.browse = _button(row,"Choose…",self._source)
        self.listing = _button(row,"List installed",self._catalog)
        _button(row,"Inspect…",self._inspect)
        form.addRow("Model or tag",row)
        self.context = _spin(1048576,4096)
        form.addRow("Context budget",self.context)
        self.rpc = QLineEdit()
        self.rpc.setPlaceholderText("Optional · isolated RPC workers in order, e.g. 127.0.0.1:50052")
        self.split = QLineEdit()
        self.split.setPlaceholderText("Automatic by memory, or proportions in device order, e.g. 3,1")
        self.trust = QCheckBox("I verified an isolated link or private tunnel. RPC has no authentication.")
        form.addRow("GGUF distribution",self.rpc)
        form.addRow("Device shares",self.split)
        form.addRow("",self.trust)
        layout.addWidget(_label("Storage shards form one model. The engine assigns layers at load time. "
            "Leave RPC empty for single-computer inference. Allow additional RAM for cache and runtime overhead."))
        _button(layout,"Approve this profile",self._approve,True)
        self.kind.currentTextChanged.connect(self._reset)
        self.managed.toggled.connect(self._reset)
        self._reset()

        page = QWidget()
        self.tabs.addTab(page,"2   Run and benchmark")
        layout = QVBoxLayout(page)
        self.target = QComboBox()
        self.target.addItem("This computer")
        for i,e in enumerate(self.endpoints[1:]):
            self.target.addItem(f"Client {i+1}   /   {e['url']}")
        row = _row(layout)
        row.addWidget(self.target)
        self.profile = QComboBox()
        row.addWidget(self.profile,1)
        _button(row,"Refresh profiles",self.refresh)
        self.revoke = _button(row,"Revoke",self._revoke)
        self.target.currentIndexChanged.connect(self._switch)
        row = _row(layout)
        for text,op in (("Start / load","start"),("Check status","status"),("Stop / unload","stop")):
            _button(row,text,lambda op=op:self._call(op))
        self.prompt = QPlainTextEdit("Explain why the sky looks blue.")
        self.prompt.setAccessibleName("User message")
        layout.addWidget(self.prompt)
        row = _row(layout)
        row.addWidget(_label("New tokens"))
        self.count = _spin(4096,32)
        row.addWidget(self.count)
        _button(row,"Generate",lambda:self._call("generate"),True)
        row.addStretch()
        row.addWidget(_label("Samples"))
        self.repeats = _spin(30,3)
        row.addWidget(self.repeats)
        _button(row,"Benchmark",lambda:self._call("benchmark"))
        layout.addWidget(_label("Benchmarks exclude one warm-up. Timings include the request round trip. "
                                "Stop only terminates processes launched by this profile. Attached Ollama can unload its selected tag."))
        row = _row(outer)
        self.state = _label("Ready")
        row.addWidget(self.state,1)
        self.cancel = Event()
        self.stop = _button(row,"Stop after sample",self.cancel.set)
        self.stop.hide()
        self.output = QPlainTextEdit()
        self.output.setAccessibleName("Engine results")
        self.output.setReadOnly(True)
        self.output.setMinimumHeight(115)
        outer.addWidget(self.output,1)
        self.results = Queue()
        self.timer = QTimer(self)
        self.timer.timeout.connect(self._drain)
        self._set_profiles(engines.dispatch(host,engines.ROUTES[0],{"action":"list"})["profiles"])
        if self.profile.count() or len(self.endpoints)>1:
            self.tabs.setCurrentIndex(1)

    def _reset(self,*_):
        kind = self.kind.currentText()
        managed = self.managed.isChecked()
        self.port.setValue(engines.PORTS[kind])
        self.exe.setEnabled(managed)
        self.select_bin.setEnabled(managed)
        self.exe.setText((engines.discover()[kind] or "") if managed else "")
        self.exe.setPlaceholderText("Choose a local binary" if managed else "Attach to the existing local service")
        self.model.clear()
        self.model.lineEdit().setPlaceholderText("Installed tag or server ID" if not managed or kind=="ollama"
                                               else "GGUF file" if kind=="llama.cpp" else "MLX model directory")
        self.listing.setEnabled(not managed or kind=="ollama")
        self.browse.setEnabled(managed and kind!="ollama")
        self.trust.setChecked(False)
        for control in (self.rpc,self.split,self.trust):
            control.setEnabled(kind=="llama.cpp" and managed)
        self.rpc.clear()
        self.split.clear()

    def _binary(self):
        s,_ = QFileDialog.getOpenFileName(self,"Select server executable")
        if s:
            self.exe.setText(s)

    def _source(self):
        path = (QFileDialog.getOpenFileName(self,"Choose GGUF model","","GGUF (*.gguf)")[0]
                if self.kind.currentText()=="llama.cpp" else QFileDialog.getExistingDirectory(self,"Choose model folder"))
        if path:
            self.model.setEditText(path)
            self._inspect()

    def _config(self):
        return dict(name=self.name.text().strip(),engine=self.kind.currentText(),model=self.model.currentText().strip(),
                    executable=self.exe.text().strip() if self.managed.isChecked() else "",port=self.port.value(),
                    context=self.context.value(),rpc=self.rpc.text().strip(),trust_rpc=self.trust.isChecked(),
                    split=self.split.text().strip())

    def _catalog(self):
        cfg = self._config()
        self._submit("catalog",lambda:engines.catalog(cfg["engine"],cfg["port"]))

    def _inspect(self):
        cfg = self._config()
        if self.managed.isChecked() and cfg["engine"]!="ollama":
            self._submit("inspect",lambda:engines.inspect_model(cfg["model"]))
        else:
            self._catalog()

    def _approve(self):
        cfg = self._config()
        if self.managed.isChecked() and not cfg["executable"]:
            self.state.setText("Choose an executable to manage or attach to an existing server.")
            return
        host = self.host
        self._submit("approve",lambda:engines.approve(cfg,host))

    def _switch(self,*_):
        self.profile.clear()
        self.revoke.setEnabled(self.target.currentIndex()==0)
        self.output.clear()
        self.refresh()

    def _set_profiles(self,profiles):
        self.profile.clear()
        for row in profiles:
            self.profile.addItem(f"{row['name']}   /   {row['engine']}   /   {row['model']}",row["name"])

    def _revoke(self):
        name,host = self.profile.currentData(),self.host
        if name and not self.target.currentIndex():
            self._submit("revoke",lambda:engines.revoke(name,host))

    def refresh(self):
        self._call("list")

    def _call(self,action):
        endpoint = self.endpoints[self.target.currentIndex()]
        host,name = self.host,self.profile.currentData()
        if not name and action!="list":
            self.state.setText("Approve a profile locally on the selected computer, then refresh.")
            return
        request = dict(action=action)
        if action!="list":
            request["name"] = name
        messages = [dict(role="user",content=self.prompt.toPlainText())]
        n,count,cancel = self.repeats.value(),self.count.value(),self.cancel
        if action=="benchmark":
            return self._submit(action,lambda:engines.benchmark(endpoint,name,messages,count,n,cancel,host))
        if action=="generate":
            request.update(messages=messages,max_tokens=count,temperature=0.0)
        self._submit(action,lambda:engines.dispatch(host,engines.ROUTES[0],request) if host is not None
                     else engines.control(endpoint,**request))

    def _submit(self,action,fn):
        if self.timer.isActive():
            return
        self.tabs.setEnabled(False)
        self.stop.setVisible(action=="benchmark")
        self.cancel.clear()
        self.state.setText(f"Running {action}…")
        self.output.clear()
        queue = self.results
        def work():
            try:
                queue.put((action,fn()))
            except Exception as exc:
                queue.put(("error",str(exc)[:500]))
        Thread(target=work,daemon=True).start()
        self.timer.start(50)

    def _drain(self):
        try:
            action,result = self.results.get_nowait()
        except Empty:
            return
        self.timer.stop()
        self.tabs.setEnabled(True)
        self.stop.hide()
        self.state.setText("Complete")
        if action=="error":
            self.state.setText(result)
            return
        if action=="catalog":
            self.model.clear()
            self.model.addItems([r["model"] for r in result])
        elif action=="inspect":
            scope = " · ".join(result["engines"]+ (["Internal analysis"] if result["internal"] else []))
            self.state.setText(f"{scope or 'Metadata only'}   /   {result['files']} storage files   /   {result['bytes']/2**20:.1f} MiB")
            if result["context"]:
                self.context.setValue(min(self.context.value(),result["context"]))
        elif action in ("approve","revoke"):
            self.target.blockSignals(True)
            self.target.setCurrentIndex(0)
            self.target.blockSignals(False)
            self.revoke.setEnabled(True)
            self.tabs.setCurrentIndex(1)
            self._set_profiles(engines.dispatch(self.host,engines.ROUTES[0],{"action":"list"})["profiles"])
            if result:
                self.profile.setCurrentIndex(self.profile.findData(result["name"]))
                self.state.setText("Approved for this session. Choose Start / load.")
        elif action=="list":
            self._set_profiles(result["profiles"])
        elif action=="generate":
            rate = result.get("decode_tokens_s")
            self.state.setText(f"{result['model']}   /   {result['completion_tokens'] if result['completion_tokens'] is not None else 'Unknown'} tokens"
                               f"   /   {result['elapsed_ms']:.1f} ms engine time"+(f"   /   {rate:.2f} tokens/s decode" if rate else ""))
            self.output.setPlainText(result["text"])
            return
        self.output.setPlainText(json.dumps(result,indent=2,ensure_ascii=False))

    def done(self,result):
        self.cancel.set()
        super().done(result)
