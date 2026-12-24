"""Local controls for accepting one pipeline stage on this computer."""
from pathlib import Path
from threading import Thread

from PySide6.QtCore import Qt, QTimer, QStandardPaths
from PySide6.QtWidgets import (QApplication, QCheckBox, QDialog, QLabel, QLineEdit, QVBoxLayout, QHBoxLayout,
                               QFormLayout, QPushButton, QSpinBox, QFileDialog)
from . import pairing
from .store import store_profile
from .discovery import Responder
from .host import ClientHost, Server


class HostWindow(QDialog):
    def __init__(self,parent=None):
        super().__init__(parent)
        self.setWindowTitle("DeepTrainer  /  Inference client")
        self.resize(685,440)
        self.server = None
        self.responder = None
        self.approval = None
        outer = QVBoxLayout(self)
        outer.setSpacing(12)
        intro = QLabel("Host one part of a model on this computer")
        intro.setStyleSheet("font-size:20px;font-weight:650")
        outer.addWidget(intro)
        helptext = QLabel("For another computer to connect, enter this computer’s private IPv4 or IPv6 address. "
                          "The default accepts connections only from this computer. Share the fingerprint and "
                          "token privately with the controller. Anyone with the token can replace or unload this stage.")
        helptext.setWordWrap(True)
        outer.addWidget(helptext)
        form = QFormLayout()
        outer.addLayout(form)
        self.bind = QLineEdit("127.0.0.1")
        self.port = QSpinBox()
        self.port.setRange(1,65535)
        self.port.setValue(8751)
        self.memory = QSpinBox()
        self.memory.setRange(32,1048576)
        self.memory.setValue(2048)
        self.disk = QSpinBox()
        self.disk.setRange(32,1048576)
        self.disk.setValue(8192)
        self.path = QLineEdit(str(Path(QStandardPaths.writableLocation(
            QStandardPaths.StandardLocation.AppLocalDataLocation))/"InferenceClient"))
        folder = QHBoxLayout()
        folder.addWidget(self.path)
        self.browse = QPushButton("Choose parent…")
        self.browse.clicked.connect(self.choose)
        folder.addWidget(self.browse)
        form.addRow("Private storage",folder)
        form.addRow("Listen on",self.bind)
        form.addRow("Port",self.port)
        form.addRow("Memory limit (MiB)",self.memory)
        form.addRow("Stage cache limit (MiB)",self.disk)
        self.visible_on_lan = QCheckBox("Allow Bonjour and local IPv4 discovery while running")
        self.visible_on_lan.setToolTip("Share the computer name, listening port and public certificate fingerprint "
                                     "on the selected local network. No token or model details are shared.")
        form.addRow("Discovery",self.visible_on_lan)
        actions = QHBoxLayout()
        self.launch = QPushButton("Start client")
        self.launch.setObjectName("primary")
        self.launch.clicked.connect(self.toggle)
        actions.addWidget(self.launch)
        self.approve = QPushButton("Approve engines…")
        self.approve.setEnabled(False)
        self.approve.clicked.connect(self.approve_engines)
        self.approve.setVisible(not store_profile())
        actions.addWidget(self.approve)
        self.invite = QPushButton("Show private invitation…")
        self.invite.setEnabled(False)
        self.invite.clicked.connect(self.show_invitation)
        actions.addWidget(self.invite)
        outer.addLayout(actions)
        self.url,self.pin,self.secret = QLineEdit(),QLineEdit(),QLineEdit()
        for widget in (self.url,self.pin,self.secret):
            widget.setReadOnly(True)
        self.secret.setEchoMode(QLineEdit.EchoMode.Password)
        creds = QFormLayout()
        outer.addLayout(creds)
        creds.addRow("Controller address",self.url)
        creds.addRow("SHA-256 fingerprint",self.pin)
        self.reveal = QPushButton("Hold to show")
        self.reveal.pressed.connect(lambda:self.secret.setEchoMode(QLineEdit.EchoMode.Normal))
        self.reveal.released.connect(lambda:self.secret.setEchoMode(QLineEdit.EchoMode.Password))
        tokens = QHBoxLayout()
        tokens.addWidget(self.secret)
        tokens.addWidget(self.reveal)
        creds.addRow("Pairing token",tokens)
        self.status = QLabel("Stopped. Closing this window stops the client. Cached files stay on disk.")
        self.status.setTextFormat(Qt.TextFormat.PlainText)
        self.status.setWordWrap(True)
        outer.addWidget(self.status)
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.monitor)
        QApplication.instance().aboutToQuit.connect(self.stop)

    def show_invitation(self):
        if not self.server:
            return
        try:
            text = pairing.invitation(self.server.host,self.bind.text().strip(),self.server.server_port)
        except ValueError as exc:
            self.status.setText(str(exc))
            return
        dialog = QDialog(self)
        dialog.setWindowTitle("Private pairing invitation")
        dialog.resize(540,150)
        box = QVBoxLayout(dialog)
        note = QLabel("Copy only to your trusted controller. Use Pair invitation within 10 minutes. "
                      "The token inside stays valid until reset. Clear your clipboard after pasting.")
        note.setWordWrap(True)
        box.addWidget(note)
        field = QLineEdit(text)
        field.setReadOnly(True)
        field.selectAll()
        box.addWidget(field)
        close = QPushButton("Close")
        close.clicked.connect(dialog.accept)
        box.addWidget(close)
        try:
            dialog.exec()
        finally:
            field.clear()
            dialog.deleteLater()

    def choose(self):
        path = QFileDialog.getExistingDirectory(self,"Parent directory for private client data")
        if path:
            self.path.setText(str(Path(path)/"InferenceClient"))

    def approve_engines(self):
        from .engines import EngineDialog
        if self.server:
            self.approval = EngineDialog([], self, host=self.server.host)
            try:
                self.approval.exec()
            finally:
                self.approval.deleteLater()
                self.approval = None

    def toggle(self):
        if self.server:
            self.stop()
        else:
            try:
                if not self.path.text().strip():
                    raise ValueError("Choose a private client folder")
                host = ClientHost(self.path.text(),self.memory.value()<<20,self.disk.value()<<20)
                server = Server(host,self.bind.text().strip(),self.port.value())
                try:
                    if self.visible_on_lan.isChecked():
                        self.responder = Responder(self.bind.text().strip(),server.server_port,host.fingerprint).start()
                    Thread(target=server.serve_forever,args=(.1,),daemon=True).start()
                except (OSError,ValueError,RuntimeError):
                    if self.responder:
                        self.responder.close()
                        self.responder = None
                    server.server_close()
                    raise
                self.server = server
                self.url.setText(pairing.address(self.bind.text().strip(),server.server_port))
                self.pin.setText(host.fingerprint)
                self.secret.setText(host.token)
                self.timer.start(1000)
                self.monitor()
            except (OSError,ValueError,RuntimeError) as exc:
                self.status.setText(str(exc))
        for control in (self.browse,self.path,self.bind,self.port,self.memory,self.disk,self.visible_on_lan):
            control.setEnabled(not self.server)
        self.approve.setEnabled(bool(self.server) and not store_profile())
        self.invite.setEnabled(bool(self.server))
        self.launch.setText("Stop client" if self.server else "Start client")

    def monitor(self):
        if not self.server:
            return
        state = self.server.host.status()
        a = state["active"]
        part = f"Layers {a['start']+1}–{a['stop']}  ·  {a['bytes']/2**20:.2f} MiB" if a else "Waiting for a stage"
        visibility = "Manual pairing"
        if self.responder:
            visibility = " + ".join(name for name, live in (
                ("Bonjour", self.responder.unregister), ("IPv4 discovery", self.responder.thread)) if live)
        self.status.setText(f"Listening   /   {visibility}   /   {part}   /   {state['requests']} calls   /   {state['last_ms']:.1f} ms")

    def stop(self):
        if self.server:
            self.timer.stop()
            if self.approval:
                self.approval.close()
            if self.responder:
                self.responder.close()
                self.responder = None
            self.server.shutdown()
            self.server.server_close()
            self.server = None
            self.status.setText("Stopped. Cached files stay on disk.")
            for field in (self.url,self.pin,self.secret):
                field.clear()

    def hideEvent(self,event):
        if self.server:
            self.toggle()
        super().hideEvent(event)
