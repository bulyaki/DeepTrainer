"""Explicit, revocable MCP access to one open desktop project over loopback HTTP."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import queue
import secrets
import threading
import time

from PySide6.QtCore import QTimer, Qt
from PySide6.QtWidgets import (QApplication, QCheckBox, QComboBox, QDialog, QHBoxLayout,
    QLabel, QLineEdit, QPlainTextEdit, QPushButton, QSpinBox, QVBoxLayout)

from .common import canonical
from .research import Session, PROTOCOLS
from .research_policy import ROLES


class _Handler(BaseHTTPRequestHandler):
    def log_message(self,*_):
        pass

    def setup(self):
        self.request.settimeout(8)
        super().setup()

    def _reply(self,code,payload=b""):
        self.send_response(code)
        self.send_header("Content-Type","application/json")
        self.send_header("Cache-Control","no-store")
        self.send_header("Content-Length",str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def do_GET(self):
        self._reply(405)

    do_DELETE = do_GET

    def do_POST(self):
        s = self.server
        if self.path != "/mcp":
            return self._reply(404)
        if self.headers.get_all("Host") != [s.authority] or self.headers.get("Origin") not in (None,"http://"+s.authority):
            return self._reply(403)
        if not secrets.compare_digest(self.headers.get("Authorization","").encode(),s.auth):
            return self._reply(401)
        if (self.headers.get_content_type()!="application/json" or self.headers.get("Transfer-Encoding") or
                self.headers.get("MCP-Protocol-Version",PROTOCOLS[0]) not in PROTOCOLS):
            return self._reply(400)
        try:
            size = int(self.headers.get("Content-Length",""))
            if not 0<size<=262144:
                return self._reply(413)
            data = json.loads(self.rfile.read(size))
            if not isinstance(data,dict):
                raise ValueError
            answer = queue.Queue(1)
            s.inbox.put_nowait((data,answer,time.monotonic()+10))
            code,body=answer.get(timeout=12)
        except (queue.Empty,queue.Full):
            return self._reply(503)
        except (ValueError,RecursionError,TypeError):
            return self._reply(400)
        return self._reply(code,body)


class Bridge(ThreadingHTTPServer):
    """Bound the incoming queue. Only the desktop timer may touch Qt or poll the Project."""
    daemon_threads=True
    allow_reuse_address=False
    def __init__(self,session):
        self.session=session
        self.inbox=queue.Queue(16)
        self.slots=threading.BoundedSemaphore(12)
        self.token=secrets.token_urlsafe(32)
        self.auth=("Bearer "+self.token).encode()
        super().__init__(("127.0.0.1",0),_Handler)
        self.authority=f"127.0.0.1:{self.server_port}"
        self.url="http://"+self.authority+"/mcp"
        self.runner=threading.Thread(target=self.serve_forever,args=(.05,),daemon=True)
        self.runner.start()

    def process_request(self,request,addr):
        if self.slots.acquire(False):
            super().process_request(request,addr)
        else:
            self.shutdown_request(request)

    def process_request_thread(self,request,addr):
        try:
            super().process_request_thread(request,addr)
        finally:
            self.slots.release()

    def pump(self):
        for _ in range(4):
            try:
                data,answer,deadline=self.inbox.get_nowait()
            except queue.Empty:
                return
            try:
                if time.monotonic()>deadline or not self.session.active():
                    answer.put((403,b""))
                    continue
                result=self.session.rpc(data)
                answer.put((200,canonical(result)) if result is not None else (202,b""))
            except Exception:
                answer.put((400,b""))

    def close(self):
        self.session.close()
        self.shutdown()
        self.server_close()
        while not self.inbox.empty():
            self.pump()


class ResearchPanel(QDialog):
    def __init__(self,window):
        super().__init__(window)
        self.window=window
        self.bridge=None
        self.setWindowTitle("MCP access · Local research")
        self.resize(830,700)
        layout=QVBoxLayout(self)
        def row():
            line=QHBoxLayout()
            layout.addLayout(line)
            return line
        def button(line,title,fn):
            b=QPushButton(title)
            b.clicked.connect(lambda:fn())
            line.addWidget(b)
            return b
        def note(text):
            lab=QLabel(text)
            lab.setWordWrap(True)
            lab.setTextFormat(Qt.TextFormat.PlainText)
            layout.addWidget(lab)
            return lab
        note("LOCAL MCP   /   ONE PROJECT     ·     Streamable HTTP")
        note("Start a session for a trusted client. Anyone with this token shares its grants. Review proposed inputs before approving. Closing this panel leaves access active until expiry. Stop revokes access and closes session listeners. Already dispatched work can continue.")
        line=row()
        self.role=QComboBox()
        self.role.addItems(ROLES)
        self.role.setToolTip("Roles limit available operations. Every plan still requires approval.")
        line.addWidget(self.role)
        self.minutes=QSpinBox()
        self.minutes.setRange(1,1440)
        self.minutes.setValue(15)
        self.minutes.setSuffix(" min")
        line.addWidget(self.minutes)
        self.start_btn=button(line,"Start session",self.start)
        self.start_btn.setObjectName("primary")
        self.end_btn=button(line,"Stop and revoke",self.stop)
        self.context=QLabel()
        line.addWidget(self.context,1)
        line=row()
        def budget(title, maximum, initial):
            line.addWidget(QLabel(title))
            field=QSpinBox()
            field.setRange(0,maximum)
            field.setValue(initial)
            line.addWidget(field)
            return field
        self.runs=budget("Submissions",10000,1000)
        self.runs.setMinimum(1)
        self.memory=budget("Worker MiB",2147483647,0)
        self.memory.setSpecialValueText("Project limit")
        self.downloads=budget("Download MiB",1073741824,0)
        self.downloads.setSpecialValueText("Off")
        line=row()
        self.url=QLineEdit()
        self.url.setReadOnly(True)
        line.addWidget(self.url)
        self.copy=button(line,"Copy bearer token",self.copy_token)
        self.config=button(line,"Copy MCP configuration",self.copy_config)
        note("PLAN REVIEW     ·     Load a request or choose an operation to prepare a local grant.")
        line=row()
        self.requests=QComboBox()
        line.addWidget(self.requests,1)
        button(line,"Review request",self.load_pending)
        button(line,"Dismiss",self.dismiss)
        line=row()
        self.actions=QComboBox()
        self.actions.setMinimumContentsLength(20)
        line.addWidget(self.actions,1)
        button(line,"Load example",self.example)
        button(line,"Use selected result",self.selected)
        button(line,"Use JEPA settings",self.jepa)
        self.editor=QPlainTextEdit()
        self.editor.setPlaceholderText("Only the exact settings below can run. Review output fields as well as inputs.")
        layout.addWidget(self.editor,4)
        note("For sweeps, add an alternatives array of exact parameter changes. A field includes nested data. Images, text, routes and weights can contain private information. A $job view binding matches any worker run granted in this session. Never approve unfamiliar paths or network destinations.")
        line=row()
        self.uses=QSpinBox()
        self.uses.setRange(1,1000)
        self.uses.setSuffix(" executions")
        line.addWidget(self.uses)
        self.cancel=QCheckBox("Allow cancel")
        self.resume=QCheckBox("Allow debug steps")
        self.vary=QCheckBox("Vary mask, anchor and groups")
        line.addWidget(self.cancel)
        line.addWidget(self.resume)
        line.addWidget(self.vary)
        self.allow=button(line,"Approve plan",self.approve)
        self.allow.setObjectName("primary")
        self.info=note("Access is off. No background listener.")
        self.log=QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumHeight(115)
        layout.addWidget(self.log,1)
        self.timer=QTimer(self)
        self.timer.timeout.connect(self.tick)
        self.stamp=0
        self.enabled(False)

    def enabled(self,on):
        for widget in (self.end_btn,self.copy,self.config,self.allow):
            widget.setEnabled(on)
        self.start_btn.setEnabled(not on)
        for field in (self.minutes,self.role,self.runs,self.memory,self.downloads):
            field.setEnabled(not on)

    def copy_token(self):
        if self.bridge:
            QApplication.clipboard().setText(self.bridge.token)

    def copy_config(self):
        if self.bridge:
            config={"mcpServers":{"deeptrainer":{"type":"http","url":self.bridge.url,
                                          "headers":{"Authorization":"Bearer "+self.bridge.token}}}}
            QApplication.clipboard().setText(json.dumps(config,indent=2))

    def start(self):
        if self.bridge or not self.window.project.hello or self.window.project.read_only:
            self.info.setText("Open a writable project and wait for the worker.")
            return
        try:
            session=Session(self.window,self.minutes.value()*60,role=self.role.currentText(),
                            runs=self.runs.value(),memory=(self.memory.value()<<20) or None,
                            downloads=self.downloads.value()<<20)
        except ValueError as exc:
            self.info.setText(str(exc)+" Check the project memory limit.")
            return
        try:
            self.bridge=Bridge(session)
        except OSError as exc:
            session.close()
            self.info.setText(str(exc))
            return
        self.url.setText(self.bridge.url)
        self.actions.clear()
        self.actions.addItems(sorted(session.catalog()))
        self.actions.setCurrentText("jepa_analyze" if "jepa_analyze" in session.catalog() else "project_history")
        self.enabled(True)
        self.info.setText("Connected to this project. No actions approved.")
        self.window.mcp_indicator.show()
        self.timer.start(35)
        self.example()

    def stop(self):
        self.timer.stop()
        if self.bridge:
            self.bridge.close()
            self.bridge=None
        self.window.mcp_indicator.hide()
        self.url.clear()
        self.requests.clear()
        self.editor.clear()
        self.actions.clear()
        self.context.clear()
        self.info.setText("Session stopped. All grants revoked.")
        self.enabled(False)

    def draft(self,operation,params,fields):
        self.uses.setValue(1)
        self.cancel.setChecked(False)
        self.resume.setChecked(False)
        self.vary.setChecked(False)
        self.editor.setPlainText(json.dumps(dict(operation=operation,params=params,fields=fields),indent=2,ensure_ascii=False))

    def example(self):
        if self.bridge:
            op=self.actions.currentText()
            entry=self.bridge.session.catalog()[op]
            self.draft(op,entry["example"],entry["output_examples"])

    def selected(self):
        r=self.window.jobs.currentRow()
        if r<0:
            self.info.setText("Select a completed run in Workbench first.")
            return
        jid=self.window.job_ids[r]
        record=self.window.project.jobs[jid]
        if record["state"]!="succeeded":
            self.info.setText("Select a completed run.")
            return
        try:
            data=self.window.project.result(jid)
        except (OSError,ValueError) as exc:
            self.info.setText(str(exc))
            return
        self.draft("examine",dict(job=jid),[])
        self.info.setText("Choose fields by name from "+(", ".join(data)[:450] if isinstance(data,dict) else "value"))

    def jepa(self):
        if self.window.jepa:
            self.draft("jepa_analyze",self.window.jepa.params(),["grid","mean_error","final_rank","temporal"])
        else:
            self.info.setText("Open JEPA Lab and select inputs first.")

    def load_pending(self):
        if self.bridge:
            p=self.bridge.session.pending.get(self.requests.currentData())
            if p:
                self.draft(**p)
                self.info.setText("Untrusted request. Check each input, output and resource limit before approval.")

    def dismiss(self):
        if self.bridge:
            self.bridge.session.pending.pop(self.requests.currentData(),None)

    def approve(self):
        if not self.bridge:
            return
        try:
            plan=json.loads(self.editor.toPlainText())
            if not isinstance(plan,dict) or set(plan)-{"alternatives"}!={"operation","params","fields"}:
                raise ValueError("Use operation, params, fields and optional alternatives.")
            key=self.bridge.session.approve(**plan,count=self.uses.value(),cancel=self.cancel.isChecked(),
                                            resume=self.resume.isChecked(),vary=self.vary.isChecked())
            self.info.setText("Approved "+key[:12]+" for this session.")
            self.editor.clear()
        except (ValueError,TypeError,KeyError,RecursionError) as e:
            self.info.setText("Cannot approve. "+str(e)[:220])

    def tick(self):
        if not self.bridge:
            return
        s=self.bridge.session
        if not s.active():
            self.stop()
            return
        self.bridge.pump()
        if time.monotonic()-self.stamp<.25:
            return
        self.stamp=time.monotonic()
        ids=list(s.pending)
        if ids!=[self.requests.itemData(i) for i in range(self.requests.count())]:
            self.requests.clear()
            for key,p in s.pending.items():
                self.requests.addItem(p["operation"]+" · "+key[:10],key)
        self.window.mcp_indicator.setText(f"MCP active · {len(ids)} pending")
        self.context.setText(f"{int(s.end-time.monotonic())} s left   ·   {s.runs} left · {s.downloads >> 20} MiB")
        summary="\n".join(f"{item['action']}    {item['outcome']}    {item['id'][:12]}" for item in s.audit[-10:])
        if self.log.toPlainText()!=summary:
            self.log.setPlainText(summary)
            self.log.verticalScrollBar().setValue(self.log.verticalScrollBar().maximum())
