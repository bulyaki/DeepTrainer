"""DeepTrainer native desktop. Execution, model reads and heavy analysis stay in the worker."""
import json
from pathlib import Path
import sys
import time

from PySide6.QtCore import QByteArray, QTimer, Qt, QUrl, QStandardPaths
from PySide6.QtGui import QAction, QDesktopServices, QFont, QFontDatabase, QKeySequence, QPalette, QColor
from PySide6.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QDockWidget, QLabel, QTabWidget, QLineEdit, QPushButton, QComboBox, QPlainTextEdit,
    QProgressBar, QFileDialog, QInputDialog, QMessageBox, QListWidget, QToolBar, QSpinBox,
    QScrollArea, QSplitter, QAbstractItemView, QTableWidgetItem, QHeaderView, QSizePolicy, QStackedWidget)

from .canvas import Canvas
from .explorer import Explorer
from .common import VERSION, atomic_json
from .views import Evidence, Matrix, table, populate, pretty
from .workspace import Project, TERMINAL
from .studio import TOOLS, Studio
from .integration_ui import ACTIONS, ModelLab

GROUPS = {"models":"Model library", "graph":"Architecture", "tensors":"Tensor inspector",
          "inference":"Prediction", "profiler":"Performance", "debugger":"Debugger",
          "context":"Attention & context", "interventions":"Interventions",
          "experiments":"Experiments", "comparison":"Comparison", "design":"Designer",
          "migration":"Weight migration", "training":"Training studio", "formats":"Execution profiles",
          "features":"Features", "circuits":"Circuits", "notebook":"Research notebook",
          "insights":"Visual analysis","split":"Split planner","jepa":"JEPA research",
          "cloud":"Embedding cloud","mechanisms":"Causal experiments","device_trace":"Device timeline",
          "jepa_train":"I-JEPA training","video_study":"Video tracking","action_world":"Action planning",
          "library":"Local models", "repositories":"Repository search", "architecture_lab":"3D architecture",
          "frameworks":"Frameworks", "interpret_lab":"Feature interventions", "serving":"Model services",
          "separation":"Functional partitioning", "studies":"Research studies",
          "plugins":"Analysis plugins"}


def style(app):
    app.setStyle("Fusion")
    pal = app.palette()
    for role, color in {"Window":"#151d27", "Base":"#101721", "AlternateBase":"#1d2936",
            "Text":"#e1eaf3", "WindowText":"#d6e1ed", "Button":"#263444", "ButtonText":"#ecf1f7",
            "Highlight":"#22585c", "HighlightedText":"#eeffff", "Mid":"#3b4d5f",
            "Link":"#6bddcb", "PlaceholderText":"#98aec0"}.items():
        pal.setColor(getattr(QPalette.ColorRole,role), QColor(color))
    app.setPalette(pal)
    app.setStyleSheet("""
        QToolBar {background:#101721; spacing:7px; padding:6px; border-bottom:1px solid #314355}
        QToolButton, QPushButton {padding:5px 8px; border-radius:4px; background:#263646; border:1px solid #37495c}
        QToolButton:hover, QPushButton:hover {background:#344c5f}
        QToolButton:checked {background:#193f43;color:#7ef2d7;border:1px solid #3b8275}
        QPushButton:disabled, QToolButton:disabled {color:#8093a5}
        QPushButton#primary {background:#61dbbd; color:#102825; font-weight:650}
        QLabel#brand {font-weight:800; color:#72e1c7; padding:0 12px}
        QDockWidget::title {padding:7px; background:#1c2836; font-weight:600}
        QComboBox,QLineEdit,QSpinBox,QDoubleSpinBox {padding:5px; border-radius:4px; border:1px solid #38495b}
        QTabBar::tab {padding:8px 11px; background:#192430}
        QTabBar::tab:selected {color:#76e4cd; border-bottom:2px solid #60cfba}
        QTabWidget::pane,QTableView,QListView,QPlainTextEdit,QTextBrowser {border:1px solid #2c3b4c}
        QTableView {gridline-color:#29394a}
        QHeaderView::section {padding:5px; background:#223141; border:0}
        QProgressBar {min-height:5px; max-height:5px; background:#243545; border:none}
        QProgressBar::chunk {background:#65d7be}
        QPushButton:focus, QToolButton:focus, QLineEdit:focus, QComboBox:focus, QPlainTextEdit:focus,
        QListView:focus,QTableView:focus {border:1px solid #81ecd8}
    """)


def button(text, callback, layout, primary=False):
    control = QPushButton(text)
    control.clicked.connect(lambda: callback())
    if primary:
        control.setObjectName("primary")
    layout.addWidget(control)
    return control


def label(text, layout):
    control = QLabel(text)
    control.setWordWrap(True)
    control.setTextFormat(Qt.TextFormat.PlainText)
    layout.addWidget(control)
    return control


def combo(name, layout):
    control = QComboBox()
    control.setAccessibleName(name)
    control.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
    control.setMinimumContentsLength(10)
    layout.addWidget(control)
    return control


class Window(QMainWindow):
    def __init__(self, project):
        super().__init__()
        self.info = {}
        self.current = None
        self.project = None
        self.units = "B"
        self.base_font = QApplication.font()
        self.planner = self.fleet = self.host_window = None
        self.jepa = self.observatory = self.research = self.hub = self.lab = None
        self.guide = None
        self.studios = {}
        self.setMinimumSize(740, 520)
        self.resize(1370, 885)
        self.tabs = QTabWidget()
        self.pages = QStackedWidget()
        self.pages.addWidget(self.tabs)
        self.explorer = Explorer()
        self.pages.addWidget(self.explorer)
        self.setCentralWidget(self.pages)
        self.explorer.analyze.connect(self.analyze)
        self.explorer.inspect.connect(self.inspect_stage)
        self.explorer.tensor.connect(self.tensor)
        self.canvas = Canvas()
        self.canvas.tensorSelected.connect(self.tensor)
        self.canvas.submit.connect(self.submit)
        self.tensor_view, self.prediction, self.evidence = Matrix(), Matrix(), Evidence()
        for widget, title in ((self.canvas,"Architecture"),(self.tensor_view,"Tensor"),
                              (self.prediction,"Prediction"),(self.evidence,"Evidence")):
            self.tabs.addTab(widget, title)
        self.library()
        self.controls()
        self.history()
        self.menus()
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.tick)
        self.attach(project)
        self.timer.start(35)

    def visual(self, enabled):
        self.explore_action.setChecked(enabled)
        self.bench_action.setChecked(not enabled)
        if enabled == (self.pages.currentWidget() is self.explorer):
            return
        docks = (self.left,self.right,self.bottom)
        if enabled:
            self.bench_layout = self.saveState()
            for dock in docks:
                dock.hide()
            self.pages.setCurrentWidget(self.explorer)
        else:
            self.pages.setCurrentWidget(self.tabs)
            self.restoreState(self.bench_layout)

    def inspect_stage(self, path):
        self.visual(False)
        self.tabs.setCurrentWidget(self.canvas)
        if path:
            self.canvas.select(path)

    def open_studio(self, op):
        if op not in TOOLS:
            raise ValueError("Choose a research instrument")
        if op not in self.studios:
            self.studios[op] = Studio(self,op)
        dialog = self.studios[op]
        dialog.show()
        dialog.raise_()
        return dialog

    def open_jepa(self, params=None):
        from .jepa_ui import JepaDialog
        if self.jepa is None:
            self.jepa = JepaDialog(self, lambda args:self.submit("jepa_analyze",args), self.cancel_job)
        if params is not None:
            self.jepa.configure(params)
        self.jepa.show()
        self.jepa.raise_()
        return self.jepa

    def open_observatory(self):
        from .observatory import Observatory
        if self.observatory is None:
            self.observatory = Observatory(self.project,self,self.show_job,self.cancel_job)
        self.observatory.show()
        self.observatory.raise_()
        return self.observatory

    def research_environment(self):
        from PySide6.QtCore import QSettings
        import os
        settings = QSettings("DeepTrainer","Research")
        active = os.getenv("DEEPTRAINER_RESEARCH_PYTHON", "Built-in")
        answer = QMessageBox.question(self, "Research environment",
            "Current interpreter   "+active+"\n\nChoose a trusted local Python environment for optional packages? "
            "Choose No to remove the saved preference. Changes apply next time DeepTrainer starts. "
            "The DEEPTRAINER_RESEARCH_PYTHON environment variable takes precedence.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No | QMessageBox.StandardButton.Cancel,
            QMessageBox.StandardButton.Cancel)
        if answer == QMessageBox.StandardButton.Yes:
            path = QFileDialog.getOpenFileName(self,"Choose a trusted Python interpreter", "",
                      "Python (python.exe python python3 python3.*);;All files (*)",
                      options=QFileDialog.Option.DontResolveSymlinks)[0]
            if not path:
                return
            settings.setValue("interpreter",path)
        elif answer == QMessageBox.StandardButton.No:
            settings.remove("interpreter")
        else:
            return
        self.statusBar().showMessage("Research environment updated. Restart DeepTrainer to apply.",10000)

    def open_lab(self, operation="graph_inspect", params=None):
        if self.lab is None:
            self.lab = ModelLab(self)
        self.lab.refresh_history()
        self.lab.configure(operation, params)
        self.lab.show()
        self.lab.raise_()
        return self.lab

    def open_hub(self):
        from .hub_ui import ModelBrowser
        if self.hub is None:
            self.hub = ModelBrowser(self)
        self.hub.show()
        self.hub.raise_()
        self.hub.query.setFocus()
        return self.hub

    def open_guide(self):
        from .onboarding import GettingStarted
        if self.guide is None:
            self.guide = GettingStarted(self)
        self.guide.open()
        return self.guide

    def open_research(self):
        from .research_mcp import ResearchPanel
        if self.research is None:
            self.research = ResearchPanel(self)
        self.research.show()
        self.research.raise_()
        return self.research

    def open_planner(self):
        if self.planner is None:
            from .split_ui import SplitWindow
            self.planner = SplitWindow(self)
            self.planner.submit.connect(self.plan_split)
            self.planner.cancel.connect(lambda:self.cancel_job(self.planner.job_id))
            self.planner.network.connect(self.open_network)
            self.planner.folder.connect(self.folder)
            self.planner.load(self.info)
        self.planner.show()
        self.planner.raise_()

    def plan_split(self,params):
        jid = self.submit("split_model",params)
        if jid:
            self.planner.started(jid)
        else:
            self.planner.hint.setText(self.status.text())

    def open_network(self,manifest=""):
        if self.fleet is None:
            from .fleet_ui import FleetWindow
            self.fleet = FleetWindow(self)
        if manifest:
            self.fleet.set_manifest(manifest)
        self.fleet.show()
        self.fleet.raise_()

    def install_client(self):
        from .installer import InstallerDialog
        modal = InstallerDialog(self)
        modal.exec()
        modal.deleteLater()

    def open_client(self):
        if self.host_window is None:
            from .host_ui import HostWindow
            self.host_window = HostWindow(self)
        self.host_window.show()
        self.host_window.raise_()

    def analyze(self, params):
        jid = self.submit("explore",params)
        if jid:
            self.visual_job = jid
            self.explorer.busy(True)
        else:
            self.explorer.notice(self.status.text())

    def dock(self, title, area):
        dock = QDockWidget(title,self)
        dock.setObjectName(title)
        self.addDockWidget(area,dock)
        body = QWidget()
        layout = QVBoxLayout(body)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        scroll.setWidget(body)
        dock.setWidget(scroll)
        return dock,layout

    def library(self):
        self.left, layout = self.dock("Model",Qt.DockWidgetArea.LeftDockWidgetArea)
        self.left.setMinimumWidth(194)
        self.name = label("Opening model…",layout)
        self.name.setObjectName("brand")
        self.stats = label("",layout)
        self.library_select = combo("Model revisions",layout)
        self.library_select.activated.connect(self.reopen_revision)
        self.filter = QLineEdit()
        self.filter.setPlaceholderText("Find a weight…")
        self.filter.setAccessibleName("Filter weights")
        layout.addWidget(self.filter)
        self.weights = QListWidget()
        self.weights.setAccessibleName("Weights, press Return to inspect")
        self.weights.itemActivated.connect(lambda item:self.tensor(item.text()))
        layout.addWidget(self.weights,1)
        self.filter.textChanged.connect(self.filter_weights)
        button("Inspect tensor",lambda:self.tensor(self.weights.currentItem().text()) if self.weights.currentItem() else None,layout)
        button("3D architecture…", self.open_lab, layout)
        self.source = label("Local only",layout)

    def controls(self):
        self.right, layout = self.dock("Run configuration",Qt.DockWidgetArea.RightDockWidgetArea)
        self.right.setMinimumWidth(263)
        self.group = combo("Workflow",layout)
        self.operation = combo("Operation",layout)
        self.group.currentIndexChanged.connect(self.fill_ops)
        self.operation.currentIndexChanged.connect(self.example)
        self.prompt = QLineEdit()
        self.prompt.setAccessibleName("Prompt text or integer token IDs")
        self.prompt.setPlaceholderText("Token IDs, e.g. 1 3 7")
        self.prompt.returnPressed.connect(self.run)
        layout.addWidget(self.prompt)
        self.help = label("Edit settings below. Each attempt is saved separately.",layout)
        self.editor = QPlainTextEdit()
        self.editor.setAccessibleName("Operation settings, JSON")
        self.editor.setTabChangesFocus(True)
        self.editor.setFont(QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont))
        layout.addWidget(self.editor,1)
        row = QHBoxLayout()
        layout.addLayout(row)
        button("Reset",self.example,row)
        self.launch = button("Run",self.run,row,True)
        self.progress = QProgressBar()
        self.progress.setAccessibleName("Job progress")
        self.progress.setTextVisible(False)
        layout.addWidget(self.progress)
        self.status = label("Connecting to CPU worker…",layout)
        self.step_mode = combo("Step mode",layout)
        self.step_mode.currentTextChanged.connect(lambda: self.update_controls() if self.project else None)
        self.step_mode.addItems(["resume","operation","head","block","token","cursor"])
        self.cursor = QLineEdit()
        self.cursor.setPlaceholderText("Run to hook path")
        self.cursor.setAccessibleName("Cursor hook")
        layout.addWidget(self.cursor)
        row = QHBoxLayout()
        layout.addLayout(row)
        self.resume_btn = button("Continue",self.resume,row)
        self.cancel_btn = button("Cancel",self.cancel,row)

    def history(self):
        self.bottom, layout = self.dock("Run history",Qt.DockWidgetArea.BottomDockWidgetArea)
        self.jobs = table("Run history, press Return to inspect a job")
        self.jobs.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.jobs.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.jobs.setColumnCount(5)
        self.jobs.setHorizontalHeaderLabels(["Started (UTC)", "Operation", "Status", "Attempt", "Result"])
        self.jobs.horizontalHeader().setStretchLastSection(True)
        self.jobs.verticalHeader().hide()
        self.jobs.cellActivated.connect(lambda r,c:self.show_job(self.job_ids[r]))
        layout.addWidget(self.jobs,1)
        actions = QHBoxLayout()
        layout.addLayout(actions)
        for text, callback in (("Inspect",self.show_job),("Use settings",self.use_job),
                               ("Retry",self.retry),("Open output",self.open_output),("Run folder",self.folder),("Cancel queued",self.cancel_job)):
            button(text,lambda f=callback:self.selected(f),actions)
        self.resizeDocks([self.bottom],[182],Qt.Orientation.Vertical)
        self.resizeDocks([self.left,self.right],[235,320],Qt.Orientation.Horizontal)

    def menus(self):
        bar = QToolBar("Workspace actions",self)
        bar.setObjectName("toolbar")
        bar.setMovable(False)
        self.addToolBar(bar)
        brand = QLabel("◈   DeepTrainer")
        brand.setObjectName("brand")
        bar.addWidget(brand)
        file = self.menuBar().addMenu("&Project")
        def action(menu, text, shortcut, callback, tool=False):
            act = QAction(text,self)
            if shortcut:
                act.setShortcut(QKeySequence(shortcut))
            act.triggered.connect(lambda:callback())
            menu.addAction(act)
            if tool:
                bar.addAction(act)
            return act
        action(file,"New project…","Ctrl+N",lambda:self.choose(True))
        view = self.menuBar().addMenu("&View")
        self.explore_action = action(view,"Explore","Ctrl+E",lambda:self.visual(True),True)
        self.bench_action = action(view,"Workbench","Ctrl+B",lambda:self.visual(False),True)
        for item in (self.explore_action,self.bench_action):
            item.setCheckable(True)
        research = self.menuBar().addMenu("&Research")
        action(research,"Model Lab","Ctrl+Shift+L",self.open_lab,True)
        action(research,"JEPA Lab","Ctrl+Shift+J",self.open_jepa,True)
        action(research,"Run Observatory","Ctrl+Shift+O",self.open_observatory,True)
        research.addSeparator()
        for op,(title,_) in TOOLS.items():
            action(research,title,None,lambda key=op:self.open_studio(key))
        research.addSeparator()
        from .store import store_profile
        if not store_profile():
            action(research,"Research environment…",None,self.research_environment)
        action(research,"Plot a saved result…",None,lambda:self.safe(self.plot_result))
        action(research,"MCP access…",None,self.open_research)
        bar.addSeparator()
        action(file,"Open project…","Ctrl+O",lambda:self.choose(False),True)
        action(file,"Browse Hugging Face…",None,self.open_hub)
        action(file,"Import model…","Ctrl+I",self.browse_model,True)
        action(file,"Import model folder…",None,lambda:self.browse_model(directory=True))
        action(file,"TINY","Ctrl+T",lambda:self.submit("import_model",{"model":""}),True)
        network = self.menuBar().addMenu("&Network")
        action(network,"Split model…","Ctrl+Shift+S",self.open_planner,True)
        action(network,"Network inference…","Ctrl+Shift+N",self.open_network,True)
        action(network,"Host on this computer…",None,self.open_client)
        if not store_profile():
            action(network,"Install or update client…",None,self.install_client)
        bar.addSeparator()
        action(file,"Relink model…",None,lambda:self.browse_model(True))
        action(file,"Relink model folder…",None,lambda:self.browse_model(True,directory=True))
        action(file,"Budgets…",None,self.budgets)
        action(file,"Restore previous project settings",None,lambda:self.safe(self.project.restore_previous))
        action(file,"Preview diagnostics…",None,self.diagnostics)
        action(file,"Clear derived cache",None,lambda:self.safe(self.project.clear_cache))
        action(file,"Close","Ctrl+W",self.close)
        run = self.menuBar().addMenu("&Run")
        for text, key, op in (("Predict","Ctrl+1","infer"),("Debug","Ctrl+2","debug"),
                              ("CHANNEL","Ctrl+3","channel"),("Profile","Ctrl+4","profile")):
            action(run,text,key,lambda op=op:self.configure(op),True)
        action(run,"Run settings","Ctrl+Return",lambda:self.explorer.request()
               if self.pages.currentWidget() is self.explorer else self.run())
        action(run,"Continue","F5",self.resume)
        action(run,"Stop","Ctrl+.",self.cancel)
        action(run,"Reconnect worker",None,lambda:self.safe(self.project.start))
        for dock in (self.left,self.right,self.bottom):
            view.addAction(dock.toggleViewAction())
            dock.toggleViewAction().triggered.connect(lambda checked,d=dock: self.open_dock(d,checked))
        action(view,"Toggle bytes / MiB",None,self.toggle_units)
        action(view,"Save view…","Ctrl+S",self.save_as)
        self.view_menu = view.addMenu("Restore view")
        for scale in (1,1.25,1.5,2):
            action(view,f"Text {round(scale*100)}%",None,lambda s=scale:self.scale(s))
        action(self.menuBar().addMenu("&Help"), "Getting started…", None, self.open_guide)
        self.connection = QLabel("Offline")
        self.mcp_indicator = QPushButton("MCP active")
        self.mcp_indicator.clicked.connect(self.open_research)
        self.statusBar().addPermanentWidget(self.mcp_indicator)
        self.mcp_indicator.hide()
        self.statusBar().addPermanentWidget(self.connection)

    def open_dock(self,dock,checked):
        if checked and self.pages.currentWidget() is self.explorer:
            self.visual(False)
            dock.show()

    def safe(self, fn, *args):
        try:
            return fn(*args)
        except (ValueError,TypeError,KeyError,RuntimeError,OSError,IndexError) as exc:
            self.status.setText(str(exc)[:400])
            self.statusBar().showMessage(str(exc),12000)
            return None

    def attach(self, p):
        if self.project and self.project is not p:
            self.detach()
        self.project = p
        if self.planner:
            self.planner.load({})
            self.planner.hide()
        self.visual(False)
        self.visual_job = None
        self.explorer.load({})
        self.explorer.busy(False)
        self.setWindowTitle(f"{p.manifest.get('title','Project')}   —   DeepTrainer  {VERSION}")
        self.info = {}
        self.requested = "infer"
        self.epoch = self.current = self.last_trace = None
        self.units = "B"
        self.seen = {key:job["state"] for key,job in p.jobs.items()}
        self.job_ids = []
        self.jobs.setRowCount(0)
        self.library_select.clear()
        self.weights.clear()
        self.group.clear()
        self.editor.clear()
        self.canvas.saved.clear()
        self.canvas.revision = None
        self.canvas.load_model({"revision":"empty","config":{},"tensors":{}})
        self.name.setText("No model")
        self.stats.clear()
        self.evidence.setProperty("job",None)
        self.evidence.show_data("Project opened",p.diagnostics())
        for matrix in (self.tensor_view,self.prediction):
            matrix.setProperty("job",None)
            matrix.rows = []
            matrix.grid.clear()
            matrix.stack.setCurrentWidget(matrix.grid)
            matrix.title.setText("No selection")
            matrix.summary.clear()
        for job in p.jobs.values():
            self.update_job(job)
            if job["state"] == "succeeded":
                self.remember(job)
        self.refresh_views()
        if "Autosave" in p.views:
            self.restore("Autosave")
        elif self.library_select.count():
            self.reopen_revision(self.library_select.count()-1)
        if "explore" not in p.views.get("Autosave",{}):
            self.visual(True)
        self.launch.setEnabled(False)
        self.status.setText("Connecting to CPU worker…")
        if p.read_only:
            self.status.setText(p.reason)
            self.connection.setText("Read only")
        else:
            p.start()
            if not self.info:
                self.submit("import_model",{"model":""})
        self.update_controls()

    def detach(self):
        if self.research:
            self.research.stop()
        for dialog in self.studios.values():
            dialog.close()
            dialog.deleteLater()
        self.studios.clear()
        for key in ("jepa","observatory","research","hub","lab","guide"):
            dialog = getattr(self,key)
            if dialog:
                dialog.close()
                dialog.deleteLater()
                setattr(self,key,None)
        if not self.project.read_only:
            self.safe(self.store,"Autosave")
        self.project.close()

    def closeEvent(self, event):
        for window in (self.fleet,self.host_window,self.planner):
            if window:
                window.close()
        self.timer.stop()
        self.detach()
        event.accept()

    def choose(self, create):
        path = QFileDialog.getExistingDirectory(self,"Choose empty project folder" if create else "Open project")
        if path:
            p = self.safe(Project.create,path,Path(path).name) if create else self.safe(Project.open,path)
            if p:
                self.attach(p)

    def browse_model(self, relink=False, *, directory=False):
        if directory:
            path = QFileDialog.getExistingDirectory(self,"Choose local SafeTensors folder")
        else:
            path, _ = QFileDialog.getOpenFileName(
                self, "Choose a SafeTensors file or shard index", "",
                "SafeTensors (*.safetensors *.safetensors.index.json);;All files (*)")
        if not path:
            return
        if relink:
            return self.submit("relink_model",{"model":path,"revision":self.info.get("revision")})
        # JEPA Lab opens a checkpoint directory. Never substitute a sibling
        # checkpoint for an explicitly selected standalone file.
        if directory or Path(path).name in ("model.safetensors","model.safetensors.index.json"):
            folder = Path(path) if directory else Path(path).parent
            config = folder/"config.json"
            try:
                if not config.is_symlink() and config.stat().st_size <= (1<<20):
                    family = json.loads(config.read_bytes()).get("model_type")
                    if family in ("ijepa","vjepa2"):
                        return self.safe(self.open_jepa,dict(family=family,checkpoint=str(folder)))
            except (OSError,ValueError,AttributeError):
                pass
        return self.submit("import_model",{"model":path})

    def budgets(self):
        changes = {}
        for field in ("memory","disk"):
            number, ok = QInputDialog.getInt(self,"Project budgets",f"{field.title()} limit in KiB",
                min(2147483647, self.project.manifest[field]//1024),1,2147483647)
            if not ok:
                return
            changes[field] = number*1024
        self.safe(lambda:self.project.save(**changes))

    def diagnostics(self):
        data = self.project.diagnostics()
        if QMessageBox.question(self,"Save redacted diagnostics?",pretty(data)) == QMessageBox.StandardButton.Yes:
            path,_ = QFileDialog.getSaveFileName(self,"Save diagnostics","diagnostics.json")
            if path:
                self.safe(atomic_json,path,data)

    def scale(self, factor):
        font = QFont(self.base_font)
        font.setPointSizeF(font.pointSizeF()*factor)
        QApplication.setFont(font)
        self.editor.setFont(font)

    def toggle_units(self):
        self.units = "B" if self.units=="MiB" else "MiB"
        self.set_stats()

    def store(self, name):
        visual = self.pages.currentWidget() is self.explorer
        layout = self.bench_layout if visual else self.saveState()
        exp = self.explorer
        self.project.save_view(name, {"layout":bytes(layout.toBase64()).decode(),
            "explore":visual, "analysis":exp.jid, "mode":exp.mode,
            "stage":exp.stage.currentIndex(), "head":exp.head.currentIndex(), "pos":exp.position.currentIndex(),
            "focused":exp.focus.isChecked(),"layer":exp.layer.currentIndex(),
            "tab":self.tabs.currentIndex(), "model":self.current, "document":self.tabs.currentWidget().property("job"), "units":self.units,
            "canvas":self.canvas.save_view(), "operation":self.operation.currentData(),
            "tensor":self.weights.currentItem().text() if self.weights.currentItem() else None})
        self.refresh_views()

    def save_as(self):
        name, ok = QInputDialog.getText(self,"Save workspace","View name")
        if ok and name.strip():
            self.safe(self.store,name.strip())

    def refresh_views(self):
        self.view_menu.clear()
        for index,name in enumerate(self.project.views):
            action = self.view_menu.addAction(name)
            if index < 9:
                action.setShortcut(f"Ctrl+Alt+{index+1}")
            action.triggered.connect(lambda checked=False,n=name:self.restore(n))

    def restore(self, name):
        view = self.project.views[name]
        self.visual(False)
        self.restoreState(QByteArray.fromBase64(view["layout"].encode()))
        for dock in (self.left,self.right,self.bottom):
            if dock.isFloating() and not any(s.availableGeometry().intersects(dock.frameGeometry())
                                              for s in QApplication.screens()):
                dock.setFloating(False)
        self.units = view["units"]
        if view["model"] in self.project.jobs:
            self.load_revision(view["model"])
            self.canvas.restore_view(view["canvas"])
            if view.get("tensor"):
                items = self.weights.findItems(view["tensor"],Qt.MatchFlag.MatchExactly)
                if items:
                    self.weights.setCurrentItem(items[0])
        document = view.get("document")
        if document in self.project.jobs and self.project.jobs[document]["operation"] not in ("import_model", "relink_model", "create_tiny"):
            self.show_job(document)
        self.tabs.setCurrentIndex(view["tab"])
        self.requested = view["operation"] or "infer"
        if self.project.hello:
            self.configure(self.requested)
        if view.get("explore"):
            exp = self.explorer
            job = self.project.jobs.get(view.get("analysis"))
            if job and job["state"]=="succeeded" and job["operation"]=="explore":
                exp.measured(job)
            for box,key in ((exp.layer,"layer"),(exp.stage,"stage"),(exp.head,"head"),(exp.position,"pos")):
                if 0 <= view.get(key,-1) < box.count():
                    box.setCurrentIndex(view[key])
            exp.focus.setChecked(view.get("focused",False))
            exp.zoom_points()
            if exp.data and view.get("mode") in exp.modes:
                exp.switch(exp.modes.index(view["mode"]))
            self.visual(True)
        else:
            self.visual(False)

    def remember(self, job):
        result = job["result"] or {}
        if job["operation"] in ("create_tiny","import_model","relink_model") and "revision" in result:
            rev = result["revision"]
            title = (result["config"].get("family") or "").upper() or Path(result.get("model","")).name or "Unknown"
            self.library_select.addItem(f"{title}   {rev[:8]}",job["id"])
        if "trace" in result and isinstance(result["trace"],dict):
            self.last_trace = job["id"]

    def reopen_revision(self, i):
        if i >= 0:
            self.load_revision(self.library_select.itemData(i))

    def load_revision(self, jid):
        self.current = jid
        info = dict(self.project.jobs[jid]["result"])
        if info.get("owned") == "TINY":
            info["model"] = str(self.project.work(jid)/"TINY")
        info["model"] = self.project.manifest.get("external",{}).get(info["revision"],info.get("model",""))
        self.info = info
        self.library_select.setCurrentIndex(self.library_select.findData(jid))
        self.canvas.load_model(info)
        self.explorer.load(info)
        if self.planner:
            self.planner.load(info)
        self.explorer.busy(self.visual_job is not None)
        self.weights.clear()
        self.weights.addItems(sorted(info["tensors"]))
        self.filter.clear()
        self.weights.setCurrentRow(0)
        self.name.setText(info["config"].get("family","Unmapped").upper()+"   ·   "+info["revision"][:8])
        self.set_stats()
        self.source.setText(" · ".join(k for k,v in info["capabilities"].items() if v)
                            if info["capabilities"]["run"] else "Tensor inspection only")
        self.source.setToolTip("\n".join(info["diagnostics"]))
        self.example()

    def set_stats(self):
        if self.info:
            size = self.info["bytes"]
            total = f"{size:,} B" if self.units=="B" else f"{size/2**20:.4g} MiB"
            self.stats.setText(f"{self.info['parameters']:,} parameters\n{len(self.info['tensors'])} tensors  ·  {total}")

    def filter_weights(self, text):
        for i in range(self.weights.count()):
            item = self.weights.item(i)
            item.setHidden(text.casefold() not in item.text().casefold())

    def fill_ops(self):
        self.operation.clear()
        if not self.project or not self.project.hello:
            return
        for op,group in self.project.hello["groups"].items():
            if group == self.group.currentData():
                self.operation.addItem(op.replace("_"," ").capitalize(),op)

    def configure(self, op, background=False):
        if not background:
            self.visual(False)
        if op == "profile":
            op = "profile_forward"
        hello = self.project.hello
        if not hello or op not in hello["groups"]:
            self.status.setText("Unavailable on this worker. Check the connection and profile.")
            return
        self.group.setCurrentIndex(self.group.findData(hello["groups"][op]))
        self.operation.setCurrentIndex(self.operation.findData(op))
        self.example()
        if background:
            return
        self.right.show()
        self.right.raise_()
        (self.prompt if self.prompt.isVisible() else self.editor).setFocus()

    def example(self):
        op = self.operation.currentData()
        if not op or not self.project.hello:
            return
        params = dict(self.project.hello["examples"][op])
        model = self.info.get("model","")
        if "model" in params and isinstance(params["model"], str) and op not in ("import_model","relink_model","action_world","serving_generate","framework_diffuse"):
            params["model"] = model
        if op in ("replay","fork_trace") and self.last_trace:
            record = self.project.jobs[self.last_trace]["result"]["trace"]
            params.update(trace=str(self.project.work(self.last_trace)/"trace.json"),sha256=record["sha256"])
        previous = {"replay_experiment":"experiment", "replay_circuit":"export_circuit",
                    "replay_report":"export_report", "publish_adapter":"train"}
        if op in previous:
            for job in reversed(self.project.jobs.values()):
                if job["operation"] != previous[op] or job["state"] != "succeeded":
                    continue
                root = self.project.work(job["id"])
                result = job["result"]
                if op=="replay_experiment":
                    params["bundle"] = str(root)
                elif op=="replay_circuit":
                    params.update(handle=str(root/result["handle"]),expected_sha256=result["sha256"])
                elif op=="replay_report":
                    params["package_path"] = str(root/result["relative_package_dir"])
                elif result.get("adapter"):
                    params.update(adapter=str(root/result["adapter"]),model=job["params"].get("model",""))
                else:
                    continue
                break
        if op == "context_retention_study" and self.info.get("capabilities",{}).get("text"):
            params["model"] = model
        if op == "relink_model":
            params["revision"] = self.info.get("revision","")
        if op=="explore" and self.info.get("capabilities",{}).get("text"):
            params.pop("ids",None)
            params["text"] = self.explorer.prompt.text()
        if op=="split_model" and self.info.get("capabilities",{}).get("text"):
            from .split import TEXT_CALIBRATION,TEXT_VALIDATION
            params.update(calibration=TEXT_CALIBRATION,validation=TEXT_VALIDATION)
        if op in ("infer","debug") and self.info.get("capabilities",{}).get("text"):
            from .common import fixture
            params.pop("ids",None)
            params.update(text=fixture("CHANNEL")[0]["text"], candidates=[" 3"," 7"])
        if op == "channel" and not self.info.get("capabilities",{}).get("text"):
            self.help.setText("Import a local Pythia checkpoint with its tokenizer to compare CHANNEL.")
        elif op == "debug":
            self.help.setText("Break at the selected hook. Choose a step mode below to continue.")
        elif op in ("infer","debug","channel","train") and self.info and not self.info["capabilities"].get("run"):
            self.help.setText("Inspection only. "+" ".join(self.info["diagnostics"]))
        else:
            self.help.setText("Edit parameters below. Run creates a new, local record.")
        self.set_params(op,params)

    def set_params(self, op, params):
        params = dict(params)
        self.prompt.setVisible(op in ("infer","debug"))
        if op in ("infer","debug"):
            self.text_mode = "text" in params
            self.prompt.setPlaceholderText("Enter text" if self.text_mode else "Token IDs separated by spaces")
            self.prompt.setText(params.pop("text") if self.text_mode else " ".join(map(str,params.pop("ids",[]))))
        self.editor.setPlainText(pretty(params))

    def run(self):
        def dispatch():
            op = self.operation.currentData()
            params = json.loads(self.editor.toPlainText())
            if not isinstance(params, dict):
                raise ValueError("Settings must be a JSON object")
            if op in ("infer","debug"):
                if self.text_mode:
                    params["text"] = self.prompt.text()
                else:
                    params["ids"] = [int(x) for x in self.prompt.text().replace(","," ").split()]
            return self.submit(op,params)
        return self.safe(dispatch)

    def tensor(self, name):
        if name not in self.info.get("tensors",{}):
            self.status.setText("Unresolved tensor reference for current revision")
            return
        matches = self.weights.findItems(name,Qt.MatchFlag.MatchExactly)
        if matches:
            self.weights.setCurrentItem(matches[0])
        params = {"model":self.info.get("model",""),"name":name,"revision":self.info["revision"]}
        self.configure("tensor_slice")
        self.set_params("tensor_slice",params)
        return self.submit("tensor_slice",params)

    def submit(self, op, params):
        if not op:
            return
        params = dict(params)
        bound = self.info and params.get("model") == self.info.get("model","")
        if bound and op in ("infer","debug","channel","tensor_slice","tensor_export","tensor_svd","explore","split_model","attribution","hypothesis_search","cloud","device_trace"):
            params.setdefault("revision",self.info["revision"])
        if bound and op in ("infer","debug","channel","train","preview_training","split_model"):
            cap = {"split_model":"partition","debug":"hooks","channel":"text","train":"train","preview_training":"train"}.get(op,"run")
            flags = self.info["capabilities"]
            legacy = cap=="partition" and flags.get("run") and self.info.get("config",{}).get("layers",0)>=2
            if not flags.get(cap, legacy):
                self.status.setText(f"Unsupported {op} for this model. "+" ".join(self.info["diagnostics"]))
                return
        jid = self.safe(self.project.submit,op,params)
        if jid:
            if op in ("import_model","relink_model") and self.pages.currentWidget() is self.explorer:
                self.explorer.notice("Checking model files…")
            self.update_job(self.project.jobs[jid])
            self.jobs.selectRow(0)
            self.status.setText(f"Queued   ·   {op}")
            self.progress.setRange(0,0)
        return jid

    def plot_result(self):
        from .figures import from_result, paths
        records = [j for j in reversed(list(self.project.jobs.values())) if j["state"]=="succeeded"]
        if not records:
            raise ValueError("Complete a job first")
        choices = [f"{j['created']}   {j['operation']}   {j['id']}" for j in records]
        source,ok = QInputDialog.getItem(self,"Plot a saved result","Completed job",choices,0,False)
        if not ok:
            return
        jid = records[choices.index(source)]["id"]
        available = paths(self.project.result(jid))
        if not available:
            raise ValueError("No numeric series with 4–1024 rows. Open the job to inspect its native view.")
        key,ok = QInputDialog.getItem(self,"Plot a saved result","Numeric series or matrix",list(available),0,False)
        if ok:
            field,path = available[key]
            params = from_result(self.project,jid,field,path,{})
            self.open_studio("cloud").configure(params)

    def selected(self, callback):
        row = self.jobs.currentRow()
        if row >= 0:
            self.safe(callback,self.job_ids[row])

    def open_output(self, jid):
        job = self.project.jobs[jid]
        root = self.project.work(jid)
        result = job["result"] or {}
        if job["operation"] in ("train","export_variant","publish_adapter"):
            name = result.get("bundle",result.get("revision"))
            if name in ("variant","revision"):
                self.submit("import_model",{"model":str(root/name)})
                return
        if job["operation"] in ("experiment","export_circuit","export_report"):
            self.configure({"experiment":"replay_experiment","export_circuit":"replay_circuit",
                            "export_report":"replay_report"}[job["operation"]])
            if job["operation"]=="experiment":
                params = {"bundle":str(root)}
            elif job["operation"]=="export_circuit":
                params = {"handle":str(root/result["handle"]), "expected_sha256":result["sha256"]}
            else:
                params = {"package_path":str(root/result["relative_package_dir"])}
            self.set_params(self.operation.currentData(), params)
            return
        if (root/"trace.json").is_file():
            self.configure("replay")
            self.set_params("replay",{"trace":str(root/"trace.json"),"frame":-1,
                                      "sha256":result.get("trace",{}).get("sha256")})
            return
        self.show_job(jid)

    def folder(self, jid):
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.project.work(jid).parent)))

    def use_job(self, jid):
        job = self.project.jobs[jid]
        self.configure(job["operation"])
        self.set_params(job["operation"],job["params"])

    def retry(self, jid):
        job_id = self.project.retry(jid)
        self.update_job(self.project.jobs[job_id])

    def resume(self):
        jid = self.project.active
        if jid:
            mode = self.step_mode.currentText()
            if mode == "cursor":
                mode += ":"+self.cursor.text()
            self.safe(self.project.resume,jid,mode)

    def cancel(self):
        if self.project.active:
            self.cancel_job(self.project.active)

    def cancel_job(self, jid):
        self.safe(self.project.cancel,jid)

    def update_controls(self):
        p = self.project
        paused = bool(p.active and p.jobs[p.active]["state"]=="paused")
        self.resume_btn.setEnabled(paused)
        self.step_mode.setEnabled(paused)
        self.cancel_btn.setEnabled(bool(p.active))
        self.cursor.setVisible(paused and self.step_mode.currentText()=="cursor")

    def update_job(self, job):
        jid = job["id"]
        if jid not in self.job_ids:
            self.job_ids.insert(0,jid)
            self.jobs.insertRow(0)
        row = self.job_ids.index(jid)
        summary = job.get("error") or (job["digest"][:12] if job["state"] == "succeeded" else job.get("message",""))
        for col,value in enumerate((job["created"][11:19],job["operation"],job["state"],job["attempt"][:10],summary)):
            item = QTableWidgetItem(value)
            item.setToolTip(value)
            self.jobs.setItem(row,col,item)
        self.jobs.setColumnWidth(1,160)

    def show_job(self, jid, auto=False):
        job = self.project.jobs[jid]
        op = job["operation"]
        result = job.get("result") or {}
        state = job["state"]
        if op in ACTIONS and state in TERMINAL:
            if self.lab and self.lab.jid==jid:
                self.lab.update_job(job)
            elif not auto and state=="succeeded":
                self.safe(lambda:self.open_lab(op).display(jid))
            if state=="succeeded":
                result = {k:v for k,v in result.items() if not isinstance(v,(list,dict))}
                result["figure"] = ACTIONS[op][0]
        if op in TOOLS and state in TERMINAL:
            dialog = self.studios.get(op)
            mine = bool(dialog and dialog.jid==jid)
            if mine:
                dialog.update_job(job)
            if state=="succeeded":
                if mine or not auto or not (dialog and dialog.jid):
                    self.safe(lambda:self.open_studio(op).display(jid))
                result = {k:v for k,v in result.items() if not isinstance(v,(dict,list))}
                result["figure"] = TOOLS[op][0]
        if op == "jepa_analyze" and state in TERMINAL:
            owned = self.jepa and self.jepa.jid == jid
            if owned:
                self.jepa.update_job(dict(job,result=None))
            if state=="succeeded" and (owned or not auto or not self.jepa or not self.jepa.jid):
                def render():
                    data = result if "layers" in result else self.project.result(jid)
                    lab = self.open_jepa(job["params"])
                    lab.display(data)
                    lab.displayed_job = jid
                self.safe(render)
            if "layers" in result:
                result = {k:v for k,v in result.items() if k not in ("frames","layers","cka")}
        if op=="split_model" and state in TERMINAL:
            revision = result.get("revision",job["params"].get("revision"))
            if revision and revision!=self.info.get("revision"):
                self.statusBar().showMessage("Select the original model revision to view this split.",8000)
                return
            if not auto or not self.planner:
                self.open_planner()
            if not auto or self.planner.job_id in (None,jid) or self.planner.controls.isEnabled():
                self.planner.finish(job,self.project.work(jid))
        elif op=="explore":
            mine = jid == self.visual_job
            if mine:
                self.visual_job = None
                self.explorer.busy(False)
            if state=="succeeded" and result.get("revision")==self.info.get("revision"):
                self.explorer.measured(job)
                if not auto or not mine:
                    self.visual(True)
            elif mine:
                self.explorer.notice(job.get("error") or ("Model changed. Select the original revision to reopen this run."
                                     if state=="succeeded" else state.capitalize()))
            elif not auto and state=="succeeded":
                self.statusBar().showMessage("Select the matching model revision to reopen this analysis.",8000)
                return
        elif state in ("cancelled","failed","interrupted") and self.pages.currentWidget() is self.explorer:
            self.explorer.notice(job.get("error") or state.capitalize())
        if state == "paused":
            result = job["frame"]
        if state in ("cancelled","failed","interrupted"):
            result = {"error":job["error"], "events":job["events"], "partial":"Check the attempt folder for committed frames and ledger."}
        self.evidence.show_data(f"{op}  /  {state}  /  {job['attempt'][:10]}",result)
        target = self.evidence
        if state == "succeeded":
            if op in ("import_model","create_tiny","relink_model") and result.get("revision"):
                self.load_revision(jid)
                if not self.info["capabilities"]["run"]:
                    self.visual(False)
                    self.left.show()
                    self.status.setText("Imported for inspection. Select a weight and choose Inspect tensor.")
                target = self.canvas
            elif op == "tensor_slice" and result.get("values"):
                if auto and job["params"].get("revision",self.info.get("revision")) != self.info.get("revision"):
                    return
                def offset(axis):
                    value = job["params"].get(axis,0)
                    return value[0] if isinstance(value,list) else value or 0
                self.tensor_view.load(f"{result['name']}  ·  {result['shape']}  ·  {result['dtype']}  ·  {result['revision'][:8]}",
                                      result["values"],offset("row"),offset("column"))
                target = self.tensor_view
            elif op in ("infer","debug","fork_trace") and result.get("logits"):
                spec = result["spec"]
                ids = result["generated"] or [result["steps"][0]["id"]]
                self.prediction.load(f"Prefill logits   ·   query {len(spec['ids'])-1} → token {ids[0]}   ·   generated {result['generated']}",
                                     result["logits"])
                target = self.prediction
            elif op == "timeline":
                populate(self.evidence.summary,["Checkpoint","Score","Selected","Status"],
                         [(pt.get(result["coordinate"]),pt.get("score"),
                           "Selected" if pt.get(result["coordinate"])==result["selected"] else "",
                           "Missing" if pt.get("score") is None else "Observed") for pt in result["points"]])
            elif op == "channel":
                populate(self.evidence.summary,["Prompt","IDs","3 − 7 margin","Metric"],
                         [(item["id"],item["ids"],item["margin"],item["metric"]) for item in result["observations"]])
            elif op == "replay" and isinstance(result.get("preview"),list):
                preview = result["preview"]
                while preview and isinstance(preview[0],list) and isinstance(preview[0][0],list):
                    preview = preview[0]
                self.tensor_view.load("Recorded frame  ·  "+result["frame"]["hook"],preview)
                target = self.tensor_view
        target.setProperty("job",jid)
        self.evidence.setProperty("job",jid)
        self.tabs.setCurrentWidget(target)

    def tick(self):
        self.safe(self.refresh)

    def refresh(self):
        p = self.project
        p.poll()
        if p.hello and self.epoch != p.hello["epoch"]:
            self.epoch = p.hello["epoch"]
            self.group.clear()
            for key, title in GROUPS.items():
                if key in p.hello["groups"].values():
                    self.group.addItem(title,key)
            self.launch.setEnabled(True)
            self.configure(getattr(self,"requested","infer"),background=True)
            self.connection.setText(f"Local CPU   ·   {len(p.hello['groups'])} operations   ·   Assistants off")
            self.connection.setToolTip(pretty(p.hello["unavailable"]))
            self.status.setText("Ready")
        if self.epoch and not p.worker:
            self.connection.setText("Disconnected   ·   Retry or reconnect")
            self.epoch = None
            self.status.setText(p.reason)
        for jid,job in p.jobs.items():
            state = job["state"]
            if state == self.seen.get(jid):
                continue
            self.seen[jid] = state
            self.update_job(job)
            if state in TERMINAL or state=="paused":
                self.progress.setRange(0,100)
                self.progress.setValue(100 if state=="succeeded" else 0)
                self.status.setText(job.get("error") or f"{state.capitalize()}   ·   {job['operation']}")
                if state=="succeeded":
                    self.remember(job)
                self.show_job(jid,True)
        if p.active:
            job = p.jobs[p.active]
            if self.lab and job["id"]==self.lab.jid:
                self.lab.update_job(job)
            if job["operation"] in self.studios:
                self.studios[job["operation"]].update_job(job)
            if self.jepa and job["id"] == self.jepa.jid:
                self.jepa.update_job(job)
            if job["state"] == "running":
                self.status.setText(job.get("message","Running "+job["operation"]))
                if self.planner and self.planner.job_id==job["id"]:
                    self.planner.hint.setText(self.status.text())
                if "fraction" in job:
                    self.progress.setRange(0,100)
                    self.progress.setValue(int(100*job["fraction"]))
        self.update_controls()


def main():
    app = QApplication(sys.argv)
    app.setApplicationName("DeepTrainer")
    app.setApplicationVersion(VERSION)
    style(app)
    if "--client" in sys.argv[1:]:
        from .host_ui import HostWindow
        client = HostWindow()
        client.show()
        return app.exec()
    base = Path(QStandardPaths.writableLocation(QStandardPaths.StandardLocation.AppLocalDataLocation))
    if len(sys.argv) >= 3 and sys.argv[1] == "--verify":
        from .qualification import exercise
        return exercise(app, Path(sys.argv[2]), sys.argv[3] if len(sys.argv)>3 else None)
    from PySide6.QtCore import QSettings
    import os
    preferred = QSettings("DeepTrainer","Research").value("interpreter","",type=str)
    if preferred:
        os.environ.setdefault("DEEPTRAINER_RESEARCH_PYTHON",preferred)
    path = Path(sys.argv[1]) if len(sys.argv)>1 and not sys.argv[1].startswith("-") else base/"Research.deeptrainer"
    try:
        project = Project.open(path) if (path/"project.json").exists() else Project.create(path,path.stem)
    except (OSError,ValueError,KeyError) as exc:
        QMessageBox.critical(None,"Could not open project",str(exc))
        return 1
    window = Window(project)
    window.show()
    if path == base/"Research.deeptrainer":
        from .onboarding import welcome
        welcome(window, QSettings("DeepTrainer", "Research"))
    return app.exec()
