"""First-run routes into the existing local importer, explorer and reviewed Hub transfer."""
from PySide6.QtCore import QTimer, Qt
from PySide6.QtWidgets import QDialog, QGridLayout, QLabel, QPushButton

PYTHIA = dict(repo="EleutherAI/pythia-70m",
              revision="de3e4e2d6cbb3b1a51f90fe153ea51fcd8c7c852",
              entry="model.safetensors", authenticated=False)


def welcome(window, settings):
    if window.project.read_only or settings.value("guide/seen", False, type=bool):
        return
    window.open_guide()
    settings.setValue("guide/seen", True)


class GettingStarted(QDialog):
    def __init__(self, window):
        super().__init__(window)
        self.workspace = window
        self.setWindowTitle("Getting started with DeepTrainer")
        self.resize(650, 420)
        grid = QGridLayout(self)
        grid.setContentsMargins(24, 22, 24, 20)
        grid.setColumnStretch(0, 1)
        grid.setHorizontalSpacing(20)
        grid.setVerticalSpacing(12)

        def section(row, title, explanation, caption, fn):
            heading = QLabel(title)
            heading.setStyleSheet("font-weight:650; color:#72e1c7")
            grid.addWidget(heading, row, 0)
            note = QLabel(explanation)
            note.setWordWrap(True)
            note.setOpenExternalLinks(True)
            grid.addWidget(note, row + 1, 0)
            button = QPushButton(caption)
            button.setAutoDefault(False)
            button.clicked.connect(fn)
            grid.addWidget(button, row, 1, 2, 1)
            return button

        heading = QLabel("Choose a model to explore")
        heading.setStyleSheet("font-size:21px; font-weight:650")
        grid.addWidget(heading, 0, 0, 1, 2)
        self.tiny = section(1, "TINY  ·  Built in",
            "This two-layer teaching model has 1,448 parameters. It uses numbers from 0 to 15 as tokens. "
            "Choose Analyze prompt, then Attention to see how much weight each position gives earlier tokens.",
            "Explore TINY", self.explore)
        self.tiny.setObjectName("primary")
        self.local = section(3, "Your checkpoint  ·  Offline",
            "Select a SafeTensors file or a shard index. You can inspect the weights even if "
            "DeepTrainer cannot run the model.",
            "Import file…", self.browse)
        self.sample = section(5, "Pythia-70M  ·  Optional sample",
            'Check the <a href="https://huggingface.co/EleutherAI/pythia-70m">model card</a> '
            'for terms before using this trained text model (about 284 MB). In Model Lab, Run '
            'requests file details from Hugging Face. Choose Review transfer and Run to download.',
            "Prepare sample…", self.prepare)
        self.status = QLabel()
        self.status.setTextFormat(Qt.TextFormat.PlainText)
        self.status.setWordWrap(True)
        grid.addWidget(self.status, 7, 0)
        dismiss = QPushButton("Close")
        dismiss.clicked.connect(self.reject)
        grid.addWidget(dismiss, 7, 1)
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.availability)

    def showEvent(self, event):
        super().showEvent(event)
        self.availability()
        self.timer.start(250)

    def hideEvent(self, event):
        self.timer.stop()
        super().hideEvent(event)

    def availability(self):
        project = self.workspace.project
        operations = (project.hello or {}).get("groups", {})
        ready = bool(project.worker and operations and not project.read_only)
        self.tiny.setEnabled(ready and "import_model" in operations)
        self.local.setEnabled(self.tiny.isEnabled())
        self.sample.setEnabled(ready and "library_plan" in operations and "library_download" in operations)
        if project.read_only:
            self.status.setText("Open a writable project to start a run.")
        elif not ready:
            self.status.setText(project.reason or "Connecting to the local worker…")
        elif not self.sample.isEnabled():
            self.status.setText("This worker does not support Hub transfers.")
        else:
            self.status.setText("Reopen this guide from Help → Getting started.")

    def explore(self):
        self.accept()
        self.workspace.visual(True)
        if self.workspace.info and not self.workspace.info.get("model"):
            self.workspace.explorer.load(self.workspace.info)
        else:
            self.workspace.submit("import_model", {"model": ""})

    def browse(self):
        self.accept()
        self.workspace.browse_model()

    def prepare(self):
        self.accept()
        self.workspace.open_lab("library_plan", dict(PYTHIA))
