"""Opt-in public model search. Only explicit actions leave the desktop."""
import os
from pathlib import Path
from queue import Empty, Queue
from threading import Event, Thread

from PySide6.QtCore import QStandardPaths, Qt, QTimer, QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (QAbstractItemView, QCheckBox, QComboBox, QDialog, QFileDialog, QGridLayout,
                               QHeaderView, QLabel, QLineEdit, QVBoxLayout, QWidget)

from . import hub, library, library_preferences
from .explorer import button, caption, row
from .model_map import TEAL
from .views import populate, table


def _number(n):
    return f"{n:,}" if n is not None else "—"


class ModelBrowser(QDialog):
    def __init__(self, parent):
        super().__init__(parent)
        self.setWindowTitle("Browse Hugging Face")
        self.resize(1080, 680)
        self.models = []
        self.entries = []
        self.last_row = 0
        self.pending = None
        layout = QVBoxLayout(self)
        layout.setContentsMargins(18, 16, 18, 16)
        layout.setSpacing(10)
        caption(layout, "Hugging Face models", TEAL, 19, True)
        caption(layout, "Search sends filters to huggingface.co. File lists use the selected revision. "
                "No sign-in or automatic downloads.", wrap=True)
        self.destination = caption(layout, "", wrap=True)
        self.destination.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        location = row(layout)
        self.choose_folder = button(location, "Choose library…", self.choose_library)
        self.reveal = button(location, "Show in folder", self.reveal_library)
        self.reset_folder = button(location, "Use original library", lambda: self.set_library(None))
        location.addStretch()
        button(location, "Verify saved models…", self.inventory)
        self.filters = QWidget()
        layout.addWidget(self.filters)
        grid = QGridLayout(self.filters)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setHorizontalSpacing(12)

        def field(i, title, hint=None):
            label = QLabel(title)
            edit = QLineEdit() if hint is not None else QComboBox()
            if hint is not None:
                edit.setPlaceholderText(hint)
                edit.setClearButtonEnabled(True)
                edit.returnPressed.connect(self.search)
            edit.setAccessibleName(title)
            label.setBuddy(edit)
            grid.addWidget(label, 2*(i//5), i%5)
            grid.addWidget(edit, 2*(i//5)+1, i%5)
            return edit

        self.query = field(0, "Model or keyword", "Wan2.2, Qwen, Pythia…")
        self.author = field(1, "Author", "Any author")
        self.task = field(2, "Task", "e.g. image-to-video")
        self.minimum = field(3, "Min parameters", "e.g. 500M")
        self.maximum = field(4, "Max parameters", "e.g. 14B")
        self.library = field(5, "Library", "e.g. transformers")
        self.architecture = field(6, "Architecture tag", "e.g. gpt_neox")
        self.license = field(7, "License", "e.g. apache-2.0")
        self.format = field(8, "Format")
        self.format.addItem("Any format", "")
        for fmt in hub.FORMATS:
            self.format.addItem(fmt, fmt)
        self.sort = field(9, "Sort by")
        for title, key in hub.SORTS.items():
            self.sort.addItem(title, key)
        grid.setColumnStretch(0, 3)
        for col in range(1, 5):
            grid.setColumnStretch(col, 2)
        actions = row(layout)
        self.ungated = QCheckBox("Exclude gated models")
        actions.addWidget(self.ungated)
        actions.addStretch()
        self.back = button(actions, "Back to results", self.restore)
        self.stop = button(actions, "Cancel", self.cancel)
        self.run = button(actions, "Search", self.search)
        self.run.setObjectName("primary")
        self.status = caption(layout, "Enter a search or browse the 25 most downloaded models.", wrap=True)
        self.grid = table("Hugging Face results")
        self.grid.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.grid.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.grid.itemSelectionChanged.connect(self.selection)
        self.grid.cellDoubleClicked.connect(lambda *_: self.open_link() if self.file_mode else self.files())
        layout.addWidget(self.grid, 1)
        self.details = caption(layout, "", wrap=True)
        self.details.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        bottom = row(layout)
        self.browse = button(bottom, "List files", self.files)
        self.plan = button(bottom, "Plan download…", self.prepare)
        self.open_btn = button(bottom, "Open repository ↗", self.open_link)
        bottom.addStretch()
        button(bottom, "Import local file…", self.import_local)
        for control in self.findChildren(type(self.run)):
            control.setAutoDefault(False)
        self.timer = QTimer(self)
        self.timer.setInterval(70)
        self.timer.timeout.connect(self.poll)
        self.file_mode = False
        self.render()

    def showEvent(self, event):
        super().showEvent(event)
        self.refresh_library()

    def refresh_library(self):
        locked = bool(os.getenv("DEEPTRAINER_LIBRARY"))
        self.choose_folder.setEnabled(not locked)
        self.reset_folder.setEnabled(not locked)
        try:
            folder = library_preferences.root()
            label = "DEEPTRAINER_LIBRARY" if locked else "Model library"
            self.destination.setText(f"{label}   ·   {folder}")
            self.reveal.setEnabled(True)
        except (ValueError, OSError) as exc:
            self.destination.setText(str(exc))
            self.reveal.setEnabled(False)

    def choose_library(self):
        documents = QStandardPaths.writableLocation(QStandardPaths.StandardLocation.DocumentsLocation)
        suggested = Path(documents) / "DeepTrainer/models"
        folder = QFileDialog.getExistingDirectory(self, "Choose or create a model library", str(suggested))
        if folder:
            self.set_library(folder)

    def set_library(self, folder):
        try:
            library_preferences.choose(folder)
            self.status.setText("Library selected. Existing files remain in their original folders.")
        except (ValueError, OSError) as exc:
            self.status.setText(str(exc))
        self.refresh_library()

    def reveal_library(self):
        try:
            folder = library_preferences.root()
            folder.mkdir(parents=True, exist_ok=True)
            if not QDesktopServices.openUrl(QUrl.fromLocalFile(str(folder))):
                self.status.setText("Could not open the library folder.")
        except (ValueError, OSError) as exc:
            self.status.setText(str(exc))

    def inventory(self):
        self.parent().open_lab("library_inventory", dict(root="", verify=True))
        self.hide()

    def prepare(self):
        i = self.grid.currentRow()
        if (self.file_mode and 0 <= i < len(self.entries) and not self.pending
                and library.supported_entry(self.entries[i]["name"])):
            item = self.models[self.last_row]
            self.parent().open_lab("library_plan",dict(repo=item["repo"],revision=item["revision"],
                                                        entry=self.entries[i]["name"]))
            self.hide()

    def import_local(self):
        self.hide()
        self.parent().browse_model()

    def selection(self):
        i = self.grid.currentRow()
        rows = self.entries if self.file_mode else self.models
        valid = 0 <= i < len(rows) and self.pending is None
        self.plan.setVisible(self.file_mode)
        self.plan.setEnabled(valid and self.file_mode and library.supported_entry(rows[i]["name"]))
        self.browse.setEnabled(valid)
        self.open_btn.setEnabled(valid)
        if not valid:
            self.details.clear()
            return
        item = self.models[self.last_row] if self.file_mode else rows[i]
        formats = item["formats"]
        action = "List files to choose a checkpoint."
        if self.file_mode:
            name = rows[i]["name"]
            if not library.supported_entry(name):
                action = "Choose SafeTensors, an index, GGUF, ONNX or model_index.json."
            else:
                action = "Plan to review dependencies and disk usage."
            formats = ["safetensors" if ".safetensors" in name else name.split(".")[-1]]
            action += "   ·   SHA-256 " + (rows[i]["sha256"] or "unavailable")
        support = hub.compatibility(item.get("architecture"), item["parameters"], formats)
        memory = support["fp32_weight_bytes"]
        estimate = "unknown" if memory is None else f"about {memory / 2**20:,.1f} MiB"
        budget = self.parent().project.manifest["memory"]
        self.details.setText(
            f"{item['revision']}   ·   {item.get('access', 'Access unknown')}   ·   {item['library'] or 'Unknown library'}\n"
            f"FP32 weights {estimate}   ·   Project budget {budget / 2**20:,.0f} MiB   ·   "
            f"Local {support['local']}   ·   Distributed {support['distributed']}\n{action}")

    def render(self):
        self.grid.setRowCount(0)
        if self.file_mode:
            populate(self.grid, ["Repository file", "Bytes"],
                     [(r["name"], _number(r["bytes"])) for r in self.entries])
        else:
            populate(self.grid, ["Model", "Parameters", "Architecture", "Task", "Formats", "License", "Downloads"],
                     [(r["repo"], _number(r["parameters"]), r.get("architecture") or "—", r["task"] or "—",
                       ", ".join(r["formats"]) or "—", ", ".join(r["licenses"]) or "—",
                       _number(r["downloads"])) for r in self.models])
            for i, item in enumerate(self.models):
                self.grid.item(i, 1).setToolTip("Hub tensor count from " + item["count_source"]
                                               if item["count_source"] else "Count unavailable")
        self.grid.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.open_btn.setText("Open file page ↗" if self.file_mode else "Open repository ↗")
        if self.grid.rowCount():
            first = next((i for i, entry in enumerate(self.entries)
                          if library.supported_entry(entry["name"])), 0)
            self.grid.selectRow(first if self.file_mode else self.last_row)
        self.controls()

    def controls(self):
        busy = self.pending is not None
        for control in (self.filters, self.ungated, self.run, self.grid):
            control.setEnabled(not busy)
        self.stop.setVisible(busy)
        self.back.setVisible(self.file_mode)
        self.browse.setVisible(not self.file_mode)
        self.selection()

    def request(self, operation, **params):
        if self.pending is not None:
            return
        cancelled, queue = Event(), Queue()
        self.pending = cancelled, queue

        def check():
            if cancelled.is_set():
                raise InterruptedError

        def run():
            try:
                queue.put(operation(**params, check=check))
            except ValueError as exc:
                queue.put(str(exc))
            except Exception:
                queue.put("Could not retrieve Hub metadata. Check the connection and try again.")

        self.status.setText("Searching Hugging Face…" if operation == hub.search else "Reading file list…")
        self.controls()
        Thread(target=run, daemon=True).start()
        self.timer.start()

    def search(self):
        if self.pending is not None:
            return
        self.models, self.entries, self.file_mode = [], [], False
        self.last_row = 0
        self.render()
        self.request(hub.search, query=self.query.text(), author=self.author.text(), task=self.task.text(),
                     minimum=self.minimum.text(), maximum=self.maximum.text(), library=self.library.text(),
                     architecture=self.architecture.text(), license=self.license.text(), format=self.format.currentData(),
                     ungated=self.ungated.isChecked(), sort=self.sort.currentData())

    def files(self):
        i = self.grid.currentRow()
        if not self.file_mode and i >= 0 and self.pending is None:
            self.last_row = i
            model = self.models[i]
            self.request(hub.files, repo=model["repo"], revision=model["revision"])

    def open_link(self):
        i = self.grid.currentRow()
        if i >= 0 and self.pending is None:
            item = (self.entries if self.file_mode else self.models)[i]
            if not QDesktopServices.openUrl(QUrl(item["url"])):
                self.status.setText("Could not open the default browser.")

    def poll(self):
        if self.pending is None:
            return
        try:
            result = self.pending[1].get_nowait()
        except Empty:
            return
        self.timer.stop()
        self.pending = None
        if isinstance(result, str):
            self.controls()
            self.status.setText(result)
        elif "files" in result:
            self.file_mode, self.entries = True, result["files"]
            self.status.setText(f"{result['repo']}   ·   {result['revision'][:12]}   ·   "
                                f"Showing {len(self.entries)} of {result['total']} files")
            self.render()
        else:
            self.models = result["models"]
            self.restore()

    def restore(self):
        self.file_mode, self.entries = False, []
        self.status.setText(f"{len(self.models)} results shown (up to 25). Hub counts can include auxiliary tensors. "
                            "A dash means unavailable." if self.models else
                            "No matches. Try removing filters. Some repositories lack parameter counts.")
        self.render()

    def cancel(self):
        if self.pending is not None:
            self.pending[0].set()
            self.pending = None
            self.timer.stop()
            self.controls()
            self.status.setText("Request cancelled.")

    def hideEvent(self, event):
        self.cancel()
        super().hideEvent(event)
