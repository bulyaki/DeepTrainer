"""Local client discovery and private inventory views."""
from queue import Empty, Queue
from threading import Thread

from PySide6.QtCore import QTimer, Qt, Signal
from PySide6.QtWidgets import (QAbstractItemView, QCheckBox, QDialog, QHBoxLayout, QHeaderView,
                               QLabel, QLineEdit, QPushButton, QTableWidget, QTableWidgetItem, QVBoxLayout)

from . import discovery, fleet


def _label(text):
    label = QLabel(text)
    label.setTextFormat(Qt.TextFormat.PlainText)
    label.setWordWrap(True)
    return label


class _ResultsDialog(QDialog):
    def __init__(self, title, intro, columns, parent):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.resize(790, 430)
        self.outer = QVBoxLayout(self)
        self.outer.setSpacing(10)
        self.outer.addWidget(_label(intro))
        self.table = QTableWidget(0, len(columns))
        self.table.setAccessibleName(title)
        self.table.setHorizontalHeaderLabels(columns)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.table.verticalHeader().setVisible(False)
        self.outer.addWidget(self.table, 1)
        self.summary = _label("")
        self.outer.addWidget(self.summary)
        self.actions = QHBoxLayout()
        self.refresh = QPushButton("Refresh")
        self.refresh.clicked.connect(self.fetch)
        self.actions.addWidget(self.refresh)
        self.actions.addStretch()
        done = QPushButton("Close")
        done.clicked.connect(self.reject)
        self.actions.addWidget(done)
        self.timer = QTimer(self)
        self.timer.timeout.connect(self._poll)

    def showEvent(self, event):
        super().showEvent(event)
        self.fetch()

    def hideEvent(self, event):
        self.timer.stop()
        super().hideEvent(event)

    def _begin(self, operation, description):
        self.refresh.setEnabled(False)
        self.summary.setText(description)
        self.table.setRowCount(0)
        self.inbox = inbox = Queue()

        def run():
            try:
                inbox.put((operation(), None))
            except (ValueError, OSError, RuntimeError) as exc:
                inbox.put(([], str(exc)))

        Thread(target=run, daemon=True).start()
        self.timer.start(30)

    def _poll(self):
        try:
            results, error = self.inbox.get_nowait()
        except Empty:
            return
        self.timer.stop()
        self.refresh.setEnabled(True)
        if error:
            self.summary.setText(error)
        else:
            self.display(results)

    def _row(self, *values):
        i = self.table.rowCount()
        self.table.insertRow(i)
        for j, value in enumerate(values):
            item = QTableWidgetItem(value)
            self.table.setItem(i, j, item)
        self.table.resizeRowToContents(i)


class DiscoveryDialog(_ResultsDialog):
    selected = Signal(str, str)

    def __init__(self, parent=None):
        super().__init__("Find clients", "Find clients via Bonjour or IPv4 multicast. "
                         "Verify the complete fingerprint on the host before sending its private token.",
                         ["Computer", "Address", "Certificate prefix"], parent)
        self.records = []
        self.fingerprint = QLineEdit()
        self.fingerprint.setAccessibleName("Full SHA-256 certificate fingerprint")
        self.fingerprint.setReadOnly(True)
        self.outer.addWidget(self.fingerprint)
        self.verified = QCheckBox("I checked this fingerprint on the client computer")
        self.outer.addWidget(self.verified)
        self.choose = QPushButton("Use this address")
        self.choose.setEnabled(False)
        self.choose.setObjectName("primary")
        self.actions.insertWidget(1, self.choose)
        self.outer.addLayout(self.actions)
        self.verified.toggled.connect(self.choose.setEnabled)
        self.table.itemSelectionChanged.connect(self._changed)
        self.choose.clicked.connect(self._use)

    def _changed(self):
        self.verified.setChecked(False)
        selection = self.table.selectionModel().selectedRows()
        self.verified.setEnabled(bool(selection))
        self.selected_index = selection[0].row() if selection else -1
        self.fingerprint.setText(self.records[self.selected_index]["fingerprint"] if selection else "")

    def fetch(self):
        self._begin(discovery.discover, "Looking for clients on your local network…")
        self.records = []
        self._changed()

    def display(self, records):
        self.records = records
        for entry in records:
            self._row(entry["name"], entry["url"], entry["fingerprint"][:16] + "…")
        if records:
            self.table.selectRow(0)
        self.summary.setText(f"{len(records)} found. If multicast is blocked, enter the address manually.")

    def _use(self):
        if self.verified.isChecked() and 0 <= self.selected_index < len(self.records):
            entry = self.records[self.selected_index]
            self.selected.emit(entry["url"], entry["fingerprint"])
            self.accept()


def _capacity(size):
    if size is None:
        return "Unknown"
    return f"{size / 2**30:.2f} GiB" if size >= 2**30 else f"{size / 2**20:.1f} MiB"


class InventoryDialog(_ResultsDialog):
    def __init__(self, endpoints, parent=None):
        super().__init__("Client hardware", "Available system memory and the client’s configured weight limit "
                         "are separate constraints. Unified GPU memory is shared with the CPU.",
                         ["Client", "Processor", "GPU", "RAM", "Storage", "Serving limits"], parent)
        self.resize(1050, 460)
        self.endpoints = [dict(ep) for ep in endpoints]
        self.outer.addLayout(self.actions)

    def fetch(self):
        entries = self.endpoints
        self._begin(lambda: fleet.status(entries), "Reading private hardware profiles…")

    def display(self, records):
        complete = 0
        for i, row in enumerate(records):
            name = f"{i+1}   {row.get('machine', 'Unavailable')}"
            data = row.get("inventory")
            if not data:
                self._row(name, row.get("error", "No inventory reported"), "", "", "",
                          _capacity(row.get("memory")))
                continue
            gpus = []
            for gpu in data["gpus"]:
                memory = "Unified" if gpu["unified"] else _capacity(gpu["memory"])
                gpus.append(f"{gpu['name']}\n{gpu['backend']}  ·  {memory}")
            cpu = f"{data['cpu']}\n{data['cores'] or '?'} cores · {data['threads'] or '?'} threads"
            self._row(f"{name}\n{data['os']}\n{data['arch']}", cpu, "\n".join(gpus) or "Unknown",
                      f"{_capacity(data['ram_total'])}\n{_capacity(data['ram_available'])} available",
                      f"{_capacity(data['disk_total'])}\n{_capacity(data['disk_free'])} free",
                      f"{_capacity(row['memory'])} RAM\n{_capacity(row.get('disk'))} cache\n"
                      f"{_capacity(row.get('cache_free'))} cache free")
            complete += 1
        self.summary.setText(f"{complete} of {len(records)} clients returned their inventory. "
                             "Unknown readings are excluded from capacity calculations.")
