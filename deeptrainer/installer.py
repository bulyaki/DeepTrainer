"""Verified per-user client installations with an atomic selection of immutable builds."""
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
from queue import Empty, Queue
import re
import shutil
import subprocess
import sys
import tempfile
from threading import Thread

from filelock import FileLock
from PySide6.QtCore import Qt, QStandardPaths, QTimer
from PySide6.QtWidgets import (QCheckBox, QDialog, QFileDialog, QFormLayout, QHBoxLayout, QLabel,
                               QLineEdit, QPushButton, QVBoxLayout)

from .common import atomic_json, file_sha

_SHA = re.compile("[a-f0-9]{64}")
_PRODUCT = "DeepTrainer.app" if sys.platform == "darwin" else "DeepTrainer"
_ENTRY = "Contents/MacOS/DeepTrainer" if sys.platform == "darwin" else "DeepTrainer.exe"


def _indirect(path):
    return path.is_symlink() or path.is_junction()


def _read(path, limit):
    if _indirect(path) or not path.is_file():
        raise ValueError(f"Missing or redirected file: {path.name}")
    with path.open("rb") as f:
        data = f.read(limit + 1)
    if len(data) > limit:
        raise ValueError("Oversized installation record")
    return data


def _manifest(path, expected, developer):
    raw = _read(path, 16 << 20)
    if not _SHA.fullmatch(expected) or hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError("The manifest does not match the trusted SHA-256 digest")
    doc = json.loads(raw)
    if (not isinstance(doc, dict) or doc.get("product") != _PRODUCT
            or not isinstance(doc.get("file_sha256"), dict) or _ENTRY not in doc["file_sha256"]
            or not isinstance(doc.get("links"), dict) or "publisher" not in doc
            or not isinstance(doc.get("version"), str) or not re.fullmatch(r"[\w.+-]{1,64}", doc["version"])
            or not isinstance(doc.get("source"), str) or not _SHA.fullmatch(doc["source"])):
        raise ValueError("Invalid build inventory or wrong platform")
    if doc.get("verified_signature") is True:
        if not isinstance(doc.get("publisher"), str) or not doc["publisher"]:
            raise ValueError("Missing publisher identity")
    elif not developer or doc.get("verified_signature") is not False or doc.get("publisher") is not None:
        raise ValueError("A signed build is required. Only allow local development builds you trust.")
    return raw, doc


def _publisher(root, identity):
    if sys.platform == "darwin":
        subprocess.run(["/usr/bin/codesign", "--verify", "--deep", "--strict", "--all-architectures", root],
                       check=True, timeout=120, capture_output=True)
        details = subprocess.check_output(["/usr/bin/codesign", "-dv", "--verbose=4", root],
                                          timeout=30, text=True, stderr=subprocess.STDOUT)
        trusted = identity.startswith("Developer ID Application: ") and f"Authority={identity}" in details.splitlines()
    elif sys.platform == "win32":
        shell = Path(os.environ["SystemRoot"]) / "System32/WindowsPowerShell/v1.0/powershell.exe"
        command = ("$s=Get-AuthenticodeSignature -LiteralPath $env:DEEPTRAINER_CANDIDATE; "
                   "if ($s.Status -ne 'Valid') {exit 1}; $s.SignerCertificate.Thumbprint")
        result = subprocess.check_output([str(shell), "-NoProfile", "-NonInteractive", "-Command", command],
                                         timeout=120, text=True, creationflags=subprocess.CREATE_NO_WINDOW,
                                         env={**os.environ, "DEEPTRAINER_CANDIDATE": str(root / _ENTRY)})
        trusted = bool(re.fullmatch("[0-9a-fA-F]{40}", identity)) and result.strip().lower() == identity.lower()
    else:
        trusted = False
    if not trusted:
        raise ValueError("The installed publisher does not match the trusted manifest")


def _check(root, doc, *, staged):
    """Preflight links before copying. Hash the actual staged files before selecting them."""
    if _indirect(root) or not root.is_dir():
        raise ValueError("Missing or redirected program directory")
    hashes, links = doc["file_sha256"], doc["links"]
    seen, seen_links = set(), {}
    for folder, directories, files in os.walk(root, onerror=_fail_walk, followlinks=False):
        for item in directories + files:
            path = Path(folder) / item
            name = path.relative_to(root).as_posix()
            if path.is_junction():
                raise ValueError("Directory junctions cannot be installed")
            if path.is_symlink():
                target = path.readlink()
                if target.anchor or not path.resolve(strict=True).is_relative_to(root):
                    raise ValueError(f"Link leaves installation: {name}")
                seen_links[name] = target.as_posix()
            elif not path.is_dir():
                if not path.is_file() or name not in hashes or (staged and file_sha(path) != hashes[name]):
                    raise ValueError(f"Unexpected or damaged file: {name}")
                seen.add(name)
    if seen != hashes.keys() or seen_links != links:
        raise ValueError("Files or links differ from the trusted inventory")
    if not os.access(root / _ENTRY, os.X_OK):
        raise ValueError("Client executable cannot be launched")
    if staged and doc["verified_signature"]:
        _publisher(root, doc["publisher"])


def _fail_walk(exc):
    raise exc


@contextmanager
def _locked(destination, create=False):
    if not str(destination).strip():
        raise ValueError("Choose a private installation directory")
    folder = Path(destination).expanduser()
    if _indirect(folder):
        raise ValueError("Choose a directory without redirection")
    if create:
        folder.mkdir(parents=True, exist_ok=True, mode=0o700)
    folder = folder.resolve(strict=True)
    if not folder.is_dir() or (os.name != "nt" and (folder.stat().st_uid != os.getuid() or folder.stat().st_mode & 0o022)):
        raise ValueError("Choose your own installation directory with no shared write access")
    state = folder / "active.json"
    lock = folder / ".install.lock"
    if _indirect(state) or _indirect(lock) or (lock.exists() and
                                              (not lock.is_file() or lock.stat().st_nlink != 1 or lock.stat().st_size)):
        raise ValueError("Invalid installation lock")
    if not state.exists():
        if not create:
            raise ValueError("No client installed in this directory")
        if any(p != lock and not (p.is_dir() and not _indirect(p) and
                                  (_SHA.fullmatch(p.name) or p.name.startswith(".staged-")))
               for p in folder.iterdir()):
            raise ValueError("Choose an empty directory or a managed client installation")
    with FileLock(str(lock), timeout=0):
        if create and not state.exists() and not _indirect(state):
            yield folder, None, None
        else:
            record = json.loads(_read(state, 1024))
            if (not isinstance(record, dict) or record.get("schema") != "DEEPTRAINER.install/1"
                    or not isinstance(record.get("active"), str) or not _SHA.fullmatch(record["active"])
                    or (record.get("previous") is not None and
                        (not isinstance(record["previous"], str) or not _SHA.fullmatch(record["previous"])))):
                raise ValueError("Invalid active installation record")
            yield folder, record["active"], record.get("previous")


def _verified(folder, digest, developer):
    build = folder / digest
    if _indirect(build):
        raise ValueError("Redirected installation")
    _, doc = _manifest(build / "build.json", digest, developer)
    _check(build / _PRODUCT, doc, staged=True)
    return doc


def _result(folder, doc, digest, previous):
    return dict(launch=str(folder / digest / _PRODUCT / _ENTRY), version=doc["version"],
                publisher=doc["publisher"], source=doc["source"], manifest=digest, previous=previous)


def _switch(folder, doc, digest, previous):
    atomic_json(folder / "active.json", dict(schema="DEEPTRAINER.install/1", active=digest, previous=previous))
    return _result(folder, doc, digest, previous)


def install(manifest, expected_digest, destination, *, developer=False):
    """Stage the package beside its destination. Interrupted upgrades never replace the active tree."""
    from .store import require_direct
    require_direct("Standalone client management")
    manifest = Path(manifest).expanduser()
    digest = expected_digest.strip().lower()
    raw, doc = _manifest(manifest, digest, developer)
    source = manifest.parent.resolve(strict=True) / _PRODUCT
    if Path(destination).expanduser().resolve().is_relative_to(source.resolve(strict=True)):
        raise ValueError("Installation directory cannot be inside the supplied program")
    with _locked(destination, create=True) as (folder, active, previous):
        build = folder / digest
        if build.exists() or _indirect(build):
            doc = _verified(folder, digest, developer)
        else:
            _check(source, doc, staged=False)
            with tempfile.TemporaryDirectory(dir=folder, prefix=".staged-") as temporary:
                slot = Path(temporary) / digest
                slot.mkdir()
                (slot / "build.json").write_bytes(raw)
                shutil.copytree(source, slot / _PRODUCT, symlinks=True)
                _check(slot / _PRODUCT, doc, staged=True)
                slot.rename(build)
        return _switch(folder, doc, digest, previous if active == digest else active)


def current(destination, *, developer=False):
    """Verify the selected installation before using its executable."""
    from .store import require_direct
    require_direct("Standalone client management")
    with _locked(destination) as (folder, active, previous):
        doc = _verified(folder, active, developer)
        return _result(folder, doc, active, previous)


def rollback(destination, *, developer=False):
    from .store import require_direct
    require_direct("Standalone client management")
    with _locked(destination) as (folder, active, previous):
        if not previous:
            raise ValueError("No previous version is available")
        doc = _verified(folder, previous, developer)
        return _switch(folder, doc, previous, active)


class InstallerDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Install or update this computer’s client")
        self.resize(730, 365)
        outer = QVBoxLayout(self)
        intro = QLabel("Choose build.json beside the complete DeepTrainer application. Obtain its SHA-256 "
                       "from a separate trusted source. The active version changes only after verification. "
                       "Stop the old client before launching another copy.")
        intro.setWordWrap(True)
        outer.addWidget(intro)
        fields = QFormLayout()
        outer.addLayout(fields)
        self.manifest = QLineEdit()
        self.pin = QLineEdit()
        self.pin.setPlaceholderText("64 hexadecimal characters")
        self.folder = QLineEdit(str(Path(QStandardPaths.writableLocation(
            QStandardPaths.StandardLocation.AppLocalDataLocation)) / "ClientBuilds"))
        self.browse = QPushButton("Choose build…")
        self.browse.clicked.connect(self._choose)
        self.destination = QPushButton("Choose parent…")
        self.destination.clicked.connect(self._destination)
        for name, field, button in (("Manifest", self.manifest, self.browse),
                                    ("Trusted SHA-256", self.pin, None),
                                    ("Installation", self.folder, self.destination)):
            line = QHBoxLayout()
            field.setAccessibleName(name)
            line.addWidget(field)
            if button:
                line.addWidget(button)
            fields.addRow(name, line)
        self.developer = QCheckBox("Allow local development builds without publisher verification")
        outer.addWidget(self.developer)
        self.actions = []
        row = QHBoxLayout()
        outer.addLayout(row)
        for name, action in (("Install or update", "install"), ("Verify active", "verify"),
                             ("Roll back", "rollback"), ("Launch client", "launch")):
            button = QPushButton(name)
            button.clicked.connect(lambda checked=False, op=action: self._start(op))
            button.setAutoDefault(False)
            row.addWidget(button)
            self.actions.append(button)
        self.status = QLabel("Launch checks the installed files again. Clients start only on request.")
        self.status.setTextFormat(Qt.TextFormat.PlainText)
        self.status.setWordWrap(True)
        outer.addWidget(self.status)
        self.launch_path = QLineEdit()
        self.launch_path.setReadOnly(True)
        self.launch_path.setAccessibleName("Verified executable")
        self.folder.textChanged.connect(self.launch_path.clear)
        self.developer.toggled.connect(self.launch_path.clear)
        outer.addWidget(self.launch_path)
        self.timer = QTimer(self)
        self.timer.timeout.connect(self._poll)
        self.inbox = Queue()

    def _choose(self):
        path, _ = QFileDialog.getOpenFileName(self, "Select the supplied manifest", "", "DeepTrainer (build.json)")
        if path and path != self.manifest.text():
            self.manifest.setText(path)
            self.pin.clear()

    def _destination(self):
        parent = QFileDialog.getExistingDirectory(self, "Parent of the per-user ClientBuilds folder")
        if parent:
            self.folder.setText(str(Path(parent) / "ClientBuilds"))

    def _lock(self, busy):
        for control in (self.manifest, self.pin, self.folder, self.browse, self.destination,
                        self.developer, *self.actions):
            control.setEnabled(not busy)

    def _start(self, action):
        manifest, pin, folder = self.manifest.text(), self.pin.text(), self.folder.text()
        dev = self.developer.isChecked()
        inbox = self.inbox
        self.launch_path.clear()
        self.status.setText("Verifying and staging the application…" if action == "install"
                            else "Verifying the complete installation…")
        self._lock(True)

        def run():
            try:
                if action == "install":
                    result = install(manifest, pin, folder, developer=dev)
                elif action == "rollback":
                    result = rollback(folder, developer=dev)
                else:
                    result = current(folder, developer=dev)
                if action == "launch":
                    subprocess.Popen([result["launch"], "--client"], cwd=str(Path(result["launch"]).parent),
                                     env={**os.environ, "PYINSTALLER_RESET_ENVIRONMENT": "1"})
                inbox.put((result, action, None))
            except Exception as exc:
                inbox.put((None, action, str(exc)))

        Thread(target=run, daemon=True).start()
        self.timer.start(100)

    def _poll(self):
        try:
            result, action, error = self.inbox.get_nowait()
        except Empty:
            return
        self.timer.stop()
        self._lock(False)
        if result is None:
            self.status.setText(f"Could not complete the operation. {error}")
            return
        self.launch_path.setText(result["launch"])
        self.launch_path.setCursorPosition(0)
        signer = result["publisher"] or "Local development build"
        verb = "Launch requested" if action == "launch" else "Verified"
        self.status.setText(f"{verb}   /   {result['version']}   /   {signer}   /   "
                            f"Build {result['manifest'][:12]}   /   "
                            f"{'Rollback available' if result['previous'] else 'First installation'}")

    def reject(self):
        if not self.timer.isActive():
            super().reject()
