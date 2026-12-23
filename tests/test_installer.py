"""Synthetic per-user updates never run the payload or modify installed applications."""
import json
import os
from pathlib import Path
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtWidgets import QApplication

from deeptrainer import installer
from deeptrainer.common import file_sha


def _candidate(path, version, links=False, signed=False):
    bundle = path / installer._PRODUCT
    entry = bundle / installer._ENTRY
    entry.parent.mkdir(parents=True)
    entry.write_bytes(b"synthetic binary " + version.encode())
    entry.chmod(0o700)
    dest = bundle / "data"
    dest.mkdir()
    (dest / "item").write_bytes(b"test")
    symlinks = {}
    if links:
        (bundle / "alias").symlink_to("data", target_is_directory=True)
        symlinks["alias"] = "data"
    manifest = path / "build.json"
    manifest.write_text(json.dumps(dict(version=version, source="f"*64, publisher="Test" if signed else None,
                                       verified_signature=signed, product=bundle.name, links=symlinks,
                                       file_sha256={installer._ENTRY: file_sha(entry),
                                                    "data/item": file_sha(dest / "item")})))
    return manifest, file_sha(manifest)


def test_verified_install_update_and_rollback(tmp_path):
    root = tmp_path / "install"
    first = _candidate(tmp_path / "first", "1")
    second = _candidate(tmp_path / "second", "2")
    with pytest.raises(ValueError, match="signed build"):
        installer.install(*first, root)
    with pytest.raises(ValueError, match="trusted SHA"):
        installer.install(first[0], "a" * 64, root, developer=True)
    assert not root.exists()
    other = tmp_path / "unrelated"
    other.mkdir()
    (other / "notes").write_bytes(b"keep")
    with pytest.raises(ValueError, match="empty directory"):
        installer.install(*first, other, developer=True)
    assert list(other.iterdir()) == [other / "notes"]
    a = installer.install(*first, root, developer=True)
    assert a["version"] == "1" and not a["previous"]
    assert Path(a["launch"]).read_bytes() == b"synthetic binary 1"
    with pytest.raises(ValueError, match="No previous"):
        installer.rollback(root, developer=True)
    b = installer.install(*second, root, developer=True)
    assert b["previous"] == a["manifest"]
    assert installer.install(*second, root, developer=True) == b
    assert installer.current(root, developer=True) == b
    with pytest.raises(ValueError, match="signed build"):
        installer.rollback(root)
    assert installer.rollback(root, developer=True)["manifest"] == first[1]
    assert installer.rollback(root, developer=True) == b
    Path(a["launch"]).write_bytes(b"damaged")
    with pytest.raises(ValueError, match="damaged"):
        installer.rollback(root, developer=True)
    assert installer.current(root, developer=True) == b


def test_corrupted_stage_and_interrupted_publication(tmp_path, monkeypatch):
    root = tmp_path / "managed"
    first = installer.install(*_candidate(tmp_path / "first", "1"), root, developer=True)
    broken = _candidate(tmp_path / "broken", "2")
    file = broken[0].parent / installer._PRODUCT / "data" / "item"
    file.write_bytes(b"changed")
    with pytest.raises(ValueError, match="damaged"):
        installer.install(*broken, root, developer=True)
    assert not list(root.glob(".staged-*"))
    assert installer.current(root, developer=True) == first
    file.write_bytes(b"test")
    with monkeypatch.context() as patch:
        def interrupted(*args):
            raise OSError("disk full")
        patch.setattr(installer, "atomic_json", interrupted)
        with pytest.raises(OSError, match="disk full"):
            installer.install(*broken, root, developer=True)
    assert installer.current(root, developer=True) == first
    assert installer.install(*broken, root, developer=True)["version"] == "2"


@pytest.mark.skipif(os.name == "nt", reason="Windows symlink creation may require elevated privileges")
def test_only_verified_relative_links(tmp_path):
    root = tmp_path / "private"
    valid = _candidate(tmp_path / "good", "1", links=True)
    initial = installer.install(*valid, root, developer=True)
    assert (root / initial["manifest"] / installer._PRODUCT / "alias").is_symlink()
    invalid = _candidate(tmp_path / "bad", "2", links=True)
    path = invalid[0].parent / installer._PRODUCT / "alias"
    path.unlink()
    path.symlink_to("../../good", target_is_directory=True)
    with pytest.raises(ValueError, match="leaves installation"):
        installer.install(*invalid, root, developer=True)
    assert installer.current(root, developer=True) == initial
    redirect = tmp_path / "relink"
    redirect.symlink_to(root, target_is_directory=True)
    with pytest.raises(ValueError, match="redirection"):
        installer.install(*valid, redirect, developer=True)


def test_signed_build_cannot_bypass_native_verification(tmp_path, monkeypatch):
    signed = _candidate(tmp_path / "signed", "1", signed=True)
    root = tmp_path / "private"

    def refused(*args):
        raise ValueError("publisher mismatch")

    monkeypatch.setattr(installer, "_publisher", refused)
    with pytest.raises(ValueError, match="publisher mismatch"):
        installer.install(*signed, root, developer=True)
    assert not (root / "active.json").exists()


def test_installer_ui_developer_opt_in(tmp_path):
    app = QApplication.instance() or QApplication([])
    win = installer.InstallerDialog()
    manifest, digest = _candidate(tmp_path / "build", "3")
    win.manifest.setText(str(manifest))
    win.pin.setText(digest)
    win.folder.setText(str(tmp_path / "private"))
    win.show()

    def run():
        win.actions[0].click()
        end = time.monotonic() + 5
        while win.timer.isActive():
            app.processEvents()
            time.sleep(.01)
            assert time.monotonic() < end

    run()
    assert not win.launch_path.text()
    assert "signed build" in win.status.text()
    win.developer.click()
    run()
    assert "Verified" in win.status.text()
    assert Path(win.launch_path.text()).read_bytes() == b"synthetic binary 3"
    win.close()
