"""Exercise each installer on its target platform with a disposable application."""
import hashlib
import json
from pathlib import Path
from shutil import copyfile
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_community_terms_are_included(tmp_path):
    from scripts import package

    package.bundle_terms(tmp_path)
    for name in ("LICENSE", "NOTICE", "THIRD_PARTY.md"):
        assert (tmp_path / name).read_bytes() == (ROOT / name).read_bytes()


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS disk image tools")
def test_drag_and_drop_image(tmp_path):
    from scripts.package import disk_image

    dist = tmp_path / "private distribution"
    app = dist / "DeepTrainer.app"
    app.mkdir(parents=True)
    (app / "fixture").write_bytes(b"offline")
    image = disk_image(dist, tmp_path, None)
    assert not (dist / "Applications").is_symlink()
    mount = tmp_path / "mounted"
    mount.mkdir()
    subprocess.run(["/usr/bin/hdiutil", "attach", "-readonly", "-nobrowse", "-mountpoint", mount, image],
                   check=True)
    try:
        assert (mount / "Applications").readlink() == Path("/Applications")
        assert (mount / "DeepTrainer.app/fixture").read_bytes() == b"offline"
    finally:
        subprocess.run(["/usr/bin/hdiutil", "detach", mount], check=True)


@pytest.mark.skipif(sys.platform != "win32", reason="Windows PowerShell installer")
def test_windows_install_and_remove(tmp_path):
    dist = tmp_path / "private distribution"
    app = dist / "DeepTrainer"
    (app / "_internal/release").mkdir(parents=True)
    (app / "DeepTrainer.exe").write_bytes(b"fixture")
    (app / "_internal/release/NOTICE").write_bytes(b"offline notice")
    hashes = {p.relative_to(app).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
              for p in app.rglob("*") if p.is_file()}
    manifest = dist / "build.json"
    manifest.write_text(json.dumps(dict(product="DeepTrainer", file_sha256=hashes, links={},
                                        publisher=None, verified_signature=False)))
    digest = hashlib.sha256(manifest.read_bytes()).hexdigest()
    script = copyfile(ROOT / "scripts/packaging/Install-DeepTrainer.ps1", dist / "Install-DeepTrainer.ps1")
    base = tmp_path / "user programs"
    target = base / "DeepTrainer"

    def run(*options, expected=0, pin=digest):
        proc = subprocess.run(["powershell.exe", "-NoProfile", "-NonInteractive", "-File", script,
                               "-Programs", base, "-ManifestSHA256", pin, *options],
                              capture_output=True, text=True)
        assert proc.returncode == expected, (proc.stdout, proc.stderr)

    run(expected=1)
    run("-Developer", pin="0" * 64, expected=1)
    assert not base.exists()
    (app / "DeepTrainer.exe").write_bytes(b"corrupt")
    run("-Developer", expected=1)
    assert not list(base.iterdir())
    (app / "DeepTrainer.exe").write_bytes(b"fixture")
    run("-Developer")
    assert (target / "_internal/release/NOTICE").read_bytes() == b"offline notice"
    run("-Developer", expected=1)
    extra = target / "extra"
    extra.write_bytes(b"keep")
    run("-Developer", "-Uninstall", expected=1)
    assert extra.read_bytes() == b"keep" and (target / "DeepTrainer.exe").exists()
    extra.unlink()
    run("-Developer", "-Uninstall")
    assert not target.exists() and (app / "DeepTrainer.exe").read_bytes() == b"fixture"
