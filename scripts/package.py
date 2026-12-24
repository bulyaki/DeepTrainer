"""Build a native DeepTrainer onedir bundle, leaving source and previous builds intact.

Run with the project's Python and a writable external build root as argument.
Developer mode is the default. --public requires explicit redistribution review,
a configured publisher identity and a valid signature. No automatic publication.
"""
import argparse
import hashlib
import importlib.metadata as metadata
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import sysconfig
import tempfile
import uuid

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from deeptrainer.common import VERSION, VECTORS, file_sha, digest
from scripts.build_native import build as build_native

NOTICES = ROOT / "scripts/packaging/notices"
TERMS = ("LICENSE", "NOTICE", "THIRD_PARTY.md")
WINDOWS_SETUP = ROOT / "scripts/packaging/Install-DeepTrainer.ps1"
ENTRY = ROOT / "scripts/launch.py"
MAC = sys.platform == "darwin"
EXCLUDE = ["pytest", "_pytest", "transformers"]
RESOURCES = ["torch", "safetensors", "onnx", "onnxruntime", "gguf", "tokenizers",
             "PySide6-Essentials", "numpy", "filelock", "psutil", "cryptography"]
LICENSE = re.compile(r"^(licen[cs]e|copying|notice|thirdpartynotices)([.-].*)?$", re.I)
SUPPLEMENT = {
    "pyside6-essentials": ["LGPL-3.0-only.txt", "GPL-3.0-only.txt"],
    "shiboken6": ["LGPL-3.0-only.txt", "GPL-3.0-only.txt"],
    "tokenizers": ["tokenizers-LICENSE.txt"],
}
INSTALL = """DeepTrainer offline installation

macOS arm64 users can open the disk image and drag DeepTrainer.app to Applications
or ~/Applications. Eject the image before launching. To remove, quit DeepTrainer
and move the application to the Trash.
Windows x64 users can run Install-DeepTrainer.ps1 from the extracted folder.
Verify both the script and build.json against separately trusted SHA-256 values.
In PowerShell, substitute the trusted build.json digest below.
  .\\Install-DeepTrainer.ps1 -ManifestSHA256 <digest>
Append -Developer only for a local build you trust. Launch
%LOCALAPPDATA%\\Programs\\DeepTrainer\\DeepTrainer.exe. To remove, quit DeepTrainer and run
the same installation command with -Uninstall. Keep the original package.
All platforms require the entire application directory.
Before upgrading, verify the intended publisher, stage the complete replacement
in a new folder and launch it offline. Keep the previous version for rollback.
To remove, quit and remove only that application bundle or program folder.
Keep projects, linked models and evidence in separate folders.
Developer bundles have no trusted publisher and must stay local.

Supported combinations require individual qualification. Run the capabilities
operation for the installed runtimes. The TINY CPU FP32 decoder is the offline
sample. Pythia requires separately obtained local SafeTensors and tokenizer.
Pythia cache and training are unavailable. GGUF and ONNX support bounded
profiles for internal analysis. The optional native adapters require separately installed engines. No accelerator, OS, accessibility or package verification is
implied by successful assembly. No third-party model checkpoint is shipped.
Qt and PySide are dynamically linked. Matching source releases are available
from https://download.qt.io/archive/qt/6.9/6.9.3/ and
https://download.qt.io/official_releases/QtForPython/pyside6/PySide6-6.9.3-src/ .
See LICENSE, NOTICE, THIRD_PARTY.md, notices/ and inventory.json in release/
under Contents/Resources on macOS or _internal on Windows.
"""


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def bundle_terms(folder):
    for name in TERMS:
        if not (ROOT / name).read_text(encoding="utf-8").strip():
            raise ValueError(f"Empty licence document: {name}")
        shutil.copyfile(ROOT / name, folder / name)


def build_inventory(folder, public, crates):
    """Record a conservative build environment inventory, including tool notices."""
    notices = folder / "notices"
    notices.mkdir(parents=True)
    bundle_terms(folder)
    inventory = []
    for dist in sorted(metadata.distributions(), key=lambda d: d.name.casefold()):
        name = dist.name.lower().replace("_", "-")
        if name in EXCLUDE:
            continue
        if not re.fullmatch("[a-z0-9.-]+", name) or name.startswith("."):
            raise ValueError(f"Invalid distribution name {name}")
        files = [Path(f.locate()) for f in dist.files or ()
                 if LICENSE.fullmatch(f.name) and ("dist-info" in f.parts[0] or name == "onnxruntime")]
        files.extend(NOTICES / f for f in SUPPLEMENT.get(name, []))
        refs = []
        for n, source in enumerate(files):
            dest = notices / f"{name}-{n}-{source.name}"
            shutil.copyfile(source, dest)
            refs.append({"file": dest.relative_to(folder).as_posix(), "sha256": file_sha(dest)})
        inventory.append(dict(name=name, version=dist.version, notices=refs,
                              licence=dist.metadata.get("License-Expression") or dist.metadata.get("License")))
    py_notice = next((p for p in (Path(sysconfig.get_path("stdlib")) / "LICENSE.txt",
                                  Path(sys.base_prefix) / "LICENSE.txt") if p.is_file()), None)
    if not py_notice:
        raise RuntimeError("Missing Python runtime notice")
    shutil.copyfile(py_notice, notices / "Python-LICENSE.txt")
    inventory.append(dict(name="Python", version=platform.python_version(),
                          notices=[{"file": "notices/Python-LICENSE.txt", "sha256": file_sha(py_notice)}]))
    for dep in sorted(crates,key=lambda row:(row["name"],row["version"])):
        if dep["source"] is None:
            continue
        directory = Path(dep["manifest_path"]).parent
        refs = []
        for source in sorted(directory.iterdir()):
            if source.is_file() and source.name.lower().startswith(("licence","license","notice","copyright")):
                dest = notices / f"rust-{dep['name']}-{dep['version']}-{source.name}"
                shutil.copyfile(source,dest)
                refs.append(dict(file=dest.relative_to(folder).as_posix(),sha256=file_sha(dest)))
        inventory.append(dict(name="rust/"+dep["name"],version=dep["version"],
                              notices=refs,licence=dep["license"]))
    missing = [r["name"] for r in inventory if not r["notices"]]
    if missing and public:
        raise RuntimeError(f"Missing notices for {missing}")
    code = sorted((ROOT / "deeptrainer").rglob("*.py")) + [ENTRY, Path(__file__), ROOT / "requirements.txt",
                                                    WINDOWS_SETUP, *(ROOT / name for name in TERMS)]
    code.extend(sorted((ROOT/"native/src").rglob("*.rs")))
    code.extend(ROOT/p for p in ("native/Cargo.toml","native/Cargo.lock","native/build.rs",
                                 "scripts/build_native.py","scripts/prove_native.py"))
    sources = {p.relative_to(ROOT).as_posix(): file_sha(p) for p in code}
    manifest = dict(version=VERSION, source=digest(sources), sources=sources, system=platform.platform(),
                    architecture=platform.machine(), public_candidate=public,
                    sample={"name": "DeepTrainer-Test-Vectors.json", "sha256": file_sha(VECTORS),
                            "redistribution": "reviewed" if public else "local development only"},
                    external_checkpoints="Excluded, including all Pythia revisions",
                    inventory_scope="Build environment including bundling tools, excluding pytest and transformers",
                    dependencies=inventory, missing_notices=missing, package_validation="unverified")
    write_json(folder / "inventory.json", manifest)
    (folder / "INSTALL.txt").write_text(INSTALL, encoding="utf-8")
    # Include existing numerical evidence as a scoped source-run record only.
    real = ROOT / "evidence/real.json"
    if real.is_file():
        evidence = json.loads(real.read_text(encoding="utf-8"))
        write_json(folder / "source-validation.json", {
            "scope": "Separate source checks only. Packaged runtime unverified.",
            "platform": evidence["platform"], "reference": evidence["reference"],
            "torch": evidence["torch"], "transformers": evidence["transformers"],
            "checks": [{"revision": c["revision"],
                        "max_abs_error": max(v["max_abs_error"] for v in c["comparisons"])}
                       for c in evidence["checkpoints"]]})
    return manifest


def spec_text(folder, identity, runtime, *, store=False, icon=None):
    """Use PyInstaller's standard PySide and torch hooks plus the worker modules."""
    hidden = ["deeptrainer." + path.stem for path in (ROOT / "deeptrainer").glob("*.py") if path.stem != "__init__"]
    hidden.append("_deeptrainer_native")
    data = [(str(VECTORS), "requirements"), (str(folder), "release")]
    if not store:
        data.append((str(VECTORS), "addons/requirements"))
        for name in ("__init__", "native", "common", "worker", "models", "real", "inference",
                     "optional", "frameworks", "interpret_lab", "studies", "library",
                     "library_preferences", "store", "hub", "rotary"):
            data.append((str(ROOT/"deeptrainer"/(name+".py")), "addons/deeptrainer"))
    return f"""
from pathlib import Path
from PyInstaller.utils.hooks import copy_metadata
data = {data!r}
for distribution in {RESOURCES!r}:
    data += copy_metadata(distribution)
a = Analysis([{str(ENTRY)!r}], pathex=[{str(runtime)!r},{str(ROOT)!r}], datas=data,
             hiddenimports={sorted(hidden)!r}, excludes={EXCLUDE!r})
modules = {{m[0] for m in a.pure}}
if any(Path(item[1]).resolve().parent == Path({str(runtime)!r}).resolve() and Path(item[0]).stem == "_deeptrainer_native" for item in a.binaries):
    modules.add("_deeptrainer_native")
missing = set({hidden!r}) - modules
if missing:
    raise RuntimeError(f"Missing worker modules: {{missing}}")
pyz = PYZ(a.pure)
exe = EXE(pyz, a.scripts, [], name="DeepTrainer", exclude_binaries=True, strip=False,
          upx=False, console=False, icon={str(icon) if icon else None!r}, target_arch={"'arm64'" if MAC else "None"},
          codesign_identity={identity if MAC else None!r})
bundle = COLLECT(exe, a.binaries, a.datas, name="DeepTrainer", strip=False, upx=False)
""" + (f"""
app = BUNDLE(bundle, name="DeepTrainer.app", bundle_identifier="com.deeptrainer.desktop",
             version={VERSION!r}, info_plist={{"CFBundleVersion": {VERSION!r},
                                              "NSHighResolutionCapable": True}})
""" if MAC else "")


def publisher(public):
    if not public:
        return None
    if os.environ.get("DEEPTRAINER_SAMPLE_REVIEW_SHA256") != file_sha(VECTORS):
        raise RuntimeError("A redistribution review matching the sample SHA-256 is required")
    if MAC:
        identity = os.environ.get("DEEPTRAINER_MAC_IDENTITY", "")
        if not identity.startswith("Developer ID Application: "):
            raise RuntimeError("Set DEEPTRAINER_MAC_IDENTITY to the full Developer ID Application name")
    else:
        identity = os.environ.get("DEEPTRAINER_WINDOWS_THUMBPRINT", "")
        if not re.fullmatch("[0-9a-fA-F]{40}", identity):
            raise RuntimeError("Set DEEPTRAINER_WINDOWS_THUMBPRINT to the publisher certificate thumbprint")
    return identity


def verify_candidate(product, identity, sign_windows=False):
    if MAC:
        subprocess.run(["/usr/bin/codesign", "--verify", "--deep", "--strict", "--all-architectures",
                        product], check=True)
        details = subprocess.check_output(["/usr/bin/codesign", "-dv", "--verbose=4", product],
                                          text=True, stderr=subprocess.STDOUT)
        if f"Authority={identity}" not in details.splitlines():
            raise RuntimeError("Unexpected macOS publisher")
    else:
        exe = product / "DeepTrainer.exe"
        if sign_windows:
            subprocess.run(["signtool", "sign", "/sha1", identity, "/fd", "SHA256", "/tr",
                            os.environ["DEEPTRAINER_TIMESTAMP_URL"], "/td", "SHA256", exe], check=True)
        subprocess.run(["signtool", "verify", "/pa", "/all", exe], check=True)
        actual = subprocess.check_output([
            "powershell.exe", "-NoProfile", "-NonInteractive", "-Command",
            "(Get-AuthenticodeSignature -LiteralPath $env:DEEPTRAINER_CANDIDATE).SignerCertificate.Thumbprint"
        ], env={**os.environ, "DEEPTRAINER_CANDIDATE": str(exe)}, text=True).strip()
        if actual.casefold() != identity.casefold():
            raise RuntimeError("Unexpected Windows publisher")


def disk_image(dist, stage, identity):
    """Build from a fresh distribution only, so unrelated files cannot enter the image."""
    image = stage / f"DeepTrainer-{VERSION}-arm64.dmg"
    link = dist / "Applications"
    link.symlink_to("/Applications", target_is_directory=True)
    try:
        subprocess.run(["/usr/bin/hdiutil", "create", "-volname", "DeepTrainer", "-srcfolder", dist,
                        "-format", "UDZO", "-fs", "HFS+", image], check=True)
    finally:
        link.unlink()
    if identity:
        subprocess.run(["/usr/bin/codesign", "--sign", identity, "--timestamp", image], check=True)
        subprocess.run(["/usr/bin/codesign", "--verify", "--strict", image], check=True)
    subprocess.run(["/usr/bin/hdiutil", "verify", image], check=True)
    return image.rename(dist / image.name)


def windows_setup(dist, identity):
    script = dist / WINDOWS_SETUP.name
    shutil.copyfile(WINDOWS_SETUP, script)
    if identity:
        subprocess.run(["signtool", "sign", "/sha1", identity, "/fd", "SHA256", "/tr",
                        os.environ["DEEPTRAINER_TIMESTAMP_URL"], "/td", "SHA256", script], check=True)
        subprocess.run(["signtool", "verify", "/pa", "/all", script], check=True)
    return script


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("build_root", type=Path)
    parser.add_argument("--public", action="store_true", help="Require release review and publisher signing")
    args = parser.parse_args()
    root = args.build_root.resolve()
    if root.is_relative_to(ROOT) or not root.is_dir():
        parser.error("Use an existing external build directory outside the source tree")
    if MAC:
        if platform.machine() != "arm64":
            parser.error("Build on an Apple silicon Mac in a native arm64 environment")
    elif sys.platform != "win32" or platform.machine().lower() not in ("x86_64", "amd64") or sys.maxsize < 2**32:
        parser.error("Use macOS arm64 or Windows x64")
    identity = publisher(args.public)
    base = root / "package"
    for name in ("tmp", "cache", "work"):
        (base / name).mkdir(exist_ok=True, parents=True)
    os.environ.update(PYINSTALLER_CONFIG_DIR=str(base / "cache"), PYTHONDONTWRITEBYTECODE="1",
                      PYINSTALLER_STRICT_BUNDLE_CODESIGN_ERROR="1", HF_HUB_OFFLINE="1",
                      HF_HOME=str(base / "cache/hf"), TORCH_HOME=str(base / "cache/torch"),
                      XDG_CACHE_HOME=str(base / "cache"), **{v: str(base / "tmp") for v in ("TMP", "TEMP", "TMPDIR")})
    stage = Path(tempfile.mkdtemp(dir=base, prefix="stage-"))
    folder = stage / "release"
    runtime, crates = build_native(root)
    manifest = build_inventory(folder, args.public, crates)
    spec = base / "DeepTrainer.spec"
    spec.write_text(spec_text(folder, identity, runtime), encoding="utf-8")
    subprocess.run([sys.executable, "-m", "PyInstaller", "--noconfirm", "--workpath", base / "work",
                    "--distpath", stage / "out", spec], check=True, cwd=base)
    product = stage / "out" / ("DeepTrainer.app" if MAC else "DeepTrainer")
    data = product / ("Contents/Resources" if MAC else "_internal")
    if file_sha(data / "requirements" / VECTORS.name) != manifest["sample"]["sha256"]:
        raise RuntimeError("Sample missing or corrupt")
    if file_sha(data / "release/inventory.json") != file_sha(folder / "inventory.json"):
        raise RuntimeError("Inventory missing or corrupt")
    for name in TERMS:
        if file_sha(data / "release" / name) != manifest["sources"][name]:
            raise RuntimeError(f"Licence document missing or corrupt: {name}")
    for relative, sha in manifest["sources"].items():
        if file_sha(ROOT / relative) != sha:
            raise RuntimeError(f"Source changed during assembly: {relative}")
    if args.public:
        verify_candidate(product, identity, sign_windows=True)
    dist = base / "dist"
    if dist.exists():
        dist = base / f"dist-{VERSION}-{uuid.uuid4().hex[:8]}"
    dist.mkdir()
    destination = dist / product.name
    if MAC:
        product.rename(destination)
    else:
        # A private temporary directory on Windows has owner-only ACLs.
        # Create the installation copy under dist so it inherits that folder's
        # normal user access without modifying any existing permissions.
        shutil.copytree(product, destination)
    shutil.copyfile(folder / "INSTALL.txt", dist / "INSTALL.txt")
    write_json(dist / "build.json", dict(version=VERSION, source=manifest["source"],
               publisher=identity, verified_signature=args.public, product=destination.name,
               links={f.relative_to(destination).as_posix():f.readlink().as_posix()
                      for f in sorted(destination.rglob("*")) if f.is_symlink()},
               file_sha256={f.relative_to(destination).as_posix(): file_sha(f)
                            for f in sorted(destination.rglob("*")) if f.is_file() and not f.is_symlink()}))
    print(f"DeepTrainer {VERSION}: {destination}", flush=True)
    print("build.json SHA-256:", file_sha(dist / "build.json"), flush=True)
    installer = disk_image(dist, stage, identity) if MAC else windows_setup(dist, identity)
    print(f"{installer.name} SHA-256: {file_sha(installer)}", flush=True)


if __name__ == "__main__":
    main()
