"""Build and round-trip a DeepTrainer x64 desktop MSIX with the Windows SDK."""
import argparse
import os
from pathlib import Path
import platform
import re
import shutil
import struct
import subprocess
import sys
import tempfile
from xml.etree import ElementTree as ET

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import package
from scripts.packaging.icons import write_icon

DEVELOPER_NAME = "DeepTrainer.Local"
DEVELOPER_PUBLISHER = "CN=DeepTrainer Local"
LOGOS = {"StoreLogo": 50, "Square44x44Logo": 44, "Square150x150Logo": 150}
APP = "http://schemas.microsoft.com/appx/manifest/foundation/windows10"
UAP = "http://schemas.microsoft.com/appx/manifest/uap/windows10"
RESCAP = "http://schemas.microsoft.com/appx/manifest/foundation/windows10/restrictedcapabilities"


def validate_identity(name, publisher, display_publisher, version, public):
    if not re.fullmatch(r"[A-Za-z0-9.-]{3,50}", name) or name in (".", "..", "..."):
        raise ValueError("Invalid package identity name")
    if not re.fullmatch(r"CN=[^\x00-\x1f]+", publisher) or not publisher[3:].strip():
        raise ValueError("Expected a publisher distinguished name starting with CN=")
    if not display_publisher.strip() or len(display_publisher) > 256:
        raise ValueError("Expected a publisher display name")
    if (not re.fullmatch(r"[1-9][0-9]{0,4}\.\d{1,5}\.\d{1,5}\.0", version, re.ASCII)
            or any(int(field) > 65535 for field in version.split("."))):
        raise ValueError("Use a numeric Store version Major.Minor.Build.0 with a positive major")
    if public and (name == DEVELOPER_NAME or publisher == DEVELOPER_PUBLISHER):
        raise ValueError("Public builds require the Partner Center identity and publisher")


def manifest(name, publisher, display_publisher, version):
    root = ET.Element("Package", xmlns=APP, IgnorableNamespaces="uap rescap",
                      **{"xmlns:uap": UAP, "xmlns:rescap": RESCAP})
    ET.SubElement(root, "Identity", Name=name, Publisher=publisher,
                  Version=version, ProcessorArchitecture="x64")
    properties = ET.SubElement(root, "Properties")
    ET.SubElement(properties, "DisplayName").text = "DeepTrainer"
    ET.SubElement(properties, "PublisherDisplayName").text = display_publisher
    ET.SubElement(properties, "Logo").text = r"Assets\StoreLogo.png"
    ET.SubElement(ET.SubElement(root, "Dependencies"), "TargetDeviceFamily",
                  Name="Windows.Desktop", MinVersion="10.0.19041.0", MaxVersionTested="10.0.26100.0")
    ET.SubElement(ET.SubElement(root, "Resources"), "Resource", Language="en-US")
    application = ET.SubElement(ET.SubElement(root, "Applications"), "Application",
                                Id="DeepTrainer", Executable="DeepTrainer.exe",
                                EntryPoint="Windows.FullTrustApplication")
    ET.SubElement(application, "uap:VisualElements", DisplayName="DeepTrainer",
                  Description="Inspect models, visualize experiments and share inference.",
                  BackgroundColor="#101721", Square44x44Logo=r"Assets\Square44x44Logo.png",
                  Square150x150Logo=r"Assets\Square150x150Logo.png")
    ET.SubElement(ET.SubElement(root, "Capabilities"), "rescap:Capability", Name="runFullTrust")
    ET.indent(root)
    return ET.tostring(root, encoding="utf-8", xml_declaration=True)


def executable_icon(stage):
    # An ICO directory may contain PNG frames at their native resolutions.
    frames = []
    sizes = (16, 24, 32, 48, 64, 128, 256)
    offset = 6 + 16 * len(sizes)
    icon = stage / "DeepTrainer.ico"
    with icon.open("wb") as stream:
        stream.write(struct.pack("<HHH", 0, 1, len(sizes)))
        for size in sizes:
            path = stage / f"icon-{size}.png"
            write_icon(path, size)
            data = path.read_bytes()
            frames.append(data)
            stream.write(struct.pack("<BBBBHHII", size % 256, size % 256, 0, 0,
                                     1, 32, len(data), offset))
            offset += len(data)
        stream.writelines(frames)
    return icon


def collect(base, stage, public):
    runtime, crates = package.build_native(base)
    release = stage / "release"
    inventory = package.build_inventory(release, public, crates)
    (release / "INSTALL.txt").write_text(
        "Launch DeepTrainer from Start. Use Windows Settings to remove the application.\n"
        "Keep models and projects outside the installation directory.\n"
        "Qt and PySide are dynamically linked. Matching sources are available at\n"
        "https://download.qt.io/archive/qt/6.9/6.9.3/ and\n"
        "https://download.qt.io/official_releases/QtForPython/pyside6/PySide6-6.9.3-src/\n",
        encoding="utf-8")
    spec = base / "DeepTrainer-Store.spec"
    spec.write_text(package.spec_text(release, None, runtime, store=True,
                                      icon=str(executable_icon(stage))), encoding="utf-8")
    # An installed desktop copy in the build environment must not shadow this checkout.
    search = [str(runtime), str(ROOT)]
    if os.environ.get("PYTHONPATH"):
        search.append(os.environ["PYTHONPATH"])
    subprocess.run([sys.executable, "-m", "PyInstaller", "--noconfirm", "--workpath",
                    base / "work", "--distpath", stage, spec], check=True, cwd=base,
                   env=dict(os.environ, PYTHONPATH=os.pathsep.join(search)))
    product = stage / "DeepTrainer"
    data = product / "_internal"
    for relative, digest in inventory["sources"].items():
        if package.file_sha(ROOT / relative) != digest:
            raise ValueError(f"Source changed during assembly: {relative}")
    for filename in (*package.TERMS, "inventory.json"):
        if package.file_sha(data / "release" / filename) != package.file_sha(release / filename):
            raise ValueError(f"Corrupt release metadata: {filename}")
    if package.file_sha(data / "requirements" / package.VECTORS.name) != inventory["sample"]["sha256"]:
        raise ValueError("Corrupt sample")
    package.write_json(product / "DeepTrainerStore.json", {"store": "windows"})
    return product


def payload_files(product):
    files = {}
    names = set()
    for path in product.rglob("*"):
        key = path.relative_to(product).as_posix()
        if key.casefold() in names or path.is_symlink() or path.is_junction():
            raise ValueError(f"Ambiguous or linked MSIX path: {key}")
        names.add(key.casefold())
        if path.is_file():
            files[key] = package.file_sha(path)
    required = {"DeepTrainer.exe", "_internal/_deeptrainer_native.pyd", "DeepTrainerStore.json",
                "AppxManifest.xml", *(f"Assets/{logo}.png" for logo in LOGOS)}
    missing = required - files.keys()
    if missing:
        raise ValueError(f"Missing MSIX files: {sorted(missing)}")
    if (product / "_internal/addons").exists():
        raise ValueError("External research add-ons must be excluded")
    return files


def assemble(product, stage, xml, thumbprint):
    assets = product / "Assets"
    assets.mkdir()
    for name, size in LOGOS.items():
        write_icon(assets / f"{name}.png", size)
    (product / "AppxManifest.xml").write_bytes(xml)
    expected = payload_files(product)
    msix = stage / "DeepTrainer-x64.msix"
    subprocess.run(["makeappx.exe", "pack", "/d", product, "/p", msix], check=True)
    if thumbprint:
        subprocess.run(["signtool.exe", "sign", "/sha1", thumbprint, "/fd", "SHA256",
                        "/tr", "http://timestamp.digicert.com", "/td", "SHA256", msix], check=True)
        subprocess.run(["signtool.exe", "verify", "/pa", "/all", msix], check=True)
    unpacked = stage / "unpacked"
    subprocess.run(["makeappx.exe", "unpack", "/p", msix, "/d", unpacked], check=True)
    decoded = payload_files(unpacked)
    for relative, digest in expected.items():
        if decoded.get(relative) != digest:
            raise ValueError(f"Changed MSIX content: {relative}")
    package.write_json(stage / "msix.json", dict(
        identity=ET.fromstring(xml).find(f"{{{APP}}}Identity").attrib,
        signed=bool(thumbprint), version=package.VERSION, sha256=package.file_sha(msix),
        payload=expected))
    return msix


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("build_root", type=Path)
    parser.add_argument("--identity", default=DEVELOPER_NAME)
    parser.add_argument("--publisher", default=DEVELOPER_PUBLISHER)
    parser.add_argument("--publisher-display-name")
    parser.add_argument("--version")
    parser.add_argument("--public", action="store_true", help="Require release review and publisher signature")
    args = parser.parse_args()
    if args.public and not (args.version and args.publisher_display_name):
        parser.error("Supply --version and --publisher-display-name for public builds")
    identity = (args.identity, args.publisher, args.publisher_display_name or "DeepTrainer",
                args.version or "1.0.0.0")
    validate_identity(*identity, args.public)
    thumbprint = package.publisher(args.public)
    root = args.build_root.resolve()
    if not root.is_dir() or root.is_relative_to(ROOT):
        parser.error("Use an existing external build directory")
    if sys.platform != "win32" or platform.machine().lower() not in ("amd64", "x86_64") or sys.maxsize < 2**32:
        parser.error("Build with 64-bit Python on Windows x64")
    if not shutil.which("makeappx.exe") or (args.public and not shutil.which("signtool.exe")):
        parser.error("Add the Windows SDK x64 binaries to PATH")
    base = root / "msix"
    for name in ("tmp", "cache", "work"):
        (base / name).mkdir(parents=True, exist_ok=True)
    os.environ.update(PYINSTALLER_CONFIG_DIR=str(base / "cache"), PYTHONDONTWRITEBYTECODE="1",
                      HF_HUB_OFFLINE="1", HF_HOME=str(base / "cache/hf"), TORCH_HOME=str(base / "cache/torch"),
                      **{k: str(base / "tmp") for k in ("TMP", "TEMP", "TMPDIR")})
    stage = Path(tempfile.mkdtemp(dir=base, prefix="stage-"))
    product = collect(base, stage, args.public)
    result = assemble(product, stage, manifest(*identity), thumbprint)
    print(f"Verified MSIX: {result}")


if __name__ == "__main__":
    main()
