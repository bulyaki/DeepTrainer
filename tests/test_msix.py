"""Cross-platform checks for Store identity, launch surface and package inputs."""
from xml.etree import ElementTree as ET

import pytest
from PySide6.QtGui import QImage

from scripts import msix


def test_desktop_activation_and_brand_assets(tmp_path):
    identity = ("Research.DeepTrainer", "CN=Example & Partners", "Example & Partners", "1.8.1.0")
    msix.validate_identity(*identity, public=True)
    manifest = ET.fromstring(msix.manifest(*identity))
    ns = {"app": msix.APP, "uap": msix.UAP, "rescap": msix.RESCAP}
    assert manifest.find("app:Identity", ns).attrib == {
        "Name": identity[0], "Publisher": identity[1], "Version": identity[3],
        "ProcessorArchitecture": "x64"}
    launch, = manifest.findall("app:Applications/app:Application", ns)
    assert launch.get("Executable") == "DeepTrainer.exe"
    assert launch.get("EntryPoint") == "Windows.FullTrustApplication"
    assert [x.get("Name") for x in manifest.findall("app:Capabilities/*", ns)] == ["runFullTrust"]
    assert not manifest.findall(".//{*}Extension")
    visual = launch.find("uap:VisualElements", ns)
    for name, side in msix.LOGOS.items():
        logo = (manifest.findtext("app:Properties/app:Logo", namespaces=ns)
                if name == "StoreLogo" else visual.get(name))
        assert logo == f"Assets\\{name}.png"
        path = tmp_path / f"{name}.png"
        msix.write_icon(path, side)
        image = QImage(str(path))
        assert image.width() == image.height() == side
        assert image.pixelColor(0, 0) != image.pixelColor(side // 2, side // 4)


@pytest.mark.parametrize("name,publisher,version", [
    ("My.App", "CN=Example", "1.2.3"), ("My.App", "CN=Example", "1.2.3.4"),
    ("My.App", "CN=Example", "1.2.65536.0"), ("My.App", "CN=Example", "0.1.2.0"),
    ("Invalid name", "CN=Example", "1.2.3.0"), ("My.App", "Example", "1.2.3.0"),
    (msix.DEVELOPER_NAME, msix.DEVELOPER_PUBLISHER, "1.2.3.0"),
])
def test_invalid_public_identity(name, publisher, version):
    with pytest.raises(ValueError):
        msix.validate_identity(name, publisher, "Example", version, public=True)


def test_unsigned_release_cannot_start(monkeypatch, tmp_path):
    monkeypatch.setattr(msix.package, "MAC", False)
    monkeypatch.setattr(msix.sys, "argv", [
        "msix.py", str(tmp_path), "--public", "--identity", "Research.Test",
        "--publisher", "CN=Example", "--publisher-display-name", "Example", "--version", "1.2.3.0"])
    monkeypatch.setenv("DEEPTRAINER_SAMPLE_REVIEW_SHA256", msix.package.file_sha(msix.package.VECTORS))
    monkeypatch.delenv("DEEPTRAINER_WINDOWS_THUMBPRINT", raising=False)
    with pytest.raises(RuntimeError, match="THUMBPRINT"):
        msix.main()
    assert not list(tmp_path.iterdir())
