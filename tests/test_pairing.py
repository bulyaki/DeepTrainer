"""Pairing consent, local DNS-SD and per-peer admission over real TLS sockets."""
import json
import socket
import subprocess
import sys
import time
from types import SimpleNamespace

from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QApplication, QInputDialog, QMessageBox
import pytest

from deeptrainer import discovery, fleet, fleet_ui, models, pairing, pipeline
from deeptrainer.host import ClientHost
from deeptrainer.host_ui import HostWindow
from tests.test_network_host import client


def test_invitation_rejects_stale_ambiguous_and_unsafe_addresses(tmp_path):
    host = ClientHost(tmp_path/"private",64<<20,64<<20)
    text = pairing.invitation(host,"::1",8751)
    endpoint = pairing.parse_invitation(text)
    assert endpoint == dict(url="https://[::1]:8751", token=host.token, fingerprint=host.fingerprint)
    original = json.loads(text)
    changes = [dict(url=url) for url in (
        "https://user@127.0.0.1:8751","http://127.0.0.1:8751","https://127.0.0.1:8751/path",
        "https://localhost:8751","https://[::1]junk:8751","https://[::]:8751","https://[ff02::1]:8751",
        "https://127.0.0.1:8751?","https://[::1]:99999","https://0.0.0.0:1234")]
    changes += [dict(expires=1),dict(expires=True),dict(expires=int(time.time())+86400),
                dict(token=None),dict(fingerprint="wrong"),dict(extra=True)]
    for bad in [json.dumps(dict(original,**fields)) for fields in changes] + [
            text[:-1]+',"token":"duplicate"}',text[:20],text*20]:
        with pytest.raises(ValueError) as error:
            pairing.parse_invitation(bad)
        assert host.token not in str(error.value)
    fleet.validate_endpoint(dict(endpoint,url="https://[fe80::1%en0]:8751"))


@pytest.mark.skipif(sys.platform!="darwin",reason="Uses the built-in macOS Bonjour daemon")
def test_ipv6_bonjour_only_advertises_public_fields(tmp_path):
    host = ClientHost(tmp_path/"private",64<<20,64<<20)

    def scan():
        return [row for row in discovery.discover(.45,"::1") if row["fingerprint"]==host.fingerprint]

    with discovery.Responder("::1",8751,host.fingerprint):
        rows = scan()
        assert len(rows)==1 and rows[0]["url"]=="https://[::1]:8751"
        assert set(rows[0])=={"name","url","fingerprint"} and host.token not in str(rows)
    assert not scan()


def test_desktop_ipv6_consent_import_and_stop(tmp_path,monkeypatch):
    app = QApplication.instance() or QApplication([])
    settings = QSettings(str(tmp_path/"test.ini"),QSettings.Format.IniFormat)
    monkeypatch.setattr(fleet_ui,"QSettings",lambda *_:settings)
    monkeypatch.setattr(fleet_ui.QSettings,"Status",QSettings.Status,raising=False)
    host,controller = HostWindow(),fleet_ui.FleetWindow()
    with socket.socket(socket.AF_INET6) as sock:
        sock.bind(("::1",0))
        port = sock.getsockname()[1]
    host.bind.setText("::1")
    host.port.setValue(port)
    host.path.setText(str(tmp_path/"client"))
    host.show()
    controller.show()
    app.processEvents()
    try:
        assert not host.server and not host.invite.isEnabled()
        with pytest.raises(OSError):
            socket.create_connection(("::1",port),timeout=1)
        host.launch.click()
        assert host.invite.isEnabled() and host.responder is None
        assert host.url.text()==f"https://[::1]:{port}"
        text = pairing.invitation(host.server.host,"::1",port)
        monkeypatch.setattr(QInputDialog,"getText",lambda *_:(text,True))
        monkeypatch.setattr(QMessageBox,"question",lambda *_:QMessageBox.StandardButton.No)
        controller.pair.click()
        assert not controller._endpoints()
        monkeypatch.setattr(QMessageBox,"question",lambda *_:QMessageBox.StandardButton.Yes)
        controller.pair.click()
        ep, = controller._endpoints()
        assert fleet.status([ep])[0]["disk"]==host.disk.value()<<20
        controller.save.click()
        assert ep["token"] not in settings.value(fleet_ui.PROFILE_KEY)
        assert "401" in fleet.status([dict(ep,token="rejected")])[0]["error"]
        host.launch.click()
        assert "unavailable" in fleet.status([ep])[0]["error"]
        host.launch.click()
        assert "error" not in fleet.status([ep])[0]
    finally:
        host.close()
        controller.close()
    assert "unavailable" in fleet.status([ep])[0]["error"]


def test_desktop_controller_with_headless_peer_checks_disk_before_first_upload(tmp_path):
    ctx = SimpleNamespace(memory=1<<30,disk=1<<30,work=tmp_path,check=lambda:None)
    model = models.inspect_model()
    manifest = tmp_path/pipeline.export(model,pipeline.plan(model,2,3,ctx),ctx)
    root = tmp_path/"headless"
    # Block Qt imports even if this desktop test environment has Qt installed.
    code = "import runpy,sys;sys.modules['PySide6']=None;runpy.run_module('deeptrainer',run_name='__main__')"
    proc = subprocess.Popen([sys.executable,"-c",code,"--host",str(root),"--port","0",
                             "--bind","::1","--disk-mib","1"],stdout=subprocess.PIPE,text=True)
    try:
        deadline = time.monotonic()+10
        while not (root/"fingerprint.txt").exists():
            assert proc.poll() is None and time.monotonic()<deadline
            time.sleep(.01)
        url = proc.stdout.readline().strip()
        endpoint = dict(url=url,fingerprint=(root/"fingerprint.txt").read_text(),
                        token=(root/"pairing-token.txt").read_text())
        assert url.startswith("https://[::1]:") and endpoint["token"] not in url
        with client(tmp_path/"first") as first:
            peers = [first,endpoint]
            full = root/"full.safetensors"
            full.write_bytes(bytes(1<<20))
            with pytest.raises(ValueError,match="Client 2.*cache"):
                fleet.deploy(peers,manifest)
            assert not list((tmp_path/"first").glob("*.safetensors"))
            full.unlink()
            progress = []
            update = lambda i,message:progress.append((i,message))
            result = fleet.deploy(peers,manifest,update)
            assert {i for i,message in progress if "sent" in message} == {0,1}
            output = fleet.infer(peers,manifest,[1,3,7],update)
            assert output["stages"][1]["input_bytes"]==96
            assert any("96 activation bytes in" in message for i,message in progress if i==1)
            fleet.stop(peers,result["deployment"])
    finally:
        proc.terminate()
        proc.wait(timeout=10)
