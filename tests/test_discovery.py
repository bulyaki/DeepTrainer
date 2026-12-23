"""Pairing boundaries, inventory and connection measurements on temporary loopback clients."""
from contextlib import contextmanager
from ipaddress import IPv4Network
import os
import socket
import threading
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import pytest
from PySide6.QtWidgets import QApplication

from deeptrainer import discovery, fleet
from deeptrainer.discovery_ui import DiscoveryDialog, InventoryDialog
from deeptrainer.host import ClientHost, Server
from deeptrainer.host_ui import HostWindow


_LOCAL = "127.0.0.1"


def test_discover_local_lifetimes_and_deduplication():
    def scan():
        return [r for r in discovery.discover(.3, _LOCAL) if r["fingerprint"] in ("a" * 64, "b" * 64)]

    with discovery.Responder(_LOCAL, 8751, "a" * 64):
        with discovery.Responder(_LOCAL, 8753, "b" * 64):
            rows = scan()
            assert len(rows) == 2 and all(set(r) == {"name", "fingerprint", "url"} for r in rows)
            assert {r["url"] for r in rows} == {"https://127.0.0.1:8751", "https://127.0.0.1:8753"}
        assert [r["fingerprint"] for r in scan()] == ["a" * 64]
    assert not scan()


def test_spoofed_and_malformed_records_are_discarded():
    nonce = b"c" * 32
    packet = b"DEEPTRAINER/1 HERE " + nonce + b" 8751 " + b"a" * 64 + b" test"
    net = IPv4Network("127.0.0.0/8")
    assert discovery._decode(packet, nonce, _LOCAL, net)["url"] == "https://127.0.0.1:8751"
    assert discovery._decode(packet, b"d" * 32, _LOCAL, net) is None
    assert discovery._decode(packet, nonce, "10.0.0.1", net) is None
    for bad in (packet + b" bad", packet + b"\xff", packet.replace(b"8751", b"65536"), packet * 2,
                packet.replace(b"test", b"<img>"), packet.replace(b"a" * 64, b"f" * 62)):
        assert discovery._decode(bad, nonce, _LOCAL, net) is None


def test_inventory_missing_and_invalid_readings(tmp_path):
    profile = discovery.inventory(tmp_path)
    assert profile["ram_total"] > 0 and profile["disk_total"] > 0
    missing = discovery.validate_inventory(dict(profile, gpus=[], ram_available=None, token="bad"))
    assert missing["gpus"] == [] and missing["ram_available"] is None and "token" not in missing
    for override in (dict(ram_available=-1), dict(disk_free=profile["disk_total"]+1), dict(threads=True),
                     dict(cpu="x" * 129), dict(gpus=[dict(name="gpu", backend="test", unified=1)])):
        with pytest.raises(ValueError):
            discovery.validate_inventory(dict(profile, **override))


@contextmanager
def _server(path):
    host = ClientHost(path, 64 << 20, 64 << 20)
    with Server(host, _LOCAL, 0) as server:
        thread = threading.Thread(target=server.serve_forever, args=(.05,), daemon=True)
        thread.start()
        try:
            yield dict(url=f"https://127.0.0.1:{server.server_port}", fingerprint=host.fingerprint, token=host.token)
        finally:
            server.shutdown()
            thread.join(2)


def test_authentication_and_live_measurements(tmp_path):
    with _server(tmp_path / "paired") as ep:
        for changed in (dict(ep, token="wrong"), dict(ep, fingerprint="f" * 64)):
            with pytest.raises(ValueError):
                discovery.probe(changed)
            assert set(fleet.status([changed])[0]) == {"error"}
        with pytest.raises(ValueError):
            fleet._request(ep, "POST", "/v1/probe", data=dict(echo="x" * (512 << 10)))
        observed = discovery.probe(ep)
        assert observed["mbps"] > 0 and observed["latency_ms"] > 0 and observed["gflops"] > 0
        state = fleet.status([ep])[0]
        assert state["inventory"]["ram_total"] > 0 and state["memory"] == 64 << 20
        assert state["requests"] == 0 and state["active"] is None


def _until(app, condition):
    end = time.monotonic() + 6
    while not condition():
        app.processEvents()
        time.sleep(.01)
        assert time.monotonic() < end


def test_private_by_default_and_picker_explicit_trust(tmp_path, monkeypatch):
    app = QApplication.instance() or QApplication([])
    host = HostWindow()
    with socket.socket() as unused:
        unused.bind((_LOCAL, 0))
        host.port.setValue(unused.getsockname()[1])
    host.path.setText(str(tmp_path / "client"))
    host.show()
    try:
        host.launch.click()
        assert host.server and host.responder is None and host.approve.isEnabled()
        host.launch.click()
        host.visible_on_lan.setChecked(True)
        host.launch.click()
        assert host.responder and not host.visible_on_lan.isEnabled()
        scan = discovery.discover
        monkeypatch.setattr(discovery, "discover", lambda: scan(.3, _LOCAL))
        picker = DiscoveryDialog()
        selected = []
        picker.selected.connect(lambda *args: selected.append(args))
        picker.show()
        _until(app, picker.refresh.isEnabled)
        for i, entry in enumerate(picker.records):
            if entry["fingerprint"] == host.pin.text():
                picker.table.selectRow(i)
        assert not picker.choose.isEnabled()
        assert picker.fingerprint.text() == host.pin.text()
        picker.verified.click()
        picker.choose.click()
        assert selected == [(host.url.text(), host.pin.text())]
        view = InventoryDialog([dict(url=host.url.text(), fingerprint=host.pin.text(), token=host.secret.text())])
        view.show()
        _until(app, view.refresh.isEnabled)
        assert "1 of 1" in view.summary.text()
        assert "available" in view.table.item(0, 3).text()
        view.close()
    finally:
        host.close()
    assert not host.responder and not host.server
