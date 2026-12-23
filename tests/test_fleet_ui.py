"""Desktop controls use the fleet API without contacting external clients."""
from __future__ import annotations
import json
import os
import threading
import time

os.environ.setdefault("QT_QPA_PLATFORM","offscreen")
import pytest
from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QApplication, QLineEdit

from deeptrainer import fleet, fleet_ui
from deeptrainer.desktop import style


def until(condition):
    start = time.monotonic()
    while not condition():
        QApplication.processEvents()
        time.sleep(.005)
        assert time.monotonic()-start<4
    QApplication.processEvents()


@pytest.fixture
def ui(tmp_path,monkeypatch):
    app = QApplication.instance() or QApplication([])
    style(app)
    profile = QSettings(str(tmp_path/"profiles.ini"),QSettings.Format.IniFormat)
    monkeypatch.setattr(fleet_ui,"QSettings",lambda *_:profile)
    monkeypatch.setattr(fleet_ui.QSettings,"Status",QSettings.Status,raising=False)
    path = tmp_path/"manifest.json"
    data = dict(schema="DEEPTRAINER.pipeline/1",revision="a"*64,
                config=dict(family="tiny",vocab=16,layers=2,max_positions=32,width=8),
                stages=[dict(start=i,stop=i+1,bytes=4096,sha256=str(i)*64) for i in range(2)])
    path.write_text(json.dumps(data))
    w = fleet_ui.FleetWindow()
    w.show()
    w.set_manifest(path)
    for i in range(2):
        for k,val in enumerate((f"https://machine-{i}:8751",str(i)*64,f"secret-token-{i}")):
            w.clients.cellWidget(i,k).setText(val)
    app.processEvents()
    yield w
    w.close()


def test_deploy_infer_monitor_and_unload(ui,monkeypatch):
    w = ui
    calls = []
    def states(entries,active=True):
        assert threading.current_thread()!=threading.main_thread()
        calls.append("status")
        return [dict(machine=f"Machine {i+1}",requests=2,last_ms=42.7,active=
                     dict(deployment=w.deployment,index=i,revision="a"*64,sha256=str(i)*64,
                          bytes=4096,start=i,stop=i+1) if active else None)
                for i in range(len(entries))]
    def deploy(entries,path,progress):
        assert len(entries)==2 and path==w.path.text()
        progress(0,"Uploading")
        return dict(machines=states(entries),deployment=w.deployment)
    def run(entries,path,ids,progress,last_only):
        assert threading.current_thread()!=threading.main_thread()
        assert last_only
        calls.append(tuple(ids))
        return dict(logits=[[0.,1.,2.]],elapsed_ms=11,deployment=w.deployment,
                    stages=[dict(index=i,ms=3.,elapsed_ms=5.,output_base64_bytes=2048) for i in range(2)])
    monkeypatch.setattr(fleet,"status",states)
    monkeypatch.setattr(fleet,"deploy",deploy)
    monkeypatch.setattr(fleet,"infer",run)
    monkeypatch.setattr(fleet,"stop",lambda entries,key:dict(machines=states(entries,False),deployment=key))
    assert not calls and not w.monitor.isChecked()
    w.deploy.click()
    assert w.busy and not w.infer.isEnabled()
    until(lambda:not w.busy)
    assert "2 of 2" in w.health.text() and w.status_table.item(0,1).text()=="Serving"
    assert w.status_table.item(1,2).text()=="2–2"
    assert w.monitor.isChecked() and w.poll.isActive()
    w.count.setValue(2)
    w.infer.click()
    until(lambda:not w.busy)
    assert calls[-3:]==[(1,3,7),(1,3,7,2),"status"]
    assert "2  2" in w.generated.text() and "66.52%" in w.ranking.text()
    assert w.status_table.item(1,7).text()=="5.00 ms"
    assert w.status_table.item(1,8).text()=="2 KiB"
    w.unload.click()
    until(lambda:not w.busy)
    assert w.status_table.item(1,1).text()=="Idle"
    w.poll.start(1)
    until(lambda:len(calls)>=6 and not w.busy)
    w.hide()
    assert not w.poll.isActive() and not w.monitor.isChecked()


def test_profile_privacy_and_validation(ui,monkeypatch):
    w = ui
    assert w.clients.cellWidget(0,2).echoMode()==QLineEdit.EchoMode.Password
    w.save.click()
    profile = w.settings.value(fleet_ui.PROFILE_KEY)
    assert "machine-1" in profile and "secret" not in profile and "token" not in profile
    another = fleet_ui.FleetWindow()
    assert another.clients.cellWidget(0,0).text()=="https://machine-0:8751"
    assert not another.clients.cellWidget(0,2).text()
    another.close()
    w.clients.cellWidget(0,0).setText("https://name:password@host:8751")
    w.save.click()
    assert w.settings.value(fleet_ui.PROFILE_KEY)==profile
    w.clients.cellWidget(0,0).setText("https://machine-0:8751")
    w.ids.setText("16")
    w.infer.click()
    assert not w.busy and "between 0 and 15" in w.summary.text()
    def blocked(*_):
        raise ValueError("secret-token-0 test")
    monkeypatch.setattr(fleet,"deploy",blocked)
    w.deploy.click()
    until(lambda:not w.busy)
    assert "[redacted]" in w.summary.text() and "secret" not in w.summary.text()
    w.clients.selectRow(0)
    w.remove.click()
    w.deploy.click()
    assert "one computer per stage" in w.summary.text()


def test_busy_hide_and_offline_row(ui,monkeypatch):
    w = ui
    release = threading.Event()
    def offline(_):
        release.wait(2)
        return [dict(error="Offline"),dict(machine="Desk",active=None,requests=0,last_ms=0)]
    monkeypatch.setattr(fleet,"status",offline)
    w.refresh.click()
    assert w.busy and not w.refresh.isEnabled()
    w.close()
    release.set()
    until(lambda:not w.busy)
    assert not w.poll.isActive()
    assert w.status_table.item(0,1).text()=="Offline"
    assert "1 of 2" in w.health.text()
