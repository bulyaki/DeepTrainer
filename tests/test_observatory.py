"""Run journal timing, metric comparison and scope boundaries."""
import csv
from datetime import datetime, timezone
import json
import os
from types import SimpleNamespace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import pytest
from PySide6.QtWidgets import QApplication

from deeptrainer.observatory import Observatory, _record


def stamp(second):
    return datetime.fromtimestamp(second, timezone.utc).isoformat()


def job(jid, intervals, **extra):
    events = [{"timestamp": stamp(s), "type":kind} for s,kind in intervals]
    return dict(id=jid, operation="train", state=events[-1]["type"], created=events[0]["timestamp"],
                events=events, params={"prompt":"confidential"}, **extra)


def test_queue_resume_pause_eta_and_terminal_duration():
    d = job("a", [(1,"queued"),(3,"running"),(5,"paused"),(10,"running")], fraction=.5)
    observations = [(3,.1,""), (4,.3,""), (10,.4,""), (11,.5,"")]
    row = _record(d,12, observations)
    assert row["metrics"] == {"elapsed_s":11,"queued_s":2,"running_s":4,"paused_s":5}
    assert row["eta_s"] == pytest.approx(5)
    assert _record(d,18, observations)["eta_s"] is None  # stopped reporting progress
    assert _record(d,12, [(3,.1,""),(10,.5,"")])["eta_s"] is None  # no rate across a pause
    assert _record(d,12, [(9,.8,""),(10,.5,"")])["eta_s"] is None  # stage restarted
    cancelled = job("a", [(1,"queued"),(2,"cancelling"),(2,"cancelled")])
    record = _record(cancelled,200)
    assert record["metrics"]["elapsed_s"] == 1
    assert record["metrics"]["running_s"] == 0
    assert record["fraction"] is None and record["eta_s"] is None


def test_jepa_depth_series_preserves_missing_and_zero():
    d = job("a", [(1,"queued"),(3,"running"),(5,"succeeded")],
            result={"layers":[{"layer":0, "effective_rank":2, "mean_drift":None},
                              {"layer":1, "effective_rank":3, "mean_drift":0}],
                    "frames":["private pixels"], "mean_error":None})
    d["operation"] = "jepa_analyze"
    row = _record(d,8)
    assert row["series"]["effective_rank"] == [[0,2],[1,3]]
    assert row["series"]["mean_drift"] == [[1,0]]
    assert "mean_error" not in row["metrics"]
    assert "private pixels" not in json.dumps(row)


def test_inspect_compare_filter_and_export(tmp_path):
    app = QApplication.instance() or QApplication([])
    jobs = {}
    for i, loss in enumerate((4., 1.5)):
        jobs[str(i)] = job(str(i), [(i,"queued"),(i+1,"running"),(i+4,"succeeded")],
                           result={"history":[{"step":2,"loss":loss+1}, {"step":4,"loss":loss,
                                  "held_out":{"loss":7.-loss}}], "prompt":"confidential"})
    jobs["2"] = job("2", [(9,"queued"),(9,"failed")], error="private failure detail")
    jobs["3"] = job("3", [(10,"queued")], parent="2", message="private stage")
    p = SimpleNamespace(jobs=jobs, worker=None, active=None, read_only=False, closed=False)
    selection, cancellation = [], []
    w = Observatory(p, None, selection.append, cancellation.append)
    w.show()
    app.processEvents()
    assert w.timer.isActive()
    w.select_job("1")
    w.compare_to("0")
    w.set_metric("curve:held_out.loss")
    assert w.points.rowCount() == 2
    data = w.snapshot()
    assert data["delta"]["last.loss"] == -2.5
    assert data["delta"]["last.held_out.loss"] == 2.5
    assert not w.stop.isEnabled()
    w.jump.click()
    assert selection == ["1"]
    path = tmp_path / "comparison.csv"
    w.export_csv(path)
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert [(r["coordinate"],r["value"]) for r in rows if r["job"]=="1" and r["measure"]=="loss"] == [
        ("2","2.5"), ("4","1.5")]
    w.set_filter(state="failed")
    assert w.runs.rowCount() == 1 and w.selected == "2"
    assert w.detail.text() == "private failure detail"
    w.select_job("3")
    assert w.stop.isEnabled() and "Retry of" in w.detail.text()
    w.stop.click()
    assert cancellation == ["3"]
    restricted = w.snapshot(allowed={"3"})
    assert restricted["runs"][0]["parent"] is None
    assert [r["id"] for r in restricted["runs"]] == ["3"]
    assert restricted["reference"] is None and not restricted["delta"] and not restricted["worker"]
    for snapshot in (data,restricted):
        sent = json.dumps(snapshot,allow_nan=False)
        assert "private" not in sent and "confidential" not in sent
    restricted["runs"][0]["metrics"].clear()
    assert w.snapshot(allowed={"3"})["runs"][0]["metrics"]
    w.set_filter("unknown")
    assert w.selected is None and not w.jump.isEnabled() and not w.stop.isEnabled()
    w.close()
    assert not w.timer.isActive()
