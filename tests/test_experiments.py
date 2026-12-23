import json
from types import SimpleNamespace

import pytest

from deeptrainer import experiments as exp
from deeptrainer.common import fixture


def ctx(root):
    root.mkdir(exist_ok=True)
    return SimpleNamespace(work=root, memory=1 << 28, disk=1 << 28,
                           check=lambda: None, progress=lambda *_: None)


def test_S10_T01(tmp_path):
    for name in ("cases.csv", "cases.jsonl"):
        path = tmp_path / name
        rows = fixture("CHANNEL")
        path.write_text("id,text\nA,hello\nB,test\nC,\n" if name.endswith("csv") else
                        "\n".join(map(json.dumps, rows + [{"id": "C", "text": ""}])))
        report = exp.preview({"dataset": str(path)}, ctx(tmp_path))
        assert report["primary_count"] == 12 and report["control_count"] == 36
        assert report["excluded"] == [{"id": "C", "reason": "empty"}]
        assert len({t["key"] for t in report["preview"][:12]}) == 12


def test_S10_T02(tmp_path):
    for options in ({"trial_cap": 11, "controls": []}, {"remote": True, "limits": {"cost": 3}},
                    {"limits": {"seconds": 3}}, {"hooks": ["missing"]}):
        with pytest.raises(ValueError):
            exp.experiment(options, ctx(tmp_path))
    assert not list(tmp_path.iterdir())


def test_S10_T03(tmp_path):
    report = exp.experiment({"run_limit": 5}, ctx(tmp_path))
    assert report["pending_primary"] == 7
    params = {"prompts": list(reversed(fixture("CHANNEL"))), "resume": str(tmp_path / "ledger.json")}
    resumed = exp.experiment(params, ctx(tmp_path / "next"))
    assert resumed["primary_attempts"] == 12 and resumed["digest"] == report["digest"]
    params["prompts"][0]["text"] += "Changed"
    with pytest.raises(ValueError, match="Changed plan"):
        exp.experiment(params, ctx(tmp_path / "changed"))


def test_S10_T04(tmp_path, monkeypatch):
    original = exp._evaluate
    def fail_once(*args):
        monkeypatch.setattr(exp, "_evaluate", original)
        raise RuntimeError("intentional interruption")
    monkeypatch.setattr(exp, "_evaluate", fail_once)
    assert exp.experiment({}, ctx(tmp_path))["failures"] == 1
    report = exp.experiment({"resume": str(tmp_path / "ledger.json"), "retry_failed": True}, ctx(tmp_path / "new"))
    assert report["primary_attempts"] == 13 and report["statistics"]["complete"] == 12
    attempts = json.loads((tmp_path / "new" / "ledger.json").read_text())["attempts"]
    assert attempts[-1]["previous"] == attempts[0]["id"]
    assert attempts[0]["reason"] == "intentional interruption"


def test_S10_T05():
    rows = [{"baseline": 0, "score": n, "prompt": str(n)} for n in [1, 2, 3, None]]
    result = exp.paired_statistics(rows)
    assert result["mean"] == 2 and result["complete"] == 3 and result["missing"] == 1
    assert result == exp.paired_statistics(rows)
    assert exp.paired_statistics(rows + [rows[0]])["mean"] == 2


def test_S10_T06():
    cases = fixture("CHANNEL")
    assert exp.split_report(cases)["scope"] == "exploratory only"
    cases.append(dict(cases[0], id="C", split="validation"))
    assert exp.split_report(cases)["overlap"] == ["A", "C"]


def test_S10_T07(tmp_path):
    result = exp.experiment({}, ctx(tmp_path))
    assert any(r["baseline"] == -4 and r["score"] == 4 for r in result["observations"])
    assert exp.replay({"bundle": tmp_path}, ctx(tmp_path / "new"))["matched"]
    exp.experiment({"redact": ["prompts"]}, ctx(tmp_path / "redacted"))
    assert "Guitar" not in (tmp_path / "redacted" / "plan.json").read_text()
    with pytest.raises(ValueError, match="Incomplete"):
        exp.replay({"bundle": tmp_path / "redacted"}, ctx(tmp_path / "newer"))
