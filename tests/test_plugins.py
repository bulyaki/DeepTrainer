"""Analysis extension contract, including the real project worker and local MCP grants."""
import json
import math
from pathlib import Path
from types import SimpleNamespace

import pytest

from deeptrainer import plugins
from deeptrainer.research import Session
from deeptrainer.sdk import Client
from deeptrainer.workspace import Project


SAMPLE = json.loads((Path(__file__).parents[1] / "examples/activation-change.json").read_text())
CTX = SimpleNamespace(memory=2 << 20, progress=lambda *_: None)


@pytest.mark.parametrize("patch", [
    {"schema": "DEEPTRAINER.analysis/2"}, {"steps": ["eval('2+2')"]},
    {"steps": [{"open": "/tmp"}]}, {"id": "../plugin"}, {"path": "/private"},
    {"metrics": ["mean", "mean"]}, {"steps": ["abs"] * 9}, {"metrics": []},
])
def test_rejects_unrecognised_manifest(patch):
    manifest = dict(SAMPLE["manifest"], **patch)
    with pytest.raises(ValueError):
        plugins.validate({"manifest": manifest}, CTX)
    with pytest.raises(ValueError):
        plugins.run(dict(SAMPLE, manifest=manifest), CTX)


@pytest.mark.parametrize("values", [[1], [True, 2], [[1], 2], [0, math.inf], [0, math.nan],
                                    [1] * 4097, [1e30, -1e30]])
def test_input_and_intermediate_limits(values):
    with pytest.raises(ValueError):
        plugins.run(dict(SAMPLE, values=values), CTX)


def test_normalization_and_budget():
    params = dict(SAMPLE, manifest=dict(SAMPLE["manifest"], steps=["zscore"]))
    assert plugins.run(dict(params, values=[7, 7]), CTX)["series"] == [0, 0]
    assert plugins.run(dict(params, values=[1, 3]), CTX)["series"] == [-1, 1]
    with pytest.raises(ValueError, match="resource_exhausted"):
        plugins.run(SAMPLE, SimpleNamespace(memory=1))


def test_desktop_sdk_mcp_and_reopen(tmp_path):
    from PySide6.QtWidgets import QApplication
    from deeptrainer.desktop import Window

    app = QApplication.instance() or QApplication([])
    root = tmp_path / "analysis"
    project = Project.create(root, "Activation changes")
    window = Window(project)
    session = Session(window)

    def rpc(name, **kwargs):
        return session.rpc(dict(jsonrpc="2.0", id=1, method="tools/call",
                                params=dict(name=name, arguments=kwargs)))

    def call(name, **kwargs):
        return rpc(name, **kwargs)["result"]["structuredContent"]

    try:
        client = Client(project)
        validated = client.run("plugins.validate", {"manifest": SAMPLE["manifest"]})
        assert validated["minimum_values"] == 2
        window.refresh()
        window.configure("plugins.run")
        assert window.group.currentData() == "plugins"
        assert json.loads(window.editor.toPlainText()) == SAMPLE
        job = window.run()
        assert client.wait(job)["state"] == "succeeded"
        result = project.result(job)
        assert result["manifest_digest"] == validated["manifest_digest"]
        assert result["series"] == [4, 0, 3, 2]
        assert result["metrics"] == {"max": 4, "mean": 2.25, "rms": math.sqrt(29 / 4)}
        assert client.run("plugins.run", SAMPLE) == result

        assert call("catalog", operation="plugins.run")["example"] == SAMPLE
        request = dict(operation="plugins.run", params=SAMPLE, fields=["metrics"])
        proposal = call("propose", **request)
        assert not proposal["approved"]
        assert "error" in rpc("submit", plan=proposal["plan"])
        approval = session.approve(**request)
        assert approval == proposal["plan"]
        remote = call("submit", plan=approval)["job"]
        assert client.wait(remote)["state"] == "succeeded"
        assert call("read", job=remote, field="metrics")["value"] == result["metrics"]
        assert "error" in rpc("read", job=remote, field="series")
        assert "error" in rpc("submit", plan=approval)
    finally:
        session.close()
        window.close()
        app.processEvents()

    with Client.open(root) as reopened:
        assert reopened.status(job)["params"] == SAMPLE
        assert reopened.project.result(job) == result
