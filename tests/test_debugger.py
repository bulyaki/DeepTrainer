import json
from pathlib import Path
import threading
import time
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import load_file

from deeptrainer import debugger as dbg
from deeptrainer.common import file_sha, fixture
from deeptrainer.inference import infer
from deeptrainer.models import write_tiny
from deeptrainer.worker import Cancelled
from deeptrainer.workspace import Project


@pytest.fixture
def ctx(tmp_path):
    frames = []
    def pause(frame):
        frames.append(frame)
        return "resume"
    return SimpleNamespace(work=tmp_path, memory=1 << 28, disk=1 << 27,
                           check=lambda: None, progress=lambda *_: None, pause=pause, frames=frames)


def test_S07_T01(ctx):
    modes = iter(["head", "block", "token", "resume"])
    def pause(frame):
        assert json.loads((ctx.work / "ledger.json").read_text())["generated"] == []
        ctx.frames.append(frame)
        return next(modes)
    ctx.pause = pause
    result = dbg.debug(dbg.EXAMPLES["debug"], ctx)
    assert [f["hook"] for f in ctx.frames] == [
        "blocks.0.output", "blocks.1.head_output", "blocks.1.output", "logits"]
    assert ctx.frames[0]["preview"] == pytest.approx(fixture("TINY")["expected_float64"]["blocks.0.output"][2])
    assert ctx.frames[1]["selection"] == {"head": [0]}
    assert result["generated"] == [7]


def test_S07_T02(ctx):
    params = {"breakpoints": [{"hook": "blocks.0.output", "predicate": "max > 2"}], "capture": []}
    recorder = dbg.Recorder(params, ctx)
    try:
        recorder.bind({"cache": False}, {"layers": 1})
        for n, value in enumerate([1., 3., 1.]):
            recorder.start(n, 1)
            recorder("blocks.0.output", torch.tensor([[[value]]]))
    finally:
        recorder.close()
    assert [f["occurrence"] for f in ctx.frames] == [2]
    with pytest.raises(ValueError, match="predicate"):
        dbg.debug({"breakpoints": [{"hook": "logits", "predicate": "__import__('os')"}]}, ctx)
    dbg.debug({"breakpoints": [{"hook": "blocks.1.q", "side": "before", "phase": "decode",
                                "occurrence": 2, "position": 3}], "max_new_tokens": 2}, ctx)
    assert ctx.frames[-1]["shape"] == [1, 1, 8] and ctx.frames[-1]["step"] == 1


def test_S07_T03(ctx):
    params = {"capture": [{"hook": "blocks.0.attention", "heads": [1], "positions": [1, 2]}]}
    dbg.debug(params, ctx)
    trace = json.loads((ctx.work / "trace.json").read_text())
    frame, = trace["frames"]
    assert frame["shape"] == [1, 1, 2, 3] and frame["dtype"] == "torch.float32"
    assert frame["axes"] == ["batch", "head", "query", "key"]
    observed = load_file(str(ctx.work / frame["file"]))["value"]
    ref = fixture("TINY")["expected_float64"][frame["hook"]][1][1:]
    torch.testing.assert_close(observed[0, 0], torch.tensor(ref))
    with pytest.raises(ValueError, match="Unsupported hook"):
        dbg.debug({"capture": [{"hook": "blocks.2.scores"}]}, ctx)
    with pytest.raises(ValueError, match="unavailable"):
        dbg.debug({"format": "onnx"}, ctx)


def test_S07_T04(ctx):
    golden = torch.tensor(fixture("TINY")["expected_float64"]["logits"])
    raw = infer({}, ctx)
    paused = dbg.debug(dbg.EXAMPLES["debug"], ctx)
    full = dbg.debug({"capture": [{"hook": "*"}]}, ctx)
    assert full["trace"]["frames"] == 30
    for result in (raw, paused, full):
        torch.testing.assert_close(torch.tensor(result["logits"]), golden, atol=1e-5, rtol=1e-5)
    assert paused["trace"]["suitable"] and full["trace"]["suitable"]
    recorder = dbg.Recorder({}, ctx)
    try:
        recorder.bind({"cache": False}, {"layers": 2})
        recorder.start(0, 3)
        recorder.compare(golden + .1, lambda: golden)
        assert not recorder.finish()["suitable"]
    finally:
        recorder.close()


def test_S07_T05(ctx, monkeypatch):
    blocked = threading.Event()
    release = threading.Event()
    original = dbg._write
    def stalled(*args):
        blocked.set()
        assert release.wait(5)
        return original(*args)
    monkeypatch.setattr(dbg, "_write", stalled)
    params = {"capture": [{"hook": "*"}], "queue_chunks": 2, "queue_bytes": 192, "policy": "sample"}
    rec = dbg.Recorder(params, ctx)
    try:
        rec.bind({"cache": False}, {"layers": 2})
        rec.start(0, 3)
        for _ in range(5):
            rec("blocks.0.output", torch.ones(1, 3, 8))
        assert blocked.wait(2)
        assert rec.trace["peak_bytes"] == 192 and rec.trace["peak_chunks"] == 2
        assert [g["range"] for g in rec.gaps] == [[3,4], [4,5], [5,6]]
        def cancel():
            raise Cancelled()
        ctx.check = cancel
        with pytest.raises(Cancelled):
            rec.flush()
        release.set()
        ctx.check = lambda: None
        assert rec.finish()["gaps"] == 3
        for frame in rec.frames:
            assert file_sha(ctx.work / frame["file"]) == frame["sha256"]
    finally:
        release.set()
        rec.close()


def test_S07_T06(ctx):
    model = ctx.work / "tiny"
    write_tiny(model)
    params = {**dbg.EXAMPLES["debug"], "model": str(model), "breakpoints": []}
    result = dbg.debug(params, ctx)
    path = ctx.work / "trace.json"
    ref = {"trace": str(path), "sha256": result["trace"]["sha256"]}
    assert dbg.replay(ref, ctx)["frame"]["hook"] == "blocks.1.output"
    assert dbg.replay(dict(ref, frame=-2), ctx)["frame"]["hook"] == "blocks.0.output"
    ctx.work = ctx.work / "fork"
    ctx.work.mkdir()
    fork = dbg.fork_trace(ref, ctx)
    assert ctx.frames[-1]["hook"] == "blocks.1.output"
    assert fork["logits"] == result["logits"] and file_sha(path) == ref["sha256"]
    model.rename(ctx.work / "missing")
    assert not dbg.replay(ref, ctx)["can_fork"]
    with pytest.raises((ValueError, OSError)):
        dbg.fork_trace(ref, ctx)
    frame = dbg.replay(ref, ctx)["frame"]
    (path.parent / frame["file"]).write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="Changed capture chunk"):
        dbg.replay(ref, ctx)


def test_S07_T07(ctx):
    p = Project.create(ctx.work / "project", "Lost pause")
    try:
        job_id = p.submit("debug", dbg.EXAMPLES["debug"])
        job = p.jobs[job_id]
        deadline = time.monotonic() + 35
        while job["state"] != "paused":
            p.poll()
            assert job["state"] != "failed" and time.monotonic() < deadline, job
            time.sleep(.01)
        epoch, pause = job["epoch"], job["pause_id"]
        p.worker.kill()
        assert p.wait(job_id)["state"] == "interrupted"
        with pytest.raises(ValueError, match="stale"):
            p.resume(job_id, epoch=epoch, pause_id=pause)
        recorded = dbg.replay({"trace": str(p.work(job_id) / "trace.json")}, ctx)
        assert recorded["frame"]["hook"] == "blocks.0.output"
        assert recorded["status"] == "partial"
    finally:
        p.close()


def test_S05_T01_S07_T04_real_capture(ctx):
    import os
    from deeptrainer.real import tokenizer

    root = Path(os.environ.get("DEEPTRAINER_REAL_ROOT", Path(os.environ.get("DEEPTRAINER_BUILD_DIR", ".")) / "real"))
    path = root / "143000"
    if not (path / "model.safetensors").is_file():
        pytest.skip("Pinned REAL checkpoint absent")
    ctx.memory = 1 << 30
    prompt = "  Guitar  Guitar\n🎵 cafe\u0301  "
    result = dbg.debug({"model": str(path), "text": prompt, "candidates": [" 3", " 7"],
                        "max_new_tokens": 1, "capture": [{"hook": "blocks.0.attention",
                                                            "heads": [0], "positions": [1]}],
                        "breakpoints": [{"hook": "blocks.0.q", "side": "before", "position": 0}]}, ctx)
    spec = result["spec"]
    assert spec["prompt"] == spec["rendered_prompt"] == prompt
    import unicodedata
    assert tokenizer(path).decode(spec["ids"]) == unicodedata.normalize("NFC", prompt)
    spans = dict.fromkeys((r["start"], r["end"]) for r in spec["prompt_tokens"])
    assert b"".join(prompt.encode()[a:b] for a,b in spans).decode() == prompt
    assert spec["ids"] == [t["id"] for t in spec["prompt_tokens"]]
    assert result["trace"]["suitable"] and result["trace"]["frames"] == 1
    assert ctx.frames[0]["side"] == "before"
    assert result["steps"][0]["query"] == len(spec["ids"]) - 1
    assert result["generated_text"] == tokenizer(path).decode(result["generated"], skip_special_tokens=False)
    dist = load_file(str(ctx.work / result["distribution"]["file"]))
    torch.testing.assert_close(dist["probabilities"].sum(-1), torch.ones(len(spec["ids"])),
                               atol=1e-5, rtol=1e-5)
    assert result["differences_left_minus_right"][0]["logit_difference"] is not None
