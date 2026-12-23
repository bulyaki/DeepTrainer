"""Acquisition boundary tests use small disposable model files and local response objects."""
import hashlib
from io import BytesIO
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from deeptrainer import library, models
from deeptrainer.worker import Cancelled

_REVISION = "a" * 40
_SECRET = "hf_private"
_INDEX = "model.safetensors.index.json"


def _tensor(name):
    header = json.dumps({name: dict(shape=[4], dtype="U8", data_offsets=[0, 4])}).encode()
    return len(header).to_bytes(8, "little") + header + bytes(4)


class Response(BytesIO):
    def __init__(self, body, status=200, **headers):
        super().__init__(body)
        self.status = status
        self.headers = headers

    def getheader(self, key):
        return self.headers.get(key)


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setenv("DEEPTRAINER_LIBRARY", str(tmp_path / "models"))
    monkeypatch.delenv("DEEPTRAINER_HF_TOKEN", raising=False)
    monkeypatch.delenv("HF_TOKEN", raising=False)
    contents = {
        "config.json": b"{}",
        "tokenizer.json": b"{}",
        "model-1.safetensors": _tensor("first"),
        "model-2.safetensors": _tensor("second"),
        _INDEX: json.dumps(dict(weight_map=dict(first="model-1.safetensors",
                                                second="model-2.safetensors"))).encode(),
        "untrusted.py": b"do not download", "weights.bin": b"untrusted",
    }
    context = SimpleNamespace(memory=1 << 20, disk=1 << 20, progress=lambda *_: None, check=lambda: None)
    state = SimpleNamespace(context=context, contents=contents, calls=[], continue_range=True,
                            interrupt=False, stale=False, mismatch=False)
    def metadata():
        rows = []
        for name, data in contents.items():
            item = dict(rfilename=name, size=len(data))
            if name.endswith(".safetensors"):
                item.update(lfs=dict(sha256=hashlib.sha256(data).hexdigest()))
            else:
                item.update(blobId=hashlib.sha1(f"blob {len(data)}\0".encode() + data,
                                                usedforsecurity=False).hexdigest())
            rows.append(item)
        return json.dumps(dict(id="org/model", sha=_REVISION, siblings=rows,
                               tags=["license:apache-2.0"], private=True, gated="auto")).encode()

    class Connection:
        def __init__(self, *_args, **_kwargs):
            pass

        def request(self, method, target, headers):
            state.calls.append((target, headers))
            self.target = target
            self.offset = int(headers.get("Range", "bytes=0-")[6:-1])

        def getresponse(self):
            if self.target.startswith("/api/"):
                return Response(metadata())
            assert f"/resolve/{_REVISION}/" in self.target
            name = self.target.rsplit("/", 1)[1]
            data = contents[name]
            if name == "model-1.safetensors":
                if state.mismatch:
                    data = data[:-1] + b"!"
                if state.interrupt:
                    return Response(data[:12])
                if self.offset and state.continue_range:
                    start = self.offset + int(state.stale)
                    return Response(data[start:], 206, **{"Content-Range": f"bytes {start}-{len(data)-1}/{len(data)}"})
            return Response(data)

        def close(self):
            pass

    monkeypatch.setattr(library.hub, "_HubConnection", Connection)
    state.arguments = dict(repo="org/model", revision="main", entry=_INDEX)
    return state


@pytest.mark.parametrize("range_support", [True, False])
def test_sharded_plan_resume_integrity_and_offline_cache(env, range_support, monkeypatch):
    ctx = env.context
    env.continue_range = range_support
    p = library.plan(env.arguments, ctx)
    assert p == library.plan(env.arguments, ctx)
    assert p["revision"] == _REVISION and p["license"] == "apache-2.0"
    assert set(r["name"] for r in p["files"]) == set(env.contents) - {"untrusted.py", "weights.bin"}
    assert all("/api/" in url or url.endswith(_INDEX) for url, _ in env.calls)
    args = dict(plan=p["plan"])
    env.interrupt = True
    with pytest.raises(ValueError, match="Incomplete transfer"):
        library.download(args, ctx)
    assert not library.inventory({}, ctx)["models"]
    env.interrupt = False
    if range_support:
        env.stale = True
        with pytest.raises(ValueError, match="resumed byte range"):
            library.download(args, ctx)
        env.stale = False
    fetched = library.download(args, ctx)
    assert not fetched["cached"] and all(r["sha256"] for r in fetched["files"])
    assert any(h.get("Range") == "bytes=12-" for _, h in env.calls)
    assert set(models.inventory(fetched["model"])) == {"first", "second"}
    assert Path(fetched["model"]).parent == Path(fetched["path"])
    monkeypatch.setattr(library, "_request", lambda *_: pytest.fail("Offline snapshot contacted Hub"))
    assert library.download(args, ctx)["cached"]
    assert library.inventory({"verify": True}, ctx)["models"][0]["status"] == "verified"
    path = Path(fetched["path"]) / "tokenizer.json"
    path.write_bytes(b"[]")
    assert library.inventory({"verify": True}, ctx)["models"][0]["status"] == "invalid"
    with pytest.raises(ValueError, match="checksum"):
        library.download(args, ctx)
    assert path.read_bytes() == b"[]"


def test_bad_download_rejected_without_publication(env):
    ctx = env.context
    args = dict(plan=library.plan(env.arguments, ctx)["plan"])
    ctx.disk = 10
    with pytest.raises(ValueError, match="resource_exhausted"):
        library.download(args, ctx)
    ctx.disk = 1 << 20
    env.mismatch = True
    with pytest.raises(ValueError, match="checksum"):
        library.download(args, ctx)
    assert library.inventory({}, ctx)["models"] == []
    env.mismatch = False
    assert library.download(args, ctx)["verified"]


def test_selecting_single_shard_requires_consistent_index(env):
    first, second = "model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"
    env.contents[first] = env.contents.pop("model-1.safetensors")
    env.contents[second] = env.contents.pop("model-2.safetensors")
    env.contents[_INDEX] = json.dumps(dict(weight_map=dict(first=first, second=second))).encode()
    args = dict(env.arguments, entry=second)
    p = library.plan(args, env.context)
    assert p["entry"] == _INDEX
    assert {first, second, _INDEX} <= {f["name"] for f in p["files"]}
    env.contents[_INDEX] = json.dumps(dict(weight_map=dict(first=first))).encode()
    with pytest.raises(ValueError, match="absent from the index"):
        library.plan(args, env.context)
    del env.contents[_INDEX]
    with pytest.raises(ValueError, match="complete SafeTensors"):
        library.plan(args, env.context)


def test_cancel_and_resume_retains_verified_files(env):
    ctx = env.context
    args = dict(plan=library.plan(env.arguments, ctx)["plan"])
    def cancel(_fraction, message):
        if message == "Verified config.json":
            raise Cancelled()
    ctx.progress = cancel
    with pytest.raises(Cancelled):
        library.download(args, ctx)
    assert not library.inventory({}, ctx)["models"]
    ctx.progress = lambda *_: None
    env.calls.clear()
    assert library.download(args, ctx)["verified"]
    assert all(not path.endswith("config.json") for path, _ in env.calls)


def test_link_in_staging_cannot_overwrite_external_file(env, tmp_path):
    ctx = env.context
    key = library.plan(env.arguments, ctx)["plan"]
    folder = library._root() / "partial" / key
    folder.mkdir(parents=True)
    outside = tmp_path / "keep.json"
    outside.write_bytes(b"x")
    (folder / "config.json").hardlink_to(outside)
    with pytest.raises(ValueError, match="unshared"):
        library.download(dict(plan=key), ctx)
    assert outside.read_bytes() == b"x"


def test_bad_references_and_changed_plan(env):
    ctx = env.context
    for name in ("../x.safetensors", "/a.onnx", "x\\y.onnx", "C:/x.onnx", "con.onnx"):
        with pytest.raises(ValueError):
            library.plan(dict(env.arguments, entry=name), ctx)
    assert not env.calls
    key = library.plan(env.arguments, ctx)["plan"]
    path = library._root() / "plans" / (key + ".json")
    path.write_bytes(b"{}")
    with pytest.raises(ValueError, match="Changed library plan"):
        library.download(dict(plan=key), ctx)
    env.contents[_INDEX] = json.dumps(dict(weight_map=dict(first="../x.safetensors"))).encode()
    with pytest.raises(ValueError, match="Unsafe"):
        library.plan(env.arguments, ctx)


def test_authenticated_access_and_redirects(env, monkeypatch):
    args = dict(env.arguments, authenticated=True)
    with pytest.raises(ValueError, match="HF_TOKEN"):
        library.plan(args, env.context)
    monkeypatch.setenv("DEEPTRAINER_HF_TOKEN", _SECRET)
    p = library.plan(args, env.context)
    assert _SECRET not in json.dumps(p)
    assert all(h["Authorization"] == "Bearer " + _SECRET for _, h in env.calls)
    assert _SECRET not in (library._root() / "plans" / (p["plan"]+".json")).read_text()
    observed = []
    redirects = iter([Response(b"", 302, Location="https://cdn.hf.co/weights?signed=yes"),
                      Response(b"data"), Response(b"", 302, Location="https://example.invalid/"),
                      Response(b"", 429)])
    class Redirect:
        def __init__(self, *_args, **_kwargs):
            pass
        def close(self):
            pass
        def request(self, method, target, headers):
            observed.append(headers)
        def getresponse(self):
            return next(redirects)
    monkeypatch.setattr(library.hub, "_HubConnection", Redirect)
    monkeypatch.setattr(library.http.client, "HTTPSConnection", Redirect)
    assert library._metadata("/entry", _SECRET, env.context) == b"data"
    assert observed[0]["Authorization"] and "Authorization" not in observed[1]
    with pytest.raises(ValueError, match="destination"):
        library._metadata("/entry", _SECRET, env.context)
    with pytest.raises(ValueError, match="rate limit"):
        library._metadata("/entry", _SECRET, env.context)


def test_local_inventory(env, tmp_path):
    (tmp_path / "model.safetensors").write_bytes(_tensor("weight"))
    (tmp_path / "old.bin").write_bytes(b"ignored")
    (tmp_path / "bad.safetensors").write_bytes(b"bad")
    result = library.inventory(dict(root=str(tmp_path), verify=True), env.context)
    assert [(r["name"], r["status"]) for r in result["models"]] == [
        ("bad.safetensors", "invalid"), ("model.safetensors", "headers valid")]
