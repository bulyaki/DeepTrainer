"""Provider contracts and public metadata boundaries, no network required."""
from io import BytesIO
import json
from types import SimpleNamespace
from urllib.parse import parse_qs, urlsplit

import pytest

from deeptrainer import repositories


@pytest.fixture
def remote(monkeypatch):
    state = SimpleNamespace(ctx=SimpleNamespace(memory=1 << 20, check=lambda: None),
                            requests=[], status=200, payload={})

    class Connection:
        def __init__(self, host, **_options):
            self.host = host

        def request(self, method, path, headers):
            assert method == "GET" and "Authorization" not in headers
            state.requests.append((self.host, path))

        def getresponse(self):
            reply = BytesIO(json.dumps(state.payload).encode())
            reply.status = state.status
            return reply

        def close(self):
            pass

    monkeypatch.setattr(repositories.http.client, "HTTPSConnection", Connection)
    return state


def test_modelscope_filters_and_recursive_files(remote):
    remote.payload = {"success": True, "data": {"models": [
        dict(id="Qwen/demo", file_size=0, tasks=["text-generation"], license="apache-2.0", gated=False),
        dict(id="Qwen/second", params=0)]}}
    data = repositories.search(dict(provider="modelscope", query="Qwen & Co", author="Qwen",
                                    task="text-generation", limit=2), remote.ctx)
    host, path = remote.requests[0]
    assert host == "modelscope.cn" and path.startswith("/openapi/v1/models?")
    assert parse_qs(urlsplit(path).query) == {"page_size": ["2"], "search": ["Qwen & Co"],
                                               "owner": ["Qwen"], "filter.task": ["text-generation"]}
    one, two = data["models"]
    assert one["bytes"] == 0 and one["parameters"] is None and not one["pinned"]
    assert two["bytes"] is None and two["parameters"] == 0 and two["gated"] is None
    assert one["licenses"] == ["apache-2.0"] and not one["gated"]
    remote.payload = {"Success": True, "Data": {"Files": [
        dict(Path="weights", Type="tree"), dict(Path="weights/part 1.safetensors", Type="blob",
                                                Revision="1" * 40, Size=15, Sha256="a" * 64)]}}
    files = repositories.files(dict(provider="modelscope", repo=one["repo"], revision=one["revision"]), remote.ctx)
    assert remote.requests[-1][1] == "/api/v1/models/Qwen/demo/repo/files?Revision=master&Recursive=true"
    assert files["total"] == 1 and files["files"][0]["revision"] == "1" * 40
    assert files["files"][0]["url"].endswith("weights/part%201.safetensors")
    remote.payload["Data"]["Files"][1]["Path"] = "../outside"
    with pytest.raises(ValueError, match="Unsafe"):
        repositories.files(dict(provider="modelscope", repo=one["repo"]), remote.ctx)


def test_civitai_version_selection_permissions_and_untrusted_links(remote):
    item = dict(id=123, name="Visual demo", type="Checkpoint", availability="Public",
                allowCommercialUse=["Image", "RentCivit"], allowDerivatives=False,
                modelVersions=[dict(id=456, name="beta", files=[]),
                               dict(id=789, name="alpha", availability="EarlyAccess",
                                    files=[dict(name="sample.safetensors", hashes=dict(SHA256="B"*64),
                                                sizeKB=2.5, downloadUrl="https://evil.invalid/download"),
                                           dict(name="unknown.gguf")])])
    remote.payload = dict(items=[item])
    data = repositories.search(dict(provider="civitai", query="a+b", author="creator", task="art"), remote.ctx)
    host, path = remote.requests[0]
    assert host == "civitai.com" and path.startswith("/api/v1/models?")
    assert parse_qs(urlsplit(path).query) == dict(query=["a+b"], username=["creator"], tag=["art"],
                                                   nsfw=["false"], limit=["10"])
    row = data["models"][0]
    assert row["revision"] == "456" and row["versions"][1]["revision"] == "789"
    assert row["license_terms"]["allowDerivatives"] is False
    assert row["license_terms"]["allowCommercialUse"] == "Image, RentCivit"
    remote.payload = item
    args = dict(provider="civitai", repo=row["repo"], revision="789")
    result = repositories.files(args, remote.ctx)
    assert remote.requests[-1][1] == "/api/v1/models/123"
    assert result["gated"] and result["files"][0]["sha256"] == "b" * 64
    assert result["files"][0]["bytes"] == 2560 and result["files"][0]["approximate"]
    assert result["files"][1]["bytes"] is None and "evil.invalid" not in json.dumps(result)
    with pytest.raises(ValueError, match="unavailable"):
        repositories.files(dict(args, revision="888"), remote.ctx)
    remote.payload["id"] = 321
    with pytest.raises(ValueError, match="another repository"):
        repositories.files(args, remote.ctx)


def test_reject_unknown_filters_and_paths_before_request(remote):
    for args in (dict(provider="other"), dict(provider="modelscope", url="https://evil.invalid"),
                 dict(provider="civitai", limit=500), dict(provider="civitai", token="secret")):
        with pytest.raises(ValueError):
            repositories.search(args, remote.ctx)
    for args in (dict(provider="modelscope", repo="owner/../file"),
                 dict(provider="civitai", repo="123/456"),
                 dict(provider="modelscope", repo="owner/repo", revision="../secret")):
        with pytest.raises(ValueError):
            repositories.files(args, remote.ctx)
    assert not remote.requests


def test_bound_and_sanitize_provider_errors(remote):
    args = dict(provider="civitai")
    remote.payload = {"Message": "secret from provider", "success": False}
    for status, detail in [(429, "rate limit"), (302, "unavailable"), (451, "unavailable"),
                           (500, "HTTP 500"), (200, "rejected")]:
        remote.status = status
        with pytest.raises(ValueError, match=detail) as exc:
            repositories.search(args, remote.ctx)
        assert "secret" not in str(exc.value)
    assert len(remote.requests) == 5
    remote.ctx.memory = 4
    with pytest.raises(ValueError, match="resource_exhausted"):
        repositories.search(args, remote.ctx)
