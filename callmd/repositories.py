"""Read-only discovery on public ModelScope and Civitai endpoints."""
import http.client
import re
import ssl
import time
from urllib.parse import quote, urlencode

import certifi

from . import hub, models
from .common import guard
from .library import _relative

_HOSTS = {"modelscope": "modelscope.cn", "civitai": "civitai.com"}
EXAMPLES = {
    "repository_search": dict(provider="modelscope", query="wan", author="", task="", limit=10),
    "repository_files": dict(provider="modelscope", repo="Qwen/Qwen2.5-0.5B", revision=""),
}


def _get(provider, path, ctx):
    """Bound metadata, omit ambient credentials and never follow redirects."""
    ctx.check()
    host = _HOSTS[provider]
    conn = http.client.HTTPSConnection(host, timeout=12,
                                      context=ssl.create_default_context(cafile=certifi.where()))
    try:
        deadline = time.monotonic() + 25
        conn.request("GET", path, headers={"Accept": "application/json", "User-Agent": "DeepTrainer"})
        with conn.getresponse() as reply:
            if reply.status == 429:
                raise ValueError(f"{host} rate limit reached. Retry later.")
            if reply.status in (401, 403, 451) or 300 <= reply.status < 400:
                raise ValueError(f"{host} public metadata is unavailable here (HTTP {reply.status}).")
            if reply.status != 200:
                raise ValueError(f"{host} returned HTTP {reply.status}. Check the repository and filters.")
            data = bytearray()
            cap = min(8 << 20, ctx.memory)
            while True:
                ctx.check()
                if time.monotonic() > deadline:
                    raise TimeoutError
                chunk = reply.read1(65536)
                if not chunk:
                    break
                guard(len(data) + len(chunk), cap)
                data.extend(chunk)
    except (http.client.HTTPException, OSError):
        raise ValueError(f"Could not read {host} public metadata. Retry later.") from None
    finally:
        conn.close()
    try:
        value = models._parse(data, host)
    except ValueError:
        raise ValueError(f"{host} did not return valid public metadata.") from None
    if value.get("success") is False or value.get("Success") is False or value.get("Code", 200) != 200:
        raise ValueError(f"{host} rejected the request. Check access and revision.")
    return value


def _choice(params, op):
    provider = params.get("provider")
    if not isinstance(provider, str) or provider not in _HOSTS or set(params) - EXAMPLES[op].keys():
        raise ValueError("Choose modelscope or civitai and use only the supported filters")
    return provider


def _rows(obj, field):
    rows = obj.get(field) if isinstance(obj, dict) else None
    if not isinstance(rows, list) or not all(isinstance(row, dict) for row in rows):
        raise ValueError(f"Missing or invalid provider metadata for {field}")
    return rows


def _ms_repo(repo):
    if not isinstance(repo, str) or not hub._ID.fullmatch(repo) or "/" not in repo:
        raise ValueError("Select a ModelScope owner/repository")
    return repo


def _id(value):
    if not re.fullmatch(r"[1-9][0-9]{0,17}", str(value)):
        raise ValueError("Expected a Civitai model or version ID")
    return str(value)


def _flag(value):
    return value if type(value) is bool else None


def _ms_model(item):
    repo = _ms_repo(item.get("id"))
    license_name = hub._text(item.get("license") or "", 250)
    tasks = item.get("tasks") or []
    if not isinstance(tasks, list):
        raise ValueError("Invalid ModelScope task list")
    return dict(provider="modelscope", repo=repo, revision="master", pinned=False,
                name=hub._text(item.get("display_name") or repo, 300),
                url=f"https://modelscope.cn/models/{repo}",
                task=", ".join(hub._text(value) for value in tasks[:8]),
                bytes=hub._number(item.get("file_size")), parameters=hub._number(item.get("params")),
                downloads=hub._number(item.get("downloads")), licenses=[license_name] if license_name else [],
                gated=_flag(item.get("gated")), private=_flag(item.get("private")))


def _civit_model(item, revision=""):
    repo = _id(item.get("id"))
    versions = _rows(item, "modelVersions")
    version = next((v for v in versions if not revision or _id(v.get("id")) == revision), None)
    if revision and not version:
        raise ValueError("The requested version is unavailable on this Civitai model")
    revision = _id(version.get("id")) if version else ""
    url = f"https://civitai.com/models/{repo}"
    if revision:
        url += "?modelVersionId=" + revision
    terms = {k: _flag(item.get(k)) for k in ("allowNoCredit", "allowDerivatives", "allowDifferentLicense")}
    commercial = item.get("allowCommercialUse")
    if isinstance(commercial, list):
        commercial = ", ".join(hub._text(v) for v in commercial[:20])
    terms["allowCommercialUse"] = hub._text(commercial, 300) if isinstance(commercial, str) else None
    access = hub._text((version or {}).get("availability") or item.get("availability") or "")
    mode = hub._text(item.get("mode") or "")
    stats = item.get("stats") or {}
    return dict(provider="civitai", repo=repo, revision=revision, pinned=bool(revision),
                name=hub._text(item.get("name") or repo, 300), task=hub._text(item.get("type") or ""),
                url=url, bytes=None, parameters=None, downloads=hub._number(stats.get("downloadCount")),
                licenses=[], license_terms=terms, access=access, mode=mode,
                gated=access.lower() != "public" if access else None, private=None,
                versions=[dict(revision=_id(v.get("id")), name=hub._text(v.get("name") or "", 300))
                          for v in versions[:50]]), version


def search(params, ctx):
    """Search by keyword, owner and ModelScope task or Civitai tag."""
    provider = _choice(params, "repository_search")
    query, owner, task = (hub._text(params.get(key, "")) for key in ("query", "author", "task"))
    limit = params.get("limit", 10)
    if type(limit) is not int or not 1 <= limit <= 50:
        raise ValueError("Choose between 1 and 50 results")
    if provider == "modelscope":
        filters = {"search": query, "owner": owner, "filter.task": task, "page_size": limit}
        path = "/openapi/v1/models?"
    else:
        filters = dict(query=query, username=owner, tag=task, limit=limit, nsfw="false")
        path = "/api/v1/models?"
    data = _get(provider, path + urlencode({k: v for k, v in filters.items() if v}), ctx)
    rows = (_rows(data.get("data"), "models") if provider == "modelscope" else _rows(data, "items"))
    results = []
    for item in rows[:limit]:
        ctx.check()
        results.append(_ms_model(item) if provider == "modelscope" else _civit_model(item)[0])
    return dict(provider=provider, models=results, limit=limit, filters=filters)


def _sha(value):
    if isinstance(value, str) and re.fullmatch("[a-fA-F0-9]{64}", value):
        return value.lower()
    return None


def files(params, ctx):
    """List public files and their source identities without following any download link."""
    provider = _choice(params, "repository_files")
    revision = hub._text(params.get("revision", ""), 200)
    entries = []
    if provider == "modelscope":
        repo = _ms_repo(params.get("repo"))
        revision = revision or "master"
        if not re.fullmatch(r"[\w.-]+(?:/[\w.-]+)*", revision) or any(
                part in (".", "..") for part in revision.split("/")):
            raise ValueError("Invalid ModelScope revision")
        path = f"/api/v1/models/{repo}/repo/files?" + urlencode(dict(Revision=revision, Recursive="true"))
        data = _get(provider, path, ctx)
        raw = [f for f in _rows(data.get("Data"), "Files") if f.get("Type") == "blob"]
        url = f"https://modelscope.cn/models/{repo}"
        result = dict(provider=provider, repo=repo, revision=revision, url=url,
                      pinned=bool(hub._SHA.fullmatch(revision)))
        for f in raw[:1000]:
            ctx.check()
            name = _relative(f.get("Path"))
            commit = hub._text(f.get("Revision") or "", 200)
            entries.append(dict(name=name, bytes=hub._number(f.get("Size")), sha256=_sha(f.get("Sha256")),
                                revision=commit, url=f"{url}/blob/{quote(revision, safe='')}/{quote(name)}"))
    else:
        repo = _id(params.get("repo"))
        if revision:
            revision = _id(revision)
        data = _get(provider, f"/api/v1/models/{repo}", ctx)
        if _id(data.get("id")) != repo:
            raise ValueError("Civitai returned another repository")
        result, version = _civit_model(data, revision)
        raw = _rows(version, "files") if version else []
        for f in raw[:1000]:
            ctx.check()
            kb = f.get("sizeKB")
            size = round(kb * 1024) if type(kb) in (int, float) and 0 <= kb < 2**53 else None
            entries.append(dict(name=_relative(f.get("name")), bytes=size, approximate=size is not None,
                                sha256=_sha((f.get("hashes") or {}).get("SHA256")),
                                revision=result["revision"], url=result["url"]))
    return dict(result, files=entries, total=len(raw), truncated=len(raw) > len(entries))


OPERATIONS = {"repository_search": search, "repository_files": files}
