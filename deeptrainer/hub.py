"""Public Hugging Face metadata. No ambient credentials, redirects or weight downloads."""
import http.client
import json
import re
import socket
import ssl
import time
from urllib.parse import quote, urlencode

import certifi

_HOST = "huggingface.co"
_MAX = 8 << 20
SORTS = {"Downloads": "downloads", "Likes": "likes", "Trending": "trendingScore",
         "Updated": "lastModified", "Newest": "createdAt"}
FORMATS = ("safetensors", "gguf", "onnx", "pytorch", "tf", "jax", "coreml")
_ID = re.compile(r"[a-zA-Z0-9_][a-zA-Z0-9_.-]{0,95}(/[a-zA-Z0-9_][a-zA-Z0-9_.-]{0,95})?")
_SHA = re.compile(r"[a-f0-9]{40}")


class _HubConnection(http.client.HTTPSConnection):
    """Bound the entire address list even on networks with unreachable IPv6 routes."""

    def __init__(self, check):
        self.context = ssl.create_default_context(cafile=certifi.where())
        super().__init__(_HOST, timeout=10, context=self.context)
        self.check = check
        self.deadline = time.monotonic() + 10

    def connect(self):
        addresses = socket.getaddrinfo(_HOST, 443, type=socket.SOCK_STREAM)
        for family, kind, protocol, _, address in sorted(addresses, key=lambda a: a[0] != socket.AF_INET):
            self.check()
            remaining = self.deadline - time.monotonic()
            if remaining <= 0:
                break
            with socket.socket(family, kind, protocol) as stream:
                stream.settimeout(min(3, remaining))
                try:
                    stream.connect(address)
                except OSError:
                    continue
                stream.settimeout(8)
                self.sock = self.context.wrap_socket(stream, server_hostname=_HOST)
                return
        raise TimeoutError("Cannot reach Hugging Face")


def _get(path, check):
    check()
    connection = _HubConnection(check)
    try:
        connection.request("GET", path, headers={"Accept": "application/json", "User-Agent": "DeepTrainer"})
        with connection.getresponse() as response:
            if response.status == 429:
                raise ValueError("Hugging Face rate limit reached. Try again later.")
            if response.status != 200:
                raise ValueError(f"Hub request failed (HTTP {response.status}). Check the filters or access.")
            data = bytearray()
            deadline = time.monotonic() + 20
            while True:
                check()
                if time.monotonic() > deadline:
                    raise TimeoutError
                chunk = response.read1(65536)
                if not chunk:
                    break
                if len(data) + len(chunk) > _MAX:
                    raise ValueError("Metadata exceeds 8 MiB. Narrow the search or open the repository.")
                data.extend(chunk)
        check()
        return json.loads(data)
    finally:
        connection.close()


def _count(value):
    if isinstance(value, str):
        value = value.strip()
    if value == "":
        return None
    match = re.fullmatch(r"([0-9]{1,16})(?:\.([0-9]{1,9}))?([KMBT]?)", str(value).upper())
    if not match:
        raise ValueError("Enter a parameter count such as 500M, 1.5B or 7000000000.")
    whole, digits, unit = match.groups()
    digits = digits or ""
    scale = {"": 1, "K": 10**3, "M": 10**6, "B": 10**9, "T": 10**12}
    total, remainder = divmod(int(whole + digits) * scale[unit], 10 ** len(digits))
    if remainder or not 0 <= total < 2**63:
        raise ValueError("Parameter counts must be whole numbers in range.")
    return total


def _text(value, maximum=120):
    if not isinstance(value, str) or len(value) > maximum or (value and not value.isprintable()):
        raise ValueError("Invalid search text or repository metadata.")
    return value.strip()


def _number(value):
    return value if type(value) is int and 0 <= value < 2**63 else None


def _repository(repo, revision):
    if (not isinstance(repo, str) or not _ID.fullmatch(repo)
            or not isinstance(revision, str) or not _SHA.fullmatch(revision)):
        raise ValueError("Choose a repository with a valid commit ID.")
    return f"https://{_HOST}/{repo}/tree/{revision}"


def _architecture(item):
    config = item.get("config")
    if not isinstance(config, dict):
        return None
    kind = config.get("model_type")
    names = config.get("architectures")
    if not kind and isinstance(names, list) and names:
        kind = names[0]
    return _text(kind or "") or None


def _access(item):
    if item.get("private"):
        return "Private · local token required"
    if item.get("gated") in ("auto", "manual", True):
        return "Gated · accept terms on the Hub and use a local token"
    return "Public" if item.get("gated") is False else "Access unknown"


def compatibility(architecture, parameters, formats):
    """Metadata is indicative. Only local tensor validation can confirm execution."""
    from .frameworks import _DECODERS
    from .rotary import FAMILIES
    family = (architecture or "").lower().removesuffix("forcausallm")
    family = {"gptneox": "gpt_neox"}.get(family, family)
    weights = parameters * 4 if parameters is not None else None
    if not formats or not family:
        local = distributed = "unknown"
    elif "safetensors" not in formats:
        local = "check ONNX inputs" if "onnx" in formats else "no native decoder"
        distributed = "unsupported"
    elif family in ("tiny", "gpt_neox", *FAMILIES):
        local = distributed = "candidate · validate after import"
    else:
        local = "check Transformers runtime" if family in _DECODERS else "inspection only"
        distributed = "unsupported"
    return dict(fp32_weight_bytes=weights, local=local, distributed=distributed)


def search(*, query="", author="", task="", library="", format="", license="", tag="", architecture="",
           minimum="", maximum="", sort="downloads", limit=25, ungated=False, check=lambda: None):
    if (sort not in SORTS.values() or type(limit) is not int or not 1 <= limit <= 50
            or type(ungated) is not bool or format not in ("", *FORMATS)):
        raise ValueError("Invalid model filters or result limit.")
    lo, hi = _count(minimum), _count(maximum)
    if lo is not None and hi is not None and hi < lo:
        raise ValueError("The maximum must be at least the minimum.")
    options = dict(limit=limit, sort=sort, expand=["sha", "config", "pipeline_tag", "library_name", "tags",
                   "safetensors", "gguf", "downloads", "likes", "gated"])
    for key, value in (("search", query), ("author", author), ("pipeline_tag", task)):
        if _text(value):
            options[key] = value.strip()
    filters = [v for v in (format, _text(library), _text(tag), _text(architecture),
                           "license:" + license.strip() if _text(license) else "") if v]
    if filters:
        options["filter"] = filters
    if ungated:
        options["gated"] = "false"
    if lo is not None or hi is not None:
        options["num_parameters"] = ",".join(f"{k}:{v}" for k, v in (("min", lo), ("max", hi))
                                             if v is not None)
    results = _get("/api/models?" + urlencode(options, doseq=True), check)
    if not isinstance(results, list):
        raise ValueError("Unexpected model list.")
    rows = []
    for item in results[:limit]:
        check()
        repo, sha = item["id"], item["sha"]
        url = _repository(repo, sha)
        tags = set(t for t in item.get("tags", []) if isinstance(t, str))
        kind = next((k for k in (format, "safetensors", "gguf")
                     if k and isinstance(item.get(k), dict) and _number(item[k].get("total")) is not None), "")
        meta = item.get(kind, {})
        formats = [f for f in FORMATS if f in tags or f == kind]
        arch, parameters = _architecture(item), _number(meta.get("total"))
        rows.append(dict(repo=repo, revision=sha, url=url, parameters=parameters,
                         architecture=arch, access=_access(item),
                         compatibility=compatibility(arch, parameters, formats),
                         count_source=kind, task=_text(item.get("pipeline_tag") or ""),
                         library=_text(item.get("library_name") or ""),
                         formats=formats,
                         licenses=sorted(_text(t[8:]) for t in tags if t.startswith("license:"))[:8],
                         gated=item.get("gated") in ("auto", "manual", True),
                         downloads=_number(item.get("downloads")), likes=_number(item.get("likes"))))
    return dict(models=rows, limit=limit)


def files(repo, revision, check=lambda: None):
    url = _repository(repo, revision)
    info = _get(f"/api/models/{repo}/revision/{revision}?blobs=true", check)
    if info.get("id") != repo or info.get("sha") != revision or not isinstance(info.get("siblings"), list):
        raise ValueError("Repository or revision changed. Repeat the search.")
    entries = []
    for item in info["siblings"][:1000]:
        check()
        name = item["rfilename"]
        if (_text(name, 1024) != name or "\\" in name or
                any(part in {"", ".", ".."} for part in name.split("/"))):
            raise ValueError("Invalid repository filename.")
        digest = (item.get("lfs") or {}).get("sha256")
        entries.append(dict(name=name, bytes=_number(item.get("size")),
                            sha256=digest if isinstance(digest, str) and re.fullmatch("[0-9a-f]{64}", digest) else None,
                            url=f"https://{_HOST}/{repo}/blob/{revision}/{quote(name)}"))
    return dict(repo=repo, revision=revision, url=url, files=entries, total=len(info["siblings"]))
