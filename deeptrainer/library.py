"""Plan immutable Hub snapshots and publish their verified files to an operator-owned library."""
from contextlib import contextmanager
import hashlib
import http.client
import os
from pathlib import Path, PureWindowsPath
import re
import shutil
import ssl
from urllib.parse import quote, urljoin, urlsplit

import certifi
from filelock import FileLock

from . import hub, models
from .library_preferences import root as _root
from .common import atomic_json, canonical, digest, file_signature, guard

_EXAMPLE = dict(repo="hf-internal-testing/tiny-random-bert", revision="main",
                entry="model.safetensors", authenticated=False)
EXAMPLES = {"library_plan": _EXAMPLE, "library_download": dict(plan=""),
            "library_inventory": dict(root="", verify=False)}
_SIDES = set(models._ASSETS) | {"vocab.txt", "vocab.bpe", "sentencepiece.bpe.model", "tokenizer.model",
                               "spiece.model", "preprocessor_config.json", "processor_config.json",
                               "sentencepiece.model", "adapter_config.json", "feature_extractor_config.json",
                               "scheduler_config.json", "video_preprocessor_config.json"}
_ENTRY = (".safetensors", ".safetensors.index.json", ".gguf", ".onnx")
_SHA = re.compile("[0-9a-f]{64}")
_CAP = 8 << 20


def _relative(name):
    if (not isinstance(name, str) or not name or len(name) > 700 or not name.isprintable()
            or any(c in name for c in '\\:*?"<>|') or
            any(not part or part in (".", "..") or part.endswith((" ", ".")) or
                PureWindowsPath(part).is_reserved() for part in name.split("/"))):
        raise ValueError("Unsafe checkpoint filename")
    return name


def _child(base, name):
    path = base
    for part in _relative(name).split("/"):
        path = path / part
        if path.is_symlink() or path.is_junction():
            raise ValueError("Links are not allowed in the managed model library")
    if path.exists() and not path.is_dir() and (not path.is_file() or path.stat().st_nlink != 1):
        raise ValueError("Expected an unshared regular file")
    return path


def _credential(authenticated):
    if type(authenticated) is not bool:
        raise ValueError("Specify authenticated as a boolean")
    if authenticated:
        token = os.getenv("DEEPTRAINER_HF_TOKEN") or os.getenv("HF_TOKEN")
        if not token or not re.fullmatch("[A-Za-z0-9_-]{1,512}", token):
            raise ValueError("Set DEEPTRAINER_HF_TOKEN or HF_TOKEN locally and restart DeepTrainer")
        return token
    return None


@contextmanager
def _request(path, token, offset, ctx):
    """Authorize only on the Hub. Follow signed HTTPS downloads without logging their URLs."""
    url = "https://huggingface.co" + path
    for hop in range(6):
        ctx.check()
        parsed = urlsplit(url)
        host = parsed.hostname or ""
        if (parsed.scheme != "https" or parsed.username is not None or parsed.port not in (None, 443)
                or not (host == "huggingface.co" or host.endswith((".huggingface.co", ".hf.co")))):
            raise ValueError("Unsupported Hub download destination")
        headers = {"User-Agent": "DeepTrainer", "Accept-Encoding": "identity"}
        if offset:
            headers["Range"] = f"bytes={offset}-"
        if hop == 0 and host == "huggingface.co" and token:
            headers["Authorization"] = "Bearer " + token
        conn = (hub._HubConnection(ctx.check) if host == "huggingface.co" else
                http.client.HTTPSConnection(host, timeout=15,
                                            context=ssl.create_default_context(cafile=certifi.where())))
        try:
            target = parsed.path + ("?" + parsed.query if parsed.query else "")
            try:
                conn.request("GET", target, headers=headers)
                reply = conn.getresponse()
            except (http.client.HTTPException, OSError, ValueError):
                raise ValueError("Hub connection failed. Retry the same plan to resume.") from None
            with reply:
                if reply.status in (301, 302, 303, 307, 308):
                    location = reply.getheader("Location")
                    if not location:
                        raise ValueError("Missing Hub download location")
                    url = urljoin(url, location)
                    continue
                if reply.status == 429:
                    raise ValueError("Hub rate limit reached. Retry later.")
                if reply.status in (401, 403, 404):
                    raise ValueError("Check repository, revision, access token and gated-model approval")
                if reply.status not in (200, 206):
                    raise ValueError(f"Hub returned HTTP {reply.status}")
                yield reply
                return
        finally:
            conn.close()
    raise ValueError("Too many Hub redirects")


def _chunks(reply, ctx):
    while True:
        ctx.check()
        try:
            chunk = reply.read1(min(256 << 10, ctx.memory))
        except (http.client.HTTPException, OSError):
            raise ValueError("Interrupted Hub transfer. Retry the same plan to resume.") from None
        if not chunk:
            return
        yield chunk


def _metadata(path, token, ctx):
    data = bytearray()
    with _request(path, token, 0, ctx) as reply:
        if reply.status != 200:
            raise ValueError("Incomplete metadata")
        for chunk in _chunks(reply, ctx):
            guard(len(data) + len(chunk), min(_CAP, ctx.memory))
            data.extend(chunk)
    return data


def _hashers(row):
    git = hashlib.sha1(f"blob {row['bytes']}\0".encode(), usedforsecurity=False)
    return hashlib.sha256(), git


def _matches(row, size, sha, git):
    return size == row["bytes"] and (sha.hexdigest() == row["sha256"] if row["sha256"]
                                     else git.hexdigest() == row["git_blob"])


def _file_identity(item):
    name = _relative(item["rfilename"])
    lfs = item.get("lfs")
    sha = lfs.get("sha256") if isinstance(lfs, dict) else None
    git = item.get("blobId")
    if (hub._number(item.get("size")) is None or
            (lfs is not None and (not isinstance(sha, str) or not _SHA.fullmatch(sha))) or
            (lfs is None and (not isinstance(git, str) or not hub._SHA.fullmatch(git)))):
        raise ValueError(f"Missing size or checksum for {name}")
    return dict(name=name, bytes=item["size"], sha256=sha, git_blob=None if sha else git)


def _resolve(repo, revision, name):
    return f"/{repo}/resolve/{revision}/{quote(name)}"


def supported_entry(name):
    return name.endswith(_ENTRY) or name.rsplit("/", 1)[-1] == "model_index.json"


def _dependencies(repo, sha, entry, items, token, ctx):
    prefix = entry[:-len(entry.rsplit("/", 1)[-1])]
    names = {entry}
    names.update(p + side for side in _SIDES for p in {"", prefix} if p + side in items)
    if entry == prefix + "model_index.json":
        # Include all safe components, never the repository's Python or pickle loaders.
        names.update(k for k in items if k.startswith(prefix) and
                     (k.endswith((".safetensors", ".safetensors.index.json")) or k.rsplit("/", 1)[-1] in _SIDES))
        if not any(name.endswith(".safetensors") for name in names):
            raise ValueError("Pipeline has no SafeTensors components")
    for index in sorted(n for n in names if n.endswith(".safetensors.index.json")):
        row = _file_identity(items[index])
        guard(row["bytes"], min(_CAP, ctx.memory))
        raw = _metadata(_resolve(repo, sha, index), token, ctx)
        hashes = _hashers(row)
        for h in hashes:
            h.update(raw)
        if not _matches(row, len(raw), *hashes):
            raise ValueError("Incorrect shard index checksum")
        mapping = models._parse(raw, index).get("weight_map")
        if not isinstance(mapping, dict) or not mapping:
            raise ValueError("Invalid shard index")
        for shard in mapping.values():
            if not _relative(shard).endswith(".safetensors"):
                raise ValueError("Expected a SafeTensors shard")
            names.add(index[:-len(index.rsplit("/", 1)[-1])] + shard)
    if len(names) > 2048 or len(names) != len({name.casefold() for name in names}):
        raise ValueError("Too many dependencies or ambiguous filenames")
    if names - items.keys():
        raise ValueError(f"Missing dependency {min(names - items.keys())}")
    return [_file_identity(items[name]) for name in sorted(names)]


def plan(params, ctx):
    """Pin a Hub checkpoint to a commit and list every transfer before requesting weights."""
    if set(params) - _EXAMPLE.keys():
        raise ValueError("Unknown library plan parameter")
    repo, ref = params["repo"], params.get("revision", "main")
    entry = _relative(params.get("entry", "model.safetensors"))
    if (not isinstance(repo, str) or not hub._ID.fullmatch(repo) or not isinstance(ref, str)
            or not re.fullmatch(r"[\w.-]+(?:/[\w.-]+)*", ref) or len(ref) > 200
            or any(p in (".", "..") for p in ref.split("/")) or not supported_entry(entry)):
        raise ValueError("Select a Hub repository, revision and supported checkpoint entry")
    root = _root()
    authenticated = params.get("authenticated", False)
    token = _credential(authenticated)
    raw = _metadata(f"/api/models/{repo}/revision/{quote(ref, safe='')}?blobs=true", token, ctx)
    info = models._parse(raw, "Hub metadata")
    sha = info.get("sha")
    hub._repository(repo, sha)
    if info.get("id") != repo or (hub._SHA.fullmatch(ref) and sha != ref):
        raise ValueError("Repository or commit changed")
    siblings = info.get("siblings", [])
    items = {f["rfilename"]: f for f in siblings}
    if len(items) != len(siblings) or entry not in items:
        raise ValueError("Ambiguous repository or checkpoint entry absent at this revision")
    # A file picker can select one shard. Keep the index as the import entry so
    # a fragment is never mistaken for a complete model.
    selected = entry
    shard = re.fullmatch(r"(.+)-[0-9]+-of-[0-9]+\.safetensors", entry)
    if shard:
        entry = shard[1] + ".safetensors.index.json"
        if entry not in items:
            raise ValueError("Select a complete SafeTensors shard index")
    rows = _dependencies(repo, sha, entry, items, token, ctx)
    if selected not in {r["name"] for r in rows}:
        raise ValueError("Selected shard is absent from the index")
    license_tags = [t[8:] for t in info.get("tags", []) if t.startswith("license:")]
    manifest = dict(schema="DEEPTRAINER.library/1", repo=repo, revision=sha, entry=entry, files=rows,
                    bytes=sum(r["bytes"] for r in rows), authenticated=authenticated,
                    gated=bool(info.get("gated")), private=bool(info.get("private")),
                    license=license_tags[0] if license_tags else None)
    key = digest(manifest)
    guard(len(canonical(manifest)), min(ctx.memory, ctx.disk, _CAP))
    atomic_json(_child(root, f"plans/{key}.json"), manifest)
    return dict(manifest, plan=key, root=str(root), access=hub._access(info))


def _read_plan(root, key, ctx):
    if not isinstance(key, str) or not _SHA.fullmatch(key):
        raise ValueError("Supply the plan ID returned by library_plan")
    path = _child(root, f"plans/{key}.json")
    guard(path.stat().st_size, min(ctx.memory, _CAP) if ctx else _CAP)
    manifest = models._parse(path.read_bytes(), "Library plan")
    if digest(manifest) != key or manifest.get("schema") != "DEEPTRAINER.library/1":
        raise ValueError("Changed library plan")
    hub._repository(manifest["repo"], manifest["revision"])
    return manifest


def _verify_file(path, row, ctx):
    if not path.is_file() or path.stat().st_size != row["bytes"]:
        raise ValueError(f"Missing file or incorrect length for {row['name']}")
    sha, git = _hashers(row)
    before = file_signature(path.stat())
    with path.open("rb") as stream:
        while chunk := stream.read(min(ctx.memory, 1 << 20) if ctx else 1 << 20):
            if ctx:
                ctx.check()
            sha.update(chunk)
            if row["git_blob"]:
                git.update(chunk)
    if before != file_signature(path.stat()) or not _matches(row, before[2], sha, git):
        raise ValueError(f"Incorrect checksum for {row['name']}")
    return sha.hexdigest()


def verified_source(root, entry, hashes, ctx):
    """Bind a managed SafeTensors import to its reviewed commit and file digests."""
    for folder in (root, *root.parents):
        if folder.parent.name != "models" or not _SHA.fullmatch(folder.name):
            continue
        library = folder.parent.parent
        if library != _root():
            raise ValueError("Select the original library folder to reopen this managed checkpoint")
        key = folder.name
        folder = _child(library, f"models/{key}")
        manifest = _read_plan(library, key, ctx)
        if _child(folder, manifest["entry"]) != root / entry:
            raise ValueError("Import the reviewed snapshot entry, not a component or shard")
        expected = {r["name"]: r for r in manifest["files"]}
        for name, sha in hashes.items():
            relative = (root / name).relative_to(folder).as_posix()
            row = expected.get(relative)
            if not row:
                raise ValueError(f"Unexpected managed checkpoint asset {name}")
            path = _child(folder, relative)
            if (row["sha256"] or _verify_file(path, row, ctx)) != sha:
                raise ValueError(f"Managed checkpoint checksum mismatch for {name}")
        for name in expected:
            if not _child(folder, name).is_file():
                raise ValueError(f"Missing managed checkpoint asset {name}")
        return dict(repo=manifest["repo"], revision=manifest["revision"], plan=key,
                    licence=manifest.get("license"))
    return None


def _receive(target, row, manifest, done, ctx):
    name, expected = row["name"], row["bytes"]
    target.parent.mkdir(parents=True, exist_ok=True)
    offset = target.stat().st_size if target.exists() else 0
    if offset > expected:
        raise ValueError(f"Invalid partial file size for {name}")
    if offset < expected:
        request = _resolve(manifest["repo"], manifest["revision"], name)
        with _request(request, _credential(manifest["authenticated"]), offset, ctx) as reply:
            if reply.status == 206:
                if reply.getheader("Content-Range") != f"bytes {offset}-{expected-1}/{expected}":
                    raise ValueError("Invalid resumed byte range")
            else:
                offset = 0  # The server ignored the Range header.
            with target.open("ab" if offset else "wb") as stream:
                for chunk in _chunks(reply, ctx):
                    if offset + len(chunk) > expected:
                        raise ValueError("Hub transfer exceeds expected file size")
                    stream.write(chunk)
                    offset += len(chunk)
                    ctx.progress(.95 * (done + offset) / max(1, manifest["bytes"]), f"Downloading {name}")
                stream.flush()
                os.fsync(stream.fileno())
    elif not target.exists():
        target.touch(exist_ok=False)
    if offset != expected:
        raise ValueError("Incomplete transfer. Retry the same plan to resume.")
    try:
        return _verify_file(target, row, ctx)
    except ValueError:
        target.unlink(missing_ok=True)
        raise


def _validate_snapshot(folder, manifest, ctx):
    expected = {r["name"] for r in manifest["files"]}
    for path in folder.rglob("*"):
        ctx.check()
        if path.is_symlink() or path.is_junction() or (not path.is_dir() and path.relative_to(folder).as_posix() not in expected):
            raise ValueError("Unexpected content in model snapshot")
    for name in expected:
        if name.endswith(".safetensors.index.json") or (name == manifest["entry"] and name.endswith(".safetensors")):
            models.inventory(_child(folder, name), ctx)


def download(params, ctx):
    """Resume a reviewed plan. A verified existing revision needs no network or token."""
    if set(params) != {"plan"}:
        raise ValueError("Only a reviewed plan ID may be supplied")
    key = params["plan"]
    root = _root()
    manifest = _read_plan(root, key, ctx)
    destination = _child(root, f"models/{key}")
    lock = _child(root, f"{key}.lock")
    with FileLock(lock, timeout=0):
        cached = destination.is_dir()
        folder = destination if cached else _child(root, f"partial/{key}")
        folder.mkdir(parents=True, exist_ok=True)
        total = manifest["bytes"]
        if not cached:
            guard(total, ctx.disk)
            remaining = sum(max(0, f["bytes"] - p.stat().st_size) if p.is_file() else f["bytes"]
                            for f in manifest["files"] for p in [_child(folder, f["name"])])
            guard(remaining, shutil.disk_usage(folder).free)
        done, files = 0, []
        for row in manifest["files"]:
            ctx.check()
            path = _child(folder, row["name"])
            sha = _verify_file(path, row, ctx) if cached else _receive(path, row, manifest, done, ctx)
            files.append(dict(row, sha256=sha))
            done += row["bytes"]
            ctx.progress(.95 * done / max(total, 1), f"Verified {row['name']}")
        _validate_snapshot(folder, manifest, ctx)
        ctx.check()
        if not cached:
            destination.parent.mkdir(exist_ok=True)
            folder.rename(destination)
    return dict(manifest, files=files, cached=cached, verified=True, plan=key,
                path=str(destination), model=str(destination / manifest["entry"]))


def inventory(params, ctx):
    """List managed versions or discover local checkpoints without executing model code."""
    if set(params) - {"root", "verify"} or type(params.get("verify", False)) is not bool:
        raise ValueError("Invalid library inventory parameters")
    source = params.get("root", "")
    if not isinstance(source, str):
        raise ValueError("Select a local model directory")
    root = Path(source).expanduser().resolve(strict=True) if source else _root()
    rows = []
    verify = params.get("verify", False)
    if source and not root.is_dir():
        raise ValueError("Select a local model directory")
    if not source:
        directory = _child(root, "models")
        for folder in directory.iterdir() if directory.is_dir() else ():
            ctx.check()
            if not _SHA.fullmatch(folder.name):
                continue
            if len(rows) == 1000:
                return dict(models=rows, root=str(root), truncated=True)
            row = dict(plan=folder.name, name=folder.name, status="invalid")
            try:
                folder = _child(directory, folder.name)
                manifest = _read_plan(root, folder.name, ctx)
                row.update(repo=manifest["repo"], revision=manifest["revision"], name=manifest["entry"],
                           bytes=manifest["bytes"], model=str(_child(folder, manifest["entry"])))
                for f in manifest["files"]:
                    path = _child(folder, f["name"])
                    if not path.is_file() or path.stat().st_size != f["bytes"]:
                        raise ValueError("Changed model file size")
                    if verify:
                        _verify_file(path, f, ctx)
                if verify:
                    _validate_snapshot(folder, manifest, ctx)
                row["status"] = "verified" if verify else "sizes match"
            except (ValueError, OSError) as exc:
                row["error"] = str(exc)
            rows.append(row)
    else:
        for base, dirs, names in os.walk(root):
            ctx.check()
            dirs[:] = sorted(d for d in dirs if not (Path(base)/d).is_symlink() and not (Path(base)/d).is_junction())
            for name in sorted(names):
                if not supported_entry(name):
                    continue
                if len(rows) == 1000:
                    return dict(models=rows, root=str(root), truncated=True)
                path = Path(base) / name
                if path.is_symlink() or not path.is_file():
                    continue
                row = dict(model=str(path), name=path.relative_to(root).as_posix(),
                           bytes=path.stat().st_size, status="local")
                if verify and name.endswith(_ENTRY[:2]):
                    try:
                        row.update(tensors=len(models.inventory(path, ctx)), status="headers valid")
                    except (ValueError, OSError) as exc:
                        row.update(status="invalid", error=str(exc))
                rows.append(row)
    return dict(models=sorted(rows, key=lambda r: (r["name"], r["model"] if "model" in r else "")),
                root=str(root), truncated=False)


OPERATIONS = {"library_plan": plan, "library_download": download, "library_inventory": inventory}
