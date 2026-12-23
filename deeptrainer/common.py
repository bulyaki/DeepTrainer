"""Shared, deterministic identities and local publication primitives."""
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile

VERSION = "0.8.1"
VECTORS = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parents[1])) / "requirements" / "DeepTrainer-Test-Vectors.json"


def fixture(name):
    return json.loads(VECTORS.read_text(encoding="utf-8"))[name]


def tiny():
    import torch
    data = fixture("TINY")
    return data["model"], {k: torch.tensor(v, dtype=torch.float32) for k, v in data["weights"].items()}


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                      allow_nan=False).encode("utf-8")


def digest(value):
    return hashlib.sha256(b"DEEPTRAINER.json/1\0" + canonical(value)).hexdigest()


def file_signature(stat):
    # On Windows stat(path) rounds creation time differently from fstat(handle).
    # Use the file ID, write time and length on both, plus POSIX change time.
    return (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns,
            None if os.name == "nt" else stat.st_ctime_ns)


def file_sha(path):
    with open(path, "rb") as stream:
        before = os.fstat(stream.fileno())
        result = hashlib.file_digest(stream, "sha256").hexdigest()
        for after in (os.fstat(stream.fileno()), os.stat(path)):
            if file_signature(before) != file_signature(after):
                raise ValueError(f"changed_source: {path}")
        return result


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = canonical(value)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".staged-", delete=False) as stream:
        tmp = Path(stream.name)
        try:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        except BaseException:
            stream.close()
            tmp.unlink(missing_ok=True)
            raise
    try:
        os.replace(tmp, path)
        if hasattr(os, "O_DIRECTORY"):
            fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
    finally:
        tmp.unlink(missing_ok=True)


def guard(size, limit):
    from .native import core
    if (not isinstance(size, int) or not isinstance(limit, int)
            or not 0 <= size < 1 << 64 or limit < 0
            or not core.admits(size, min(limit, (1 << 64) - 1))):
        raise ValueError(f"resource_exhausted: need {size} bytes, budget {limit} bytes")
    return size
