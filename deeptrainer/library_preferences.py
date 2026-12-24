"""Local library selection shared by the desktop and its worker processes.

Preferences and macOS grants stay outside projects and the operation registry.
"""
import atexit
from base64 import b64decode, b64encode
import ctypes as ct
import json
import os
from pathlib import Path
import sys
from threading import RLock

from .common import atomic_json

_RESELECT = "Model library unavailable. Reconnect the drive or choose the library folder again."
_lock = RLock()
_active = None


def _settings():
    if sys.platform == "win32":
        base = Path(os.environ["LOCALAPPDATA"])
    elif sys.platform == "darwin":
        base = Path.home() / "Library/Application Support"
    else:
        base = Path.home() / ".local/share"
    return base / "DeepTrainer/library-location.json"


def _scoped():
    return sys.platform == "darwin"


class _MacBookmarks:
    """CoreFoundation file URLs avoid a separate Objective-C runtime dependency."""

    def __init__(self):
        cf = ct.CDLL("/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation")
        ptr, size, boolean = ct.c_void_p, ct.c_long, ct.c_ubyte

        def bind(name, result, *args):
            fn = getattr(cf, name)
            fn.argtypes, fn.restype = args, result
            return fn

        self.release = bind("CFRelease", None, ptr)
        self.file_url = bind("CFURLCreateFromFileSystemRepresentation", ptr, ptr, ct.c_char_p, size, boolean)
        self.bookmark = bind("CFURLCreateBookmarkData", ptr, ptr, ptr, ct.c_ulong, ptr, ptr, ptr)
        self.data = bind("CFDataCreate", ptr, ptr, ct.c_char_p, size)
        self.length = bind("CFDataGetLength", size, ptr)
        self.bytes = bind("CFDataGetBytePtr", ptr, ptr)
        self.resolve = bind("CFURLCreateByResolvingBookmarkData", ptr, ptr, ptr, ct.c_ulong,
                            ptr, ptr, ct.POINTER(boolean), ptr)
        self.start = bind("CFURLStartAccessingSecurityScopedResource", boolean, ptr)
        self.stop = bind("CFURLStopAccessingSecurityScopedResource", None, ptr)
        self.path = bind("CFURLGetFileSystemRepresentation", boolean, ptr, boolean, ptr, size)

    def create(self, folder):
        path = os.fsencode(folder)
        url = self.file_url(None, path, len(path), True)
        if not url:
            raise PermissionError(_RESELECT)
        try:
            data = self.bookmark(None, url, 1 << 11, None, None, None)  # WithSecurityScope
            if not data:
                raise PermissionError(_RESELECT)
            try:
                return b64encode(ct.string_at(self.bytes(data), self.length(data))).decode("ascii")
            finally:
                self.release(data)
        finally:
            self.release(url)

    def open(self, encoded, folder):
        raw = b64decode(encoded, validate=True)
        data = self.data(None, raw, len(raw))
        if not data:
            raise PermissionError(_RESELECT)
        stale = ct.c_ubyte()
        # WithSecurityScope, WithoutUI and WithoutMounting
        flags = (1 << 10) | (1 << 8) | (1 << 9)
        try:
            url = self.resolve(None, data, flags, None, None, ct.byref(stale), None)
        finally:
            self.release(data)
        if not url:
            raise PermissionError(_RESELECT)
        buf = ct.create_string_buffer(4096)
        if (stale.value or not self.path(url, True, buf, len(buf))
                or Path(os.fsdecode(buf.value)) != folder or not self.start(url)):
            self.release(url)
            raise PermissionError(_RESELECT)
        return url

    def close(self, url):
        self.stop(url)
        self.release(url)


@atexit.register
def _release():
    global _active
    with _lock:
        if _active is not None:
            _, bridge, url = _active
            bridge.close(url)
            _active = None


def _validate(record):
    global _active
    path = Path(record["path"])
    if not path.is_absolute() or path == Path(path.anchor):
        raise PermissionError(_RESELECT)
    with _lock:
        if _scoped() and (_active is None or _active[0] != record):
            bridge = _MacBookmarks()
            url = bridge.open(record["bookmark"], path)
            _release()
            _active = record, bridge, url
        if (path.resolve(strict=True) != path or not path.is_dir()
                or path.stat().st_ino != record["inode"] or not os.access(path, os.R_OK | os.W_OK | os.X_OK)):
            raise PermissionError(_RESELECT)
    return path


def choose(folder):
    """Only called after a native directory picker or explicit reset in the desktop."""
    if os.getenv("DEEPTRAINER_LIBRARY"):
        raise ValueError("DEEPTRAINER_LIBRARY controls the download location.")
    if folder is None:
        _settings().unlink(missing_ok=True)
        _release()
        return root()
    path = Path(folder).resolve(strict=True)
    record = dict(path=str(path), inode=path.stat().st_ino)
    if _scoped():
        record["bookmark"] = _MacBookmarks().create(path)
    _validate(record)
    atomic_json(_settings(), record)
    return path


def _read():
    try:
        record = json.loads(_settings().read_bytes())
        if not isinstance(record, dict) or not isinstance(record.get("path"), str):
            raise ValueError("Invalid library selection")
        return record
    except FileNotFoundError:
        return None
    except (ValueError, OSError) as exc:
        raise PermissionError(_RESELECT) from exc


def root():
    override = os.getenv("DEEPTRAINER_LIBRARY")
    if override:
        path = Path(override).expanduser()
        if not path.is_absolute():
            raise ValueError("DEEPTRAINER_LIBRARY must be an absolute directory")
        return path.resolve()
    record = _read()
    if record is None:
        _release()
        return (_settings().parent / "Library").resolve()
    try:
        return _validate(record)
    except (KeyError, ValueError, TypeError, OSError, RuntimeError) as exc:
        raise PermissionError(_RESELECT) from exc


def activate_for_model(model):
    """A worker may have started before the operator granted access to this folder."""
    if not model or not isinstance(model, (str, Path)) or os.getenv("DEEPTRAINER_LIBRARY"):
        return
    record = _read()
    if record and Path(model).expanduser().is_relative_to(record["path"]):
        root()
