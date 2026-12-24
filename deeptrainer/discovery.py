"""Opt-in local discovery. Only a pinned and authenticated connection carries telemetry."""
from functools import lru_cache
from ipaddress import IPv4Address, IPv4Network, ip_address
import math
import os
from pathlib import Path
import platform
import re
import secrets
import select
import socket
from statistics import median
import subprocess
import threading
import time

import psutil

from . import bonjour
from .native import core

_GROUP = "239.255.73.82"
_PORT = 8752
_SCOPES = tuple(map(IPv4Network, ("127.0.0.0/8", "10.0.0.0/8", "172.16.0.0/12",
                                   "192.168.0.0/16", "169.254.0.0/16")))
_QUERY = b"DEEPTRAINER/1 FIND "
_PIN = re.compile("[0-9a-f]{64}")


def _interfaces(bind="0.0.0.0"):
    """Limit announcements to directly connected private IPv4 subnets."""
    pairs = []
    for addresses in psutil.net_if_addrs().values():
        for addr in addresses:
            if addr.family != socket.AF_INET or bind not in ("0.0.0.0", addr.address):
                continue
            ip = IPv4Address(addr.address)
            for scope in _SCOPES:
                if ip in scope:
                    net = IPv4Network((addr.address, addr.netmask or "255.255.255.255"), strict=False)
                    pairs.append((addr.address, net if net.subnet_of(scope) else scope))
                    break
    return pairs[:32]


class Responder:
    """Answer a short local multicast challenge without advertising a token or credentials."""

    def __init__(self, bind, port, fingerprint):
        if not _PIN.fullmatch(fingerprint) or not 0 < port < 65536:
            raise ValueError("Invalid discovery identity")
        name = re.sub("[^a-zA-Z0-9_.-]", "-", socket.gethostname())[:64] or "Client"
        self.port, self.fingerprint, self.name = port, fingerprint, name
        self.bind = bind
        self.stop = threading.Event()
        self.thread = None
        self.unregister = None

    def start(self):
        if self.thread or self.unregister or self.stop.is_set():
            raise RuntimeError("Discovery already started")
        try:
            self.unregister = bonjour.register(self.bind, self.port, self.fingerprint, self.name)
        except OSError:
            if ip_address(self.bind).version == 6:
                raise
        if ip_address(self.bind).version == 4:
            try:
                self._start_ipv4()
            except OSError:
                if not self.unregister:
                    raise
            except Exception:
                self.close()
                raise
        return self

    def _start_ipv4(self):
        udp = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            udp.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            if hasattr(socket, "SO_REUSEPORT"):
                udp.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEPORT, 1)
            udp.bind(("", _PORT))
            joined = []
            for addr, net in _interfaces(self.bind):
                try:
                    member = socket.inet_aton(_GROUP) + socket.inet_aton(addr)
                    udp.setsockopt(socket.IPPROTO_IP, socket.IP_ADD_MEMBERSHIP, member)
                except OSError:
                    continue
                joined.append((addr, net))
            if not joined:
                raise OSError("Cannot enable multicast on this address. Use private IPv4 or manual pairing.")
            udp.settimeout(.08)
            self.thread = threading.Thread(target=self._listen, args=(udp, joined), daemon=True)
            self.thread.start()
        except Exception:
            udp.close()
            raise
        return self

    def _listen(self, udp, joined):
        last = 0
        with udp:
            while not self.stop.is_set():
                try:
                    msg, peer = udp.recvfrom(512)
                    response = core.discovery_reply(msg, self.port, self.fingerprint, self.name)
                    if response is None:
                        continue
                    addr = next((a for a, net in joined if IPv4Address(peer[0]) in net), None)
                    if not addr or time.monotonic() - last < .02:
                        continue
                    last = time.monotonic()
                    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as reply:
                        reply.bind((addr, 0))
                        reply.sendto(response, peer)
                except OSError:
                    continue

    def close(self):
        self.stop.set()
        if self.unregister:
            self.unregister()
            self.unregister = None
        if self.thread:
            self.thread.join(.25)

    __enter__ = start

    def __exit__(self, *_):
        self.close()


def _decode(packet, nonce, address, network):
    row = core.parse_reply(packet, nonce, address, str(network))
    return dict(name=row[0], url=row[1], fingerprint=row[2]) if row else None


def discover(timeout=1.2, bind="0.0.0.0"):
    """Merge opt-in DNS-SD and legacy multicast without extending the scan deadline."""
    from concurrent.futures import ThreadPoolExecutor
    timeout = min(4.,max(.16,timeout))
    results = {}
    with ThreadPoolExecutor(max_workers=2) as threads:
        scans = []
        if ip_address(bind).version == 4:
            scans.append(threads.submit(_discover_ipv4,timeout,bind))
        scans.append(threads.submit(bonjour.browse,timeout,bind))
        errors = []
        for scan in scans:
            try:
                for row in scan.result():
                    results.setdefault((row["url"],row["fingerprint"]),row)
            except OSError as exc:
                errors.append(exc)
        if len(errors) == len(scans):
            raise OSError("Discovery unavailable. Enter the client address manually.") from errors[0]
    return list(results.values())[:64]


def _discover_ipv4(timeout, bind):
    """Probe twice with a fresh nonce. Discard all records on each rescan."""
    sockets = {}
    rows = []
    nonce = secrets.token_hex(16).encode("ascii")
    try:
        for addr, net in _interfaces(bind):
            udp = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            try:
                udp.bind((addr, 0))
                udp.setsockopt(socket.IPPROTO_IP, socket.IP_MULTICAST_IF, socket.inet_aton(addr))
                udp.setsockopt(socket.IPPROTO_IP, socket.IP_MULTICAST_TTL, 1)
                udp.setblocking(False)
                sockets[udp] = net
            except OSError:
                udp.close()
        if not sockets:
            raise OSError("No eligible private IPv4 interface. Use manual pairing.")
        for _ in range(2):
            end = time.monotonic() + min(2., max(.08, timeout / 2))
            for udp in sockets:
                try:
                    udp.sendto(_QUERY + nonce, (_GROUP, _PORT))
                except OSError:
                    pass
            while time.monotonic() < end and len(rows) < 64:
                readable, _, _ = select.select(list(sockets), [], [], max(0., end - time.monotonic()))
                for udp in readable:
                    try:
                        msg, peer = udp.recvfrom(512)
                    except OSError:
                        continue
                    record = core.parse_reply(msg, nonce, peer[0], str(sockets[udp]))
                    if record:
                        rows = core.discovery_hosts([*rows, record])
        return [dict(name=name, url=url, fingerprint=pin) for name, url, pin in rows]
    finally:
        for udp in sockets:
            udp.close()


def _command(*args):
    try:
        return subprocess.check_output(args, timeout=2, stderr=subprocess.DEVNULL, text=True,
                                       creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)).strip()
    except (OSError, subprocess.SubprocessError, UnicodeError):
        return ""


def _label(value):
    return "".join(c for c in str(value) if c.isprintable()).strip()[:128] or "Unknown"


@lru_cache(maxsize=1)
def _hardware():
    system, arch = platform.system(), platform.machine()
    cpu = platform.processor() or arch
    gpus = []
    if system == "Darwin":
        cpu = _command("/usr/sbin/sysctl", "-n", "machdep.cpu.brand_string") or cpu
        if arch == "arm64":
            gpus.append(dict(name=_label(cpu), backend="Metal", memory=None, unified=True))
    else:
        paths = [Path("/usr/bin/nvidia-smi")]
        if os.name == "nt":
            paths = [Path(os.environ.get("SystemRoot", r"C:\Windows"))/"System32/nvidia-smi.exe",
                     Path(os.environ.get("ProgramFiles", r"C:\Program Files"))/"NVIDIA Corporation/NVSMI/nvidia-smi.exe"]
        for path in paths:
            if path.is_file():
                rows = _command(str(path), "--query-gpu=name,memory.total", "--format=csv,noheader,nounits")
                for row in rows.splitlines()[:32]:
                    name, _, mib = row.rpartition(",")
                    if name:
                        gpus.append(dict(name=_label(name), backend="NVIDIA", unified=False,
                                         memory=int(mib) << 20 if mib.strip().isdigit() else None))
                break
    return dict(os=_label(f"{system} {platform.release()}"), arch=_label(arch), cpu=_label(cpu),
                cores=psutil.cpu_count(logical=False), threads=psutil.cpu_count(), gpus=gpus)


def inventory(root):
    ram = psutil.virtual_memory()
    try:
        disk = psutil.disk_usage(str(root))
    except OSError:
        disk = None
    return validate_inventory(dict(**_hardware(), ram_total=ram.total, ram_available=ram.available,
                                   disk_total=disk.total if disk else None, disk_free=disk.free if disk else None))


def validate_inventory(value):
    """Copy only bounded, known fields. Unknown telemetry is distinct from a zero reading."""
    def number(v):
        if v is not None and (type(v) is not int or not 0 <= v < 2**63):
            raise ValueError("Invalid hardware capacity")
        return v

    def label(v):
        if not isinstance(v, str) or not 0 < len(v) <= 128 or not v.isprintable():
            raise ValueError("Invalid hardware description")
        return v

    if not isinstance(value, dict) or not isinstance(value.get("gpus"), list) or len(value["gpus"]) > 32:
        raise ValueError("Invalid hardware inventory")
    result = {key: label(value.get(key)) for key in ("os", "arch", "cpu")}
    for key in ("cores", "threads", "ram_total", "ram_available", "disk_total", "disk_free"):
        result[key] = number(value.get(key))
    for free, total in (("ram_available", "ram_total"), ("disk_free", "disk_total")):
        if result[free] is not None and result[total] is not None and result[free] > result[total]:
            raise ValueError("Invalid available capacity")
    result["gpus"] = []
    for gpu in value["gpus"]:
        if not isinstance(gpu, dict) or type(gpu.get("unified")) is not bool:
            raise ValueError("Invalid GPU inventory")
        result["gpus"].append(dict(name=label(gpu.get("name")), backend=label(gpu.get("backend")),
                                   memory=number(gpu.get("memory")), unified=gpu["unified"]))
    return result


def _compute():
    import torch
    n = 512
    a = torch.ones(n, n, dtype=torch.float32)
    b = torch.empty_like(a)
    torch.mm(a, a, out=b)
    timings = []
    for _ in range(5):
        start = time.perf_counter()
        torch.mm(a, a, out=b)
        timings.append(time.perf_counter() - start)
    elapsed = median(timings)
    return 2 * n**3 / elapsed / 1e9 if elapsed > 0 and b[0, 0].item() == n else None


_SMALL = 64
_LARGE = 256 * 1024


def dispatch(host, path, doc):
    """Serve an authenticated, fixed-size link echo or an in-memory CPU calibration."""
    if path != "/v1/probe":
        raise ValueError("Invalid probe")
    if set(doc) == {"cached"} and isinstance(doc["cached"],str) and _PIN.fullmatch(doc["cached"]):
        path = host.root / (doc["cached"] + ".safetensors")
        return dict(cached_bytes=path.stat().st_size if path.is_file() and not path.is_symlink() else 0)
    if doc == {"compute": "fp32"}:
        return dict(gflops=_compute() if host.memory >= 4 << 20 else None)
    payload = doc.get("echo")
    if not isinstance(payload, str) or len(payload) not in (_SMALL, _LARGE) or not payload.isascii():
        raise ValueError("Invalid probe size")
    return dict(echo=payload)


def probe(endpoint):
    """Time both relay directions. Effective rate includes serialization and server processing."""
    from .fleet import _request

    def echo(size):
        data = secrets.token_hex(size // 2)
        start = time.perf_counter()
        result = _request(endpoint, "POST", "/v1/probe", data=dict(echo=data))
        elapsed = time.perf_counter() - start
        if result.get("echo") != data:
            raise ValueError("Client link probe did not round-trip")
        return elapsed

    gflops = _request(endpoint, "POST", "/v1/probe", data=dict(compute="fp32")).get("gflops")
    if gflops is not None and (type(gflops) not in (int, float) or not 0 < gflops < math.inf):
        raise ValueError("Invalid client compute rate")
    echo(_SMALL)
    short, long = [], []
    for _ in range(3):
        short.append(echo(_SMALL))
        long.append(echo(_LARGE))
    floor = median(short)
    # Avoid a spurious unbounded estimate when network jitter hides the payload cost.
    delta = median(long) - floor
    duration = delta if delta > 0 else median(long)
    if duration <= 0:
        raise ValueError("No measurable transfer time")
    return dict(mbps=2 * (_LARGE - _SMALL) * 8 / duration / 1e6,
                latency_ms=floor * 500, gflops=gflops)
