"""Bounded local DNS-SD registration and browsing via the system Bonjour API."""
import ctypes as C
import ipaddress
import re
import select
import socket
import sys
import time
from contextlib import ExitStack
from functools import lru_cache

import psutil

from .pairing import address

_TYPE = b"_deeptrainer._tcp"
_LOCAL = 0xffffffff
_Ref, _Str, _Int = C.c_void_p, C.c_char_p, C.c_uint32
_Callback = C.WINFUNCTYPE if sys.platform == "win32" else C.CFUNCTYPE
_Browse = _Callback(None, _Ref, _Int, _Int, C.c_int, _Str, _Str, _Str, _Ref)
_Resolve = _Callback(None, _Ref, _Int, _Int, C.c_int, _Str, _Str, C.c_ushort, C.c_ushort, _Ref, _Ref)


@lru_cache(maxsize=1)
def _library():
    if sys.platform == "darwin":
        lib = C.CDLL("/usr/lib/libSystem.B.dylib")
    elif sys.platform == "win32":
        # Only load a system installation of Bonjour, never the working directory.
        lib = C.WinDLL("dnssd.dll", winmode=0x800)
    else:
        raise OSError("System Bonjour unavailable")
    common = [C.POINTER(_Ref), _Int, _Int]
    lib.DNSServiceRegister.argtypes = common + [_Str, _Str, _Str, _Str, C.c_ushort, C.c_ushort, _Str, _Ref, _Ref]
    lib.DNSServiceBrowse.argtypes = common + [_Str, _Str, _Browse, _Ref]
    lib.DNSServiceResolve.argtypes = common + [_Str, _Str, _Str, _Resolve, _Ref]
    for fn in (lib.DNSServiceRefSockFD, lib.DNSServiceProcessResult, lib.DNSServiceRefDeallocate):
        fn.argtypes = [_Ref]
    lib.DNSServiceRefDeallocate.restype = None
    return lib


def _interface(ip):
    if ip.is_loopback:
        return _LOCAL
    for name, entries in psutil.net_if_addrs().items():
        if any(row.address.split("%")[0] == str(ip).split("%")[0] for row in entries):
            return socket.if_nametoindex(name)
    raise OSError("Choose a specific local interface for Bonjour")


def register(bind, port, fingerprint, name):
    ip = ipaddress.ip_address(bind)
    if ip.is_unspecified or ip.is_multicast or not ip.is_private:
        raise OSError("Choose a private interface for Bonjour")
    interface = _interface(ip)
    lib = _library()
    fields = (b"v=1", b"pin="+fingerprint.encode("ascii"), b"ip="+str(ip).split("%")[0].encode("ascii"))
    txt = b"".join(bytes([len(part)]) + part for part in fields)
    ref = _Ref()
    service = (name[:43]+"-"+fingerprint[:12]).encode("ascii")
    if lib.DNSServiceRegister(C.byref(ref), 0, interface, service, _TYPE, b"local.", None,
                              socket.htons(port), len(txt), txt, None, None):
        raise OSError("Bonjour registration failed")
    return lambda: lib.DNSServiceRefDeallocate(ref)


def _record(txt, interface, port, name):
    fields = {}
    while txt:
        size = txt[0]
        if not size or size >= len(txt):
            raise ValueError
        key, value = txt[1:size+1].decode("ascii").split("=", 1)
        if key in fields:
            raise ValueError
        fields[key] = value
        txt = txt[size+1:]
    ip = ipaddress.ip_address(fields["ip"])
    if (fields.get("v") != "1" or not re.fullmatch("[0-9a-f]{64}",fields["pin"])
            or not ip.is_private or ip.is_multicast or ip.is_unspecified
            or getattr(ip, "scope_id", None) or getattr(ip, "ipv4_mapped", None)
            or ip.is_loopback != (interface == _LOCAL)):
        raise ValueError
    if ip.version == 6 and ip.is_link_local:
        ip = f"{ip}%{interface}"
    return dict(name=name, url=address(ip, port), fingerprint=fields["pin"])


def browse(timeout, bind):
    """One scan with a shared deadline, including all service resolutions."""
    lib = _library()
    target = ipaddress.ip_address(bind)
    interface = 0 if target.is_unspecified else _interface(target)
    pending, rows, sockets, callbacks = {}, {}, {}, []

    @_Browse
    def found(_, flags, index, error, name, kind, domain, context):
        if error or not name or not re.fullmatch(rb"[A-Za-z0-9_.-]{1,63}",name):
            return
        key = (index, name)
        if flags & 2:  # kDNSServiceFlagsAdd
            if len(pending) < 64:
                pending.setdefault(key, False)
        else:
            pending.pop(key, None)
            rows.pop(key, None)

    def resolver(key):
        @_Resolve
        def resolved(_, flags, index, error, fullname, host, port, length, raw, context):
            if error or not raw or not 0 < length <= 512 or key not in pending:
                return
            try:
                row = _record(C.string_at(raw,length),index,socket.ntohs(port),key[1].decode("ascii"))
                if target.is_unspecified or row["url"] == address(target, socket.ntohs(port)):
                    rows[key] = row
            except (ValueError, KeyError):
                pass
        return resolved

    with ExitStack() as stack:
        def watch(fn, index, *args):
            ref = _Ref()
            if fn(C.byref(ref),0,index,*args,None):
                raise OSError("Bonjour query failed")
            stack.callback(lib.DNSServiceRefDeallocate, ref)
            fd = lib.DNSServiceRefSockFD(ref)
            if fd < 0:
                raise OSError("Bonjour service unavailable")
            sockets[fd] = ref

        watch(lib.DNSServiceBrowse, interface, _TYPE, b"local.", found)
        deadline = time.monotonic()+timeout
        while (remaining := deadline-time.monotonic()) > 0:
            for fd in select.select(list(sockets), [], [], remaining)[0]:
                if lib.DNSServiceProcessResult(sockets[fd]):
                    raise OSError("Bonjour service unavailable")
            for key, started in list(pending.items()):
                if not started and len(callbacks) < 64:
                    pending[key] = True
                    callbacks.append(resolver(key))  # keep callbacks alive until deallocation
                    watch(lib.DNSServiceResolve,key[0],key[1],_TYPE,b"local.",callbacks[-1])
    return list(rows.values())
