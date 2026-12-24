"""Run a paired DeepTrainer CPU inference worker without the desktop."""
import argparse
from contextlib import contextmanager, nullcontext
import ipaddress
import json
import os
from pathlib import Path
import signal
import sys

from . import fleet, pairing
from .common import VERSION, atomic_json
from .host import ClientHost, Server
from .models import _parse

_SETTINGS = "client.json"
_CREDENTIALS = ("identity.pem", "pairing-token.txt")
_DEFAULTS = dict(bind="127.0.0.1", port=8751, memory_mib=2048, disk_mib=8192,
                 allow_network=False, discoverable=False)


def default_root():
    base = Path.home() / ("Library/Application Support" if sys.platform == "darwin" else ".local/share")
    return base / "DeepTrainer/client"


@contextmanager
def _locked(root, writing):
    """Readers can inspect a live worker. Only a stopped worker can be reconfigured."""
    import fcntl
    fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        info = os.fstat(fd)
        if info.st_uid != os.getuid() or info.st_mode & 0o077:
            raise ValueError("Use a private client directory owned by this user (0700)")
        try:
            fcntl.flock(fd, (fcntl.LOCK_EX if writing else fcntl.LOCK_SH) | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError("Stop the client or wait for configuration to finish") from None
        yield
    finally:
        os.close(fd)


def _validate(cfg):
    if (set(cfg) != set(_DEFAULTS) or type(cfg["allow_network"]) is not bool
            or type(cfg["discoverable"]) is not bool or not isinstance(cfg["bind"], str)):
        raise ValueError("Invalid client settings")
    for key, maximum in (("port", 65535), ("memory_mib", (1 << 43)-1), ("disk_mib", (1 << 43)-1)):
        if type(cfg[key]) is not int or not 1 <= cfg[key] <= maximum:
            raise ValueError(f"Invalid {key}")
    ip = ipaddress.ip_address(cfg["bind"])
    if (ip.is_unspecified or ip.is_multicast or (ip.is_reserved and not ip.is_loopback)
            or (ip.version == 6 and (ip.is_link_local or ip.scope_id or ip.ipv4_mapped))):
        raise ValueError("Choose a specific unicast interface address")
    if not ip.is_loopback and not cfg["allow_network"]:
        raise ValueError("A non-loopback address requires --allow-network")
    cfg["bind"] = str(ip)


def _serve(host, cfg):
    from .discovery import Responder
    bind, port = cfg["bind"], cfg["port"]
    stopping = False

    def stop(*_):
        nonlocal stopping
        stopping = True

    with Server(host, bind, port) as server:
        server.timeout = .2
        discovery = Responder(bind, port, host.fingerprint) if cfg["discoverable"] else nullcontext()
        with discovery:
            previous = {s: signal.signal(s, stop) for s in (signal.SIGTERM, signal.SIGINT)}
            try:
                print(f"DeepTrainer client listening on {pairing.address(bind, port)} "
                      f"(PyTorch CPU, {cfg['memory_mib']} MiB memory, {cfg['disk_mib']} MiB disk)",
                      flush=True)
                while not stopping:
                    server.handle_request()
            finally:
                for sig, handler in previous.items():
                    signal.signal(sig, handler)


def _run(args):
    root = args.root.expanduser().absolute()
    command = args.command
    configuring = command == "pair"
    if configuring:
        root.mkdir(mode=0o700, parents=True, exist_ok=True)
    elif not root.exists():
        if command == "status":
            return dict(configured=False, running=False)
        raise ValueError("Client not configured. Run deeptrainer-client pair first.")
    with _locked(root, configuring or command == "unpair"):
        settings = root / _SETTINGS
        if command == "unpair":
            for name in (_SETTINGS, *_CREDENTIALS):
                (root / name).unlink(missing_ok=True)
            return dict(configured=False)
        if not configuring and not settings.exists():
            if command == "status":
                return dict(configured=False, running=False)
            raise ValueError("Client not configured. Run deeptrainer-client pair first.")
        for name in (_SETTINGS, *_CREDENTIALS):
            path = root / name
            if configuring and not path.exists() and not path.is_symlink():
                continue
            if (path.is_symlink() or not path.is_file() or path.stat().st_uid != os.getuid()
                    or path.stat().st_mode & 0o077):
                raise ValueError(f"Missing or insecure {name}. Check permissions or unpair and pair again.")
        if configuring:
            cfg = {key: getattr(args, key) for key in _DEFAULTS}
        else:
            try:
                if settings.stat().st_size > 4096:
                    raise ValueError
                cfg = _parse(settings.read_bytes(), "settings")
            except ValueError:
                raise ValueError("Malformed client settings") from None
        _validate(cfg)
        host = ClientHost(root, cfg["memory_mib"] << 20, cfg["disk_mib"] << 20, external_engines=False)
        bind, port = cfg["bind"], cfg["port"]
        if configuring:
            atomic_json(settings, cfg)
        elif command == "serve":
            return _serve(host, cfg)
        elif command == "invite":
            print(pairing.invitation(host, bind, port))
            return
        result = dict(cfg, configured=True, url=pairing.address(bind, port), fingerprint=host.fingerprint)
        if command == "status":
            endpoint = dict(url=result["url"], fingerprint=host.fingerprint, token=host.token)
            state = fleet.status([endpoint])[0]
            result.update(running="error" not in state, status=state)
        return result


def main(argv=None):
    parser = argparse.ArgumentParser(prog="deeptrainer-client", description=__doc__)
    parser.add_argument("--version", action="version", version=f"DeepTrainer client {VERSION}")
    parser.add_argument("--root", type=Path, default=default_root(), help="Private state directory")
    commands = parser.add_subparsers(dest="command", required=True)
    pair = commands.add_parser("pair", help="Set address and budgets while stopped, retaining identity",
                               formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    pair.add_argument("--bind", help="Specific local IP")
    pair.add_argument("--port", type=int, help="HTTPS port")
    pair.add_argument("--memory-mib", type=int, help="Stage memory budget in MiB")
    pair.add_argument("--disk-mib", type=int, help="Stage cache budget in MiB")
    pair.add_argument("--allow-network", action="store_true", help="Permit a non-loopback interface")
    pair.add_argument("--discoverable", action="store_true", help="Answer local discovery requests")
    pair.set_defaults(**_DEFAULTS)
    commands.add_parser("invite", help="Print a private ten-minute invitation for the controller")
    commands.add_parser("serve", help="Serve in the foreground until Ctrl-C or SIGTERM")
    commands.add_parser("status", help="Check local configuration and authenticated HTTPS status")
    commands.add_parser("unpair", help="Remove settings and identity while stopped, keeping cached stages")
    args = parser.parse_args(argv)
    if sys.byteorder != "little" or os.name != "posix":
        parser.error("Requires a little-endian POSIX host")
    try:
        result = _run(args)
        if result is not None:
            print(json.dumps(result, indent=2))
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    sys.exit(main())
