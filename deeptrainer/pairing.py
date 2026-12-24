"""Local pairing invitations. Discovery never receives these documents."""
import ipaddress
import re
import time

from .common import canonical
from .models import _parse

_SCHEMA = "DEEPTRAINER.pairing/1"
_LIFETIME = 600


def address(bind, port):
    """Format a literal listen address as a direct HTTPS endpoint."""
    ip = ipaddress.ip_address(bind)
    if type(port) is not int or not 1 <= port <= 65535:
        raise ValueError("Invalid client port")
    return f"https://[{ip}]:{port}" if ip.version == 6 else f"https://{ip}:{port}"


def invitation(host, bind, port):
    """Create a private document only on an explicit local user action."""
    doc = dict(schema=_SCHEMA, expires=int(time.time()) + _LIFETIME,
               url=address(bind, port), fingerprint=host.fingerprint, token=host.token)
    text = canonical(doc).decode()
    parse_invitation(text)
    return text


def parse_invitation(text):
    """Validate without DNS resolution, connection attempts or echoing untrusted input."""
    from .fleet import _address
    if not isinstance(text, str) or not text.isascii() or not 0 < len(text) <= 2048:
        raise ValueError("Invalid pairing invitation")
    try:
        doc = _parse(text.encode("ascii"), "invitation")
        schema = doc.pop("schema")
        expires = doc.pop("expires")
        if (schema != _SCHEMA or type(expires) is not int
                or set(doc) != {"url", "fingerprint", "token"}):
            raise ValueError
        host, port, pin = _address(doc)
        ip = ipaddress.ip_address(host)
        if (not pin or pin != doc["fingerprint"] or address(host, port) != doc["url"]
                or not re.fullmatch("[A-Za-z0-9_-]{40,128}", doc["token"])
                or ip.is_unspecified or ip.is_multicast or ip.is_reserved and not ip.is_loopback
                or getattr(ip, "ipv4_mapped", None) or getattr(ip, "scope_id", None)):
            raise ValueError
    except (KeyError, TypeError, ValueError):
        raise ValueError("Invalid invitation. Use a specific unicast IP and HTTPS port.") from None
    if not time.time() < expires <= time.time() + _LIFETIME:
        raise ValueError("Expired or invalid invitation. Request a new one on the client.")
    return doc
