"""
Input guards for file paths and outbound URLs used by the ETL tools.
"""
import ipaddress
import socket
from pathlib import Path
from typing import Optional
from urllib.parse import urlparse

from data_agent.config import default_data_dir


class UnsafePathError(ValueError):
    """Path resolves outside the allowed data folder."""


class UnsafeURLError(ValueError):
    """URL is not an allowed public http(s) endpoint."""


def resolve_data_path(path: str, must_exist: bool = False, base: Optional[Path] = None) -> Path:
    """
    Resolve `path` and require it to lie inside `base` (default: the configured data folder).

    Relative paths are resolved from the current working directory, so "data/x.csv"
    means ./data/x.csv. Symlinks are resolved first, so a link pointing outside the
    data folder is rejected too.
    """
    if not isinstance(path, str) or not path.strip():
        raise UnsafePathError("A file or folder path is required.")

    base = (base or default_data_dir()).resolve()
    candidate = Path(path.strip()).expanduser()
    if not candidate.is_absolute():
        candidate = Path.cwd() / candidate
    resolved = candidate.resolve()

    if resolved != base and base not in resolved.parents:
        raise UnsafePathError(f"Paths must be inside the data folder: {base}")
    if must_exist and not resolved.is_file():
        raise FileNotFoundError(f"File not found: {resolved.name}")
    return resolved


def validate_public_http_url(url: str) -> str:
    """
    Allow only http(s) URLs whose host resolves exclusively to public IP
    addresses. Blocks loopback, private, link-local (e.g. cloud metadata at
    169.254.169.254) and other non-global ranges.
    """
    if not isinstance(url, str) or not url.strip():
        raise UnsafeURLError("A URL is required.")
    parsed = urlparse(url.strip())
    if parsed.scheme not in ("http", "https"):
        raise UnsafeURLError("Only http and https URLs are allowed.")
    if not parsed.hostname:
        raise UnsafeURLError("URL has no host.")

    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    try:
        infos = socket.getaddrinfo(parsed.hostname, port, proto=socket.IPPROTO_TCP)
    except socket.gaierror:
        raise UnsafeURLError("Host could not be resolved.") from None

    for info in infos:
        ip = ipaddress.ip_address(info[4][0])
        if ip.version == 6 and ip.ipv4_mapped is not None:
            ip = ip.ipv4_mapped
        if not ip.is_global:
            raise UnsafeURLError("URL resolves to a non-public address and was blocked.")
    return url.strip()
