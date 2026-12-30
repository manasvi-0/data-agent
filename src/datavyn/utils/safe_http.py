"""
Outbound HTTP GET for ETL extraction, built so that the validated address is the only one used.

* DNS is resolved once per hop by security.resolve_public_target. The connection goes to
  the first validated IP address directly. There is no second name lookup, so a DNS answer
  that changes after the check cannot redirect the connection.
* HTTPS keeps full certificate verification. The server name (SNI) and the certificate check
  use the original hostname, not the IP.
* Redirects are followed only up to MAX_REDIRECTS hops, and every hop is revalidated and pinned.
* Requests are refused, not sent, when a proxy is configured in the environment. A proxy
  would resolve the destination itself, outside these checks.
"""
import os
from urllib.parse import urljoin

import requests
import urllib3
from requests.certs import where as _ca_bundle

from datavyn.utils.security import PublicTarget, UnsafeURLError, resolve_public_target

MAX_REDIRECTS = 3
REDIRECT_STATUSES = (301, 302, 303, 307, 308)
PROXY_VARIABLES = ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY")
USER_AGENT = "datavyn/0.1.0"
DEFAULT_TIMEOUT = (5, 20)  # (connect, read) seconds


def _refuse_proxy_configuration() -> None:
    for name in PROXY_VARIABLES:
        for variable in (name, name.lower()):
            if os.environ.get(variable, "").strip():
                raise UnsafeURLError(
                    f"A proxy is configured ({variable}). Extraction is refused because the proxy would "
                    "resolve the destination itself. Unset the proxy variables to extract."
                )


def _host_header(target: PublicTarget) -> str:
    default = 443 if target.scheme == "https" else 80
    host = target.host if ":" not in target.host else f"[{target.host}]"
    return host if target.port == default else f"{host}:{target.port}"


def _send_request(target: PublicTarget, timeout: tuple):
    """Open a connection to the pinned address and send one GET. Returns the raw urllib3 response."""
    address = target.addresses[0]
    timeouts = urllib3.Timeout(connect=timeout[0], read=timeout[1])
    headers = {"Host": _host_header(target), "User-Agent": USER_AGENT, "Accept": "application/json, */*;q=0.5"}
    if target.scheme == "https":
        pool = urllib3.HTTPSConnectionPool(
            address, port=target.port, timeout=timeouts, maxsize=1, block=False,
            cert_reqs="CERT_REQUIRED", ca_certs=_ca_bundle(),
            server_hostname=target.host, assert_hostname=target.host,
        )
    else:
        pool = urllib3.HTTPConnectionPool(address, port=target.port, timeout=timeouts, maxsize=1, block=False)
    return pool.urlopen("GET", target.request_path, headers=headers, redirect=False, retries=False,
                        preload_content=False, assert_same_host=False)


class PinnedResponse:
    """Response wrapper with the interface the ETL code uses: status_code, raise_for_status, iter_content."""

    def __init__(self, raw):
        self._raw = raw
        self.status_code = raw.status

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise requests.exceptions.HTTPError(f"{self.status_code} error")

    def iter_content(self, chunk_size: int = 64 * 1024):
        try:
            yield from self._raw.stream(chunk_size, decode_content=True)
        except urllib3.exceptions.HTTPError as error:
            raise requests.exceptions.ChunkedEncodingError(type(error).__name__) from None

    def close(self) -> None:
        self._raw.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc) -> bool:
        self.close()
        return False


def fetch_public(url: str, *, timeout: tuple = DEFAULT_TIMEOUT, max_redirects: int = MAX_REDIRECTS) -> PinnedResponse:
    """
    GET a public http(s) URL with pinned addresses and revalidated redirects.
    Raises UnsafeURLError for any unsafe destination, proxy configuration or redirect loop,
    and requests.exceptions.RequestException for network failures.
    """
    _refuse_proxy_configuration()
    current = url
    for _hop in range(max_redirects + 1):
        target = resolve_public_target(current)
        try:
            raw = _send_request(target, timeout)
        except urllib3.exceptions.HTTPError as error:
            raise requests.exceptions.ConnectionError(f"{type(error).__name__}") from None
        if raw.status in REDIRECT_STATUSES:
            location = raw.headers.get("Location")
            raw.drain_conn()
            if not location:
                raise UnsafeURLError("Redirect without a Location header was refused.")
            current = urljoin(target.url, location)  # revalidated and pinned on the next pass
            continue
        return PinnedResponse(raw)
    raise UnsafeURLError(f"Too many redirects (limit {max_redirects}).")
