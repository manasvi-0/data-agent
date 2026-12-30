"""
Logging and client identification helpers for the API.

* client_ip(): identifies the caller behind a reverse proxy WITHOUT trusting
  spoofable headers blindly. Forwarded headers are only read when the operator
  sets TRUSTED_PROXY_HOPS to the number of proxies in front of the app, and then
  only the entry appended by the nearest trusted proxy is used.
* configure_logging(): JSON logs to stdout, with configured secret values
  redacted from every line.
"""
import ipaddress
import json
import logging
import os
import sys
from datetime import datetime, timezone

# Environment variables whose values must never appear in logs.
_SECRET_ENV_NAMES = (
    "OPENAI_API_KEY", "ANTHROPIC_API_KEY", "GOOGLE_API_KEY", "DATA_AGENT_LLM_API_KEY",
    "APP_API_KEY", "password", "ADMIN_DB_PASSWORD",
)
_MIN_SECRET_LENGTH = 8  # avoid redacting short, common substrings by accident

_secret_values: list[str] = []


def _load_secret_values() -> None:
    _secret_values.clear()
    for name in _SECRET_ENV_NAMES:
        value = os.environ.get(name, "")
        if len(value) >= _MIN_SECRET_LENGTH:
            _secret_values.append(value)


def redact(text: str) -> str:
    for value in _secret_values:
        text = text.replace(value, "[REDACTED]")
    return text


# ----------------------------- Client identification -----------------------------

def _trusted_hops() -> int:
    try:
        return max(0, int(os.environ.get("TRUSTED_PROXY_HOPS", "0")))
    except ValueError:
        return 0


def client_ip(request) -> str:
    """
    Return the caller's IP address.

    With TRUSTED_PROXY_HOPS=0 (default, and correct when the app is not behind a
    proxy) the socket peer address is used and forwarded headers are ignored.

    With TRUSTED_PROXY_HOPS=N, each of the N trusted proxies appends the address
    it received to X-Forwarded-For. The entry at position -N is the one added by
    the proxy nearest the client, so anything a client prepends is ignored.
    """
    peer = request.client.host if request.client else "unknown"
    hops = _trusted_hops()
    if hops == 0:
        return peer

    forwarded = request.headers.get("x-forwarded-for", "")
    parts = [p.strip() for p in forwarded.split(",") if p.strip()]
    if len(parts) < hops:
        return peer

    candidate = parts[-hops]
    try:
        ipaddress.ip_address(candidate)
    except ValueError:
        return peer
    return candidate


# ----------------------------- Logging -----------------------------

class JsonFormatter(logging.Formatter):
    _EXTRA_FIELDS = ("request_id", "client", "method", "path", "status", "duration_ms")

    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "ts": datetime.fromtimestamp(record.created, timezone.utc).isoformat(timespec="milliseconds"),
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
        }
        for field in self._EXTRA_FIELDS:
            if hasattr(record, field):
                payload[field] = getattr(record, field)
        if record.exc_info:
            payload["exc"] = self.formatException(record.exc_info)
        return redact(json.dumps(payload, default=str))


def configure_logging() -> None:
    """Send JSON logs to stdout at LOG_LEVEL (default INFO)."""
    _load_secret_values()
    level = os.environ.get("LOG_LEVEL", "INFO").upper()
    if level not in logging.getLevelNamesMapping():
        level = "INFO"

    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(JsonFormatter())

    root = logging.getLogger()
    root.handlers = [handler]
    root.setLevel(level)
