import hmac
import logging
import os
import threading
import time
import uuid
from collections import defaultdict, deque

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from langchain_core.messages import HumanMessage
from pydantic import BaseModel, ConfigDict, Field, field_validator

from data_agent.agents.data_agent import build_data_agent
from data_agent.config import load_env_file, settings_from_env
from data_agent.utils.observability import client_ip, configure_logging

# Server entry point: load .env explicitly here, never from the library itself.
load_env_file()
configure_logging()
logger = logging.getLogger("data_agent.api")

_agent = None


def get_app_api_key() -> str | None:
    """API key required by protected endpoints. Used only by the server, never by library code."""
    key = os.environ.get("APP_API_KEY", "").strip()
    return key or None


def get_agent():
    """Build the orchestration graph on first use, from settings read at that time."""
    global _agent
    if _agent is None:
        _agent = build_data_agent(settings_from_env())
    return _agent

MAX_BODY_BYTES = 8 * 1024          # reject request bodies larger than this (by Content-Length)
MAX_MESSAGE_CHARS = 2000           # maximum length of a user question


def _int_env(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, default))
    except ValueError:
        return default


RATE_LIMIT_PER_MINUTE = _int_env("CHAT_RATE_LIMIT_PER_MINUTE", 20)


app = FastAPI(
    title="AI Data Agent",
    description="Multi-Agent SQL and ETL Orchestration System",
    version="1.0.0"
)


# ----------------------------- Request validation -----------------------------

class UserRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    message: str = Field(..., min_length=1, max_length=MAX_MESSAGE_CHARS,
                         description="The user's question")

    @field_validator("message")
    @classmethod
    def _clean_message(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("message must not be blank")
        if any(ord(c) < 32 and c not in "\n\t" for c in value):
            raise ValueError("message contains control characters")
        return value


@app.exception_handler(RequestValidationError)
async def validation_error_handler(request: Request, exc: RequestValidationError):
    # Return only location and message; do not echo the submitted input back.
    details = [{"loc": list(err["loc"]), "msg": err["msg"]} for err in exc.errors()]
    return JSONResponse(status_code=422, content={"detail": details})


@app.middleware("http")
async def request_logging(request: Request, call_next):
    """Log one structured line per request. Message bodies are never logged."""
    request_id = uuid.uuid4().hex
    started = time.perf_counter()
    response = await call_next(request)
    response.headers["X-Request-ID"] = request_id
    logger.info(
        "request completed",
        extra={
            "request_id": request_id,
            "client": client_ip(request),
            "method": request.method,
            "path": request.url.path,
            "status": response.status_code,
            "duration_ms": round((time.perf_counter() - started) * 1000, 1),
        },
    )
    return response


@app.middleware("http")
async def limit_request_size(request: Request, call_next):
    length = request.headers.get("content-length")
    if length is not None and length.isdigit() and int(length) > MAX_BODY_BYTES:
        return JSONResponse(status_code=413, content={"detail": "Request body too large."})
    return await call_next(request)


# ----------------------------- Authentication & limits -----------------------------

def require_api_key(x_api_key: str | None = Header(default=None)) -> None:
    """Validate the X-API-Key header. Fails closed if the server has no key configured."""
    expected = get_app_api_key()
    if expected is None:
        logger.error("APP_API_KEY is not set; refusing requests to protected endpoints.")
        raise HTTPException(status_code=503, detail="Service is not configured.")
    if x_api_key is None or not hmac.compare_digest(x_api_key.encode(), expected.encode()):
        raise HTTPException(
            status_code=401,
            detail="Invalid or missing API key.",
            headers={"WWW-Authenticate": "ApiKey"},
        )


class _SlidingWindowLimiter:
    """Simple in-process per-client limiter. Not shared across worker processes."""

    def __init__(self, max_requests: int, window_seconds: float = 60.0):
        self.max_requests = max_requests
        self.window = window_seconds
        self._hits: dict[str, deque] = defaultdict(deque)
        self._lock = threading.Lock()

    def allow(self, key: str) -> bool:
        now = time.monotonic()
        with self._lock:
            hits = self._hits[key]
            while hits and now - hits[0] > self.window:
                hits.popleft()
            if len(hits) >= self.max_requests:
                return False
            hits.append(now)
            return True


_limiter = _SlidingWindowLimiter(RATE_LIMIT_PER_MINUTE)


def enforce_rate_limit(request: Request) -> None:
    if not _limiter.allow(client_ip(request)):
        raise HTTPException(status_code=429, detail="Too many requests. Please try again later.")


# ----------------------------- Endpoints -----------------------------

@app.get("/")
def home():
    return {
        "status": "running",
        "message": "AI Data Agent API is live!"
    }


@app.get("/health")
def health():
    """Lightweight liveness check. Does not touch the database or the LLM."""
    return {"status": "ok"}


@app.post("/chat", dependencies=[Depends(require_api_key), Depends(enforce_rate_limit)])
def chat(request: UserRequest):
    try:
        input_data = {
            "messages": [HumanMessage(content=request.message)],
            "route_response": ""
        }
        response = get_agent().invoke(input_data)
        result = response["result"]  # decided by the framework; the API only serialises it
        return {
            "success": result.success,
            "message": result.message,
            "route": result.route,
            "status": result.status,
        }
    except Exception as error:
        # Log the type only: provider and driver messages can contain credentials or host details.
        request_id = uuid.uuid4().hex[:12]
        logger.error("Unhandled error in /chat (request_id=%s, error=%s)", request_id, type(error).__name__)
        raise HTTPException(
            status_code=500,
            detail=f"Internal server error (request id: {request_id})."
        ) from None
