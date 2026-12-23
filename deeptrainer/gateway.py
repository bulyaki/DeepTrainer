from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
import hashlib
import hmac
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
from pathlib import Path
import queue
import secrets
import threading
import time
from typing import Any
from urllib.parse import urlsplit

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QDialog,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from . import engines, fleet, models

MAX_BODY_BYTES = 65_536
MAX_MESSAGES = 32
MAX_PROMPT_CHARS = 16_384
MAX_NEW_TOKENS = 32
MAX_CONTEXT_CAP = 128
MAX_TOKENIZER_BYTES = 32 * 1024 * 1024
SOCKET_TIMEOUT_S = 10.0
DEFAULT_PORT = 8787
ALLOWED_ROLES = frozenset({"system", "user", "assistant"})
ALLOWED_KEYS = frozenset({
    "model", "messages", "max_tokens", "max_completion_tokens", "temperature",
    "stream", "n", "top_p", "presence_penalty", "frequency_penalty", "user",
})
ALLOWED_MSG_KEYS = frozenset({"role", "content"})


class GatewayError(Exception):
    def __init__(
        self, status: int, message: str,
        err_type: str = "invalid_request_error", code: str = "invalid_request",
    ) -> None:
        super().__init__(message)
        self.status = status
        self.message = message
        self.err_type = err_type
        self.code = code


@dataclass(frozen=True)
class GatewayConfig:
    mode: str
    port: int = DEFAULT_PORT
    endpoints: Sequence[dict[str, Any]] = ()
    manifest: str = ""
    endpoint: dict[str, Any] | None = None
    model_name: str = ""
    token: str = ""
    timeout_s: float = 30.0


@dataclass(frozen=True)
class _PipelineRuntime:
    manifest: str
    endpoints: list[dict[str, Any]]
    deploy_id: str
    codec: Any
    ctx_limit: int
    eos_ids: frozenset[int]


def _reject_json_constant(value: str) -> Any:
    raise ValueError(f"Unsupported JSON constant: {value}")


def _is_real_num(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def format_transcript(messages: list[dict[str, str]]) -> str:
    return "\n".join(f"{m['role'].capitalize()}: {m['content']}" for m in messages) + "\nAssistant:"


def _load_pipeline(endpoints: list[dict[str, Any]], manifest: str) -> _PipelineRuntime:
    if fleet is None:
        raise GatewayError(500, "Exact pipeline backend is unavailable.", "server_error", "unavailable")
    if not manifest.strip():
        raise GatewayError(400, "A pipeline manifest file is required for exact pipeline mode.")
    if not endpoints:
        raise GatewayError(400, "At least one paired machine is required for exact pipeline mode.")
    try:
        root, doc, deploy_id = fleet._manifest(manifest, len(endpoints))
    except Exception as exc:
        raise GatewayError(400, f"Could not load pipeline manifest: {exc}") from exc
    expected = doc.get("tokenizer_sha256") if isinstance(doc, dict) else None
    if not isinstance(expected, str) or not expected.strip():
        raise GatewayError(400, "Manifest is missing tokenizer_sha256.")
    tok_path = models.contained(Path(root),"tokenizer.json")
    if not tok_path.is_file() or tok_path.stat().st_size > MAX_TOKENIZER_BYTES:
        raise GatewayError(400, "tokenizer.json is missing or exceeds the safety size limit.")
    raw = tok_path.read_bytes()
    actual = hashlib.sha256(raw).hexdigest()
    if not hmac.compare_digest(actual.lower(), expected.strip().lower()):
        raise GatewayError(400, "tokenizer.json SHA-256 verification failed.")
    from tokenizers import Tokenizer
    codec = Tokenizer.from_buffer(raw)
    if hasattr(codec, "no_padding"):
        codec.no_padding()
    if hasattr(codec, "no_truncation"):
        codec.no_truncation()
    cfg = doc.get("config") if isinstance(doc, dict) else None
    try:
        max_pos = int(cfg["max_positions"])  # type: ignore[index]
    except Exception as exc:
        raise GatewayError(400, "Manifest is missing a valid config.max_positions.") from exc
    if max_pos < 1:
        raise GatewayError(400, "Manifest config.max_positions must be positive.")
    eos_raw = cfg.get("eos_token_id") if isinstance(cfg, dict) else None
    if isinstance(eos_raw, int) and not isinstance(eos_raw, bool):
        eos_ids = frozenset({eos_raw})
    elif isinstance(eos_raw, list):
        eos_ids = frozenset(x for x in eos_raw if isinstance(x, int) and not isinstance(x, bool))
    else:
        eos_ids = frozenset()
    return _PipelineRuntime(manifest, endpoints, str(deploy_id), codec, min(MAX_CONTEXT_CAP, max_pos), eos_ids)


def _validate_chat_body(body: Any, mode: str, expected_model: str) -> dict[str, Any]:
    if not isinstance(body, dict):
        raise GatewayError(400, "Request body must be a JSON object.")
    extra = sorted(set(body) - ALLOWED_KEYS)
    if extra:
        raise GatewayError(400, f"Unsupported request parameter(s): {', '.join(extra)}.", code="unsupported_feature")
    model = body.get("model")
    if not isinstance(model, str) or not model.strip():
        raise GatewayError(400, "Field 'model' must be a non-empty string.")
    if model != expected_model:
        raise GatewayError(404, f"Unknown model '{model}'.", code="model_not_found")
    stream = body.get("stream", False)
    if not isinstance(stream, bool):
        raise GatewayError(400, "Field 'stream' must be a boolean.")
    if "n" in body and (isinstance(body["n"], bool) or body["n"] != 1):
        raise GatewayError(400, "Only n=1 is supported.", code="unsupported_feature")
    if "top_p" in body and (not _is_real_num(body["top_p"]) or float(body["top_p"]) != 1.0):
        raise GatewayError(400, "Only top_p=1 is supported.", code="unsupported_feature")
    for pen in ("presence_penalty", "frequency_penalty"):
        if pen in body and (not _is_real_num(body[pen]) or float(body[pen]) != 0.0):
            raise GatewayError(400, f"Only {pen}=0 is supported.", code="unsupported_feature")
    if "user" in body and not isinstance(body["user"], str):
        raise GatewayError(400, "Field 'user' must be a string.")
    mt, mct = body.get("max_tokens"), body.get("max_completion_tokens")
    if mt is not None and mct is not None and mt != mct:
        raise GatewayError(400, "Conflicting max_tokens and max_completion_tokens values.")
    max_tokens = MAX_NEW_TOKENS if (mt is None and mct is None) else (mt if mt is not None else mct)
    if isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or not (1 <= max_tokens <= MAX_NEW_TOKENS):
        raise GatewayError(400, f"max_tokens must be an integer between 1 and {MAX_NEW_TOKENS}.")
    temp = body.get("temperature", 0.0)
    if not _is_real_num(temp):
        raise GatewayError(400, "Field 'temperature' must be a finite number.")
    temp_f = float(temp)
    if mode == "pipeline":
        if temp_f != 0.0:
            raise GatewayError(400, "Exact pipeline only supports temperature=0.", code="unsupported_feature")
    elif not (0.0 <= temp_f <= 2.0):
        raise GatewayError(400, "temperature must be between 0.0 and 2.0.")
    raw_msgs = body.get("messages")
    if not isinstance(raw_msgs, list) or not (1 <= len(raw_msgs) <= MAX_MESSAGES):
        raise GatewayError(400, f"Field 'messages' must contain 1 to {MAX_MESSAGES} entries.")
    messages: list[dict[str, str]] = []
    total_chars = 0
    for item in raw_msgs:
        if not isinstance(item, dict):
            raise GatewayError(400, "Each message must be an object.")
        if set(item) - ALLOWED_MSG_KEYS:
            raise GatewayError(400, "Unsupported fields inside message object.", code="unsupported_feature")
        role, content = item.get("role"), item.get("content")
        if not isinstance(role,str) or role not in ALLOWED_ROLES or not isinstance(content, str):
            raise GatewayError(400, "Messages must use system/user/assistant roles with plain text content.", code="unsupported_feature")
        total_chars += len(content)
        if total_chars > MAX_PROMPT_CHARS:
            raise GatewayError(400, f"Prompt exceeds {MAX_PROMPT_CHARS} character limit.", code="context_length_exceeded")
        messages.append({"role": role, "content": content})
    if not any(m["content"].strip() for m in messages):
        raise GatewayError(400, "Messages must contain non-empty text.")
    return {"model": model, "messages": messages, "max_tokens": max_tokens, "temperature": temp_f, "stream": stream}


def _sse_line(payload: dict[str, Any]) -> bytes:
    return f"data: {json.dumps(payload, separators=(',', ':'))}\n\n".encode("utf-8")


def _completion_payload(req_id: str, created: int, res: dict[str, Any]) -> dict[str, Any]:
    pt, ct = res["prompt_tokens"], res["completion_tokens"]
    return {
        "id": req_id, "object": "chat.completion", "created": created, "model": res["model"],
        "choices": [{"index": 0, "message": {"role": "assistant", "content": res["text"]}, "finish_reason": res["finish_reason"]}],
        "usage": None if pt is None or ct is None else {"prompt_tokens": pt, "completion_tokens": ct, "total_tokens": pt + ct},
    }


def _chunk_payload(req_id: str, created: int, model: str, delta: dict[str, str], finish: str | None) -> dict[str, Any]:
    return {
        "id": req_id, "object": "chat.completion.chunk", "created": created, "model": model,
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
    }


class _GatewayHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True
    request_queue_size = 8

    def __init__(self, addr: tuple[str, int], gateway: GatewayServer) -> None:
        self.gateway = gateway
        self.slots = threading.BoundedSemaphore(12)
        super().__init__(addr, _GatewayHandler)

    def process_request(self, request, address):
        if self.slots.acquire(False):
            super().process_request(request,address)
        else:
            self.shutdown_request(request)

    def process_request_thread(self, request, address):
        try:
            super().process_request_thread(request,address)
        finally:
            self.slots.release()


class _GatewayHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server: _GatewayHTTPServer

    def setup(self) -> None:
        super().setup()
        self.connection.settimeout(SOCKET_TIMEOUT_S)

    def log_message(self, format: str, *args: Any) -> None:
        return

    def _send_json(self, status: int, payload: dict[str, Any], extra_headers: dict[str, str] | None = None) -> None:
        data = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Connection", "close")
        for key, val in (extra_headers or {}).items():
            self.send_header(key, val)
        self.end_headers()
        self.wfile.write(data)
        self.wfile.flush()

    def _send_error(self, err: GatewayError) -> None:
        hdrs = {"WWW-Authenticate": "Bearer"} if err.status == 401 else None
        self._send_json(err.status, {"error": {"message": err.message, "type": err.err_type, "param": None, "code": err.code}}, hdrs)

    def _require_auth(self) -> None:
        auth = self.headers.get("Authorization", "")
        if not auth.isascii() or not auth.startswith("Bearer ") or not hmac.compare_digest(auth[7:], self.server.gateway.token):
            raise GatewayError(401, "Invalid or missing bearer token.", "authentication_error", "invalid_api_key")

    def _read_json_body(self) -> Any:
        if self.headers.get("Transfer-Encoding") or len(self.headers.get_all("Content-Length", []))>1:
            raise GatewayError(400, "Transfer-Encoding is not supported.", code="unsupported_feature")
        ctype = (self.headers.get("Content-Type") or "").split(";", 1)[0].strip().lower()
        if ctype != "application/json":
            raise GatewayError(400, "Content-Type must be application/json.")
        cl_raw = self.headers.get("Content-Length")
        if cl_raw is None:
            raise GatewayError(411, "Content-Length header is required.")
        try:
            length = int(cl_raw)
        except ValueError as exc:
            raise GatewayError(400, "Invalid Content-Length header.") from exc
        if length <= 0:
            raise GatewayError(400, "Request body must not be empty.")
        if length > MAX_BODY_BYTES:
            raise GatewayError(413, f"Request body exceeds {MAX_BODY_BYTES} bytes.")
        raw = self.rfile.read(length)
        if len(raw) != length:
            raise GatewayError(400, "Incomplete request body.")
        try:
            return json.loads(raw.decode("utf-8"), parse_constant=_reject_json_constant)
        except (UnicodeDecodeError, ValueError) as exc:
            raise GatewayError(400, "Request body is not valid JSON.") from exc

    def _start_sse(self) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()

    def do_GET(self) -> None:
        try:
            self._require_auth()
            path = urlsplit(self.path).path
            if path == "/v1/models":
                gw = self.server.gateway
                self._send_json(200, {"object": "list", "data": [{"id": gw.model_id, "object": "model", "created": gw.created, "owned_by": "deeptrainer"}]})
            elif path == "/v1/chat/completions":
                raise GatewayError(405, "Use POST for /v1/chat/completions.", code="method_not_allowed")
            else:
                raise GatewayError(404, "Endpoint not found.", code="not_found")
        except GatewayError as err:
            self._send_error(err)
        except (BrokenPipeError, ConnectionResetError, TimeoutError):
            return

    def do_POST(self) -> None:
        try:
            self._require_auth()
            path = urlsplit(self.path).path
            if path == "/v1/models":
                raise GatewayError(405, "Use GET for /v1/models.", code="method_not_allowed")
            if path != "/v1/chat/completions":
                raise GatewayError(404, "Endpoint not found.", code="not_found")
            gw = self.server.gateway
            req = _validate_chat_body(self._read_json_body(), gw.mode, gw.model_id)
            self._serve_chat(gw, req)
        except GatewayError as err:
            self._send_error(err)
        except (BrokenPipeError, ConnectionResetError, TimeoutError):
            return

    def _serve_chat(self, gw: GatewayServer, req: dict[str, Any]) -> None:
        req_id = f"chatcmpl-{secrets.token_hex(12)}"
        created = int(time.time())
        req_cancel = threading.Event()
        events, deadline = gw.start_generation(req, req_cancel)
        sse_started = False
        sent_role = False
        try:
            while True:
                if gw.is_cancelled:
                    req_cancel.set()
                    if not sse_started:
                        raise GatewayError(503, "Gateway is shutting down.", "server_error", "cancelled")
                    return
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    req_cancel.set()
                    if not sse_started:
                        raise GatewayError(504, "Generation timed out.", "server_error", "timeout")
                    return
                try:
                    kind, payload = events.get(timeout=min(0.15, remaining))
                except queue.Empty:
                    continue
                if kind == "error":
                    if not sse_started:
                        raise payload if isinstance(payload, GatewayError) else GatewayError(502, "Backend generation failed.", "server_error", "backend_error")
                    return
                if kind == "delta" and req["stream"]:
                    if not sse_started:
                        self._start_sse()
                        sse_started = True
                    delta = {"role": "assistant", "content": payload} if not sent_role else {"content": payload}
                    sent_role = True
                    self.wfile.write(_sse_line(_chunk_payload(req_id, created, gw.model_id, delta, None)))
                    self.wfile.flush()
                elif kind == "done":
                    if not req["stream"]:
                        self._send_json(200, _completion_payload(req_id, created, payload))
                        return
                    if not sse_started:
                        self._start_sse()
                        sse_started = True
                    if not sent_role:
                        self.wfile.write(_sse_line(_chunk_payload(req_id, created, payload["model"], {"role": "assistant", "content": payload["text"]}, None)))
                    self.wfile.write(_sse_line(_chunk_payload(req_id, created, payload["model"], {}, payload["finish_reason"])))
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()
                    return
        except (BrokenPipeError, ConnectionResetError, TimeoutError):
            req_cancel.set()

    def _unsupported_method(self) -> None:
        try:
            self._require_auth()
            raise GatewayError(405, f"HTTP method {self.command} is not supported.", code="method_not_allowed")
        except GatewayError as err:
            self._send_error(err)

    do_PUT = do_DELETE = do_PATCH = do_HEAD = do_OPTIONS = _unsupported_method


class GatewayServer:
    def __init__(self, config: GatewayConfig, on_state: Callable[[str, str], None] | None = None) -> None:
        if config.mode not in {"pipeline", "engine", "pool"} or (config.mode=="pool" and not 1<=len(config.endpoints)<=8):
            raise GatewayError(400, "Choose a pipeline, a native engine or a pool of paired clients.")
        if config.port < 0 or config.port > 65535:
            raise GatewayError(400, "Port must be between 0 and 65535.")
        if not _is_real_num(config.timeout_s) or config.timeout_s <= 0:
            raise GatewayError(400, "timeout_s must be positive.")
        self._config = config
        self._endpoints = [dict(ep) for ep in config.endpoints]
        self._endpoint = dict(config.endpoint) if config.endpoint is not None else None
        self._on_state = on_state
        self._state_lock = threading.Lock()
        self._gen_lock = threading.BoundedSemaphore(len(self._endpoints) if config.mode=="pool" else 1)
        self._routing = threading.Lock()
        self._in_use = set()
        self._next = 0
        self._identity = None
        self._cancel_event = threading.Event()
        self._httpd: _GatewayHTTPServer | None = None
        self._thread: threading.Thread | None = None
        self._pipeline: _PipelineRuntime | None = None
        self._token = config.token or secrets.token_urlsafe(32)
        self._model_id = ""
        self._port = config.port
        self.created = int(time.time())

    @property
    def mode(self) -> str:
        return self._config.mode

    @property
    def token(self) -> str:
        return self._token

    @property
    def model_id(self) -> str:
        return self._model_id

    @property
    def port(self) -> int:
        return self._port

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self._port}/v1"

    @property
    def is_running(self) -> bool:
        return self._httpd is not None

    @property
    def is_cancelled(self) -> bool:
        return self._cancel_event.is_set()

    def _notify(self, text: str, tone: str) -> None:
        if self._on_state is not None:
            self._on_state(text, tone)

    def start(self) -> GatewayServer:
        with self._state_lock:
            if self._httpd is not None:
                return self
            self._cancel_event.clear()
            if self._config.mode == "pipeline":
                self._pipeline = _load_pipeline(self._endpoints, self._config.manifest)
                self._model_id = self._pipeline.deploy_id
            else:
                if engines is None:
                    raise GatewayError(500, "Native engine backend is unavailable.", "server_error", "unavailable")
                name = self._config.model_name.strip()
                if not name:
                    raise GatewayError(400, "Enter an approved model name before starting.")
                self._model_id = name
            try:
                httpd = _GatewayHTTPServer(("127.0.0.1", self._config.port), self)
            except OSError as exc:
                raise GatewayError(500, f"Could not bind localhost port {self._config.port}: {exc}", "server_error", "bind_failed") from exc
            self._httpd = httpd
            self._port = int(httpd.server_address[1])
            self._thread = threading.Thread(target=httpd.serve_forever, kwargs={"poll_interval": 0.1}, daemon=True)
            self._thread.start()
        self._notify(f"Listening on {self.base_url} (localhost only).", "ready")
        return self

    def cancel(self) -> None:
        self._cancel_event.set()

    def stop(self) -> None:
        self._cancel_event.set()
        with self._state_lock:
            httpd, thread = self._httpd, self._thread
            self._httpd, self._thread = None, None
        if httpd is not None:
            httpd.shutdown()
            httpd.server_close()
        if thread is not None and thread.is_alive():
            thread.join(timeout=1.0)
        self._notify("Server stopped. No requests are accepted.", "idle")

    def __enter__(self) -> GatewayServer:
        return self.start()

    def __exit__(self, *_: object) -> None:
        self.stop()

    def start_generation(self, req: dict[str, Any], req_cancel: threading.Event) -> tuple[queue.Queue[tuple[str, Any]], float]:
        if self._cancel_event.is_set():
            raise GatewayError(503, "Gateway is shutting down.", "server_error", "cancelled")
        prefix: list[int] = []
        if self._config.mode == "pipeline":
            rt = self._pipeline
            assert rt is not None
            prefix = list(rt.codec.encode(format_transcript(req["messages"])).ids)
            if not prefix:
                raise GatewayError(400, "Prompt produced zero tokens.")
            if len(prefix)+req["max_tokens"]-1 > rt.ctx_limit:
                raise GatewayError(400, f"Prompt uses {len(prefix)} tokens, exceeding limit {rt.ctx_limit}.", code="context_length_exceeded")
        if not self._gen_lock.acquire(blocking=False):
            raise GatewayError(429, "Another generation is already in progress.", "rate_limit_error", "busy")
        events: queue.Queue[tuple[str, Any]] = queue.Queue()
        deadline = time.monotonic() + float(self._config.timeout_s)
        self._notify("Generating response...", "busy")

        def worker() -> None:
            try:
                if self._config.mode == "pipeline":
                    res = self._run_pipeline(prefix, req["max_tokens"], req["stream"], req_cancel, deadline, events)
                else:
                    res = self._run_engine(req["messages"], req["max_tokens"], req["temperature"])
                events.put(("done", res))
            except Exception as exc:
                events.put(("error", exc))
            finally:
                self._gen_lock.release()
                if not self._cancel_event.is_set() and self._httpd is not None:
                    self._notify(f"Listening on {self.base_url} (localhost only).", "ready")

        try:
            threading.Thread(target=worker, daemon=True).start()
        except Exception:
            self._gen_lock.release()
            raise
        return events, deadline

    def _run_pipeline(
        self, prefix: list[int], max_tokens: int, stream: bool,
        req_cancel: threading.Event, deadline: float, events: queue.Queue[tuple[str, Any]],
    ) -> dict[str, Any]:
        rt = self._pipeline
        assert rt is not None and fleet is not None
        max_new = min(max_tokens, rt.ctx_limit - len(prefix) + 1)
        generated: list[int] = []
        emitted = ""
        finish = "length"
        for _ in range(max_new):
            if self._cancel_event.is_set() or req_cancel.is_set():
                raise GatewayError(503, "Generation cancelled.", "server_error", "cancelled")
            if time.monotonic() >= deadline:
                raise GatewayError(504, "Generation timed out.", "server_error", "timeout")
            res = fleet.infer(rt.endpoints, rt.manifest, prefix + generated, last_only=True)
            if not isinstance(res, dict) or res.get("deployment") != rt.deploy_id:
                raise GatewayError(502, "Pipeline deployment mismatch.", "server_error", "deployment_mismatch")
            logits = res.get("logits")
            if not isinstance(logits, Sequence) or not logits or not isinstance(logits[-1], Sequence) or not logits[-1]:
                raise GatewayError(502, "Pipeline returned empty logits.", "server_error", "invalid_logits")
            row = logits[-1]
            if not all(_is_real_num(v) for v in row):
                raise GatewayError(502, "Pipeline returned non-finite logits.", "server_error", "invalid_logits")
            next_id = max(range(len(row)), key=row.__getitem__)
            if next_id in rt.eos_ids:
                finish = "stop"
                break
            generated.append(next_id)
            if stream:
                full = rt.codec.decode(generated)
                if full.startswith(emitted) and not full.endswith("\ufffd"):
                    delta = full[len(emitted):]
                    if delta:
                        emitted = full
                        events.put(("delta", delta))
        final_text = rt.codec.decode(generated)
        if stream and final_text.startswith(emitted) and len(final_text) > len(emitted):
            events.put(("delta", final_text[len(emitted):]))
        return {
            "text": final_text, "model": rt.deploy_id, "prompt_tokens": len(prefix),
            "completion_tokens": len(generated), "finish_reason": finish,
        }

    def _replica(self, messages, limit, temperature):
        # Only an idle, ready copy of the pinned model may receive a prompt.
        # Never resend after dispatch, including on an ambiguous network failure.
        with self._routing:
            count = len(self._endpoints)
            for j in range(count):
                i = (j+self._next)%count
                if i in self._in_use:
                    continue
                endpoint = self._endpoints[i]
                try:
                    row = engines.control(endpoint,"status",self._model_id)
                except (ValueError,OSError):
                    continue
                identity = (row.get("engine"),row.get("revision"))
                if row.get("state")!="Ready" or not identity[1] or self._identity not in (None,identity):
                    continue
                self._identity = identity
                self._in_use.add(i)
                self._next = (i+1)%count
                break
            else:
                raise GatewayError(503,"No idle, matching replica is ready.","server_error","unavailable")
        try:
            res = engines.generate(endpoint,self._model_id,messages,limit,temperature)
            if (res.get("engine"),res.get("revision"))!=identity:
                raise GatewayError(502,"Replica identity changed.","server_error","deployment_mismatch")
            return res
        finally:
            with self._routing:
                self._in_use.discard(i)

    def _run_engine(self, messages: list[dict[str, str]], max_tokens: int, temperature: float) -> dict[str, Any]:
        if self.mode=="pool":
            res = self._replica(messages,max_tokens,temperature)
        else:
            res = engines.generate(self._endpoint, self._model_id, messages, max_tokens=max_tokens, temperature=temperature)
        if not isinstance(res, dict) or "text" not in res:
            raise GatewayError(502, "Engine returned an invalid response.", "server_error", "invalid_engine_response")
        return {
            "text": str(res.get("text", "")), "model": self._model_id,
            "prompt_tokens": res.get("prompt_tokens"),
            "completion_tokens": res.get("completion_tokens"),
            "finish_reason": str(res.get("finish_reason") or "stop"),
        }


_STYLESHEET = """
QDialog, QScrollArea, QWidget#body { background: #181a1f; color: #edf1f5; font-size: 14px; }
QFrame#card { background: #22262f; border: 1px solid #343a46; border-radius: 10px; }
QLabel#title { font-size: 19px; font-weight: 700; color: #70e3ca; }
QLabel#section { font-size: 15px; font-weight: 600; color: #ffc175; }
QLabel#help { color: #b5becd; font-size: 13px; }
QLabel#status { background: #1d2129; border: 1px solid #343a46; border-radius: 8px; padding: 10px 12px; font-weight: 600; }
QLabel#status[tone="ready"] { border-color: #70e3ca; color: #70e3ca; }
QLabel#status[tone="busy"] { border-color: #ffc175; color: #ffc175; }
QLabel#status[tone="error"] { border-color: #ffc175; color: #ffc175; background: #2a241c; }
QLineEdit, QComboBox, QSpinBox { background: #14171c; color: #edf1f5; border: 1px solid #3c4352; border-radius: 7px; padding: 7px 10px; min-height: 24px; }
QLineEdit:focus, QComboBox:focus, QSpinBox:focus { border-color: #70e3ca; }
QLineEdit:disabled, QComboBox:disabled, QSpinBox:disabled { color: #7d8696; background: #1a1d24; }
QComboBox QAbstractItemView { background: #1c2028; color: #edf1f5; selection-background-color: #2c4a46; selection-color: #70e3ca; border: 1px solid #3c4352; }
QPushButton { background: #2a303c; color: #edf1f5; border: 1px solid #454e60; border-radius: 7px; padding: 8px 16px; min-height: 24px; font-weight: 600; }
QPushButton:hover { border-color: #70e3ca; }
QPushButton#primary { background: #70e3ca; color: #111518; border: none; }
QPushButton#primary:hover { background: #8beadb; }
QPushButton#stop { background: #ffc175; color: #1a150e; border: none; }
QPushButton#stop:hover { background: #ffd096; }
"""


def _plain_label(text: str, obj_name: str = "") -> QLabel:
    lbl = QLabel(text)
    lbl.setTextFormat(Qt.TextFormat.PlainText)
    lbl.setWordWrap(True)
    if obj_name:
        lbl.setObjectName(obj_name)
    return lbl


class GatewayDialog(QDialog):
    _state_signal = Signal(str, str)

    def __init__(self, endpoints: list[dict[str, Any]], manifest: str = "", parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._endpoints = [dict(ep) for ep in (endpoints or [])]
        self._manifest = (manifest or "").strip()
        self._server: GatewayServer | None = None
        self.setWindowTitle("DeepTrainer Local OpenAI Gateway")
        self.setMinimumSize(660, 560)
        self.resize(760, 680)
        self.setStyleSheet(_STYLESHEET)
        self._state_signal.connect(self._set_status)
        self._build_ui()
        self._sync_controls()

    def _build_ui(self) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(16, 16, 16, 16)
        outer.setSpacing(12)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        body = QWidget()
        body.setObjectName("body")
        lay = QVBoxLayout(body)
        lay.setContentsMargins(4, 4, 8, 4)
        lay.setSpacing(14)

        lay.addWidget(_plain_label("Local OpenAI-Compatible Gateway", "title"))
        lay.addWidget(_plain_label(
            "Let compatible apps on this computer send chat requests to DeepTrainer over localhost (127.0.0.1). "
            "The gateway keeps requests in memory. Closing it stops the listener. A native engine may finish a request already in progress.",
            "help",
        ))

        cfg_card = QFrame()
        cfg_card.setObjectName("card")
        cfg_lay = QVBoxLayout(cfg_card)
        cfg_lay.setContentsMargins(16, 14, 16, 14)
        cfg_lay.setSpacing(10)
        cfg_lay.addWidget(_plain_label("1. Choose Backend & Port", "section"))

        form = QFormLayout()
        form.setSpacing(10)
        self._backend_combo = QComboBox()
        self._backend_combo.addItem("Exact Pipeline (verified multi-machine)", ("pipeline", None))
        self._backend_combo.addItem("Local Engine (this computer)", ("engine", None))
        if len(self._endpoints)>1:
            self._backend_combo.addItem("Route whole requests to replicas", ("pool", None))
        for idx, ep in enumerate(self._endpoints, start=1):
            url = str(ep.get("url", "unknown"))
            fp = str(ep.get("fingerprint", ""))[:10]
            label = f"Machine {idx}: {url} [{fp}]" if fp else f"Machine {idx}: {url}"
            self._backend_combo.addItem(label, ("engine", ep))
        self._backend_combo.setCurrentIndex(0 if (self._manifest and self._endpoints) else 1)
        self._backend_combo.currentIndexChanged.connect(self._sync_controls)
        form.addRow(_plain_label("Backend:"), self._backend_combo)

        self._name_edit = QLineEdit()
        self._name_edit.setPlaceholderText("Type an approved model name (for Local or Machine engine)")
        form.addRow(_plain_label("Approved model:"), self._name_edit)

        self._port_spin = QSpinBox()
        self._port_spin.setRange(1024, 65535)
        self._port_spin.setValue(DEFAULT_PORT)
        form.addRow(_plain_label("Local port:"), self._port_spin)
        cfg_lay.addLayout(form)

        self._backend_help = _plain_label("", "help")
        cfg_lay.addWidget(self._backend_help)
        lay.addWidget(cfg_card)

        cred_card = QFrame()
        cred_card.setObjectName("card")
        cred_lay = QVBoxLayout(cred_card)
        cred_lay.setContentsMargins(16, 14, 16, 14)
        cred_lay.setSpacing(10)
        cred_lay.addWidget(_plain_label("2. Connection Details (Copy into Your App)", "section"))
        cred_lay.addWidget(_plain_label(
            "A fresh temporary bearer key is created each time you start the gateway. "
            "Up to 32 new tokens per request. Each serving replica handles one reply at a time.",
            "help",
        ))
        cred_form = QFormLayout()
        cred_form.setSpacing(10)
        self._url_edit, self._copy_url_btn = self._readonly_copy_row("Start the gateway to view URL")
        self._model_edit = QLineEdit()
        self._model_edit.setReadOnly(True)
        self._model_edit.setPlaceholderText("Active model ID appears once started")
        self._secret_edit, self._copy_secret_btn = self._readonly_copy_row("Start the gateway to generate secret key")
        cred_form.addRow(_plain_label("Base URL:"), self._wrap_row(self._url_edit, self._copy_url_btn))
        cred_form.addRow(_plain_label("Model ID:"), self._model_edit)
        cred_form.addRow(_plain_label("Secret key:"), self._wrap_row(self._secret_edit, self._copy_secret_btn))
        cred_lay.addLayout(cred_form)
        lay.addWidget(cred_card)

        self._status_lbl = _plain_label("Server stopped. Configure a backend and click Start Gateway.", "status")
        self._status_lbl.setProperty("tone", "idle")
        lay.addWidget(self._status_lbl)
        lay.addStretch(1)

        scroll.setWidget(body)
        outer.addWidget(scroll, 1)

        actions = QHBoxLayout()
        actions.setSpacing(10)
        self._toggle_btn = QPushButton("Start Gateway")
        self._toggle_btn.setObjectName("primary")
        self._toggle_btn.clicked.connect(self._toggle_server)
        close_btn = QPushButton("Close")
        close_btn.clicked.connect(self.reject)
        actions.addWidget(self._toggle_btn)
        actions.addStretch(1)
        actions.addWidget(close_btn)
        outer.addLayout(actions)

    def _readonly_copy_row(self, placeholder: str) -> tuple[QLineEdit, QPushButton]:
        edit = QLineEdit()
        edit.setReadOnly(True)
        edit.setPlaceholderText(placeholder)
        btn = QPushButton("Copy")
        btn.setEnabled(False)
        btn.clicked.connect(lambda: self._copy_field(edit, btn))
        return edit, btn

    def _wrap_row(self, edit: QLineEdit, btn: QPushButton) -> QWidget:
        box = QWidget()
        row = QHBoxLayout(box)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(8)
        row.addWidget(edit, 1)
        row.addWidget(btn)
        return box

    def _copy_field(self, edit: QLineEdit, btn: QPushButton) -> None:
        text = edit.text()
        if not text:
            return
        QApplication.clipboard().setText(text)
        btn.setText("Copied")
        QTimer.singleShot(1400, btn, lambda: btn.setText("Copy"))

    def _set_status(self, text: str, tone: str) -> None:
        self._status_lbl.setText(text)
        self._status_lbl.setProperty("tone", tone)
        self._status_lbl.style().unpolish(self._status_lbl)
        self._status_lbl.style().polish(self._status_lbl)

    def _sync_controls(self) -> None:
        running = self._server is not None and self._server.is_running
        mode, _ = self._backend_combo.currentData()
        self._backend_combo.setEnabled(not running)
        self._port_spin.setEnabled(not running)
        self._name_edit.setEnabled(not running and mode != "pipeline")
        if mode == "pool":
            self._backend_help.setText("Start the same approved profile on each client. Whole requests rotate between idle copies matching the first available model revision.")
        elif mode == "pipeline":
            if self._manifest and self._endpoints:
                self._backend_help.setText(
                    f"Exact Pipeline uses verified manifest ({Path(self._manifest).name}) across "
                    f"{len(self._endpoints)} machine(s), deterministic temperature=0, and verified tokenizer."
                )
            else:
                self._backend_help.setText(
                    "Exact Pipeline requires both a pipeline manifest and at least one paired machine. "
                    "Choose Local Engine or a paired machine instead."
                )
        else:
            self._backend_help.setText(
                "Native Engine runs the approved model name you type above on the selected machine or this computer."
            )
        self._toggle_btn.setText("Stop Gateway" if running else "Start Gateway")
        self._toggle_btn.setObjectName("stop" if running else "primary")
        self._toggle_btn.style().unpolish(self._toggle_btn)
        self._toggle_btn.style().polish(self._toggle_btn)
        self._copy_url_btn.setEnabled(running)
        self._copy_secret_btn.setEnabled(running)

    def _toggle_server(self) -> None:
        if self._server is not None and self._server.is_running:
            self.stop_server()
            return
        mode, endpoint = self._backend_combo.currentData()
        cfg = GatewayConfig(
            mode=mode, port=self._port_spin.value(), endpoints=self._endpoints,
            manifest=self._manifest, endpoint=endpoint, model_name=self._name_edit.text().strip(),
        )
        srv = GatewayServer(cfg, on_state=self._state_signal.emit)
        try:
            srv.start()
        except GatewayError as exc:
            self._set_status(exc.message, "error")
            return
        except Exception:
            self._set_status("Could not start gateway server.", "error")
            return
        self._server = srv
        self._url_edit.setText(srv.base_url)
        self._model_edit.setText(srv.model_id)
        self._secret_edit.setText(srv.token)
        self._sync_controls()

    def stop_server(self) -> None:
        srv, self._server = self._server, None
        if srv is not None:
            srv.stop()
        self._url_edit.clear()
        self._model_edit.clear()
        self._secret_edit.clear()
        self._sync_controls()

    def done(self, result: int) -> None:
        self.stop_server()
        super().done(result)

    def closeEvent(self, event: Any) -> None:
        self.stop_server()
        super().closeEvent(event)
