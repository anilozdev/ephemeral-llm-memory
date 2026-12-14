"""OpenAI-compatible HTTP serving for EphemeralSession (stdlib only).

Exposes the usual local-server surface so OpenAI client libraries work
by only changing ``base_url``:

- ``GET  /health``
- ``GET  /v1/models`` and ``GET /v1/models/{id}``
- ``POST /v1/chat/completions`` (``stream: true`` -> SSE `chat.completion.chunk`)

This module imports **no torch and no model code** at import time: the
HTTP layer talks to a small backend protocol (``complete(messages,
max_tokens, on_token) -> str``). The real backend wraps
``EphemeralSession`` (imported lazily in :func:`serve_main`), which keeps
the server testable with a fake backend and zero GPU.

Semantics (v1, documented honestly):
- Stateful single session: the wrapped EphemeralSession keeps rolling
  multi-turn memory across requests. The last user message is sent to
  ``session.chat``; system messages override ``session.system_prompt``.
- Decoding is the session's greedy, safety-gated path: ``temperature``
  and ``top_p`` are accepted for API compatibility but ignored.
- Token usage is reported as zeros (session does not expose counts yet).
- Optional bearer auth: set ``--api-key`` / ``EPHEMERAL_API_KEY``.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Callable, Optional
from urllib.parse import unquote, urlparse

MAX_BODY_BYTES = 16 * 1024 * 1024
MAX_TOKENS_CAP = 4096


def extract_text(content) -> str:
    """OpenAI message content -> plain text (str or text parts list)."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for part in content:
            if isinstance(part, str):
                parts.append(part)
            elif isinstance(part, dict) and part.get("type") in ("text", "input_text"):
                parts.append(str(part.get("text", "")))
            elif isinstance(part, dict) and "text" in part:
                parts.append(str(part.get("text", "")))
        return "\n".join(p for p in parts if p)
    raise ValueError("message content must be a string or a list of text parts")


def split_messages(messages):
    """Return (system_text, last_user_text) or raise ValueError."""
    if not isinstance(messages, list) or not messages:
        raise ValueError("'messages' must be a non-empty list")
    system_parts, user_text = [], None
    for msg in messages:
        if not isinstance(msg, dict) or "role" not in msg or "content" not in msg:
            raise ValueError("each message must have 'role' and 'content'")
        text = extract_text(msg["content"])
        if msg["role"] == "system":
            if text:
                system_parts.append(text)
        elif msg["role"] == "user":
            user_text = text
    if user_text is None:
        raise ValueError("no user message in 'messages'")
    return "\n".join(system_parts), user_text


class EphemeralBackend:
    """Adapts an EphemeralSession to the server's backend protocol."""

    def __init__(self, session, model_id: str):
        self.session = session
        self.model_id = model_id
        self._lock = threading.Lock()

    def complete(self, messages, max_tokens=256, on_token=None) -> str:
        system_text, user_text = split_messages(messages)
        with self._lock:
            if system_text:
                self.session.system_prompt = system_text
            return self.session.chat(
                user_text,
                max_new_tokens=max_tokens,
                stream_callback=on_token,
            )


class _Handler(BaseHTTPRequestHandler):
    server_version = "EphemeralOpenAI/1.0"
    protocol_version = "HTTP/1.1"

    # -- helpers ---------------------------------------------------------
    @property
    def app(self) -> "OpenAIServer":
        return self.server  # type: ignore[return-value]

    def log_message(self, fmt, *args):  # keep test/CI output clean-ish
        sys.stderr.write("%s - %s\n" % (self.address_string(), fmt % args))

    def _send_json(self, status: int, obj) -> None:
        body = json.dumps(obj).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_error(self, status: int, message: str, err_type: str, code: str) -> None:
        self._send_json(status, {"error": {"message": message, "type": err_type,
                                            "param": None, "code": code}})

    def _authorized(self) -> bool:
        key = self.app.api_key
        if not key:
            return True
        header = self.headers.get("Authorization", "")
        return header == f"Bearer {key}"

    def _require_auth(self) -> bool:
        if self._authorized():
            return True
        self._send_error(401, "Incorrect API key provided", "authentication_error", "invalid_api_key")
        return False

    def _model_obj(self) -> dict:
        return {"id": self.app.model_id, "object": "model", "created": 0,
                "owned_by": "ephemeral"}

    # -- routes ------------------------------------------------------------
    def do_GET(self):  # noqa: N802 (http.server naming)
        path = urlparse(self.path).path.rstrip("/") or "/"
        if path in ("/", "/health"):
            self._send_json(200, {"status": "ok", "model": self.app.model_id})
        elif path == "/v1/models":
            if self._require_auth():
                self._send_json(200, {"object": "list", "data": [self._model_obj()]})
        elif path.startswith("/v1/models/"):
            if not self._require_auth():
                return
            model_id = unquote(path[len("/v1/models/"):])
            if model_id == self.app.model_id:
                self._send_json(200, self._model_obj())
            else:
                self._send_error(404, f"The model '{model_id}' does not exist",
                                 "invalid_request_error", "model_not_found")
        else:
            self._send_error(404, f"Unknown path: {path}", "invalid_request_error", "not_found")

    def do_POST(self):  # noqa: N802
        path = urlparse(self.path).path.rstrip("/") or "/"
        if path != "/v1/chat/completions":
            self._send_error(404, f"Unknown path: {path}", "invalid_request_error", "not_found")
            return
        if not self._require_auth():
            return
        length = int(self.headers.get("Content-Length") or 0)
        if length > MAX_BODY_BYTES:
            self._send_error(413, "Request body too large", "invalid_request_error", "body_too_large")
            return
        raw = self.rfile.read(length) if length else b""
        try:
            body = json.loads(raw.decode("utf-8")) if raw else {}
        except (ValueError, UnicodeDecodeError):
            self._send_error(400, "Request body is not valid JSON",
                             "invalid_request_error", "invalid_json")
            return
        if not isinstance(body, dict):
            self._send_error(400, "Request body must be a JSON object",
                             "invalid_request_error", "invalid_json")
            return
        requested_model = body.get("model")
        if requested_model is not None and requested_model != self.app.model_id:
            self._send_error(404, f"The model '{requested_model}' does not exist",
                             "invalid_request_error", "model_not_found")
            return
        messages = body.get("messages")
        try:
            split_messages(messages)
        except ValueError as exc:
            self._send_error(400, str(exc), "invalid_request_error", "invalid_messages")
            return
        max_tokens = body.get("max_tokens", body.get("max_completion_tokens",
                                                     self.app.default_max_tokens))
        if not isinstance(max_tokens, int) or isinstance(max_tokens, bool) or max_tokens <= 0:
            self._send_error(400, "'max_tokens' must be a positive integer",
                             "invalid_request_error", "invalid_max_tokens")
            return
        max_tokens = min(max_tokens, MAX_TOKENS_CAP)
        stream = bool(body.get("stream", False))
        completion_id = f"chatcmpl-{uuid.uuid4().hex[:24]}"
        created = int(time.time())
        base = {"id": completion_id, "object": "chat.completion",
                "created": created, "model": self.app.model_id}

        if not stream:
            try:
                text = self.app.backend.complete(messages, max_tokens=max_tokens)
            except ValueError as exc:
                self._send_error(400, str(exc), "invalid_request_error", "invalid_messages")
                return
            except Exception as exc:  # backend failure: no internals leaked
                sys.stderr.write(f"backend error: {type(exc).__name__}: {exc}\n")
                self._send_error(500, "Backend generation failed",
                                 "server_error", "backend_error")
                return
            self._send_json(200, {**base, "choices": [{
                "index": 0, "message": {"role": "assistant", "content": text},
                "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}})
            return

        # Streaming (SSE): role first, token deltas, finish chunk, [DONE].
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()
        self.close_connection = True

        def send_obj(obj) -> None:
            self.wfile.write(f"data: {json.dumps(obj)}\n\n".encode("utf-8"))
            self.wfile.flush()

        def chunk(delta, finish=None):
            return {**base, "object": "chat.completion.chunk",
                    "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}

        try:
            send_obj(chunk({"role": "assistant", "content": ""}))
            self.app.backend.complete(
                messages, max_tokens=max_tokens,
                on_token=lambda piece: send_obj(chunk({"content": piece})),
            )
            send_obj(chunk({}, finish="stop"))
        except Exception as exc:
            sys.stderr.write(f"backend error (stream): {type(exc).__name__}: {exc}\n")
            send_obj({"error": {"message": "Backend generation failed",
                                "type": "server_error", "code": "backend_error"}})
        self.wfile.write(b"data: [DONE]\n\n")
        self.wfile.flush()


class OpenAIServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, address, backend, model_id: str, api_key: Optional[str] = None,
                 default_max_tokens: int = 256):
        self.backend = backend
        self.model_id = model_id
        self.api_key = api_key
        self.default_max_tokens = default_max_tokens
        super().__init__(address, _Handler)


def create_server(backend, host: str = "127.0.0.1", port: int = 8000,
                  api_key: Optional[str] = None, default_max_tokens: int = 256,
                  model_id: Optional[str] = None) -> OpenAIServer:
    return OpenAIServer((host, port), backend,
                        model_id or getattr(backend, "model_id", "ephemeral-model"),
                        api_key=api_key, default_max_tokens=default_max_tokens)


def serve_main(argv=None) -> int:
    """`ephemeral-serve` entry point. Loads the real model (GPU/CPU via torch)."""
    parser = argparse.ArgumentParser(
        prog="ephemeral-serve",
        description="Serve a frozen LLM + Ephemeral memory via an OpenAI-compatible API",
    )
    parser.add_argument("--model", default=os.environ.get("EPHEMERAL_MODEL", "Qwen/Qwen3-1.7B"),
                        help="Hugging Face model ID (default: $EPHEMERAL_MODEL or Qwen/Qwen3-1.7B)")
    parser.add_argument("--host", default="127.0.0.1", help="bind host (default 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8000, help="bind port (default 8000)")
    parser.add_argument("--api-key", default=os.environ.get("EPHEMERAL_API_KEY"),
                        help="optional: require this Bearer key (default: $EPHEMERAL_API_KEY, off)")
    parser.add_argument("--max-new-tokens", type=int, default=256,
                        help="default max_tokens when a request omits it")
    args = parser.parse_args(argv)

    # Lazy: importing torch/model code only happens for a real serve run.
    from .hooks import load_frozen_llm, setup_device
    from .session import EphemeralSession

    _device, _dtype, hw_str = setup_device()
    print(f"[ephemeral-serve] hardware: {hw_str}")
    print(f"[ephemeral-serve] loading frozen {args.model} ...", flush=True)
    model, tokenizer = load_frozen_llm(args.model, device=_device, dtype=_dtype)
    session = EphemeralSession(model, tokenizer)
    backend = EphemeralBackend(session, model_id=args.model)
    server = create_server(backend, host=args.host, port=args.port,
                           api_key=args.api_key, default_max_tokens=args.max_new_tokens)
    print(f"[ephemeral-serve] OpenAI-compatible API at http://{args.host}:{args.port}/v1")
    print("[ephemeral-serve] try: curl http://%s:%d/v1/chat/completions "
          "-H 'Content-Type: application/json' -d '{\"model\":\"%s\",\"messages\":"
          "[{\"role\":\"user\",\"content\":\"Hello\"}]}'" % (args.host, args.port, args.model))
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[ephemeral-serve] shutting down")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(serve_main())
