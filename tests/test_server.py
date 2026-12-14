"""OpenAI-compatible server tests: fake backend, no torch, no GPU, no model.

The server module is loaded directly from its file so importing it here
does not pull in the torch-heavy package __init__.
"""

import importlib.util
import json
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "ephemeral_server", ROOT / "ephemeral_memory" / "server.py"
)
server_mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(server_mod)


class FakeBackend:
    model_id = "fake-model"

    def complete(self, messages, max_tokens=256, on_token=None):
        last_user = next(m["content"] for m in reversed(messages) if m["role"] == "user")
        text = f"echo:{last_user}"
        if on_token is not None:
            for piece in (text[:4], text[4:]):
                on_token(piece)
        return text


class FakeSession:
    """Mimics the EphemeralSession surface EphemeralBackend relies on."""

    def __init__(self):
        self.system_prompt = "default"
        self.calls = []

    def chat(self, user_message, max_new_tokens=256, stream_callback=None):
        self.calls.append((user_message, max_new_tokens))
        reply = f"reply:{user_message}"
        if stream_callback is not None:
            stream_callback(reply)
        return reply


def http(method, url, body=None, headers=None):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, method=method, headers=headers or {})
    if data:
        req.add_header("Content-Type", "application/json")
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            return resp.status, resp.read().decode()
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read().decode()


class ServerFixture:
    def __init__(self, backend, api_key=None):
        self.server = server_mod.create_server(
            backend, host="127.0.0.1", port=0, api_key=api_key
        )
        self.port = self.server.server_address[1]
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.server.shutdown()
        self.server.server_close()

    def url(self, path):
        return f"http://127.0.0.1:{self.port}{path}"


class ChatCompletionsTests(unittest.TestCase):
    def test_health_and_models(self):
        with ServerFixture(FakeBackend()) as fx:
            code, body = http("GET", fx.url("/health"))
            self.assertEqual((code, json.loads(body)["status"]), (200, "ok"))
            code, body = http("GET", fx.url("/v1/models"))
            self.assertEqual(code, 200)
            self.assertEqual(json.loads(body)["data"][0]["id"], "fake-model")
            code, _ = http("GET", fx.url("/v1/models/fake-model"))
            self.assertEqual(code, 200)
            code, body = http("GET", fx.url("/v1/models/nope"))
            self.assertEqual(code, 404)
            self.assertEqual(json.loads(body)["error"]["code"], "model_not_found")

    def test_chat_completion_non_stream(self):
        with ServerFixture(FakeBackend()) as fx:
            code, body = http("POST", fx.url("/v1/chat/completions"), {
                "model": "fake-model",
                "messages": [{"role": "user", "content": "hello"}],
                "max_tokens": 16,
            })
            self.assertEqual(code, 200)
            obj = json.loads(body)
            self.assertEqual(obj["object"], "chat.completion")
            self.assertEqual(obj["choices"][0]["message"]["content"], "echo:hello")
            self.assertEqual(obj["choices"][0]["finish_reason"], "stop")

    def test_chat_completion_stream_sse(self):
        with ServerFixture(FakeBackend()) as fx:
            code, raw = http("POST", fx.url("/v1/chat/completions"), {
                "model": "fake-model",
                "messages": [{"role": "user", "content": "hello"}],
                "stream": True,
            })
            self.assertEqual(code, 200)
            self.assertIn("chat.completion.chunk", raw)
            self.assertIn('"content": "echo"', raw.replace('"content":"echo"', '"content": "echo"')
                          if '"content":"echo"' in raw else raw)
            self.assertIn("data: [DONE]", raw)

    def test_unknown_model_rejected(self):
        with ServerFixture(FakeBackend()) as fx:
            code, body = http("POST", fx.url("/v1/chat/completions"), {
                "model": "other-model",
                "messages": [{"role": "user", "content": "hi"}],
            })
            self.assertEqual(code, 404)
            self.assertEqual(json.loads(body)["error"]["code"], "model_not_found")

    def test_missing_user_message_400(self):
        with ServerFixture(FakeBackend()) as fx:
            code, body = http("POST", fx.url("/v1/chat/completions"), {
                "messages": [{"role": "system", "content": "only system"}],
            })
            self.assertEqual(code, 400)
            self.assertEqual(json.loads(body)["error"]["type"], "invalid_request_error")

    def test_unknown_path_404(self):
        with ServerFixture(FakeBackend()) as fx:
            code, _ = http("GET", fx.url("/nope"))
            self.assertEqual(code, 404)

    def test_bearer_auth_when_key_set(self):
        with ServerFixture(FakeBackend(), api_key="secret123") as fx:
            code, _ = http("POST", fx.url("/v1/chat/completions"),
                           {"messages": [{"role": "user", "content": "hi"}]})
            self.assertEqual(code, 401)
            code, body = http("POST", fx.url("/v1/chat/completions"),
                              {"messages": [{"role": "user", "content": "hi"}]},
                              headers={"Authorization": "Bearer secret123"})
            self.assertEqual(code, 200)
            self.assertIn("echo:hi", body)


class EphemeralBackendTests(unittest.TestCase):
    def test_system_override_and_last_user_extraction(self):
        session = FakeSession()
        backend = server_mod.EphemeralBackend(session, model_id="m")
        text = backend.complete([
            {"role": "system", "content": "Be terse."},
            {"role": "user", "content": "first"},
            {"role": "assistant", "content": "answer"},
            {"role": "user", "content": [{"type": "text", "text": "second"}]},
        ], max_tokens=7)
        self.assertEqual(session.system_prompt, "Be terse.")
        self.assertEqual(session.calls, [("second", 7)])
        self.assertEqual(text, "reply:second")


if __name__ == "__main__":
    unittest.main()
