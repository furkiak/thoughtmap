import json
import os
import random
import socket
import struct
import sys
import threading
import types
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest import mock

from thoughtmap import providers
from thoughtmap.providers import ProviderError, ThinkTagSplitter


class FakeServer:
    """Serves canned streaming responses and records the request bodies."""

    def __init__(self, routes):
        self.routes, self.requests = routes, []
        outer = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def _route(self, body=None):
                for prefix, handler in outer.routes.items():
                    if self.path.startswith(prefix):
                        return handler(body) if callable(handler) else handler
                return 404, [b"{}"]

            def do_GET(self):
                status, chunks = self._route()
                self.send_response(status)
                self.end_headers()
                self.wfile.write(b"".join(chunks))

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                outer.requests.append((self.path, dict(self.headers), body))
                status, chunks = self._route(body)
                self.send_response(status)
                self.end_headers()
                for c in chunks:
                    self.wfile.write(c)
                    self.wfile.flush()

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()


def sse(*objs):
    return [f"data: {json.dumps(o)}\n\n".encode() for o in objs] + [b"data: [DONE]\n\n"]


def collect(events):
    out = {"thinking": "", "answer": ""}
    for kind, text in events:
        out[kind] += text
    return out


class SplitterTests(unittest.TestCase):
    def test_think_tags_any_chunking(self):
        text = "<think>First, 2+2. Wait, carry.</think>The answer is 4."
        rng = random.Random(3)
        for _ in range(50):
            sp, chunks, i = ThinkTagSplitter(), [], 0
            while i < len(text):
                n = rng.randint(1, 5)
                chunks.append(text[i:i + n])
                i += n
            events = [e for c in chunks for e in sp.feed(c)] + list(sp.flush())
            self.assertEqual(collect(events), {"thinking": "First, 2+2. Wait, carry.", "answer": "The answer is 4."})


class OllamaHostTests(unittest.TestCase):
    def test_reads_the_variable_like_ollama(self):
        for value, url in {"": "http://127.0.0.1:11434", "0.0.0.0": "http://127.0.0.1:11434",
                           "0.0.0.0:5000": "http://127.0.0.1:5000", ":5000": "http://127.0.0.1:5000",
                           "[::]:11434": "http://127.0.0.1:11434", "[::1]": "http://[::1]:11434",
                           "192.168.1.5": "http://192.168.1.5:11434", "http://box:11434/": "http://box:11434",
                           "https://ollama.example/api-root": "https://ollama.example/api-root"}.items():
            with self.subTest(value=value), mock.patch.dict(os.environ, {"OLLAMA_HOST": value}):
                self.assertEqual(providers._ollama_host(), url)


class HttpProviderTests(unittest.TestCase):
    def tearDown(self):
        self.server.close()

    def test_ollama(self):
        lines = [json.dumps({"message": {"thinking": "Let me add. "}}).encode() + b"\n",
                 json.dumps({"message": {"thinking": "2+2=4."}}).encode() + b"\n",
                 json.dumps({"message": {"content": "4"}}).encode() + b"\n",
                 json.dumps({"done": True}).encode() + b"\n"]
        self.server = FakeServer({"/api/chat": (200, lines), "/api/tags": (200, [b'{"models":[{"name":"qwen3:8b"}]}'])})
        with mock.patch.dict(os.environ, {"OLLAMA_HOST": self.server.url}):
            self.assertEqual(collect(providers.ollama_stream("qwen3:8b", "2+2?")), {"thinking": "Let me add. 2+2=4.", "answer": "4"})
            self.assertEqual(providers.ollama_models(), ["qwen3:8b"])
            self.assertIsNone(providers.ollama_available())
        self.assertTrue(self.server.requests[0][2]["think"])

    def test_ollama_model_without_thinking_falls_back(self):
        def chat(body):
            if body.get("think"):
                return 400, [b'{"error":"\"gemma3\" does not support thinking"}']
            return 200, [json.dumps({"message": {"content": "<think>hm</think>ok"}}).encode() + b"\n"]

        self.server = FakeServer({"/api/chat": chat})
        with mock.patch.dict(os.environ, {"OLLAMA_HOST": self.server.url}):
            self.assertEqual(collect(providers.ollama_stream("gemma3", "q")), {"thinking": "hm", "answer": "ok"})
        self.assertEqual([("think" in r[2]) for r in self.server.requests], [True, False])

    def test_openai_compatible_reasoning_content(self):
        chunks = sse({"choices": [{"delta": {"reasoning_content": "Think "}}]},
                     {"choices": [{"delta": {"reasoning": "more."}}]},
                     {"choices": [{"delta": {"content": "Done."}}]})
        self.server = FakeServer({"/v1/chat/completions": (200, chunks), "/v1/models": (200, [b'{"data":[{"id":"local"}]}'])})
        with mock.patch.dict(os.environ, {"THOUGHTMAP_OPENAI_BASE_URL": self.server.url + "/v1", "THOUGHTMAP_OPENAI_API_KEY": "k"}):
            self.assertEqual(collect(providers.compat_stream("local", "q")), {"thinking": "Think more.", "answer": "Done."})
            self.assertEqual(providers.compat_models(), ["local"])
        self.assertEqual(self.server.requests[0][1]["Authorization"], "Bearer k")

    def test_openai_compatible_error_inside_the_stream(self):
        self.server = FakeServer({"/v1/chat/completions": (200, sse({"error": {"message": "context length exceeded"}}))})
        with mock.patch.dict(os.environ, {"THOUGHTMAP_OPENAI_BASE_URL": self.server.url + "/v1"}):
            with self.assertRaisesRegex(ProviderError, "context length exceeded"):
                list(providers.compat_stream("local", "q"))

    def test_broken_connection_is_a_provider_error(self):
        self.server = FakeServer({})
        listener = socket.create_server(("127.0.0.1", 0))
        first_line_read = threading.Event()

        def reset_mid_stream():
            conn, _ = listener.accept()
            conn.recv(65536)
            conn.sendall(b"HTTP/1.1 200 OK\r\n\r\n{}\n")
            first_line_read.wait(10)
            conn.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("hh" if os.name == "nt" else "ii", 1, 0))
            conn.close()

        threading.Thread(target=reset_mid_stream, daemon=True).start()
        with listener:
            lines = providers._post_stream(f"http://127.0.0.1:{listener.getsockname()[1]}/", {})
            self.assertEqual(next(lines), b"{}\n")
            first_line_read.set()
            with self.assertRaisesRegex(ProviderError, "broke off"):
                next(lines)

    def test_model_defaults_to_an_installed_one(self):
        self.server = FakeServer({"/api/tags": (200, [b'{"models":[{"name":"gpt-oss:20b"}]}'])})
        ollama = providers.PROVIDERS["ollama"]
        with mock.patch.dict(os.environ, {"OLLAMA_HOST": self.server.url}):
            self.assertEqual(ollama.pick_model(), "gpt-oss:20b")
            self.assertEqual(ollama.pick_model("phi4"), "phi4")
        self.assertEqual(providers.PROVIDERS["openai"].pick_model(), "gpt-5")

    def test_openai_responses_summary(self):
        chunks = sse({"type": "response.reasoning_summary_text.delta", "item_id": "r1", "summary_index": 0, "delta": "Plan it."},
                     {"type": "response.reasoning_summary_text.delta", "item_id": "r1", "summary_index": 1, "delta": "Check it."},
                     {"type": "response.output_text.delta", "delta": "Answer."})
        self.server = FakeServer({"/v1/responses": (200, chunks)})
        with mock.patch.dict(os.environ, {"OPENAI_API_KEY": "k", "OPENAI_BASE_URL": self.server.url + "/v1"}):
            out = collect(providers.openai_stream("gpt-5", "q"))
        self.assertEqual(out, {"thinking": "Plan it.\n\nCheck it.", "answer": "Answer."})
        self.assertEqual(self.server.requests[0][2]["reasoning"]["summary"], "auto")

    def test_gemini_thought_parts(self):
        chunks = sse({"candidates": [{"content": {"parts": [{"text": "**Plan** I will add.", "thought": True}]}}]},
                     {"candidates": [{"content": {"parts": [{"text": "4"}]}}]})
        self.server = FakeServer({"/": (200, chunks)})
        with mock.patch.dict(os.environ, {"GEMINI_API_KEY": "k"}), \
                mock.patch.object(providers, "_post_stream", lambda url, body, headers=None: self._redirect(url, body, headers)):
            out = collect(providers.gemini_stream("gemini-2.5-flash", "q"))
        self.assertEqual(out, {"thinking": "**Plan** I will add.", "answer": "4"})
        path, headers, body = self.server.requests[0]
        self.assertIn("gemini-2.5-flash:streamGenerateContent", path)
        self.assertTrue(body["generationConfig"]["thinkingConfig"]["includeThoughts"])

    def _redirect(self, url, body, headers):
        path = url.split("googleapis.com", 1)[1]
        return providers.__dict__["_post_stream_real"](self.server.url + path, body, headers)

    def test_unreachable_server_is_a_provider_error(self):
        self.server = FakeServer({})
        self.server.close()
        with mock.patch.dict(os.environ, {"OLLAMA_HOST": self.server.url}):
            with self.assertRaises(ProviderError):
                list(providers.ollama_stream("m", "q"))
        self.server = FakeServer({})


providers._post_stream_real = providers._post_stream


class FakeAnthropic(types.ModuleType):
    """Just enough of the SDK surface claude_stream uses."""

    def __init__(self, events, stop_reason="end_turn"):
        super().__init__("anthropic")
        self.calls = []
        ns = lambda **k: types.SimpleNamespace(**k)
        outer = self

        class Stream:
            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

            def __iter__(self):
                return iter(events)

            def get_final_message(self):
                return ns(stop_reason=stop_reason, stop_details=ns(category="cyber") if stop_reason == "refusal" else None)

        class Messages:
            def stream(self, **kw):
                outer.calls.append(kw)
                return Stream()

        class Client:
            def __init__(self):
                self.beta = ns(messages=Messages())

        self.Anthropic = Client
        for name in ("AuthenticationError", "RateLimitError", "APIStatusError", "APIConnectionError"):
            setattr(self, name, type(name, (Exception,), {}))


def claude_events():
    ns = lambda **k: types.SimpleNamespace(**k)
    return [ns(type="content_block_start", content_block=ns(type="thinking")),
            ns(type="content_block_delta", delta=ns(type="thinking_delta", thinking="The user asks 2+2.")),
            ns(type="content_block_start", content_block=ns(type="text")),
            ns(type="content_block_delta", delta=ns(type="text_delta", text="4"))]


class ClaudeTests(unittest.TestCase):
    def test_summarized_thinking_stream(self):
        fake = FakeAnthropic(claude_events())
        with mock.patch.dict(sys.modules, {"anthropic": fake}):
            out = collect(providers.claude_stream("claude-opus-5-5", "2+2?"))
        self.assertEqual(out, {"thinking": "\n\nThe user asks 2+2.", "answer": "4"})
        call = fake.calls[0]
        self.assertEqual(call["thinking"], {"type": "adaptive", "display": "summarized"})
        self.assertEqual(call["model"], "claude-opus-5-5")
        self.assertEqual(call["fallbacks"], "default")

    def test_refusal_is_reported(self):
        fake = FakeAnthropic(claude_events(), stop_reason="refusal")
        with mock.patch.dict(sys.modules, {"anthropic": fake}):
            with self.assertRaisesRegex(ProviderError, "declined"):
                list(providers.claude_stream("claude-opus-5-5", "q"))


if __name__ == "__main__":
    unittest.main()
