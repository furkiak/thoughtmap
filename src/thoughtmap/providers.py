"""Model providers. Each one streams ("thinking", text) and ("answer", text) events for a prompt.

Ollama and OpenAI-compatible servers (LM Studio, llama.cpp, vLLM, OpenRouter, DeepSeek) stream the raw reasoning of
open models. Claude, OpenAI and Gemini never expose their raw chain of thought: they stream a *summary* of it, which
is what thoughtmap shows for them.
"""
from __future__ import annotations

import http.client
import json
import os
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Callable, Iterator
from urllib.parse import urlsplit, urlunsplit

Event = tuple[str, str]  # ("thinking" | "answer", text)


class ProviderError(Exception):
    pass


def _post_stream(url: str, body: dict, headers: dict | None = None, timeout: float = 600) -> Iterator[bytes]:
    req = urllib.request.Request(url, data=json.dumps(body).encode(), method="POST",
                                 headers={"Content-Type": "application/json", **(headers or {})})
    try:
        resp = urllib.request.urlopen(req, timeout=timeout)
    except urllib.error.HTTPError as e:
        detail = e.read().decode("utf-8", "replace")[:500]
        raise ProviderError(f"HTTP {e.code} from {url}: {detail}") from e
    except (urllib.error.URLError, TimeoutError, OSError) as e:
        raise ProviderError(f"Cannot reach {url}: {getattr(e, 'reason', e)}") from e
    with resp:
        try:
            for line in resp:
                yield line
        except (OSError, http.client.HTTPException) as e:
            raise ProviderError(f"The connection to {url} broke off: {e or type(e).__name__}") from e


def _get_json(url: str, headers: dict | None = None, timeout: float = 2) -> dict:
    req = urllib.request.Request(url, headers=headers or {})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.load(resp)


def _sse(lines: Iterator[bytes]) -> Iterator[dict]:
    """Parses `data: {...}` lines of a server-sent event stream."""
    for raw in lines:
        line = raw.decode("utf-8", "replace").strip()
        if not line.startswith("data:"):
            continue
        data = line[5:].strip()
        if not data or data == "[DONE]":
            continue
        try:
            yield json.loads(data)
        except ValueError:
            continue


class ThinkTagSplitter:
    """Splits <think>...</think> (and <thinking>) out of a content stream, across chunk boundaries."""

    OPEN = ("<think>", "<thinking>")
    CLOSE = ("</think>", "</thinking>")

    def __init__(self):
        self.inside = False
        self.pending = ""

    def feed(self, text: str) -> Iterator[Event]:
        self.pending += text
        while self.pending:
            tags = self.CLOSE if self.inside else self.OPEN
            positions = [(self.pending.find(t), t) for t in tags if t in self.pending]
            if positions:
                pos, tag = min(positions)
                if pos:
                    yield ("thinking" if self.inside else "answer", self.pending[:pos])
                self.pending = self.pending[pos + len(tag):]
                self.inside = not self.inside
                continue
            # Hold back a possible partial tag at the end.
            hold = max((len(t) - 1 for t in tags), default=0)
            cut = len(self.pending)
            for i in range(1, min(hold, len(self.pending)) + 1):
                if any(t.startswith(self.pending[-i:]) for t in tags):
                    cut = len(self.pending) - i
            if cut:
                yield ("thinking" if self.inside else "answer", self.pending[:cut])
            self.pending = self.pending[cut:]
            return

    def flush(self) -> Iterator[Event]:
        if self.pending:
            yield ("thinking" if self.inside else "answer", self.pending)
            self.pending = ""


@dataclass
class Provider:
    id: str
    name: str
    stream: Callable[[str, str], Iterator[Event]]
    models: Callable[[], list[str]]
    available: Callable[[], str | None]   # None when usable, else the reason it is not
    summary_only: bool = False
    default_model: str = ""

    def pick_model(self, model: str = "") -> str:
        """The model to use when none is named: the default, or for a local server one it really has."""
        if model or self.id not in ("ollama", "openai-compatible"):
            return model or self.default_model
        installed = self.models()
        return self.default_model if self.default_model in installed or not installed else installed[0]


# Ollama ===============================================================================================================

def _ollama_host() -> str:
    """OLLAMA_HOST read the way Ollama reads it. It is also the server's listen address, so it may hold no port, or a
    wildcard such as 0.0.0.0, which is not an address a client can connect to on Windows."""
    host = os.environ.get("OLLAMA_HOST", "").strip().rstrip("/") or "127.0.0.1"
    bare = "://" not in host
    url = urlsplit("http://" + host if bare else host)
    name = url.hostname or ""
    try:
        port = url.port
    except ValueError:
        port = None
    port = port or (11434 if bare else None)
    if name in ("", "0.0.0.0", "::"):
        name = "127.0.0.1"
    netloc = (f"[{name}]" if ":" in name else name) + (f":{port}" if port else "")
    return urlunsplit((url.scheme, netloc, url.path, "", ""))


def ollama_stream(model: str, prompt: str) -> Iterator[Event]:
    splitter = ThinkTagSplitter()
    body = {"model": model, "stream": True, "think": True, "messages": [{"role": "user", "content": prompt}]}
    try:
        for line in _post_stream(_ollama_host() + "/api/chat", body):
            yield from _ollama_line(line, splitter)
    except ProviderError as e:
        if "think" in str(e).lower() and "support" in str(e).lower():
            # Models without a thinking mode: ask again without it; <think> tags (if any) are still split out.
            body.pop("think")
            for line in _post_stream(_ollama_host() + "/api/chat", body):
                yield from _ollama_line(line, splitter)
        else:
            raise
    yield from splitter.flush()


def _ollama_line(line: bytes, splitter: ThinkTagSplitter) -> Iterator[Event]:
    try:
        data = json.loads(line)
    except ValueError:
        return
    if data.get("error"):
        raise ProviderError(str(data["error"]))
    msg = data.get("message") or {}
    if msg.get("thinking"):
        yield ("thinking", msg["thinking"])
    if msg.get("content"):
        yield from splitter.feed(msg["content"])


def ollama_models() -> list[str]:
    try:
        return [m["name"] for m in _get_json(_ollama_host() + "/api/tags").get("models", [])]
    except (OSError, ValueError, urllib.error.URLError):
        return []


def ollama_available() -> str | None:
    try:
        _get_json(_ollama_host() + "/api/tags")
        return None
    except (OSError, ValueError, urllib.error.URLError):
        return f"Ollama is not running at {_ollama_host()}"


# OpenAI-compatible chat completions (LM Studio, llama.cpp, vLLM, OpenRouter, DeepSeek, ...) ==========================

def _compat_base() -> str:
    return os.environ.get("THOUGHTMAP_OPENAI_BASE_URL", "http://127.0.0.1:1234/v1").rstrip("/")


def _compat_headers() -> dict:
    key = os.environ.get("THOUGHTMAP_OPENAI_API_KEY")
    return {"Authorization": f"Bearer {key}"} if key else {}


def compat_stream(model: str, prompt: str) -> Iterator[Event]:
    splitter = ThinkTagSplitter()
    body = {"model": model, "stream": True, "messages": [{"role": "user", "content": prompt}]}
    for data in _sse(_post_stream(_compat_base() + "/chat/completions", body, _compat_headers())):
        if data.get("error"):  # sent inside a 200 stream, for example when the context is too long
            error = data["error"]
            raise ProviderError(str(error.get("message") or error) if isinstance(error, dict) else str(error))
        for choice in data.get("choices") or []:
            delta = choice.get("delta") or {}
            reasoning = delta.get("reasoning_content") or delta.get("reasoning") or delta.get("thinking")
            if isinstance(reasoning, str) and reasoning:
                yield ("thinking", reasoning)
            if delta.get("content"):
                yield from splitter.feed(delta["content"])
    yield from splitter.flush()


def compat_models() -> list[str]:
    try:
        return [m["id"] for m in _get_json(_compat_base() + "/models", _compat_headers()).get("data", [])]
    except (OSError, ValueError, urllib.error.URLError):
        return []


def compat_available() -> str | None:
    return None if compat_models() else f"No OpenAI-compatible server at {_compat_base()} (set THOUGHTMAP_OPENAI_BASE_URL)"


# OpenAI (Responses API, reasoning summaries) ==========================================================================

def openai_stream(model: str, prompt: str) -> Iterator[Event]:
    key = os.environ.get("OPENAI_API_KEY")
    if not key:
        raise ProviderError("Set OPENAI_API_KEY to use OpenAI.")
    body = {"model": model, "input": prompt, "stream": True, "reasoning": {"effort": "medium", "summary": "auto"}}
    url = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/") + "/responses"
    last_summary = None
    for data in _sse(_post_stream(url, body, {"Authorization": f"Bearer {key}"})):
        kind = data.get("type", "")
        if kind == "response.reasoning_summary_text.delta":
            # Each summary part is its own paragraph.
            part = (data.get("item_id"), data.get("summary_index"))
            if last_summary is not None and part != last_summary:
                yield ("thinking", "\n\n")
            last_summary = part
            yield ("thinking", data.get("delta", ""))
        elif kind == "response.output_text.delta":
            yield ("answer", data.get("delta", ""))
        elif kind in ("error", "response.failed"):
            raise ProviderError(json.dumps(data.get("error") or data.get("response", {}).get("error") or data)[:500])


def _key_check(var: str) -> Callable[[], str | None]:
    return lambda: None if os.environ.get(var) else f"Set {var}"


# Google Gemini (thought summaries) ====================================================================================

def gemini_stream(model: str, prompt: str) -> Iterator[Event]:
    key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not key:
        raise ProviderError("Set GEMINI_API_KEY to use Gemini.")
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:streamGenerateContent?alt=sse"
    body = {"contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": {"thinkingConfig": {"includeThoughts": True}}}
    for data in _sse(_post_stream(url, body, {"x-goog-api-key": key})):
        if data.get("error"):
            raise ProviderError(json.dumps(data["error"])[:500])
        for cand in data.get("candidates", []):
            for part in (cand.get("content") or {}).get("parts", []):
                if part.get("text"):
                    yield ("thinking" if part.get("thought") else "answer", part["text"])


# Anthropic Claude (summarized thinking) ===============================================================================

def claude_stream(model: str, prompt: str) -> Iterator[Event]:
    try:
        import anthropic
    except ImportError as e:
        raise ProviderError("Claude needs the Anthropic SDK: pip install 'thoughtmap[claude]'") from e

    client = anthropic.Anthropic()  # ANTHROPIC_API_KEY, or a profile from `ant auth login`
    try:
        # Claude never returns its raw chain of thought; display="summarized" streams a readable summary of it.
        # On a policy decline, the server-side fallback re-runs the request on a fallback model in the same call.
        with client.beta.messages.stream(
            model=model,
            max_tokens=64000,
            thinking={"type": "adaptive", "display": "summarized"},
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
            messages=[{"role": "user", "content": prompt}],
        ) as stream:
            for event in stream:
                if event.type == "content_block_start" and event.content_block.type == "thinking":
                    yield ("thinking", "\n\n")
                elif event.type == "content_block_delta":
                    if event.delta.type == "thinking_delta":
                        yield ("thinking", event.delta.thinking)
                    elif event.delta.type == "text_delta":
                        yield ("answer", event.delta.text)
            final = stream.get_final_message()
            if final.stop_reason == "refusal":
                category = getattr(final.stop_details, "category", None) if final.stop_details else None
                raise ProviderError(f"Claude declined this request ({category or 'refusal'}).")
    except anthropic.AuthenticationError as e:
        raise ProviderError("Claude: no valid credentials. Run `ant auth login`, or set ANTHROPIC_API_KEY.") from e
    except anthropic.RateLimitError as e:
        raise ProviderError("Claude: rate limited, try again shortly.") from e
    except anthropic.APIStatusError as e:
        raise ProviderError(f"Claude API error {e.status_code}: {e.message}") from e
    except anthropic.APIConnectionError as e:
        raise ProviderError("Claude: cannot reach the API.") from e


def claude_available() -> str | None:
    try:
        import anthropic  # noqa: F401
    except ImportError:
        return "pip install 'thoughtmap[claude]'"
    return None  # credentials may come from `ant auth login`, so a missing env var is not decisive


# Demo: replays a bundled trace, no model needed =======================================================================

def demo_stream(model: str, prompt: str) -> Iterator[Event]:
    import time
    from .demo import DEMO_ANSWER, DEMO_THINKING
    for i in range(0, len(DEMO_THINKING), 6):
        yield ("thinking", DEMO_THINKING[i:i + 6])
        time.sleep(0.012)
    for i in range(0, len(DEMO_ANSWER), 8):
        yield ("answer", DEMO_ANSWER[i:i + 8])
        time.sleep(0.01)


PROVIDERS: dict[str, Provider] = {p.id: p for p in [
    Provider("ollama", "Ollama", ollama_stream, ollama_models, ollama_available, default_model="qwen3:8b"),
    Provider("openai-compatible", "LM Studio / llama.cpp / vLLM / OpenRouter", compat_stream, compat_models, compat_available),
    Provider("claude", "Anthropic Claude", claude_stream,
             lambda: ["claude-opus-5-5", "claude-sonnet-5-5", "claude-haiku-5-5", "claude-fable-5-2"],
             claude_available, summary_only=True, default_model="claude-opus-5-5"),
    Provider("openai", "OpenAI", openai_stream, lambda: ["gpt-5", "gpt-5-mini", "o4-mini"],
             _key_check("OPENAI_API_KEY"), summary_only=True, default_model="gpt-5"),
    Provider("gemini", "Google Gemini", gemini_stream, lambda: ["gemini-2.5-pro", "gemini-2.5-flash"],
             lambda: None if (os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")) else "Set GEMINI_API_KEY",
             summary_only=True, default_model="gemini-2.5-flash"),
    Provider("demo", "Demo (bundled trace)", demo_stream, lambda: ["demo"], lambda: None, default_model="demo"),
]}
