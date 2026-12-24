"""Local web server: streams thought trees to the browser over server-sent events."""
from __future__ import annotations

import ipaddress
import json
import os
import queue
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib import resources
from urllib.parse import parse_qs, urlparse, urlsplit

from . import __version__
from .providers import PROVIDERS, ProviderError
from .tree import ThoughtTree
from .watchers import AGENTS, follow, read_events, sessions


class Run:
    def __init__(self, hub: "Hub", run_id: int, title: str, source: str, model: str = ""):
        self.id, self.title, self.source, self.model = run_id, title, source, model
        self.status = "running"
        self.created = time.time()
        self.hub = hub
        self._seq = 0
        self.tree = ThoughtTree(prompt=title, emit=self._emit)

    def _emit(self, op: dict) -> None:
        # seq is the op's index in tree.ops: a browser that loaded the first N ops skips seq < N.
        self.hub.publish(self.id, op, self._seq)
        self._seq += 1

    def info(self) -> dict:
        return {"id": self.id, "title": self.title[:120], "source": self.source, "model": self.model,
                "status": self.status, "created": self.created, "stats": self.tree.stats()}

    def finish(self, status: str = "done", **extra) -> None:
        if self.status == "running":
            self.tree.finish(**extra)
            self.status = status
            self.hub.announce(self)


class Hub:
    """Holds every run and fans operations out to connected browsers."""

    def __init__(self):
        self.lock = threading.RLock()  # new_run holds it while the new tree emits its root node
        self.runs: dict[int, Run] = {}
        self.listeners: list[queue.Queue] = []
        self.watching: dict[str, threading.Event] = {}

    def new_run(self, title: str, source: str, model: str = "") -> Run:
        with self.lock:
            run = Run(self, len(self.runs) + 1, title, source, model)
            self.runs[run.id] = run
        self.announce(run)
        return run

    def announce(self, run: Run) -> None:
        self._send({"type": "run", "run": run.info()})

    def publish(self, run_id: int, op: dict, seq: int) -> None:
        self._send({"type": "op", "run": run_id, "seq": seq, "op": op})

    def _send(self, message: dict) -> None:
        data = json.dumps(message, ensure_ascii=False)
        with self.lock:
            for q in list(self.listeners):
                q.put(data)

    def subscribe(self) -> queue.Queue:
        q: queue.Queue = queue.Queue()
        with self.lock:
            self.listeners.append(q)
        return q

    def unsubscribe(self, q: queue.Queue) -> None:
        with self.lock:
            if q in self.listeners:
                self.listeners.remove(q)


# Driving trees ========================================================================================================

def ask(hub: Hub, provider_id: str, model: str, prompt: str) -> Run:
    provider = PROVIDERS[provider_id]
    model = provider.pick_model(model)
    run = hub.new_run(prompt, provider.name + (" (summary)" if provider.summary_only else ""), model)

    def work():
        try:
            for kind, text in provider.stream(model, prompt):
                (run.tree.thinking if kind == "thinking" else run.tree.answer)(text)
            run.finish("done")
        except ProviderError as e:
            run.tree.answer(f"\n\n**Error:** {e}")
            run.finish("error")
        except Exception as e:  # keep the server alive whatever a provider does
            run.tree.answer(f"\n\n**Error:** {type(e).__name__}: {e}")
            run.finish("error")

    threading.Thread(target=work, daemon=True).start()
    return run


class AgentFeed:
    """Turns watcher events into runs: every user prompt starts a new tree."""

    def __init__(self, hub: Hub, agent_name: str, session: str):
        self.hub, self.agent_name, self.session = hub, agent_name, session
        self.run: Run | None = None

    def feed(self, events) -> None:
        for event in events:
            kind = event[0]
            if kind == "prompt":
                if self.run:
                    self.run.finish("done")
                self.run = self.hub.new_run(event[1], self.agent_name, os.path.basename(self.session))
                continue
            if self.run is None:
                self.run = self.hub.new_run("(session already in progress)", self.agent_name, os.path.basename(self.session))
            tree = self.run.tree
            if kind == "thinking":
                tree.thinking(event[1])
            elif kind == "action":
                tree.action(event[1], event[2])
            elif kind == "say":
                tree.say(event[1])
            elif kind == "answer":
                tree.answer(event[1])
                tree.end_thought()
            self.hub.announce(self.run)


def watch(hub: Hub, agent_id: str, path: str | None = None, history: int = 3) -> str:
    agent = AGENTS[agent_id]
    if not path:
        found = sessions(agent, 1)
        if not found:
            raise FileNotFoundError(f"No {agent.name} sessions found ({agent.pattern})")
        path = found[0]
    key = f"{agent_id}:{path}"
    if key in hub.watching:
        return path
    stop = threading.Event()
    hub.watching[key] = stop
    feed = AgentFeed(hub, agent.name, path)

    # Show the last few turns of the session first, then follow it live.
    events = read_events(agent, path)
    prompts = [i for i, e in enumerate(events) if e[0] == "prompt"]
    start = prompts[-history] if len(prompts) >= history else 0
    feed.feed(events[start:])

    def work():
        for batch in follow(agent, path, stop=stop.is_set, from_start=False):
            feed.feed(batch)

    threading.Thread(target=work, daemon=True).start()
    return path


# HTTP =================================================================================================================

def ui_html() -> str:
    return resources.files("thoughtmap").joinpath("ui.html").read_text(encoding="utf-8")


def export_html(run: Run) -> str:
    payload = {"run": run.info(), "ops": run.tree.ops, "version": __version__}
    data = json.dumps(payload, ensure_ascii=False).replace("</", "<\\/")
    return ui_html().replace("/*__EXPORT__*/null", data, 1)


class Handler(BaseHTTPRequestHandler):
    hub: Hub = None  # set by serve()
    server_version = "thoughtmap/" + __version__

    def log_message(self, *args):  # quiet
        pass

    def _send(self, code: int, body: str | bytes, ctype: str = "application/json", extra: dict | None = None):
        data = body.encode("utf-8") if isinstance(body, str) else body
        self.send_response(code)
        self.send_header("Content-Type", ctype + ("; charset=utf-8" if "charset" not in ctype else ""))
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(data)

    def _json(self, obj, code: int = 200):
        self._send(code, json.dumps(obj, ensure_ascii=False))

    def _foreign(self) -> bool:
        """True for a request another web site made the browser send. The server can read agent transcripts and spend
        API credit, so a page the user merely visits must not reach it, directly or through DNS rebinding."""
        host = self.headers.get("Host", "")
        origin = self.headers.get("Origin")
        if origin and urlsplit(origin).netloc.lower() != host.lower():
            return True
        # Bound to loopback, only local names are genuine. With --host the user chose to serve other machines.
        return _is_loopback(self.server.server_address[0]) and not _is_loopback(urlsplit("//" + host).hostname or "")

    def do_GET(self):
        if self._foreign():
            return self._json({"error": "request from another site refused"}, 403)
        url = urlparse(self.path)
        hub = self.hub
        if url.path == "/":
            return self._send(200, ui_html(), "text/html")
        if url.path == "/api/state":
            return self._json({"version": __version__, "runs": [r.info() for r in hub.runs.values()]})
        if url.path.startswith("/api/run/"):
            run = hub.runs.get(_int(url.path.rsplit("/", 1)[-1]))
            return self._json({"run": run.info(), "ops": run.tree.ops}) if run else self._json({"error": "no such run"}, 404)
        if url.path == "/api/providers":
            # Availability checks probe local ports; run them side by side so a closed port costs once, not per provider.
            from concurrent.futures import ThreadPoolExecutor
            with ThreadPoolExecutor(len(PROVIDERS)) as pool:
                checks = dict(zip(PROVIDERS, pool.map(lambda p: p.available(), PROVIDERS.values())))
            return self._json([{"id": p.id, "name": p.name, "summary_only": p.summary_only, "default_model": p.default_model,
                                "unavailable": checks[p.id]} for p in PROVIDERS.values()])
        if url.path == "/api/models":
            p = PROVIDERS.get(parse_qs(url.query).get("provider", [""])[0])
            return self._json(p.models() if p else [])
        if url.path == "/api/agents":
            return self._json([{"id": a.id, "name": a.name,
                                "sessions": [{"path": s, "name": os.path.basename(s), "mtime": os.path.getmtime(s)}
                                             for s in sessions(a, 8)]} for a in AGENTS.values()])
        if url.path.startswith("/export/"):
            name = url.path.rsplit("/", 1)[-1]
            run = hub.runs.get(_int(name.split(".")[0]))
            if not run:
                return self._json({"error": "no such run"}, 404)
            disp = {"Content-Disposition": f'attachment; filename="thoughtmap-{run.id}.{name.rsplit(".", 1)[-1]}"'}
            if name.endswith(".json"):
                return self._send(200, json.dumps({"run": run.info(), "ops": run.tree.ops}, ensure_ascii=False, indent=1),
                                  "application/json", disp)
            return self._send(200, export_html(run), "text/html", disp)
        if url.path == "/events":
            return self._events()
        self._json({"error": "not found"}, 404)

    def do_POST(self):
        if self._foreign():
            return self._json({"error": "request from another site refused"}, 403)
        url = urlparse(self.path)
        try:
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
        except ValueError:
            return self._json({"error": "bad json"}, 400)
        if url.path == "/api/ask":
            if body.get("provider") not in PROVIDERS or not str(body.get("prompt", "")).strip():
                return self._json({"error": "provider and prompt are required"}, 400)
            run = ask(self.hub, body["provider"], str(body.get("model", "")).strip(), body["prompt"].strip())
            return self._json(run.info())
        if url.path == "/api/watch":
            if body.get("agent") not in AGENTS:
                return self._json({"error": "unknown agent"}, 400)
            path = body.get("path") or None
            if path and os.path.abspath(path) not in {os.path.abspath(s) for s in sessions(AGENTS[body["agent"]], 200)}:
                return self._json({"error": "not a session file of that agent"}, 400)
            try:
                return self._json({"path": watch(self.hub, body["agent"], path)})
            except FileNotFoundError as e:
                return self._json({"error": str(e)}, 404)
        self._json({"error": "not found"}, 404)

    def _events(self):
        q = self.hub.subscribe()
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        try:
            self.wfile.write(b": connected\n\n")
            self.wfile.flush()
            while True:
                try:
                    data = q.get(timeout=15)
                    self.wfile.write(f"data: {data}\n\n".encode("utf-8"))
                except queue.Empty:
                    self.wfile.write(b": ping\n\n")
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
            pass
        finally:
            self.hub.unsubscribe(q)


def _is_loopback(host: str) -> bool:
    if host.lower() == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _int(s: str) -> int:
    try:
        return int(s)
    except ValueError:
        return -1


def serve(host: str = "127.0.0.1", port: int = 7878, hub: Hub | None = None) -> tuple[ThreadingHTTPServer, Hub]:
    hub = hub or Hub()
    handler = type("BoundHandler", (Handler,), {"hub": hub})
    httpd = ThreadingHTTPServer((host, port), handler)
    httpd.daemon_threads = True
    return httpd, hub
