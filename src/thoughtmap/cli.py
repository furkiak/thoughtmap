"""Command line: `thoughtmap` opens the live UI; `ask`, `watch` and `demo` start it with something to show."""
from __future__ import annotations

import argparse
import json
import sys
import threading
import webbrowser

from . import __version__
from .providers import PROVIDERS, ProviderError
from .server import ask, serve, watch
from .tree import ThoughtTree
from .watchers import AGENTS, read_events, sessions

MARK = {"plan": "PLAN", "step": "step", "backtrack": "BACK", "alternative": "ALT ", "verify": "CHK ", "conclude": "DONE",
        "action": "TOOL", "say": "say ", "answer": "ANS "}


def _serve(args, start=None) -> int:
    try:
        httpd, hub = serve(args.host, args.port)
    except OSError as e:
        print(f"thoughtmap: cannot listen on {args.host}:{args.port} ({e}). Try --port.", file=sys.stderr)
        return 1
    url = f"http://{args.host}:{httpd.server_address[1]}/"
    print(f"thoughtmap {__version__} running at {url}  (Ctrl+C to stop)")
    if start:
        start(hub)
    if not args.no_browser:
        threading.Timer(0.4, lambda: webbrowser.open(url)).start()
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print()
    return 0


def _print_tree(tree: ThoughtTree) -> None:
    # Indent only where the line of thought branches, so a long chain stays flat.
    children: dict = {}
    for n in tree.nodes.values():
        children.setdefault(n.parent, []).append(n.id)
    depth = {}
    for n in tree.nodes.values():
        if n.parent is None:
            depth[n.id] = 0
            continue
        siblings = children[n.parent]
        depth[n.id] = depth[n.parent] + (1 if len(siblings) > 1 and n.id != siblings[0] else 0)
        if n.kind == "prompt":
            continue
        text = " ".join(n.text.split())
        label = f"{n.label}: " if n.label else ""
        dead = " (abandoned)" if n.abandoned else ""
        print(f"{'  ' * depth[n.id]}[{MARK.get(n.kind, n.kind)}] {label}{text[:110]}{'...' if len(text) > 110 else ''}{dead}")


def _ask_text(args) -> int:
    """`ask --text`: no browser, print the tree (or its JSON ops) when the model is done."""
    provider = PROVIDERS[args.provider]
    model = provider.pick_model(args.model)
    if not args.model:
        print(f"thoughtmap: using {model or provider.name}", file=sys.stderr)
    tree = ThoughtTree(prompt=args.prompt)
    try:
        for kind, text in provider.stream(model, args.prompt):
            (tree.thinking if kind == "thinking" else tree.answer)(text)
            if kind == "thinking" and not args.json:
                print(".", end="", flush=True, file=sys.stderr)
    except ProviderError as e:
        print(f"\nthoughtmap: {e}", file=sys.stderr)
        return 1
    stats = tree.finish()
    print(file=sys.stderr)
    if args.json:
        print(json.dumps({"prompt": args.prompt, "ops": tree.ops}, ensure_ascii=False))
    else:
        _print_tree(tree)
        print(f"\n{stats['steps']} steps, {stats['backtracks']} backtracks, {stats['alternatives']} alternatives, "
              f"{stats['verifications']} checks, {stats['seconds']}s")
    return 0


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8" if not stream.isatty() else stream.encoding, errors="replace")
    parser = argparse.ArgumentParser(prog="thoughtmap", description="Watch a reasoning model think, as a live tree.")
    parser.add_argument("--version", action="version", version=f"thoughtmap {__version__}")
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--host", default="127.0.0.1")
    common.add_argument("--port", type=int, default=7878)
    common.add_argument("--no-browser", action="store_true", help="do not open a browser tab")
    sub = parser.add_subparsers(dest="cmd")

    sub.add_parser("ui", parents=[common], help="open the live UI (the default)")

    p = sub.add_parser("ask", parents=[common], help="ask a model and watch it think")
    p.add_argument("prompt")
    p.add_argument("-p", "--provider", default="ollama", choices=sorted(PROVIDERS))
    p.add_argument("-m", "--model", default="")
    p.add_argument("--text", action="store_true", help="print the tree in the terminal instead of the browser")
    p.add_argument("--json", action="store_true", help="with --text: print the tree operations as JSON")

    p = sub.add_parser("watch", parents=[common], help="follow a coding agent's session live")
    p.add_argument("agent", choices=sorted(AGENTS))
    p.add_argument("session", nargs="?", help="session file (default: the most recent one)")

    p = sub.add_parser("sessions", help="list recent agent sessions thoughtmap can read")
    p.add_argument("agent", nargs="?", choices=sorted(AGENTS))

    p = sub.add_parser("tree", help="print the tree of an agent session in the terminal")
    p.add_argument("agent", choices=sorted(AGENTS))
    p.add_argument("session", nargs="?")
    p.add_argument("--turns", type=int, default=1, help="how many recent turns to print")

    sub.add_parser("demo", parents=[common], help="replay a bundled reasoning trace (no model needed)")
    sub.add_parser("providers", help="show which providers are set up")

    argv = sys.argv[1:] if argv is None else argv
    if not argv or (argv[0].startswith("-") and argv[0] not in ("-h", "--help", "--version")):
        argv = ["ui", *argv]  # `thoughtmap --port 8000` opens the UI too
    args = parser.parse_args(argv)
    cmd = args.cmd
    if cmd == "ui":
        return _serve(args)
    if cmd == "ask":
        if args.text or args.json:
            return _ask_text(args)
        return _serve(args, lambda hub: ask(hub, args.provider, args.model, args.prompt))
    if cmd == "demo":
        from .demo import DEMO_PROMPT
        return _serve(args, lambda hub: ask(hub, "demo", "demo", DEMO_PROMPT))
    if cmd == "watch":
        def start(hub):
            try:
                print("watching", watch(hub, args.agent, args.session))
            except FileNotFoundError as e:
                print(f"thoughtmap: {e}", file=sys.stderr)
        return _serve(args, start)
    if cmd == "sessions":
        for agent in ([AGENTS[args.agent]] if args.agent else AGENTS.values()):
            found = sessions(agent, 10)
            print(f"{agent.name}: {len(found)} recent session(s)")
            for f in found:
                print("  " + f)
        return 0
    if cmd == "tree":
        agent = AGENTS[args.agent]
        path = args.session or (sessions(agent, 1) or [None])[0]
        if not path:
            print(f"thoughtmap: no {agent.name} sessions found", file=sys.stderr)
            return 1
        events = read_events(agent, path)
        prompts = [i for i, e in enumerate(events) if e[0] == "prompt"] or [0]
        for i, start in enumerate(prompts[-args.turns:]):
            end = prompts[prompts.index(start) + 1] if prompts.index(start) + 1 < len(prompts) else len(events)
            turn = events[start:end]
            title = turn[0][1] if turn and turn[0][0] == "prompt" else "(turn)"
            tree = ThoughtTree(prompt=title)
            for e in turn[1:] if turn and turn[0][0] == "prompt" else turn:
                {"thinking": lambda: tree.thinking(e[1]), "action": lambda: tree.action(e[1], e[2]),
                 "say": lambda: tree.say(e[1]), "answer": lambda: tree.answer(e[1])}[e[0]]()
            stats = tree.finish()
            print(("\n" if i else "") + "> " + " ".join(title.split())[:120])
            _print_tree(tree)
            print(f"  -- {stats['steps']} thinking steps, {stats['actions']} tool calls, {stats['backtracks']} backtracks")
        return 0
    if cmd == "providers":
        for p in PROVIDERS.values():
            state = p.available() or "ready"
            kind = "reasoning summary" if p.summary_only else "raw reasoning"
            print(f"{p.id:18} {state:52} {kind}")
        return 0
    parser.print_help()
    return 0
