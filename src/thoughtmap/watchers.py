"""Watchers read the transcripts that coding agents write to disk and turn them into thought trees.

Each agent keeps a log of its sessions. A watcher parses records into events:

    ("prompt", text)            a new user request: starts a new tree
    ("thinking", text)          reasoning text (or a reasoning summary)
    ("action", label, detail)   a tool call
    ("say", text)               narration between tool calls
    ("answer", text)            the final reply of a turn

How much reasoning a log holds depends on the agent: Claude Code stores thinking text when the model returned a
summary of it, Codex stores reasoning summaries only when `model_reasoning_summary` is enabled (the rest is
encrypted), and Gemini CLI stores thought subjects and descriptions. Tool calls and narration are always there.
"""
from __future__ import annotations

import glob
import json
import os
import time
from dataclasses import dataclass
from typing import Callable, Iterable, Iterator

Event = tuple


def _short(value, limit: int = 140) -> str:
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
    text = " ".join(text.split())
    return text if len(text) <= limit else text[:limit - 1] + "…"


def _tool_detail(args) -> str:
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except ValueError:
            return _short(args)
    if isinstance(args, dict):
        for key in ("command", "cmd", "file_path", "path", "pattern", "query", "url", "description", "prompt"):
            if args.get(key):
                return _short(args[key])
    return _short(args) if args else ""


def _tool_name(name: str | None) -> str:
    """mcp__server__tool -> tool (server)."""
    name = name or "tool"
    if name.startswith("mcp__") and name.count("__") >= 2:
        _, server, tool = name.split("__", 2)
        return f"{tool} ({server})"
    return name


def _is_injected(text: str) -> bool:
    """Context the harness adds to a user turn (reminders, environment blocks, command output)."""
    t = text.lstrip()
    return not t or t.startswith(("<", "Caveat:", "# AGENTS.md", "[Request interrupted"))


# Claude Code: ~/.claude/projects/<project>/<session>.jsonl ===========================================================

def claude_code_events(records: Iterable[dict], include_subagents: bool = False) -> Iterator[Event]:
    for rec in records:
        if rec.get("isSidechain") and not include_subagents:
            continue
        msg = rec.get("message") or {}
        content = msg.get("content")
        if rec.get("type") == "user":
            if rec.get("isMeta"):
                continue
            if isinstance(content, str):
                texts = [content]
            elif isinstance(content, list):
                texts = [b.get("text", "") for b in content if isinstance(b, dict) and b.get("type") == "text"]
            else:
                texts = []
            prompt = "\n".join(t for t in texts if not _is_injected(t)).strip()
            if prompt:
                yield ("prompt", prompt)
        elif rec.get("type") == "assistant" and isinstance(content, list):
            final = msg.get("stop_reason") == "end_turn"
            for block in content:
                if not isinstance(block, dict):
                    continue
                kind = block.get("type")
                if kind == "thinking" and block.get("thinking"):
                    yield ("thinking", block["thinking"] + "\n\n")
                elif kind == "text" and block.get("text", "").strip():
                    yield ("answer" if final else "say", block["text"])
                elif kind in ("tool_use", "server_tool_use"):
                    yield ("action", _tool_name(block.get("name")), _tool_detail(block.get("input")))


# Codex: ~/.codex/sessions/YYYY/MM/DD/rollout-*.jsonl ==================================================================

def codex_events(records: Iterable[dict]) -> Iterator[Event]:
    for rec in records:
        if rec.get("type") != "response_item":
            continue
        p = rec.get("payload") or {}
        kind = p.get("type")
        if kind == "message":
            texts = [c.get("text", "") for c in p.get("content", []) if isinstance(c, dict)]
            if p.get("role") == "user":
                prompt = "\n".join(t for t in texts if not _is_injected(t)).strip()
                if prompt:
                    yield ("prompt", prompt)
            elif p.get("role") == "assistant":
                text = "".join(texts)
                if text.strip():
                    yield ("answer" if p.get("phase") == "final_answer" else "say", text)
        elif kind == "reasoning":
            for part in p.get("summary") or []:
                if isinstance(part, dict) and part.get("text"):
                    yield ("thinking", part["text"] + "\n\n")
        elif kind in ("function_call", "custom_tool_call", "local_shell_call", "web_search_call"):
            args = p.get("arguments") or p.get("input") or p.get("action")
            yield ("action", _tool_name(p.get("name") or kind.replace("_call", "")), _tool_detail(args))


# Gemini CLI: ~/.gemini/tmp/<project>/chats/session-*.json ============================================================

def gemini_cli_events(messages: Iterable[dict]) -> Iterator[Event]:
    for m in messages:
        kind = m.get("type")
        if kind == "user":
            text = m.get("content")
            if isinstance(text, list):
                text = " ".join(p.get("text", "") for p in text if isinstance(p, dict))
            if isinstance(text, str) and not _is_injected(text):
                yield ("prompt", text)
        elif kind in ("gemini", "model"):
            for thought in m.get("thoughts") or []:
                subject, desc = thought.get("subject", ""), thought.get("description", "")
                text = f"{subject}: {desc}" if subject and desc else (subject or desc)
                if text:
                    yield ("thinking", text.strip() + "\n\n")
            calls = m.get("toolCalls") or []
            for call in calls:
                yield ("action", _tool_name(call.get("name")), _tool_detail(call.get("args")))
            content = m.get("content")
            if isinstance(content, str) and content.strip():
                yield ("say" if calls else "answer", content)


# Discovery and tailing ================================================================================================

@dataclass
class Agent:
    id: str
    name: str
    pattern: str            # glob for its session files
    kind: str               # "jsonl" or "json"
    parse: Callable


def _home(*parts: str) -> str:
    return os.path.join(os.path.expanduser("~"), *parts)


AGENTS: dict[str, Agent] = {a.id: a for a in [
    Agent("claude-code", "Claude Code", _home(".claude", "projects", "*", "*.jsonl"), "jsonl", claude_code_events),
    Agent("codex", "Codex", _home(".codex", "sessions", "**", "rollout-*.jsonl"), "jsonl", codex_events),
    Agent("gemini-cli", "Gemini CLI", _home(".gemini", "tmp", "*", "chats", "*.json"), "json", gemini_cli_events),
]}


def sessions(agent: Agent, limit: int = 20) -> list[str]:
    files = glob.glob(agent.pattern, recursive=True)
    files.sort(key=lambda f: os.path.getmtime(f), reverse=True)
    return files[:limit]


def _read_jsonl(path: str, offset: int) -> tuple[list[dict], int]:
    records = []
    with open(path, "rb") as f:
        f.seek(offset)
        data = f.read()
    # Only consume complete lines; the agent may be mid-write.
    end = data.rfind(b"\n") + 1
    for line in data[:end].splitlines():
        try:
            records.append(json.loads(line))
        except ValueError:
            continue
    return records, offset + end


def _read_json_messages(path: str) -> list[dict]:
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, ValueError):
        return []
    return data.get("messages", []) if isinstance(data, dict) else data if isinstance(data, list) else []


def read_events(agent: Agent, path: str) -> list[Event]:
    if agent.kind == "jsonl":
        records, _ = _read_jsonl(path, 0)
        return list(agent.parse(records))
    return list(agent.parse(_read_json_messages(path)))


def follow(agent: Agent, path: str, interval: float = 0.5, stop: Callable[[], bool] = lambda: False,
           from_start: bool = True) -> Iterator[list[Event]]:
    """Yields new events as the agent appends to its session file."""
    offset, seen = 0, 0
    if not from_start:
        if agent.kind == "jsonl":
            offset = os.path.getsize(path)
        else:
            seen = len(_read_json_messages(path))
    while not stop():
        if agent.kind == "jsonl":
            records, offset = _read_jsonl(path, offset)
            events = list(agent.parse(records))
        else:
            # Gemini CLI rewrites the whole file; take the messages added since the last read.
            messages = _read_json_messages(path)
            events = list(agent.parse(messages[seen:]))
            seen = max(seen, len(messages))
        if events:
            yield events
        time.sleep(interval)
