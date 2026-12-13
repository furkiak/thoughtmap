"""Turns a stream of reasoning text into a tree of thought steps.

Reasoning models think in a line, but the line has structure: they plan, try something, say "wait", go back,
try another way, check their work and conclude. The tree records that structure as it streams in:

- a *backtrack* ("Wait, that's wrong", "No,", "Actually") revises the step before it: it branches off that step's
  parent, and the revised step is marked abandoned (only explicit corrections abandon anything);
- an *alternative* ("Alternatively", "Another approach") starts a new branch from the last plan;
- a *verify* step ("Let me check") and a *conclusion* ("So the answer is") continue the current line.

The tree emits small JSON operations that the browser (or a replay file) applies in order.
"""
from __future__ import annotations

import re
import time
from dataclasses import dataclass, field

KINDS = ("prompt", "plan", "step", "backtrack", "alternative", "verify", "conclude", "action", "say", "answer")

_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("backtrack", re.compile(
        r"^(?:but\s+)?(?:wait|hmm+|hold on|actually|no[,.!]|nope|oops|oh,? (?:wait|no)|on second thought|"
        r"that(?:'s| is) (?:not|wrong|incorrect)|this (?:is|isn't|doesn't) (?:wrong|right|work)|i made (?:a|an) (?:mistake|error)|"
        r"let me (?:reconsider|re-?think|re-?examine|redo|recount|re-?read)|scratch that|that doesn't|that can't|"
        r"bekle|dur(?:\s|,)|hmm|aslında|hayır|yanlış|pardon)", re.I)),
    ("alternative", re.compile(
        r"^(?:alternatively|another (?:approach|way|option|idea|possibility)|or maybe|or perhaps|instead[,]|what if|"
        r"let(?:'s| me) try (?:a |another |something )?(?:different|another|again)|a different (?:approach|way)|"
        r"maybe (?:i|we) (?:should|could) (?:instead|try)|alternatif olarak|başka bir (?:yol|yöntem)|ya da)", re.I)),
    ("verify", re.compile(
        r"^(?:let me (?:check|verify|double[- ]check|confirm|test|make sure|validate)|let's (?:check|verify|double[- ]check|test)|"
        r"(?:to )?(?:verify|double[- ]check|sanity[- ]check)|checking|check:|quick check|kontrol (?:edeyim|edelim)|doğrula)", re.I)),
    ("conclude", re.compile(
        r"^(?:so,? (?:the (?:answer|result|final)|overall|in total|that means|my answer|i(?:'ll| will) go with)|therefore|thus|hence|"
        r"in conclusion|to conclude|final(?:ly)?[, ]|the (?:final )?answer is|putting (?:it|this|everything) (?:all )?together|"
        r"(?:ok(?:ay)?|alright|great|good)[,.] so (?:the|i|we)|sonuç olarak|dolayısıyla|yani cevap)", re.I)),
    ("plan", re.compile(
        r"^(?:first[,]|to (?:start|begin)|let me (?:start|begin|think|break|figure|work|understand|outline|plan)|"
        r"let's (?:start|begin|think|break|figure|work)|the user (?:wants|is asking|asked|needs)|i need to|we need to|"
        r"my plan|plan:|step 1|the (?:task|question|problem) (?:is|asks)|okay,? (?:so )?the user|önce|kullanıcı)", re.I)),
]

# A sentence ends at . ! ? (or a closing quote/paren after them) followed by whitespace.
_SENTENCE_END = re.compile(r"(?<=[.!?])[\"')\]]*\s+")
_STRONG_START = ("backtrack", "alternative", "verify", "conclude")
_MAX_STEP_CHARS = 420
_CLASSIFY_CHARS = 160  # classify once the first sentence is complete, or after this many characters


_INTERJECTION = re.compile(r"^(?:but\s+)?(?:(?:wait|hmm+|hold on|okay|ok|alright|oh|actually|bekle|dur|tamam)[,.!]?\s+)+", re.I)
_REASSURE = re.compile(r"\b(?:to be sure|to make sure|just to (?:check|confirm|be safe)|sanity|emin olmak için)\b", re.I)
_WRONG = re.compile(r"\b(?:wrong|mistake|incorrect|error|not right|doesn't (?:work|match)|yanlış|hata)\b", re.I)


def classify(text: str) -> str:
    head = text.lstrip(" \t\n-#>•0123456789.)").strip()
    head = re.split(r"(?<=[.!?:])\s|\n", head, maxsplit=1)[0][:120]  # first sentence only
    if head.startswith("*"):
        return "step"  # "**Wait**" in markdown is prose, not the model changing its mind
    # "Wait, let me check" is a check prompted by doubt, not yet a change of mind.
    rest = _INTERJECTION.sub("", head, count=1)
    if _REASSURE.search(head) and not _WRONG.search(head):
        return "verify"  # "let me recount to be sure" re-checks; it does not reject the step before it
    if rest != head:
        for kind in ("verify", "alternative", "conclude"):
            if dict(_PATTERNS)[kind].match(rest):
                return kind
    for kind, pattern in _PATTERNS:
        if pattern.match(head):
            return kind
    return "step"


@dataclass
class Node:
    id: int
    parent: int | None
    kind: str
    text: str = ""
    t: float = 0.0
    abandoned: bool = False
    lane: int = 0
    label: str | None = None

    def as_dict(self) -> dict:
        d = {"id": self.id, "parent": self.parent, "kind": self.kind, "text": self.text, "t": round(self.t, 3),
             "abandoned": self.abandoned}
        if self.label:
            d["label"] = self.label
        return d


@dataclass
class ThoughtTree:
    """Builds the tree incrementally; every change is appended to ``ops`` (and passed to ``emit``)."""

    prompt: str = ""
    emit: object = None  # callable(op: dict) | None
    clock: object = time.monotonic
    nodes: dict[int, Node] = field(default_factory=dict)
    ops: list[dict] = field(default_factory=list)

    def __post_init__(self):
        self._t0 = self.clock()
        self._next_id = 0
        self._buffer = ""          # thinking text not yet assigned to a node
        self._open: Node | None = None   # node still receiving text
        self._cur: int | None = None     # tip of the current line of thought
        self._plan: int | None = None    # last plan node: alternatives branch from here
        self._answer: Node | None = None
        self.root = self._add(None, "prompt", self.prompt)
        self._cur = self.root.id

    # Public API ======================================================================================================

    def thinking(self, text: str) -> None:
        """Feed a chunk of streamed reasoning text."""
        if not text:
            return
        self._buffer += text
        self._drain(final=False)

    def end_thought(self) -> None:
        """The current block of reasoning is over (a tool call or an answer follows)."""
        self._drain(final=True)
        self._close()

    def action(self, label: str, text: str = "") -> Node:
        """A tool call or other action the agent took between thoughts."""
        self.end_thought()
        node = self._add(self._cur, "action", text, label=label)
        self._cur = node.id
        return node

    def say(self, text: str) -> Node | None:
        """Visible narration between actions (an agent telling the user what it is doing)."""
        text = text.strip()
        if not text:
            return None
        self.end_thought()
        node = self._add(self._cur, "say", text)
        self._cur = node.id
        return node

    def answer(self, text: str) -> None:
        """Feed a chunk of the visible answer."""
        if not text:
            return
        if self._answer is None:
            self.end_thought()
            self._answer = self._add(self._cur, "answer", "")
        self._answer.text += text
        self._op({"op": "append", "id": self._answer.id, "text": text})

    def finish(self, **stats) -> dict:
        self.end_thought()
        summary = self.stats()
        summary.update(stats)
        self._op({"op": "done", "stats": summary})
        return summary

    def stats(self) -> dict:
        kinds = [n.kind for n in self.nodes.values()]
        thinking = [n for n in self.nodes.values() if n.kind not in ("prompt", "answer", "action", "say")]
        return {
            "steps": len(thinking),
            "backtracks": kinds.count("backtrack"),
            "alternatives": kinds.count("alternative"),
            "verifications": kinds.count("verify"),
            "actions": kinds.count("action"),
            "abandoned": sum(1 for n in self.nodes.values() if n.abandoned),
            "thinking_chars": sum(len(n.text) for n in thinking),
            "seconds": round(self.clock() - self._t0, 2),
        }

    # Segmentation ====================================================================================================

    def _drain(self, final: bool) -> None:
        while self._buffer:
            if self._open is None:
                # Wait for enough text to classify the step, unless the block is over.
                stripped = self._buffer.lstrip()
                if not stripped:
                    self._buffer = ""
                    return
                if not final and len(stripped) < _CLASSIFY_CHARS and "\n" not in stripped and not _SENTENCE_END.search(stripped):
                    return
                self._buffer = stripped
                self._start(classify(stripped))
                continue

            cut = self._boundary(final)
            if cut is None:
                # No boundary yet: everything but a possible partial marker word goes into the open node.
                keep = 0 if final else min(len(self._buffer), 24)
                chunk, self._buffer = self._buffer[:len(self._buffer) - keep], self._buffer[len(self._buffer) - keep:]
                self._append(chunk)
                return
            chunk, self._buffer = self._buffer[:cut], self._buffer[cut:]
            self._append(chunk)
            self._close()

    def _boundary(self, final: bool) -> int | None:
        """Where the open node ends inside the buffer, if it does."""
        buf = self._buffer
        para = buf.find("\n\n")
        size = len(self._open.text) if self._open else 0

        for m in _SENTENCE_END.finditer(buf):
            if para != -1 and m.start() > para:
                break
            rest = buf[m.end():]
            if not rest:
                break
            # A new sentence that opens with a strong marker starts a new step.
            if classify(rest) in _STRONG_START and size + m.end() >= 12:
                return m.end()
            if size + m.end() >= _MAX_STEP_CHARS:
                return m.end()
        if para != -1:
            return para + 2
        return len(buf) if final else None

    def _start(self, kind: str) -> None:
        parent = self._cur
        if kind == "backtrack" and self._cur is not None:
            revised = self.nodes[self._cur]
            if revised.kind not in ("prompt", "action", "say") and revised.parent is not None:
                parent = revised.parent
                self._abandon(revised.id)
        elif kind == "alternative":
            parent = self._plan if self._plan is not None else self.root.id
        node = self._add(parent, kind, "")
        self._open = node
        self._cur = node.id
        if kind == "plan" and self._plan is None:
            self._plan = node.id

    def _append(self, text: str) -> None:
        if not text or self._open is None:
            return
        self._open.text += text
        self._op({"op": "append", "id": self._open.id, "text": text})

    def _close(self) -> None:
        if self._open is not None:
            self._open.text = self._open.text.strip()
            self._op({"op": "close", "id": self._open.id})
            self._open = None

    # Tree helpers ====================================================================================================

    def _add(self, parent: int | None, kind: str, text: str, label: str | None = None) -> Node:
        node = Node(self._next_id, parent, kind, text, self.clock() - self._t0, label=label)
        self._next_id += 1
        self.nodes[node.id] = node
        self._op({"op": "node", "node": node.as_dict()})
        return node

    def _abandon(self, node_id: int) -> None:
        node = self.nodes[node_id]
        if not node.abandoned:
            node.abandoned = True
            self._op({"op": "abandon", "id": node_id})

    def _op(self, op: dict) -> None:
        self.ops.append(op)
        if self.emit:
            self.emit(op)


def replay(ops: list[dict]) -> dict[int, dict]:
    """Applies operations to plain dicts (what the browser does); used by tests and exports."""
    nodes: dict[int, dict] = {}
    for op in ops:
        kind = op["op"]
        if kind == "node":
            nodes[op["node"]["id"]] = dict(op["node"])
        elif kind == "append":
            nodes[op["id"]]["text"] += op["text"]
        elif kind == "abandon":
            nodes[op["id"]]["abandoned"] = True
        elif kind == "close":
            nodes[op["id"]]["text"] = nodes[op["id"]]["text"].strip()
    return nodes
