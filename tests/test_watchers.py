import json
import os
import tempfile
import threading
import time
import unittest
import urllib.request

from thoughtmap import watchers
from thoughtmap.server import serve
from thoughtmap.tree import ThoughtTree, replay

CLAUDE_CODE = [
    {"type": "user", "message": {"role": "user", "content": "<system-reminder>ignore me</system-reminder>"}, "isMeta": True},
    {"type": "user", "message": {"role": "user", "content": "Fix the failing test"}},
    {"type": "assistant", "message": {"content": [{"type": "thinking", "thinking": "The test fails on an off-by-one. Let me check the loop.", "signature": "x"}]}},
    {"type": "assistant", "message": {"content": [{"type": "text", "text": "Reading the loop."}]}},
    {"type": "assistant", "message": {"content": [{"type": "tool_use", "name": "Read", "input": {"file_path": "src/loop.py"}}]}},
    {"type": "user", "message": {"content": [{"type": "tool_result", "content": "for i in range(n+1):"}]}},
    {"type": "assistant", "isSidechain": True, "message": {"content": [{"type": "text", "text": "subagent chatter"}]}},
    {"type": "assistant", "message": {"content": [{"type": "thinking", "thinking": "", "signature": "x"}]}},
    {"type": "assistant", "message": {"stop_reason": "end_turn", "content": [{"type": "text", "text": "Fixed the range."}]}},
]

CODEX = [
    {"type": "session_meta", "payload": {"cwd": "/x"}},
    {"type": "response_item", "payload": {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "<environment_context>...</environment_context>"}]}},
    {"type": "response_item", "payload": {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "Add a --json flag"}]}},
    {"type": "response_item", "payload": {"type": "reasoning", "summary": [{"type": "summary_text", "text": "**Planning the flag** I need argparse."}], "encrypted_content": "..."}},
    {"type": "response_item", "payload": {"type": "reasoning", "summary": [], "encrypted_content": "..."}},
    {"type": "response_item", "payload": {"type": "function_call", "name": "shell", "arguments": json.dumps({"command": ["rg", "argparse"]})}},
    {"type": "response_item", "payload": {"type": "custom_tool_call", "name": "apply_patch", "input": "*** Begin Patch"}},
    {"type": "response_item", "payload": {"type": "message", "role": "assistant", "phase": "final_answer", "content": [{"type": "output_text", "text": "Added --json."}]}},
]

GEMINI = {"sessionId": "s", "messages": [
    {"type": "user", "content": "Why is CI red?"},
    {"type": "gemini", "content": "", "thoughts": [{"subject": "Reading the logs", "description": "The failure is in lint."}],
     "toolCalls": [{"name": "run_shell_command", "args": {"command": "npm run lint"}}]},
    {"type": "gemini", "content": "Lint fails on an unused import.", "thoughts": []},
]}


def build(events):
    tree = ThoughtTree(prompt=events[0][1])
    for e in events[1:]:
        {"thinking": lambda: tree.thinking(e[1]), "action": lambda: tree.action(e[1], e[2]),
         "say": lambda: tree.say(e[1]), "answer": lambda: tree.answer(e[1])}[e[0]]()
    tree.finish()
    return [(n["kind"], n.get("label"), n["text"]) for n in replay(tree.ops).values()]


class ParserTests(unittest.TestCase):
    def test_claude_code(self):
        events = list(watchers.claude_code_events(CLAUDE_CODE))
        self.assertEqual(events[0], ("prompt", "Fix the failing test"))
        self.assertEqual([e[0] for e in events], ["prompt", "thinking", "say", "action", "answer"])
        self.assertEqual(events[3], ("action", "Read", "src/loop.py"))
        nodes = build(events)
        self.assertEqual([n[0] for n in nodes], ["prompt", "step", "verify", "say", "action", "answer"])

    def test_codex(self):
        events = list(watchers.codex_events(CODEX))
        self.assertEqual(events[0], ("prompt", "Add a --json flag"))
        self.assertEqual(events[1][0], "thinking")
        self.assertEqual(events[2], ("action", "shell", '["rg", "argparse"]'))
        self.assertEqual(events[3], ("action", "apply_patch", "*** Begin Patch"))
        self.assertEqual(events[4], ("answer", "Added --json."))

    def test_gemini_cli(self):
        events = list(watchers.gemini_cli_events(GEMINI["messages"]))
        self.assertEqual(events, [("prompt", "Why is CI red?"),
                                  ("thinking", "Reading the logs: The failure is in lint.\n\n"),
                                  ("action", "run_shell_command", "npm run lint"),
                                  ("answer", "Lint fails on an unused import.")])

    def test_follow_jsonl_reads_only_complete_lines(self):
        agent = watchers.AGENTS["claude-code"]
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "s.jsonl")
            with open(path, "w", encoding="utf-8") as f:
                f.write(json.dumps(CLAUDE_CODE[1]) + "\n")
            stop = threading.Event()
            batches = []

            def run():
                for b in watchers.follow(agent, path, interval=0.05, stop=stop.is_set, from_start=True):
                    batches.append(b)

            t = threading.Thread(target=run, daemon=True)
            t.start()
            time.sleep(0.2)
            with open(path, "a", encoding="utf-8") as f:
                line = json.dumps(CLAUDE_CODE[4])
                f.write(line[:20])          # a half-written record must wait
                f.flush()
                time.sleep(0.2)
                f.write(line[20:] + "\n")
            time.sleep(0.3)
            stop.set()
            t.join(1)
        flat = [e for b in batches for e in b]
        self.assertEqual(flat, [("prompt", "Fix the failing test"), ("action", "Read", "src/loop.py")])


class ServerTests(unittest.TestCase):
    def test_ask_demo_end_to_end(self):
        httpd, hub = serve("127.0.0.1", 0)
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        base = f"http://127.0.0.1:{httpd.server_address[1]}"
        try:
            html = urllib.request.urlopen(base + "/").read().decode()
            self.assertIn("thoughtmap", html)
            req = urllib.request.Request(base + "/api/ask", method="POST", headers={"Content-Type": "application/json"},
                                         data=json.dumps({"provider": "demo", "model": "demo", "prompt": "q"}).encode())
            run = json.load(urllib.request.urlopen(req))
            for _ in range(200):
                state = json.load(urllib.request.urlopen(f"{base}/api/run/{run['id']}"))
                if state["run"]["status"] != "running":
                    break
                time.sleep(0.05)
            self.assertEqual(state["run"]["status"], "done")
            kinds = [o["node"]["kind"] for o in state["ops"] if o["op"] == "node"]
            self.assertIn("backtrack", kinds)
            self.assertEqual(kinds[-1], "answer")
            export = urllib.request.urlopen(f"{base}/export/{run['id']}.html").read().decode()
            self.assertNotIn("/*__EXPORT__*/null", export)
            self.assertIn('"ops"', export)
            bad = urllib.request.Request(base + "/api/watch", method="POST", headers={"Content-Type": "application/json"},
                                         data=json.dumps({"agent": "claude-code", "path": __file__}).encode())
            with self.assertRaises(urllib.error.HTTPError) as err:
                urllib.request.urlopen(bad)
            self.assertEqual(err.exception.code, 400)  # only the agent's own session files can be opened
        finally:
            httpd.shutdown()
            httpd.server_close()


if __name__ == "__main__":
    unittest.main()
