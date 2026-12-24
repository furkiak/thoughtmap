# thoughtmap

[![ci](https://github.com/furkiak/thoughtmap/actions/workflows/ci.yml/badge.svg)](https://github.com/furkiak/thoughtmap/actions/workflows/ci.yml)

**Watch a reasoning model think, as a live tree.**

Reasoning models write their thinking as one long wall of text. The text has structure, though: they make a plan,
try something, say *"wait, that's wrong"*, go back, try another way, check the result and conclude. thoughtmap
reads the thinking as it streams and draws that structure while it happens. Wrong turns show up as abandoned
branches, backtracks as red dashed edges, and alternative approaches as new branches.

[![A reasoning trace drawn as a tree: a wrong turn fades out, the model backtracks, tries an alternative, checks it and answers](https://raw.githubusercontent.com/furkiak/thoughtmap/main/docs/demo.gif)](https://furkiak.github.io/thoughtmap/demo.html)

**[Live demo](https://furkiak.github.io/thoughtmap/demo.html)** (a standalone replay, no install)

```
pip install thoughtmap
thoughtmap demo
```

It works with the models you already run, and with the agents you already use:

| Source | What you see | Setup |
|---|---|---|
| **Ollama** (Qwen3, DeepSeek-R1, gpt-oss, Magistral, ...) | raw reasoning | running Ollama |
| **LM Studio, llama.cpp, vLLM, OpenRouter, DeepSeek API** | raw reasoning (`reasoning_content`, or `<think>` tags) | `THOUGHTMAP_OPENAI_BASE_URL` |
| **Anthropic Claude** | reasoning summary | `pip install 'thoughtmap[claude]'`, then `ant auth login` or `ANTHROPIC_API_KEY` |
| **OpenAI** (GPT-5, o-series) | reasoning summary | `OPENAI_API_KEY` |
| **Google Gemini** | thought summary | `GEMINI_API_KEY` |
| **Claude Code** sessions | thinking, tool calls, narration | nothing, reads `~/.claude/projects` |
| **Codex** sessions | reasoning summaries, tool calls, narration | nothing, reads `~/.codex/sessions` |
| **Gemini CLI** sessions | thoughts, tool calls | nothing, reads `~/.gemini/tmp` |

Zero dependencies (the Claude provider uses the official Anthropic SDK, an optional extra). Everything runs
locally: one Python process serves a single-page UI on `127.0.0.1`.

## Use it

```bash
thoughtmap                                   # open the UI, then pick a provider or an agent session
thoughtmap ask "Is 1001 prime?" -m qwen3:8b  # ask Ollama and watch it think (no -m: a model you have)
thoughtmap ask "..." -p claude -m claude-opus-5-5
thoughtmap ask "..." -p openai-compatible -m deepseek-r1-distill-qwen-7b   # LM Studio on :1234
thoughtmap watch claude-code                 # follow your latest Claude Code session live
thoughtmap watch codex
thoughtmap providers                         # what is set up on this machine
```

No browser? `--text` prints the tree in the terminal (`--json` prints the raw operations):

```
$ thoughtmap ask --text -p demo "How many times does the digit 1 appear when you write out every whole number from 1 to 100?"
[PLAN] Okay, the user wants the number of times the digit 1 is written, not the number of numbers that contain a 1. L...
[step] Ones place first. From 1 to 99, a 1 sits in the ones place in 1, 11, 21, 31, 41, 51, 61, 71, 81 and 91. That i...
[step] Tens place: 10 through 19 each start with a 1. That is another 10.
[step] So far 10 + 10 = 20, but 11 appears in both lists, so I should subtract it once. That gives 19, plus the 1 in ... (abandoned)
  [BACK] Wait, that's wrong. I am counting digits, not numbers. 11 has two 1s, and the two lists count each of them onc...
  [step] So 1 to 99 gives 20 ones, and 100 adds one more: 21.
  [ALT ] Alternatively, I can count by position over 00 to 99 as two-digit strings. Each position runs through 0 to 9 e...
  [CHK ] Let me verify with a quick tally by decade: 1-9 has one (1). 10-19 has 11 (ten tens-place ones plus 11's secon...
  [CHK ] Hmm, actually let me recount 10-19 to be sure: 10, 11, 12, 13, 14, 15, 16, 17, 18, 19 is ten numbers with a le...
  [DONE] Therefore the answer is 21.
  [ANS ] The digit **1** is written **21 times**. - Ones place (1, 11, 21, ..., 91): 10 - Tens place (10-19): 10 - The ...

10 steps, 1 backtracks, 1 alternatives, 2 checks, 4.05s
```

In the UI, click any node to read it in full, **Replay** a run from the start, and **Export** it as one
self-contained HTML file you can send to anyone. The [live demo](https://furkiak.github.io/thoughtmap/demo.html) is
such a file.

`thoughtmap tree claude-code --turns 3` prints the last turns of an agent session the same way.

## How the tree is built

The thinking is cut into steps at sentence and paragraph boundaries, and each step is classified by how it opens:

| Kind | Opens with (examples) | Where it goes |
|---|---|---|
| plan | "The user wants", "Let me break this down", "First," | continues the line |
| backtrack | "Wait, that's wrong", "No,", "Actually,", "Hmm, wait", "Bekle" | **branches off the step it corrects**, which is marked abandoned |
| alternative | "Alternatively", "Another approach", "What if" | **new branch from the plan** |
| check | "Let me verify", "Double-check", "...to be sure" | continues the line |
| conclusion | "So the answer is", "Therefore", "In conclusion" | continues the line |

"Wait, let me check that" is a check, not a backtrack: an interjection followed by a check stays a check. Only an
explicit correction abandons a step. Turkish markers work too ("bekle", "aslında", "kontrol edeyim", "sonuç olarak").

It is a heuristic. It reads cues the models themselves write, so it is right far more often than not, and it never
needs a second model to label the text. The same text gives the same tree however it is chunked by the stream; the
tests check that.

## What you actually see from each model

Be clear about this, because it matters:

- **Open models** (through Ollama, LM Studio, llama.cpp, vLLM) stream their **raw** chain of thought. This is
  thoughtmap at its best.
- **Claude, OpenAI and Gemini** never expose the raw chain of thought. They stream a **summary** of it, written as
  the model thinks. thoughtmap maps the summary, and the UI says so.
- **Agent transcripts** always hold the tool calls and the narration between them, so you see what the agent *did*
  as a tree even when the reasoning text is missing. Claude Code saves thinking text when the model returned a
  summary; Codex keeps its reasoning encrypted and saves summaries only when `model_reasoning_summary` is set in
  `~/.codex/config.toml` (for example `model_reasoning_summary = "detailed"`).

## Configuration

| Variable | Default | |
|---|---|---|
| `OLLAMA_HOST` | `http://127.0.0.1:11434` | Ollama server; `0.0.0.0` and a missing port work as they do in Ollama |
| `THOUGHTMAP_OPENAI_BASE_URL` | `http://127.0.0.1:1234/v1` | any OpenAI-compatible server (LM Studio's default) |
| `THOUGHTMAP_OPENAI_API_KEY` | | for hosted compatible APIs (OpenRouter, DeepSeek) |
| `ANTHROPIC_API_KEY` | | or sign in once with `ant auth login` |
| `OPENAI_API_KEY`, `OPENAI_BASE_URL` | | OpenAI Responses API |
| `GEMINI_API_KEY` | | Gemini API |

Keys are read from the environment only, never stored, and only sent to their own provider. Cloud providers cost
money per request, so the UI never picks one by default. The local server refuses requests made by other web sites.

For Claude, thoughtmap streams with adaptive thinking and `display: "summarized"`, and turns on the server-side
refusal fallback (`fallbacks: "default"`), so a request a safety classifier declines is retried on a fallback model
inside the same call.

## Development

```bash
git clone https://github.com/furkiak/thoughtmap && cd thoughtmap
pip install -e .
python -m unittest discover -s tests
```

The provider tests run against fake streaming servers, so they need no keys and cost nothing.

## License

MIT
