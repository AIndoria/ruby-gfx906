# Ruby-Harness: pi's design next to `examples/chat.py`, and a v2 plan

Read from pi 1.2.0 as installed on the server (`@earendil-works/pi-coding-agent`: its `docs/` and `dist/`), read-only.
Nothing was built for this.

## How pi stays small but reshapeable

pi's README sums up the idea as "a minimal, extensible agent harness that you can make your own". The core ships an
agent loop, a few tools and a session store. Everything else is a **resource** that pi finds in a folder by
convention, so users reshape pi by dropping in files rather than forking it.

| Resource | What it is | Where pi finds it |
|---|---|---|
| Extensions | TypeScript modules with a default `factory(pi)`. They call `registerTool`, `registerCommand`, `registerShortcut`/`Flag`, `registerProvider`, `registerMcpServer` and renderers, and hook lifecycle events with `pi.on(...)`: `tool_call` (can block or rewrite), `tool_result`, `context` (rewrite the history sent), `before_agent_start`, `turn_end`, `session_start`/`shutdown`, … Loaded with `jiti`, so no build step. | `~/.pi/agent/extensions/`, `.pi/extensions/`, `-e file` |
| Prompt templates | Markdown files that become `/name` commands, with `$1`, `$@`, `${1:-default}` and a `description:` front matter | `prompts/*.md` |
| Skills | `SKILL.md` folders ([Agent Skills spec](https://agentskills.io/specification)). Only name and description go in the system prompt; the model reads the full file when the task calls for it. | `skills/`, `.agents/skills/` |
| Themes | JSON colour sets. The default `system` theme derives its colours from the terminal's own palette, with a contrast floor. | `themes/` |
| Context files | `AGENTS.md` / `CLAUDE.md` from the agent dir, the working dir and its parents, added to the system prompt; `SYSTEM.md` replaces it, `APPEND_SYSTEM.md` extends it | user dir, project, ancestors |
| Packages | npm or git bundles of the four resource kinds above | `pi install npm:…` |

**In core:** the agent loop (steering and follow-up queues, parallel tool calls, abort); eight built-in tools (`read`,
`bash`, `edit`, `write` on by default, plus `grep`, `find`, `ls`, `powershell`); sessions; compaction; the TUI
(fullscreen editor, footer with context use and cost, `Ctrl+O` to expand tool output, `Ctrl+T` for thinking); print,
JSON and RPC modes; an SDK; MCP; project trust.

**Left to users, on purpose:** sub-agents, plan mode, permission prompts. pi **does not ask before every tool call**: its
security page says to sandbox (a container or VM) instead, because watching the transcript is no security boundary.
Confirmation is a 10-line `tool_call` extension.

**Sessions:** an append-only JSONL file per session, each entry with an `id` and `parentId`, so the entries form a
tree. `/tree` moves within the file, `/fork` starts a new file from an earlier message, `/clone` copies the current
branch, and `pi --continue` resumes the latest session for the folder. Compaction adds a summary entry and keeps the
original entries.

**Talking to models:** one internal message format, with adapters per API (`openai-completions`, Anthropic, Google,
…). Local servers are entries in `models.json` (`baseUrl`, `api`, `apiKey` with `$ENV` or `!command`, a `models`
list). Thinking is a level (`off` … `max`), mapped per endpoint by `compat.thinkingFormat`; `qwen-chat-template`
and `chatTemplateKwargs` with `{"$var": "thinking.enabled"}` are the Ruby case, sending `enable_thinking`. Per-level
`samplingParamsByThinkingLevel` sets the sampling. Tool calls are the native OpenAI `tool_calls`. `edit` is exact
`oldText` → `newText` replacement and fails unless the match is unique.

**Config:** JSON (`settings.json`, `models.json`, `mcp.json`, `keybindings.json`, `auth.json`) in `~/.pi/agent/`, with
the same layout repeated in `.pi/` for a project. Project settings load only after a trust prompt.

## Next to chat.py today

| | pi | `examples/chat.py` |
|---|---|---|
| Size, dependencies | a Node 22 app, an npm tree | 209 lines, stdlib Python 3.8 |
| Purpose | a daily coding agent | a demo of a Ruby model's tool calling, and a template to copy |
| Tools | 8 built-in plus extensions and MCP | 5 in a `TOOLS` dict; add one with a function and a `tool(...)` line |
| Approval | none: sandbox instead | `write_file` and `run_command` ask y/N; `-p` refuses them |
| Extending | extensions, skills, templates, themes, packages | edit the file |
| Sessions | a JSONL tree, resume, fork, compaction | in memory; `/reset` |
| Context files | AGENTS.md / CLAUDE.md, SYSTEM.md | a fixed system prompt naming the folder |
| Models | providers, `/model`, router | one URL, the first model on `/v1/models` |
| Thinking | levels, mapped per API | `/think` on/off (`enable_thinking`) |
| UI | fullscreen TUI | plain streaming print, gem banner |
| Speed shown | cost and context in the footer | nothing yet |

The gap that matters for Ruby: pi is where people *work*; chat.py is where people *first see* the model. v2 should
make chat.py better at showing Ruby off, and easy to make your own the way pi is (by dropping files in a folder),
without becoming a second pi.

## Ruby-Harness v2: candidates ranked by value to Ruby users

Line counts are estimates. All stay stdlib-only and in one file, except the optional folders users add.

| # | Feature | Why it matters for Ruby | Cost | Take from pi |
|---|---|---|---|---|
| 1 | **Live speed line** after every reply: `312 tok · 94.1 tok/s · prompt 2.1K (1.8K cached) 0.31 s · MTP 1.7/cycle` | The server's last stream chunk already carries `usage` and `timings` (`predicted_per_second`, `cache_n`, `draft_accepted_per_cycle`). It is the one thing that shows what Ruby is for. Optionally a live tok/s while streaming. | ~15 lines | the footer |
| 2 | **`edit_file` with a diff**: exact `old` → `new`, refused unless `old` occurs once; the y/N prompt shows a coloured unified diff (`difflib`) | Turns the demo into something that changes code safely, and shows the model's tool precision on Ruby. | ~30 | `edit`'s unique-match rule |
| 3 | **Project context**: read `AGENTS.md` (then `CLAUDE.md`) from the folder and its parents into the system prompt; `--system FILE` to replace the prompt | One file makes the model know the project; no config format needed. | ~12 | context files |
| 4 | **A tools folder**: every `*.py` in `~/.config/ruby-chat/tools/` (and `.ruby-chat/tools/` after a one-time trust y/N) is imported; a module exposes functions with a docstring and type hints, and chat.py builds the schema (`inspect`). `safe = True` marks read-only ones. | pi-style "drop in a file" extensibility while chat.py stays a single file. It also lets Ruby ship example tools (web fetch, calculator) without bloating the core. | ~30 | extensions, project trust |
| 5 | **Slash commands as files**: `prompts/*.md` become `/name args`, with `$1`, `$@`, `${1:-x}` and a `description:` line; `/help` lists them | The cheapest reusable workflow (`/review`, `/explain file`); matches pi's format, so files move between the two. | ~20 | prompt templates, same syntax |
| 6 | **Sessions**: append each message to `~/.local/state/ruby-chat/<folder>/<time>.jsonl`; `--continue` and `/resume` (pick from a list); `/retry` (drop the last answer and ask again) and `/undo` (drop the last turn) as the cheap form of branching | Lets people come back to a long Qwen4 context. A full tree is pi's job; undo and retry cover the demo. | ~40 | JSONL sessions (linear, not a tree) |
| 7 | **Images**: `@photo.png` in a message attaches it as `image_url` when the server has a projector | Qwen4 and Inkling have vision on Ruby; showing it in a demo costs little. | ~15 | `@` file attach |
| 8 | **Sandbox mode** `--root DIR`: file tools refuse paths outside DIR; `run_command` off unless `--allow-run` | A real boundary is the container: `docker exec ruby chat` already runs inside it. A path check stops honest mistakes, not hostile code: say so. | ~10 | the security page's stance |
| 9 | **Themes**: none; keep the fixed palette and `NO_COLOR` | Not worth a format. | 0 | skip |
| — | **Model switching through a router** | g9-server serves one model (`/v1/models` has one entry), with no router or load/unload. `/model NAME` could only switch `--url`. Needs engine work first. | — | park |
| — | **RAG through `--embed`** | g9-server has no embeddings endpoint. A grep `search` tool covers the demo. Revisit if the server gains `/v1/embeddings`. | — | park |
| — | Compaction, MCP, packages, TUI, sub-agents | pi's territory; out of scope for a template. | — | skip |

Suggested cut: 1-5 as **v2** (~110 lines on top of 209, so chat.py stays near 320), 6-8 as v2.1. Every v2 feature
gets a `chatdemo.py` check: speed line present, an edit applied with a y, an `AGENTS.md` fact used, a folder tool
called, a template expanded.

A small engine change would help: have `/v1/models` report the context size (`n_ctx`), so the speed line can show
"context 14K of 32K" the way pi's footer does.
