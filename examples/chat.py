#!/usr/bin/env python3
"""Ruby chat: a small terminal chat with tool calling, for a Ruby server (or any OpenAI-compatible one).

Standard library only, one file: copy it and change TOOLS to make your own.
    python3 chat.py [--url http://localhost:8080] [--model NAME] [--think]
    python3 chat.py -p "a question"     one question, no prompts: write_file and run_command are refused
In the chat: /think (thinking on/off), /reset (forget the conversation), /quit. Ctrl-C stops a reply.
"""
import argparse, json, os, re, shutil, subprocess, sys, urllib.error, urllib.request

ESC = "\x1b["
PINK, PALE, CYAN, DIM = ESC + "38;2;255;42;109m", ESC + "38;2;214;251;255m", ESC + "38;2;31;209;232m", ESC + "38;2;140;110;150m"
BOLD, RESET = ESC + "1m", ESC + "0m"
COLOR = sys.stdout.isatty() and not os.environ.get("NO_COLOR")
def c(color, text): return color + text + RESET if COLOR else text
def prompt(color, text):   # input() prompt: .. tell readline the colour codes take no room
    return "%s%s%s" % (color, text, RESET) if COLOR else text
if COLOR and os.name == "nt": os.system("")   # turns on colour codes in the Windows console

# ---- tools: a JSON schema for the model, a Python function to run it. Read-only ones run freely; the rest ask first.
def list_dir(path="."):
    names = sorted(n + ("/" if os.path.isdir(os.path.join(path, n)) else "") for n in os.listdir(path))
    return "\n".join(names[:300]) + ("\n... %d more" % (len(names) - 300) if len(names) > 300 else "") or "(empty)"

def read_file(path):
    with open(path, encoding="utf-8", errors="replace") as f: text = f.read(40001)
    return text[:40000] + ("\n... (cut at 40000 characters)" if len(text) > 40000 else "")

def search(pattern, path="."):
    try: rx = re.compile(pattern)
    except re.error: rx = re.compile(re.escape(pattern))
    hits = []
    for root, dirs, files in os.walk(path):
        dirs[:] = sorted(d for d in dirs if not d.startswith(".") and d not in ("node_modules", "__pycache__"))
        for name in sorted(files):
            p = os.path.join(root, name)
            try:
                if os.path.getsize(p) > 2_000_000: continue
                with open(p, encoding="utf-8") as f:
                    for i, line in enumerate(f, 1):
                        if rx.search(line): hits.append("%s:%d: %s" % (p, i, line.strip()[:200]))
            except (UnicodeDecodeError, OSError): continue
            if len(hits) >= 100: return "\n".join(hits) + "\n... (first 100 matches)"
    return "\n".join(hits) or "no matches"

def write_file(path, content):
    if os.path.dirname(path): os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f: f.write(content)
    return "wrote %d characters to %s" % (len(content), path)

def run_command(command):
    try: r = subprocess.run(command, shell=True, capture_output=True, text=True, timeout=120)
    except subprocess.TimeoutExpired: return "timed out after 120 s"
    out = (r.stdout + r.stderr)[-20000:]
    return "exit code %d\n%s" % (r.returncode, out)

def tool(fn, desc, params, required, safe):
    schema = {"type": "function", "function": {"name": fn.__name__, "description": desc, "parameters": {
        "type": "object", "properties": {k: {"type": "string", "description": v} for k, v in params.items()}, "required": required}}}
    return fn.__name__, (fn, schema, safe)

TOOLS = dict([
    tool(list_dir, "List the files and folders in a directory (folders end with /).", {"path": "directory, default ."}, [], True),
    tool(read_file, "Read a text file.", {"path": "file path"}, ["path"], True),
    tool(search, "Search files under a directory for a regular expression, like grep -rn.",
         {"pattern": "regular expression", "path": "directory or file, default ."}, ["pattern"], True),
    tool(write_file, "Create or overwrite a text file.", {"path": "file path", "content": "the whole new file"}, ["path", "content"], False),
    tool(run_command, "Run a shell command and return its exit code and output.", {"command": "the command line"}, ["command"], False),
])

# ---- the server
class ServerError(Exception): pass

def request(url, path, body=None, key=None):
    headers = {"Content-Type": "application/json"}
    if key: headers["Authorization"] = "Bearer " + key
    req = urllib.request.Request(url.rstrip("/") + path, json.dumps(body).encode() if body else None, headers)
    try: return urllib.request.urlopen(req, timeout=900)
    except urllib.error.HTTPError as e:
        try: msg = json.load(e)["error"]["message"]
        except Exception: msg = e.reason
        raise ServerError("the server said %d: %s" % (e.code, msg))
    except (urllib.error.URLError, OSError) as e:
        raise ServerError("cannot reach %s (%s).\nIs the server running? Start one with docker run ... ruby (see the README), "
                          "or pass --url." % (url, getattr(e, "reason", e)))

def stream_reply(args, messages, think):
    """One streamed reply: prints thinking (dimmed) and text as they come; returns the assistant message."""
    body = {"model": args.model, "messages": messages, "stream": True, "tools": [t[1] for t in TOOLS.values()],
            "chat_template_kwargs": {"enable_thinking": think}}
    reasoning, content, calls, mode = "", "", {}, None
    for line in request(args.url, "/v1/chat/completions", body, args.api_key):
        line = line.decode("utf-8", "replace").strip()
        if not line.startswith("data: ") or line == "data: [DONE]": continue   # ": ..." lines are keep-alives
        d = json.loads(line[6:])
        if "error" in d: raise ServerError("the server said: %s" % d["error"].get("message", d["error"]))
        delta = d["choices"][0].get("delta", {}) if d.get("choices") else {}
        for kind, text in (("think", delta.get("reasoning_content")), ("text", delta.get("content"))):
            if not text: continue
            if mode != kind: print("\n" if mode else "", end="")
            mode = kind
            print(c(DIM, text) if kind == "think" else text, end="", flush=True)
            if kind == "think": reasoning += text
            else: content += text
        for tc in delta.get("tool_calls") or []:
            call = calls.setdefault(tc.get("index", 0), {"id": "", "type": "function", "function": {"name": "", "arguments": ""}})
            call["id"] = tc.get("id") or call["id"]
            fn = tc.get("function") or {}
            call["function"]["name"] += fn.get("name") or ""
            call["function"]["arguments"] += fn.get("arguments") or ""
    if mode: print()
    msg = {"role": "assistant", "content": content}
    if reasoning: msg["reasoning_content"] = reasoning
    if calls:
        msg["tool_calls"] = [calls[i] for i in sorted(calls)]
        for i, call in enumerate(msg["tool_calls"]): call["id"] = call["id"] or "call_%d" % i
    return msg

def run_tool(call, ask):
    name, raw = call["function"]["name"], call["function"]["arguments"] or "{}"
    print(c(CYAN, "  ⚙ %s" % name) + " " + c(PALE, raw[:300]))
    if name not in TOOLS: return "error: there is no tool called %s" % name
    fn, _, safe = TOOLS[name]
    try: params = json.loads(raw)
    except json.JSONDecodeError as e: return "error: the arguments are not valid JSON (%s)" % e
    if not safe:
        allowed = ask and input(prompt(PINK, "  allow %s? [y/N] " % name)).strip().lower() in ("y", "yes")
        if not allowed:
            print(c(DIM, "    ↳ denied"))
            return "denied: the user did not allow this call"
    try: result = str(fn(**params))
    except Exception as e: result = "error: %s: %s" % (type(e).__name__, e)
    lines = result.splitlines() or [""]
    print(c(DIM, "    ↳ %s%s" % (lines[0][:100], "  (+%d lines)" % (len(lines) - 1) if len(lines) > 1 else "")))
    return result

def answer(args, messages, think, ask):
    """Reply, run the tools the model asks for, and repeat until it answers in text."""
    for _ in range(args.max_steps):
        msg = stream_reply(args, messages, think)
        messages.append(msg)
        if not msg.get("tool_calls"): return msg["content"]
        for call in msg["tool_calls"]:
            messages.append({"role": "tool", "tool_call_id": call["id"], "content": run_tool(call, ask)})
    print(c(PINK, "(stopped after %d tool rounds)" % args.max_steps))

# ---- start-up
def default_model(args):
    """The first chat model on /v1/models: embedding and reranker models carry meta.kind; a router (ruby serve)
    also lists unloaded models, so a loaded one ("ruby": {"state": "ready"}) comes first."""
    data = json.load(request(args.url, "/v1/models", key=args.api_key)).get("data") or []
    chat = [m for m in data if not (m.get("meta") or {}).get("kind")]
    if not chat: raise ServerError("%s has no chat model (only embedding or reranking models)" % args.url)
    return sorted(chat, key=lambda m: (m.get("ruby") or {}).get("state", "ready") != "ready")[0]["id"]

def banner(args, think):
    here = os.path.dirname(os.path.abspath(__file__))
    art = os.path.join(here, "ruby-gem.ans")
    if not COLOR or shutil.get_terminal_size().columns < 100 or not os.path.exists(art):
        print("Ruby chat · %s · %s · tools on · /think /reset /quit" % (args.model, args.url))
        return
    gem = open(art, encoding="utf-8").read().rstrip("\n").split("\n")
    side = {8: c(BOLD + PINK, "R U B Y"), 9: c(DIM, "gfx906 inference engine"),
            11: c(PALE, "model     ") + args.model, 12: c(PALE, "server    ") + args.url,
            13: c(PALE, "tools     ") + c(CYAN, "on") + c(DIM, "  (write_file and run_command ask first)"),
            14: c(PALE, "thinking  ") + ("on" if think else "off"),
            16: c(CYAN, "◆ ready") + c(DIM, "   /think  /reset  /quit")}
    for i, line in enumerate(gem):
        pad = 56 - len(re.sub(r"\x1b\[[0-9;]*m", "", line))
        print(line + RESET + " " * (pad + 3) + side.get(i, ""))
    print()

SYSTEM = ("You are a helpful assistant in a terminal chat, running locally on the Ruby inference engine. "
          "You have tools for the files in the current folder (%s); use them when they help, then answer briefly.")

def main():
    ap = argparse.ArgumentParser(description="Chat with a Ruby server, tools included.")
    ap.add_argument("--url", default=os.environ.get("RUBY_URL", "http://localhost:8080"))
    ap.add_argument("--model", help="default: the first chat model on /v1/models (a loaded one first)")
    ap.add_argument("--api-key", default=os.environ.get("API_KEY"), help="default: $API_KEY")
    ap.add_argument("--think", action="store_true", help="start with thinking on")
    ap.add_argument("--max-steps", type=int, default=20, help="tool rounds a question may take")
    ap.add_argument("-p", "--prompt", help="ask one question and exit; write_file and run_command are refused")
    args = ap.parse_args()
    think = args.think
    try:
        if not args.model: args.model = default_model(args)
        messages = [{"role": "system", "content": SYSTEM % os.getcwd()}]
        if args.prompt:
            messages.append({"role": "user", "content": args.prompt})
            return 0 if answer(args, messages, think, ask=False) else 1
        banner(args, think)
        try: import readline  # noqa: F401 (line editing and history, where available)
        except ImportError: pass
        while True:
            try: text = input(prompt(PINK, "› ")).strip()
            except EOFError: print(); return 0
            if not text: continue
            if text in ("/quit", "/exit"): return 0
            if text == "/reset": messages[1:] = []; print(c(DIM, "(conversation cleared)")); continue
            if text == "/think": think = not think; print(c(DIM, "(thinking %s)" % ("on" if think else "off"))); continue
            if text.startswith("/"): print(c(DIM, "commands: /think /reset /quit")); continue
            mark = len(messages)
            messages.append({"role": "user", "content": text})
            try: answer(args, messages, think, ask=True)
            except KeyboardInterrupt: del messages[mark:]; print(c(DIM, "\n(stopped; that question is forgotten)"))
            except ServerError as e: del messages[mark:]; print(c(PINK, "error: %s" % e))
            print()
    except ServerError as e:
        print("ruby chat: %s" % e, file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print()
        return 130

if __name__ == "__main__":
    sys.exit(main())
