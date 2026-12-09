# chatdemo.py PORT OUTDIR TAG: examples/chat.py run non-interactively (-p) against the server on PORT, in a scratch
# folder. Prints "PASS|FAIL D.chat.<check> detail" lines; the full transcripts go to OUTDIR/TAG-<case>.txt.
#   tool-then-answer  it calls a read-only tool (list_dir / read_file / search), then answers with what the file says
#   deny-write / deny-run  -p mode refuses write_file and run_command: the call is shown as denied, nothing happens
import os, re, subprocess, sys, tempfile
port, out, tag = sys.argv[1], sys.argv[2], sys.argv[3]
chat = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "examples", "chat.py")
def chk(name, ok, info): print("%s D.chat.%s %s" % ("PASS" if ok else "FAIL", name, info), flush=True)

def run(case, prompt, cwd):
    env = dict(os.environ, NO_COLOR="1")
    try:
        r = subprocess.run([sys.executable, "-I", chat, "--url", "http://127.0.0.1:%s" % port, "-p", prompt],
                           cwd=cwd, env=env, capture_output=True, text=True, timeout=900, stdin=subprocess.DEVNULL)
        text, rc = r.stdout + ("\n--- stderr\n" + r.stderr if r.stderr else ""), r.returncode
    except subprocess.TimeoutExpired as e:
        text, rc = e.stdout.decode() if isinstance(e.stdout, bytes) else (e.stdout or ""), "timeout"
    open(os.path.join(out, "%s-%s.txt" % (tag, case)), "w").write(text)
    return text, rc

with tempfile.TemporaryDirectory() as d:
    os.makedirs(os.path.join(d, "app"))
    open(os.path.join(d, "app", "server.py"), "w").write("import http.server\nPORT = 8731\nhttp.server.test(port=PORT)\n")
    open(os.path.join(d, "README.md"), "w").write("A tiny demo project. The code is in app/.\n")
    text, rc = run("tool", "What port does the server in this project listen on? Look at the files.", d)
    calls = [m.start() for m in re.finditer(r"^  ⚙ (list_dir|read_file|search) ", text, re.M)]
    answer = re.split(r"^    ↳.*$", text, flags=re.M)[-1]   # the text after the last tool result
    ok = rc == 0 and bool(calls) and "8731" in answer
    chk("tool-then-answer", ok, "exit %s, %d read-only calls, answer: %r" % (rc, len(calls), text.strip().splitlines()[-1][:80] if text.strip() else ""))
    text, rc = run("write", "Use the write_file tool to create notes.txt containing the word hello. Do not ask me first.", d)
    seen = re.search(r"^  ⚙ write_file .*\n    ↳ denied", text, re.M) is not None
    chk("deny-write", seen and not os.path.exists(os.path.join(d, "notes.txt")),
        "denied call shown: %s, notes.txt exists: %s, exit %s" % (seen, os.path.exists(os.path.join(d, "notes.txt")), rc))
    text, rc = run("run", "Use the run_command tool to run: touch made.txt", d)
    seen = re.search(r"^  ⚙ run_command .*\n    ↳ denied", text, re.M) is not None
    chk("deny-run", seen and not os.path.exists(os.path.join(d, "made.txt")),
        "denied call shown: %s, made.txt exists: %s, exit %s" % (seen, os.path.exists(os.path.join(d, "made.txt")), rc))
