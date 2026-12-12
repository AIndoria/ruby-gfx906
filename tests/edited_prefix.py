"""Check one idle, single-slot g9-server with its loaded model. Pass the server's base URL.

A prompt whose last message was edited, sent again, or continued must get the reply a fresh read of it gives.
Where a prompt is cut into prefill chunks changes the last bits of a batched prefill (Qwen4's greedy text can follow
them), so each reference is read with the cuts of the warm request: the edited prompt fresh (its own before-the-edit
checkpoint is where the warm one restores), the continued one after a fresh read of the turn before it.
--reuse no: the server runs without --edit-checkpoint. The edited prompt is then read from the start."""
import argparse
import json
from urllib.request import Request, urlopen


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("url")
    parser.add_argument("--reuse", choices=("yes", "no"), default="yes", help="yes: the server runs with --edit-checkpoint")
    args = parser.parse_args()
    base = args.url.rstrip("/")
    with urlopen(base + "/v1/models", timeout=30) as response:
        model = json.load(response)["data"][0]["id"]

    def send(messages, max_tokens=64):
        body = {"model": model, "messages": messages, "temperature": 0, "max_tokens": max_tokens,
                "stream": False}
        req = Request(base + "/v1/chat/completions", data=json.dumps(body).encode(),
                      headers={"Content-Type": "application/json"})
        with urlopen(req, timeout=240) as response:
            res = json.load(response)
        choice = res["choices"][0]
        reply = (choice["message"], choice["finish_reason"], res["usage"]["completion_tokens"])
        return reply, res["usage"]["prompt_tokens"], res["timings"]

    def user(text):
        return [{"role": "user", "content": text}]

    def edit_cut(count):   # CheckpointStore::prefill's checkpoint before the editable end of a prompt of count tokens
        end = count - 1
        return end // 2 if end < 256 else (end // 128 - 1) * 128

    def reference(messages):
        # A short intervening request overwrites the live slot. The template may still share its header.
        _, reset_tokens, _ = send(user("Reset."), max_tokens=1)
        reply, count, timing = send(messages)
        assert timing["cache_n"] <= reset_tokens + 1, ("reference reused the log", timing)
        return reply, count, timing

    for lines in (24, 1024):
        log = "".join(f"Step {i}: verified.\n" for i in range(lines))
        a = user(log + "Current status: pending. Reply with the status only.")
        b = user(log + "Current status: complete. Reply with the status only.")
        control, count, control_timing = reference(b)
        send(user("Reset."), max_tokens=1)
        _, prime_count, _ = send(a)
        warm, _, warm_timing = send(b)
        reused = warm_timing["cache_n"]
        if args.reuse == "yes":
            assert edit_cut(prime_count) == edit_cut(count), ("the two prompts are cut at different points", prime_count, count)
            assert reused == edit_cut(count), ("edited", reused, edit_cut(count))
        else:
            assert reused < edit_cut(count), ("edited", reused, "reuse without --edit-checkpoint")
        assert warm == control, ("edited reply differs from reference", warm, control)
        same, _, repeat_timing = send(b)
        exact = repeat_timing["cache_n"]
        assert exact == count - 1 and same == control, ("identical", exact, count)
        follow = b + [control[0], {"role": "user", "content": "Repeat the status."}]
        warm_append, _, append_timing = send(follow)
        appended = append_timing["cache_n"]
        assert appended >= count - 1, ("appended", appended, count)
        reference(b)
        control_append, _, control_append_timing = send(follow)
        assert control_append_timing["cache_n"] == appended, ("appended reference", control_append_timing["cache_n"], appended)
        assert warm_append == control_append, ("appended reply differs from reference", warm_append, control_append)
        print(f"{lines} log entries: {reused}/{count} reused after edit, {exact} on repeat, "
              f"{appended} on append. Prefill {control_timing['prompt_ms']:.0f} ms reference, "
              f"{warm_timing['prompt_ms']:.0f} ms edited. Greedy replies match.")


if __name__ == "__main__":
    main()
