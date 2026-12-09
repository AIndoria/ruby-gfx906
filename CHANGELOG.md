# Changelog

Ruby 2.0: see the [release notes](https://github.com/G0ldd1/ruby-gfx906/releases) and the README.

## 1.1

**v1.1.8:** the Docker image now ships the per-model tune tables (`tune/`); every earlier image ran without them.
Reported, with the fix, by [@wlatic](https://github.com/wlatic) ([#13](https://github.com/G0ldd1/ruby-gfx906/issues/13)).

**v1.1.7:** Inkling replies no longer end in a literal `<|end_message|>` (v1.1.4 to v1.1.6); fix by
[@AIndoria](https://github.com/AIndoria).

**v1.1.6 (tool calls):** with tools in a request, a Qwen tool call can now only be written well formed and with a
tool that exists (a grammar on the sampler, `G9_TOOL_GRAMMAR`); thinking that merely mentions `<tool_call>` no
longer breaks the reply, and a call that cannot be read to its end is never handed to the client to run.

**v1.1.5:** Qwen4-35B-A3B reads [images](docs/qwen4-vision.md) (`--mmproj`; `G9_VISION_GPU=1` encodes them on
the GPU), thanks to @kamuiun-source. Long chats no longer time out while the server reads the prompt, Qwen tool calls
accept Python `True` / `False`, and `GET /` answers like `/health` (for llama-swap); thanks to @andyelka-creator for
the last two.

**v1.1.4 (fix):** a chat could stop right after the thinking when the model wrote a broken tool call: the reply was
lost without an error. It now arrives as text and is logged. Qwen tool-call parameters are accepted in any order, and
the first request after the server starts is no longer slower.

**v1.1.3 (fix):** a streamed reply with tool calls could stop partway with `Invalid diff: now finding less tool
calls!`, which ended a coding agent's turn. v1.1.3 fixes it.

**v1.1.2 (fix):** with thinking on (the default), the server put Qwen4's whole reply in the reasoning and its tool
calls never arrived as tool calls, so coding agents such as Qwen Code stopped. v1.1.2 fixes it. It also adds
`GET /metrics` (Prometheus, llama-server's metric names) and long context through the server: `-e G9_KV_HOST=1`
keeps Qwen4's KV cache in host RAM, tested to about 800K tokens. Other models are unchanged.

**v1.1.1 (fix):** v1.1 stopped with an error once a Qwen4 conversation passed 2051 tokens. v1.1.1 adds Qwen4's
sparse attention (QSA block selection, as in llama.cpp), so long prompts and chats work; 6 more Qwen4 quants are
tested; and `g9-gen --kv-host` keeps the KV cache in host RAM for up to 1M tokens of context. Speed below 2051
tokens and every other model are unchanged.
