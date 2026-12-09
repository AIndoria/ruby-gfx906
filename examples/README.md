# Examples

## Ruby-Harness: a terminal chat with tools

[ruby_harness/](ruby_harness/README.md) is a small terminal chat with tools, standard-library Python 3.8 or newer.
It streams the reply (thinking dimmed), shows the speed after every reply, and gives the model tools for the folder
it runs in: reading freely, writing and running only after you answer `y`. With a Ruby server it also shows the
prompt cache, MTP drafts and GPU throttling, and `/issue` writes a full bug report; it works with any
OpenAI-compatible server (Ollama, llama.cpp, LM Studio, vLLM, OpenAI, OpenRouter) and Anthropic's API.

In the Docker image, with the server running in a container named `ruby`:

    docker exec -it ruby ruby-harness        # or: docker exec -it ruby chat

Anywhere else:

    pipx install "git+https://github.com/G0ldd1/ruby-gfx906#subdirectory=examples/ruby_harness"
    ruby-harness --url http://localhost:8080

or, with nothing installed, `python3 examples/ruby_harness/build_pyz.py` and `python3 ruby-harness.pyz`.

### Modules

Everything in it is a module, and so are yours: a `.py` file in `~/.config/ruby-harness/modules/` with a
`register(h)` function can add tools, `/commands`, providers and hooks (`before_request`, `before_tool`,
`after_tool`, `on_reply`, `connect`). Markdown files in `~/.config/ruby-harness/prompts/` become `/commands` in pi's
`$1` / `$@` format. The API is in [the package README](ruby_harness/README.md#modules); two complete modules are in
[ruby_harness/modules/](ruby_harness/modules): `guard.py` blocks risky shell commands before you are asked, and
`clock.py` adds a tool, a command and two hooks.
