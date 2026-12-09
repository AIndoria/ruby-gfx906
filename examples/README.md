# Examples

## chat.py: a terminal chat with tools

One file, standard-library Python 3.8 or newer, nothing to install. It streams the reply (thinking shown dimmed),
keeps the conversation, and gives the model five tools for the folder it runs in. It prints every call and a short
result, so you can watch the model pick tools and chain them:

| Tool | Runs |
|---|---|
| `list_dir`, `read_file`, `search` (grep) | freely: they only read |
| `write_file`, `run_command` | only after you answer `y` |

In the Docker image, with the server running in a container named `ruby`:

    docker exec -it ruby chat

Anywhere else, against any Ruby (or OpenAI-compatible) server:

    python3 examples/chat.py --url http://localhost:8080

| Option | |
|---|---|
| `--url` | the server (default `http://localhost:8080`) |
| `--model` | default: the first model on `/v1/models` |
| `--api-key` | for a server started with `API_KEY` (default: `$API_KEY`) |
| `--think` | start with thinking on |
| `-p "question"` | ask one question and exit; `write_file` and `run_command` are refused (scripts, tests) |

In the chat: `/think` turns thinking on or off, `/reset` forgets the conversation, `/quit` leaves (so does Ctrl-D).
Ctrl-C stops a reply.

The gem banner comes from `ruby-gem.ans` next to `chat.py`. Without that file, with `NO_COLOR` set, when the output is
not a terminal, or in a terminal under 100 columns, there is a one-line header instead.

It is meant to be copied: to give the model a tool of your own, write a Python function and add one `tool(...)` line
to `TOOLS`.
