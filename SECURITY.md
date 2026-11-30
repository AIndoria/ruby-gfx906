# Security

## Reporting a problem

Report security problems privately through
[GitHub's private vulnerability reporting](https://github.com/G0ldd1/ruby-gfx906/security/advisories/new),
not in a public issue. Include the Ruby commit, the command you ran and how to reproduce it.

## Running the server safely

`g9-server` is an OpenAI-compatible HTTP server for your own machine or network. It has no authentication and no
TLS.

- It listens on all interfaces (`0.0.0.0`) by default. Pass `--host 127.0.0.1` unless other machines on your
  private network need it. Never expose it to the internet directly.
- If others need access, put it behind a reverse proxy that adds authentication and TLS, or a VPN.
- Only load GGUF files from sources you trust. A malformed file should fail to load, but the loader is not hardened
  against deliberately malicious input.

## Supported versions

Only the latest release and `main` get fixes.
