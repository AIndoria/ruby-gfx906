# Security

## Reporting a problem

Report security problems privately through
[GitHub's private vulnerability reporting](https://github.com/G0ldd1/ruby-gfx906/security/advisories/new),
not in a public issue. Include the Ruby commit, the command you ran and how to reproduce it.

## Running the server safely

`g9-server` is an OpenAI-compatible HTTP server for your own machine or network. It has no TLS.

- It listens on `127.0.0.1` (this machine only) by default. Pass `--host 0.0.0.0` only if other machines on your
  private network need it, and never expose it to the internet directly.
- `--api-key KEY` (or `--api-key-file F`, which keeps the key out of the process list) makes every route except
  `/health` require `Authorization: Bearer KEY`. Without a key, anyone who can reach the port can use it; the server
  warns when it listens beyond localhost without one.
- The key does not encrypt traffic. Across a network, put the server behind a reverse proxy with TLS, or a VPN.
- Only load GGUF files from sources you trust. A malformed file should fail to load, but the loader is not hardened
  against deliberately malicious input.

## Supported versions

Only the latest release and `main` get fixes.
