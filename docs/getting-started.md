# Getting started

## Requirements

- A source checkout with Python 3.11+ and [uv](https://docs.astral.sh/uv/), or
  the macOS arm64 release asset, which bundles its own Python
- Claude Code (`claude`) on `PATH`
- A provider login for each backend you map to; see [Providers](providers.md)

The server starts even when a login is missing; `/health` reports the
credential state per provider.

## Start the gateway

From the repository root of a source checkout, choose one startup mode.

### Run in the background

```sh
uv run claudex-gateway
```

With the default host and port, a successful start prints
`claudex-gateway started on http://127.0.0.1:8787` with the daemon PID and log
path (`~/.claudex/gateway.log`), then returns control to your terminal.
An invalid configuration prints `configuration error: ...` and exits without
starting; if the daemon exits during startup, the launcher prints the last
lines of its log.

### Run in the foreground

To keep the gateway attached to your terminal instead, run:

```sh
uv run claudex-gateway --foreground
```

Use a second terminal for Claude Code. Press `Ctrl+C` in the gateway terminal
when you want to stop it. A direct foreground start does not create a daemon
record for `stop`.

### Stop or restart a background daemon

When you are finished with the background daemon, stop it with:

```sh
uv run claudex-gateway stop
```

Starting in the background is idempotent: when the port already answers with
the same gateway version, the command reports the running instance and exits.
That instance keeps its configuration, so stop and start it to apply edited
settings or environment variables (see [Configuration](configuration.md)).
If the daemon reports a different version, the launcher replaces it only
when it can verify the daemon's identity. It allows 10 seconds for graceful
shutdown. Only this automatic version replacement escalates to forced
termination where supported if the verified daemon is still running; it waits
up to another 10 seconds to confirm exit before starting and checking the
replacement. If forced termination is unavailable, or exit cannot be confirmed,
replacement fails without starting a new daemon.
Forced termination interrupts in-flight requests: clients may need to retry,
and upstream work may continue even after the gateway exits. Manual `stop`
remains graceful-only and reports failure after 10 seconds without forcing
termination. A port occupied by something else fails loudly. The background
log file is rewritten each time the launcher starts a new daemon.

Both `stop` and automatic replacement verify the daemon's identity before
shutdown. The host and port in `~/.claudex/gateway.pid` tell the launcher
where to send `GET /api/hello` (via loopback for a wildcard bind address).
The `pid` and per-start `nonce` in the response must match the record. A PID
alone is not enough because the operating system can reuse it. If the record
is corrupt, contains only a PID, or cannot be matched to a running gateway,
the launcher refuses to terminate the process. Verify the running instance
independently before stopping it manually.

### From the macOS release

The `claudex-gateway-<version>-darwin-arm64.tar.gz` release asset runs only on
macOS arm64 and needs neither uv nor a system Python. From the extracted
directory, `./bin/claudex-gateway` accepts the same commands as
`uv run claudex-gateway`. The `./bin/claudex` launcher starts the gateway if
needed and launches Claude Code through it. Before running the launcher:

- If the address differs from `127.0.0.1:8787`, export `CLAUDEX_HOST` and
  `CLAUDEX_PORT`. The launcher builds the URL from its environment, not
  `settings.json`.
- If you require a local token, review [Connect Claude Code](#connect-claude-code)
  first. The launcher sets `ENABLE_TOOL_SEARCH=true` unless already set, but
  does not set `ANTHROPIC_AUTH_TOKEN`.

```sh
./bin/claudex            # extra arguments are passed to claude
./bin/claudex settings   # open the dashboard instead
```

### Check it is running

```sh
curl -s http://127.0.0.1:8787/health
```

The response lists every built-in and custom provider under `providers`. It
returns `200` with `"status": "ok"` when the Codex credentials load and every
Kimi, Grok, or custom provider the model map routes to is ready; otherwise it
returns `503` with `"status": "error"`, and the failing entry carries a
`detail`. Codex credentials count toward readiness even when nothing is mapped
to Codex; other providers report `"required": false` when unmapped. `/health`
does not require `CLAUDEX_LOCAL_TOKEN`. When that token is configured, requests
without a valid bearer token omit account ids, emails, and account names and
receive generic diagnostics instead of free-form error details; provider names
and readiness stay unchanged. Send `Authorization: Bearer <CLAUDEX_LOCAL_TOKEN>`
to see the full details, as the dashboard does. With no token configured, the
response is unchanged.

## Connect Claude Code

The commands below assume the default address. Without `CLAUDEX_LOCAL_TOKEN`,
start a logged-in Claude Code client with:

```sh
ENABLE_TOOL_SEARCH=true ANTHROPIC_BASE_URL=http://127.0.0.1:8787 claude
```

If the gateway requires `CLAUDEX_LOCAL_TOKEN`, both message and token-count
requests need that bearer token, even when `/health` succeeds without it.
**Default passthrough forwards the bearer token to Anthropic.** To keep it
local, configure [managed passthrough](model-mapping.md#mixing-claude-and-codex-models)
first. Mapping specific models does not protect unmatched requests.
With managed passthrough configured and the same nonempty token available in
the client shell, use:

```sh
ANTHROPIC_AUTH_TOKEN="${CLAUDEX_LOCAL_TOKEN:?Set the gateway token in this shell}" \
  ENABLE_TOOL_SEARCH=true ANTHROPIC_BASE_URL=http://127.0.0.1:8787 claude
```

Claude Code disables MCP tool search for a non-Anthropic base URL unless
`ENABLE_TOOL_SEARCH` is set; see
[MCP tool search and context usage](providers.md#mcp-tool-search-and-context-usage).
With an empty model map, every request is relayed to Anthropic, by default
with Claude Code's own credentials. To run Claude models on another backend,
see [Model mapping](model-mapping.md).

## Development

Running the test suite also requires Node.js (`node`) on `PATH` for the
dashboard behavior tests.

```sh
uv run pytest
```
