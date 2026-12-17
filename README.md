# claudex-gateway

A lightweight local gateway that runs mapped Claude Code models on Codex,
Kimi, Grok, or configured custom Responses/Messages backends and relays
unmapped requests to Anthropic with their original credentials by default.

```text
Claude Code ── "codex:" mapped ───▶ claudex-gateway ── Codex Responses API ─▶ Codex
Claude Code ── "kimi:" mapped ────▶ claudex-gateway ── near-verbatim relay ─▶ Kimi coding API
Claude Code ── "grok:" mapped ────▶ claudex-gateway ── Grok Responses API ──▶ Grok
Claude Code ── custom mapped ──────▶ claudex-gateway ── Responses or Messages ▶ configured upstream
Claude Code ── unmapped model ────▶ claudex-gateway ── native relay ────────▶ Anthropic API
```

- Mapped models run on Codex, Kimi, Grok, or a named custom provider, while unmapped models are relayed to Anthropic. The default Anthropic relay keeps request bodies unchanged except for [incompatible server-tool history](docs/model-mapping.md#server-tool-history-across-backends), which is replayed as text.
- Custom providers support the OpenAI Responses and Anthropic Messages wire families; static Messages providers require manual model IDs and explicit remote verification.
- The gateway reuses each built-in provider's CLI login and can serve Anthropic passthrough traffic through registered Claude accounts with fallback or balanced routing.
- Configuration, model mapping, compaction, the dashboard, and detailed behavior are documented in docs/.

Built-in provider prerequisites and logins are covered in
[Providers](docs/providers.md). Static custom-provider schemas and capability
boundaries are covered in [Custom providers](docs/custom-providers.md).

## Quickstart

From a source checkout, choose one way to start the gateway (see
[Getting started](docs/getting-started.md)):

- **Background:** Run `uv run claudex-gateway`. Logs go to
  `~/.claudex/gateway.log`. To stop it later, run `uv run claudex-gateway stop`.
- **Foreground:** Run `uv run claudex-gateway --foreground` instead. Use a
  second terminal for Claude Code and press `Ctrl+C` in the gateway terminal
  to stop it.

To start with [model mapping](docs/model-mapping.md), set `CLAUDEX_MODEL_MAP`
at launch. If the gateway is already running, stop it before using this
background start command:

```sh
CLAUDEX_MODEL_MAP='{"opus":"codex:gpt-5.6-sol","haiku":"codex:gpt-5.6-luna"}' \
uv run claudex-gateway
```

For the default local setup, point Claude Code at the gateway. If you set
`CLAUDEX_LOCAL_TOKEN`, first read [how to connect with a local token](docs/getting-started.md#connect-claude-code):
default passthrough forwards the bearer token to Anthropic.
`ENABLE_TOOL_SEARCH=true` keeps [MCP tool search](docs/providers.md#mcp-tool-search-and-context-usage)
on for a non-Anthropic base URL:

```sh
ENABLE_TOOL_SEARCH=true ANTHROPIC_BASE_URL=http://127.0.0.1:8787 claude
```

The macOS release asset also ships a `claudex` launcher that starts the gateway
and Claude Code together; see [Getting started](docs/getting-started.md#from-the-macos-release).

## Docs

- [Getting started](docs/getting-started.md)
- [Providers](docs/providers.md)
- [GPT Pro](docs/gptpro.md)
- [Claude accounts](docs/claude-accounts.md)
- [Custom providers](docs/custom-providers.md)
- [Configuration](docs/configuration.md)
- [Model mapping](docs/model-mapping.md)
- [Compaction](docs/compaction.md)
- [Dashboard](docs/dashboard.md)
