# Configuration

Every variable below can be set in `~/.claudex/settings.json` or as an
environment variable; the environment wins when both are set (even when set
to an empty string), so the file holds your durable setup and the environment
stays available for one-off overrides.

The gateway reads both sources when it starts, and a background daemon keeps
the environment of the command that started it. A background start that finds
the same gateway version already running reports it and exits without applying
the new values, so stop and start the gateway after editing the file or
changing the environment by hand. Changes made through the dashboard or admin
API apply to the running gateway without a restart.

The other GPT Pro scheduler variables are environment-only; see
[GPT Pro operations](gptpro.md#operations).

| Variable | Default | Description |
| --- | --- | --- |
| `CLAUDEX_HOST` | `127.0.0.1` | Bind address |
| `CLAUDEX_PORT` | `8787` | Bind port |
| `CLAUDEX_MODEL_MAP` | empty | JSON mapping of Claude names, exact or substring, to provider-prefixed target models — built-in prefixes are `codex:`, `kimi:`, and `grok:`, and each configured custom-provider name adds another prefix. Unmapped requests go to Anthropic with [incompatible server-tool history](model-mapping.md#server-tool-history-across-backends) replayed as text. |
| `CLAUDEX_MODEL_POLICIES` | empty | Ordered JSON object of [model policies](#model-policies) for final upstream targets. Replaces the whole `model_policies` object; an empty string clears it. |
| `CLAUDEX_CUSTOM_PROVIDERS` | empty | JSON-encoded document containing `openai_compatible` and/or `anthropic_compatible` named providers; an empty string means no custom providers. See [Custom providers](custom-providers.md#custom-providers) |
| `CLAUDEX_REASONING_EFFORT` | derived | Force `minimal`, `low`, `medium`, `high`, `xhigh`, or `max` instead of deriving the effort from each Claude request. Applies to Responses routes: Codex, Grok, and OpenAI-compatible custom providers; Grok narrows it to `low`/`medium`/`high` |
| `CLAUDEX_CODEX_SERVICE_TIER` | unset | `codex.service_tier` setting: `fast` or `ultrafast` selects an accelerated tier only for models whose authenticated catalog advertises it; unset or empty keeps Standard. See [Codex tiers](providers.md#fast-mode) |
| `GPTPRO_MAX_CONCURRENT_ASKS` | `2` | `gptpro.max_concurrent_asks` setting: maximum concurrent ask tabs for the GPT Pro MCP runtime. An empty environment variable overrides the file with `2`; otherwise the effective value must be an integer from 1 to 10 or startup fails. Editable at runtime through the dashboard and `PUT /admin/settings/gptpro` |
| `CODEX_HOME` | `~/.codex` | Directory containing Codex `auth.json` |
| `GROK_HOME` | `~/.grok` | Directory containing the Grok CLI's `auth.json` |
| `KIMI_CODE_HOME` | `~/.kimi-code` | Directory containing the Kimi Code CLI's credential store |
| `CLAUDEX_LOG_LEVEL` | `info` | Process log verbosity: `debug`, `info`, `warning`, or `error`; editable at runtime from the dashboard |
| `CLAUDEX_LOCAL_TOKEN` | unset | Bearer token required, when set, by the model request routes, the admin API behind the dashboard, and the GPT Pro `/mcp` endpoint; mandatory for non-loopback binds. `/health` and `/api/hello` stay unauthenticated; when a token is set, `/health` omits account ids, emails, and account names and replaces free-form error details with generic diagnostics unless a valid bearer token is supplied. Provider names and readiness stay unchanged. See [the passthrough interaction](model-mapping.md#mixing-claude-and-codex-models) |
| `CLAUDEX_COMPACTION_MODEL` | unset | `compaction.model` setting: opt-in `<provider>:<model-id>` reroute target (Claude, Codex, Kimi, Grok, or a registered custom provider) for oversized Claude Code compaction requests; unset (default) disables the reroute entirely. See [Compaction reroute](compaction.md#compaction-reroute) |
| `CLAUDEX_CLAUDE_ACCOUNT_ID` | unset | `claude_account.id` setting: registered Claude account ID to pin for Anthropic passthrough. With no pin, `disabled` and `fallback` forward client credentials. `balanced` uses the pool regardless of the pin. See [Serving with a registered account](claude-accounts.md#serving-with-a-registered-account-account-use) |
| `CLAUDEX_CLAUDE_ACCOUNT_ROUTING` | unset | `claude_account.routing` setting as a JSON-encoded policy document. An absent or empty policy disables multi-account routing. [Ordered fallback](claude-accounts.md#ordered-fallback-across-registered-accounts) (`{"mode": "fallback"}`) uses the pool only with a pin. Without one it forwards client credentials. [Balanced routing](claude-accounts.md#balanced-routing-across-the-pool) includes the local Claude Code login by default; use `{"mode": "balanced", "include_local_login": false}` to opt out. `include_local_login` defaults to `true`, applies only to balanced mode, and is read at startup from `settings.json` or this environment variable. Dashboard and admin API mode changes preserve it across disable/re-enable. |

## settings.json

The settings key for most variables is its environment name minus the
`CLAUDEX_` prefix, lowercased (the CLI-home variables — `CODEX_HOME`,
`GROK_HOME`, `KIMI_CODE_HOME` — having no prefix, keep their full names as
`codex_home` / `grok_home` / `kimi_code_home`). Values use native JSON types,
so maps are plain objects instead of JSON-in-a-string:

```json
{
  "model_map": {"opus": "codex:gpt-5.6-sol", "haiku": "codex:gpt-5.6-luna"},
  "model_policies": {"codex:gpt-5.6-sol": {"context_window": 872000}}
}
```

Five settings are grouped instead: `codex.service_tier`,
`gptpro.max_concurrent_asks`, `compaction.model`, `claude_account.id`, and
`claude_account.routing` are nested objects in the file, so `compaction_model`
or `claude_account_routing` is rejected as an unknown key:

```json
{
  "codex": {"service_tier": "fast"},
  "gptpro": {"max_concurrent_asks": 4},
  "compaction": {"model": "claude:claude-opus-5"},
  "claude_account": {"routing": {"mode": "fallback"}}
}
```

The file is optional. At startup the gateway first checks its structure:
invalid JSON, a non-object root or settings group, unknown settings keys,
and a setting supplied in both dotted and nested form all stop startup.
The gateway then applies environment overrides and validates the resulting
values. An override can mask an invalid file value, but not a malformed
group or an unknown settings key.

The dashboard, the admin API, and the `compact` and `account use` commands
persist their changes to this file. The admin API refuses a change with `409`
while the corresponding environment variable is set, because that variable
would override the persisted value at the next start.

### Model policies

`model_map` selects a route. `model_policies` configures the resulting
`<provider>:<model-id>` target, not the requested Claude model name. Each
entry must specify at least one of these fields:

- `context_window`: a positive integer in tokens. Only exact targets with a
  built-in route prefix or registered custom provider are valid. On mapped
  Responses routes, this overrides the catalog window for overflow reporting
  and for deciding whether to reroute a compaction request. The gateway does
  not look up a window for Messages backends, connection probes, or the
  compaction reroute destination.
- `reasoning`: only for custom `openai_compatible` Responses providers.
  Specify `effort_map`, `summary`, or both. An exact target can also have a
  `context_window`. A `^`-prefixed regex selector can set only `reasoning`.

Order matters: for each reasoning field, the first matching selector that
specifies it wins. See [Target-scoped reasoning policies](custom-providers.md#target-scoped-reasoning-policies)
for an example and the provider fallback rules. Restart the gateway to apply
changes. `CLAUDEX_MODEL_POLICIES` replaces the entire file value, not individual
entries; set it to an empty string or `{}` to clear all policies.

### Compaction destination

`compaction.model` accepts native `claude:<model-id>`, built-in
`codex:<model-id>`, `kimi:<model-id>`, `grok:<model-id>`, or a registered custom
provider's `<name>:<model-id>`. Non-Claude destinations use their existing
configured provider authentication. Remove the `compaction.model` key to disable
it in `settings.json`;
do not store JSON `null`, which fails startup validation. The admin API instead
accepts `PUT {"model": null}` to disable rerouting and removes the stored key.
Registration is validated at startup; provider definitions are fixed until
restart. Saving a target through the running gateway persists it first and
applies it to the next request without restarting; in-flight requests retain
their target. A server-rejected change leaves the active target unchanged.
A network error or lost response leaves the outcome uncertain: read
`GET /admin/settings/compaction` or reload the dashboard before retrying.
See [Compaction reroute](compaction.md#compaction-reroute)
for trigger conditions, authentication, and
[correcting invalid targets](compaction.md#correcting-invalid-targets).

### Codex service tier

Use `"codex": {"service_tier": "fast"}` or
`"codex": {"service_tier": "ultrafast"}` in the file; omit the setting for
Standard. Other tier strings, including the wire value `priority`, fail startup
validation. A `PUT` requires one `service_tier` field with value
`null`, `"fast"`, or `"ultrafast"`. Both `GET` and a successful `PUT` return the
`{"service_tier": ..., "env_locked": boolean}` envelope. The routes require the
local Host and, when `CLAUDEX_LOCAL_TOKEN` is set, an
`Authorization: Bearer <local-token>` header:

```sh
curl http://127.0.0.1:8787/admin/settings/codex
curl -X PUT http://127.0.0.1:8787/admin/settings/codex \
  -H 'Content-Type: application/json' \
  -d '{"service_tier": "ultrafast"}'
```

A `PUT` persists the selection and applies it to subsequent requests. `null`
removes the file key. If `CLAUDEX_CODEX_SERVICE_TIER` is present, even empty,
`env_locked` is `true` and a valid `PUT` returns `409` without changing the file.
Selecting a tier does not establish model support or actual backend service;
check [capability status and explicit diagnostics](providers.md#capability-status-and-refresh).

### Custom providers

A custom-provider document can contain both supported families:

```json
{
  "custom_providers": {
    "openai_compatible": {
      "responses-local": {
        "wire_api": "responses",
        "base_url": "https://responses.example/api/v1",
        "api_key": "replace-with-static-key"
      }
    },
    "anthropic_compatible": {
      "messages-local": {
        "base_url": "https://messages.example/v1",
        "api_key": "replace-with-static-key",
        "tool_schema_regex_compat": true
      }
    }
  }
}
```

The OpenAI-compatible entry keeps the required `wire_api: "responses"` field.
Both families accept an optional `api_key`; omit it for unauthenticated upstreams.
When provided, it must be a non-empty string. The Anthropic-compatible entry
requires `base_url`. Its optional `tool_schema_regex_compat` JSON boolean defaults
to `false` and should be enabled only for an upstream with the documented regex
limitation. Its
`base_url` is a versioned API prefix to which the transport appends exactly
`/messages`. Query and fragment suffixes are invalid. See
[Custom providers](custom-providers.md#anthropic-compatible-schema) for the
static authentication, catalog, and token-count boundaries.
