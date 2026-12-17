# Compaction

## Compact command

Run `uv run claudex-gateway compact` to see the current target and the last
reroute. Before enabling [rerouting](#compaction-reroute), choose a destination
that can receive the conversation and check its credentials and billing.
Use **one** of these examples with a model your account can access:

```sh
uv run claudex-gateway compact set claude:claude-opus-5
uv run claudex-gateway compact set codex:gpt-5.6-sol
# Requires a registered messages-local provider:
uv run claudex-gateway compact set messages-local:large-model
```

Run `uv run claudex-gateway compact off` to disable rerouting.

When a compatible daemon is identified, the command uses its authenticated
`GET`/`PUT /admin/settings/compaction` API, so successful changes take effect
immediately with no restart. Any failure from an identified daemon other than
`404` or `405` — including an environment-lock `409`, a malformed response, or
a transport failure — exits non-zero without a local settings-file fallback.

With no listener, a confirmed foreign process, or a daemon returning `404`
or `405`, `compact` shows the locally resolved setting. `set` and `off`
write `settings.json` for the next startup and warn if the running daemon
lacks the compaction API. These writes do not change
`CLAUDEX_COMPACTION_MODEL`: when set, it overrides the file both for local
reads and at startup, even if empty (disabled). Unset it before starting the
gateway to use the saved setting. If reachability is ambiguous, `compact`
shows the local setting with a warning and refuses to write.

For a write request, a lost or unusable response does not prove the server
rejected the change. Once the daemon is reachable, query its current target
with `uv run claudex-gateway compact` before retrying.

## Compaction reroute

The compaction reroute is opt-in and disabled by default (unset
`compaction.model`). Its **trigger source** is a detected Claude Code compaction
request mapped to a Responses backend (Codex, Grok, or a Responses custom
provider) whose estimated prompt size exceeds that source backend's known
context window. Configuring a destination does not broaden this trigger to
ordinary requests or Messages sources.

The **destination** is explicit and independent of the source mapping:

- `claude:<model-id>` sends one direct Anthropic attempt.
- `codex:<model-id>`, `kimi:<model-id>`, or `grok:<model-id>` uses that built-in
  provider's existing backend and login credentials. Authenticate the intended
  provider first as described in [Providers](providers.md).
- `<registered-custom-provider>:<model-id>` sends one attempt through that
  provider's configured Responses or Messages backend. Register it first as
  described in [Custom providers](custom-providers.md). Provider registrations
  are fixed for the process lifetime; adding or changing one requires a restart.

Unregistered provider names are rejected. An identical source and destination
bypass the reroute.

In the dashboard, choose a provider and a model, then click **Apply**. Provider
choices follow the dashboard's configured/available providers. Built-in and
custom provider catalogs supply model choices when available; choose **Custom**
to enter an unlisted ID or when a catalog is missing or fails. Native Claude
keeps its curated choices and manual entry. Loading catalogs does not replace
the saved target.

Model IDs are not checked against a remote catalog when saving. Non-Claude model
IDs preserve case and may contain colons; native Claude IDs cannot contain
colons. Selecting or saving a target does not send an inference request.

Native Claude destinations use eligible client credentials and are billed by
Anthropic separately from the mapped backend. Registered-account OAuth
credentials are not substituted. The reroute keeps a nonblank `x-api-key` or a
nonempty Bearer token, except a Bearer matching `CLAUDEX_LOCAL_TOKEN`. It records
`skipped_no_credentials` only when no credential header remains, then skips
rerouting and lets the mapped backend handle the request. The filter
does not validate upstream credentials: a dummy Bearer can still trigger an
Anthropic attempt, with a non-2xx response recorded as `fallback_mapped`.

Built-in and custom destinations instead use their existing provider
configuration and authentication. They do not forward the client's
`Authorization` or `x-api-key` headers. Kimi and custom Messages routes can
forward other headers, so do not put secrets in cookies or custom headers.
A custom provider without an API key adds no authorization header.

Connection failures and rejected HTTP statuses fall back to the original
mapped backend. Direct Claude and custom Messages streams commit on HTTP 2xx,
and Kimi streams on HTTP 200. Responses streams commit only after the first
decoded event passes basic envelope checks. A failed check still allows
fallback. After commitment, errors such as malformed event data can surface
in-band, but the gateway does not retry the mapped backend.

Non-streaming attempts can still fall back after HTTP success if reading or
processing the response fails. A `rerouted` result does not guarantee a complete
summary. Direct Claude accepts any JSON object the gateway can parse and
re-serialize, even `{}`. Kimi and custom Messages also require `type: "message"`.
Responses destinations must produce a message from translated events, but a
`response.incomplete` event can end that message.

Responses destinations reuse
the [Responses stream liveness](providers.md#responses-stream-liveness) behavior;
native Claude and Messages destinations do not.

The trigger uses `context_window` from the mapped source's exact
`<provider>:<model-id>` entry in [`model_policies`](configuration.md#model-policies),
then the source backend's catalog value if there is no override. Regex selectors
cannot set a window. If neither value is known, the reroute never triggers.
For requests with tools, the size estimate includes active tool schemas in the
translated prompt. A custom Responses destination uses its own
[reasoning policy](custom-providers.md#target-scoped-reasoning-policies).

Detection examines the last non-system message. It must be a user message
whose text starts with `CRITICAL: Respond with TEXT ONLY` and contains
`Your task is to create a detailed summary`. The detector ignores non-text
blocks and accepts standalone `Tool loaded.` text blocks before the instruction,
with or without a trailing newline. Other leading text prevents a match.

Use the gateway's own host for these admin requests. If `CLAUDEX_LOCAL_TOKEN`
is configured, add `-H 'Authorization: Bearer <local-token>'` to each `curl`
command, replacing `<local-token>` with the configured value.

```sh
curl http://127.0.0.1:8787/admin/settings/compaction
curl -X PUT http://127.0.0.1:8787/admin/settings/compaction \
  -H 'Content-Type: application/json' \
  -d '{"model": "claude:claude-opus-5"}'
# Requires a registered messages-local provider:
curl -X PUT http://127.0.0.1:8787/admin/settings/compaction \
  -H 'Content-Type: application/json' \
  -d '{"model": "messages-local:large-model"}'
curl -X PUT http://127.0.0.1:8787/admin/settings/compaction \
  -H 'Content-Type: application/json' \
  -d '{"model": null}'
```

`GET`/`PUT /admin/settings/compaction` read and change the same `compaction.model`
setting on a running gateway. A `PUT` persists the change to `settings.json`
and, like the mapping API, is refused with `409` when
`CLAUDEX_COMPACTION_MODEL` is set in the environment. The [`compact`
command](#compact-command) is a CLI front end for this same API. To disable
rerouting, send `PUT {"model": null}`; the API removes the stored
`compaction.model` key rather than persisting JSON `null`. When editing
`settings.json` directly, remove that key: explicit JSON `null` fails startup
validation.

A successful API save persists the target before making it effective for the
next request; in-flight requests keep their original target. A server-rejected
change leaves the active target unchanged. A network error or lost response
leaves the outcome uncertain: read `GET /admin/settings/compaction` or use the
read-only `compact` command before retrying. The API returns
`{"model": ..., "env_locked": ..., "last_reroute": ...}`. The dashboard does not
show reroute diagnostics; use the API or `compact` command. A non-null
`last_reroute` has seven fields: `outcome`, `timestamp`, `target_model`,
`mapped_model`, `estimated_prompt_tokens`, `context_window`, and `detail`.
`target_model` is a bare model ID for native Claude and a provider-qualified ID
for non-Claude destinations.

### Correcting invalid targets

A value such as `claude:wrtn:model` is invalid; it is **not** automatically
reinterpreted as a custom destination. Edit the stored `compaction.model` in
`settings.json` explicitly to `wrtn:model` only if `wrtn` is the intended,
registered custom provider. Otherwise choose a valid `claude:<model-id>` or
remove the `compaction.model` key to disable rerouting; do not replace it with
JSON `null`. Correct or unset `CLAUDEX_COMPACTION_MODEL` too if
it contains the invalid target, then restart the gateway with the corrected
configuration. Do not rely on `compact set` or `compact off` to repair invalid
startup configuration: those commands also load and validate configuration
before making a change.
