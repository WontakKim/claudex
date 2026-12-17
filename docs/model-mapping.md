# Model mapping

## Behavior

- `POST /v1/messages` and `POST /v1/messages/count_tokens` use `model_map`
  (`settings.json` or `CLAUDEX_MODEL_MAP`) to select a provider-prefixed target.
  Requests without a match take the Anthropic passthrough path. By default it
  forwards client credentials; [account routing](#mixing-claude-and-codex-models)
  can replace them.
- On ordinary mapped requests, both Responses and native Messages routes
  restore the requested model name in `message_start` events and non-streaming
  responses. A [compaction reroute](compaction.md#compaction-reroute) can expose
  the destination model instead. A direct `claude:` reroute leaves Anthropic's
  response model untouched.

## Runtime mapping API

You can change the map without restarting the gateway or its clients. Use the
gateway's own host. If `CLAUDEX_LOCAL_TOKEN` is configured, add
`-H 'Authorization: Bearer <local-token>'` to each `curl` command, replacing
`<local-token>` with the configured value.

```sh
curl http://127.0.0.1:8787/admin/settings/mapping
curl -X PUT http://127.0.0.1:8787/admin/settings/mapping \
  -H 'Content-Type: application/json' \
  -d '{"model_map": {"opus": "codex:gpt-5.6-sol"}}'
```

A `PUT` accepts only `model_map`, replaces the whole map for all subsequent
requests, and persists it to `settings.json` (other keys in the file are
preserved). It requires `Content-Type: application/json` (otherwise `415`);
an unknown key, an empty body, or an invalid target returns `400`. When
`CLAUDEX_MODEL_MAP` is set a valid request is refused with `409` — the
environment would silently win again on restart. Custom provider definitions
and [`model_policies`](configuration.md#model-policies) cannot be changed
through this endpoint. A new mapping uses the policies already loaded for its
final upstream target.

`GET` and a successful `PUT` return the current `model_map`, an `env_locked`
object, the `codex_home`, `grok_home`, and `kimi_code_home` paths, and, when
custom providers are configured, their safe
[metadata](custom-providers.md#catalog-health-and-dashboard-semantics).
`env_locked` is `{"model_map": "CLAUDEX_MODEL_MAP"}` while the variable is set
and `{"model_map": null}` otherwise.

## Model mapping examples

Route Claude Code model names to Codex, Kimi, Grok, or a configured custom
provider. This environment-only example uses built-ins:

```sh
CLAUDEX_MODEL_MAP='{"fable":"grok:grok-4.5","opus":"kimi:k3","sonnet":"codex:gpt-5.6-terra","haiku":"codex:gpt-5.6-luna"}' \
  uv run claudex-gateway
```

Keys match the requested model name exactly first, then as case-sensitive
substrings, where the longest matching key wins (`claude-haiku` beats a
catch-all `claude`). A request with no match uses [Anthropic passthrough](#mixing-claude-and-codex-models),
including any account routing and server-tool history repair. Values with an unknown
provider prefix, no prefix, or an empty model after the prefix are rejected at
startup and by the mapping API, so a typo like `"kim:k2.5"` fails loudly instead
of surfacing as a baffling upstream error.

`GET /health` returns `200` with `status: "ok"` when required provider
readiness checks pass; otherwise it returns `503` with `status: "error"`.
Codex credentials are always required. Kimi, Grok, and custom providers are
required only while a `model_map` value targets them.
Catalog-capable custom providers use their remote catalog for that readiness
check. Catalog-less Anthropic-compatible providers perform no remote health I/O:
an `ok` state confirms configuration and binding only, not remote entitlement or
Messages compatibility. Use `POST /admin/test` with a complete mapped target for
explicit remote verification.

### Manually mapping Codex Astra

The Router model field accepts manual IDs even when they do not appear in the
live catalog suggestions. To route Opus requests to Astra, enter the complete
target `codex:gpt-6-astra`, or configure the same target directly:

```sh
CLAUDEX_MODEL_MAP='{"opus":"codex:gpt-6-astra"}' uv run claudex-gateway
```

The `codex:` prefix selects the Codex backend, and the gateway forwards the
`gpt-6-astra` suffix unchanged. Accepting this mapping confirms only the local
routing contract; it does not confirm that the selected Codex account can use
the model. The upstream service remains authoritative and may reject the
request. A successful connection-test status alone does not prove that the
upstream served the exact model unless its response makes model identity
observable.

### Codex model IDs and speed support

The same open-ended mapping contract accepts `codex:gpt-6.1-sol` and future
Codex IDs without a gateway update. Sol 6.1 is also a no-CLI suggestion; a preset
or an accepted manual mapping does not establish account access.

The global Codex tier setting is applied per target model, not per Claude-facing
alias. Mixed mappings can therefore send Ultrafast for one advertised model and
Standard for another. `GET /admin/providers/codex/capabilities` includes mapped
IDs even when absent from the catalog, explains unknown versus unsupported tier
support, and shows configured versus applicable request tiers without running
inference. See [capability status and refresh](providers.md#capability-status-and-refresh).

An ordinary `POST /admin/test` stays untiered. Only an explicit `service_tier`
field opts into a tier probe, which can consume allowance; connection success
alone still does not confirm the requested tier. See
[explicit tier diagnostics](providers.md#explicit-tier-diagnostics) for the
requested, sent, and backend-confirmed fields.

## Custom provider targets

Custom provider names become model-map prefixes. The configured family, not the
name, selects the wire behavior. For example, a provider named
`openai-by-name` can still use `anthropic_compatible` and the Anthropic Messages
wire when configured in that family.

OpenAI-compatible entries retain the required `wire_api: "responses"` schema and
live catalog behavior. Anthropic-compatible entries require `base_url` and
accept an optional `api_key` and an optional `tool_schema_regex_compat` boolean.
Omit `api_key` for an unauthenticated upstream; explicitly empty or
whitespace-only keys are invalid. Their versioned prefix receives exactly
`/messages`, they require manual model IDs, and token counting uses the local
approximate characters/4 fallback. See [Custom providers](custom-providers.md#custom-providers).

## Mixing Claude and Codex models

With this map, `/model opus` and background haiku tasks run on Codex while
fable and sonnet use Anthropic passthrough:

```sh
CLAUDEX_MODEL_MAP='{"opus":"codex:gpt-5.6-sol","haiku":"codex:gpt-5.6-luna"}' \
uv run claudex-gateway
```

**Default passthrough** forwards client credentials and beta headers to
Anthropic. Use a valid Anthropic credential, such as Claude Code's own OAuth
token, not `ANTHROPIC_AUTH_TOKEN=dummy`. The body keeps its original bytes
unless [incompatible server-tool history](#server-tool-history-across-backends)
needs repair.

**A local token authenticates the client to the gateway.** When
`CLAUDEX_LOCAL_TOKEN` is configured, clients must send it as
`Authorization: Bearer <local-token>`. Default passthrough forwards that same
header to Anthropic, which may reject it. To keep the token local, use managed
passthrough rather than relying on a substring key such as `claude`. Unmatched
names, missing or non-string models, and unparseable JSON still reach
passthrough, including on `/v1/messages/count_tokens`.

**Managed passthrough** keeps those credentials separate. With a
[selected account](claude-accounts.md#serving-with-a-registered-account-account-use),
the gateway uses that account alone when routing is disabled. In `fallback`
mode it tries the selected account first if eligible; without a selection it
uses default passthrough. [Balanced routing](claude-accounts.md#balanced-routing-across-the-pool)
uses the pool even without a selection.

Managed requests still require the local token when configured. The gateway
strips client `Authorization` and `x-api-key` headers, supplies the serving
account's OAuth token and ensures the OAuth beta is present. In addition to
history repair, it replaces an existing `account_uuid` in the JSON string
`metadata.user_id` with the serving account's UUID or removes it if unavailable.

### Server-tool history across backends

Some Messages-compatible providers perform internal operations such as
`analyze_image` and emit a `server_tool_use` followed by a `tool_result` inside
the assistant response. Those are not client-executed function calls. Native
Anthropic rejects their nonstandard server-tool IDs, while Responses rejects a
function-call output if its server-side call was omitted during translation.

Before either Messages replay or Responses translation, the gateway converts
incompatible server calls and their assistant-side results to ordinary text.
It retains the tool name, input, result content, error indication, and cache
control without fabricating a client call or discarding the analysis. Pairing
covers consecutive assistant messages, because streaming clients may store one
response in several records. A user turn ends that pairing scope; later client
calls reusing an ID keep their own results.

Normal client `tool_use`/user `tool_result` pairs are not reclassified.
Messages-compatible replay also retains valid native Anthropic server-tool
blocks. Unrelated orphan client results are not silently deleted. Existing
transcript files remain unchanged: repair is applied to the outgoing request only.

Responses web-search calls are exposed to Claude Code using valid
`srvtoolu_gateway_...` IDs. A call and its result share the same ID. Repeated
events identified by the same upstream call ID or output index do not produce
duplicate blocks.

Responses results do not contain Anthropic's native `encrypted_content`. Before
replaying that history, the gateway converts the synthetic
call and result blocks to text, preserving their search input, result titles,
URLs, and other result data. It also converts blocks to text when their server-tool
IDs lack the required `srvtoolu_` prefix or contain invalid characters. Native-ID
search results missing `encrypted_content` are converted together with their
matching calls.

The same repair applies to Anthropic passthrough, registered-account routing,
Kimi, custom Messages providers, native token counting, Anthropic compaction
reroutes, and built-in or custom Responses providers. Existing client
transcripts are not modified. Messages-compatible replay leaves native Anthropic
search calls and signed results untouched, including their citations. Responses
instead replays native search history as text, preserving the recoverable
plaintext search input, source titles, and URLs. Opaque `encrypted_content` is
omitted, not treated as useful text. Requests that need no repair keep the usual
passthrough behavior.
