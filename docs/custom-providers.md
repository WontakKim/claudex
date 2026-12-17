# Custom providers

Custom providers add named model-map prefixes without adding a built-in vendor.
The gateway supports two families:

- `custom_providers.openai_compatible` for OpenAI Responses-compatible upstreams.
- `custom_providers.anthropic_compatible` for Anthropic Messages-compatible upstreams.

Registered providers can also be explicit [compaction reroute
destinations](compaction.md#compaction-reroute), using `<name>:<model-id>`.
This uses the same backend configuration and configured authentication as a
normal custom route, not client Anthropic credentials. Both Responses and
Messages destinations are supported, but only overflowing compaction requests
mapped to Responses sources trigger rerouting. Provider registrations are fixed
for the process lifetime; restart after changing their definitions. Changing
only the compaction target through the running gateway takes effect without a
restart. The dashboard accepts manual model IDs even without a working catalog;
saving does not verify the model remotely.

Define either or both families in `~/.claudex/settings.json`:

```json
{
  "model_map": {
    "haiku": "responses-local:upstream-small",
    "opus": "messages-local:upstream-large"
  },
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

Provider names must match `^[a-z][a-z0-9-]{0,31}$`, must be unique across
families, and cannot be `codex`, `kimi`, `grok`, `claude`, or `anthropic`.
The model ID after the provider prefix is supplied by the operator and is sent
upstream without a gateway model allowlist. Unknown families or entry keys
abort startup.

Keep every `api_key` out of **all** custom provider names and `base_url` values.
If either the key or the public field belongs to an Anthropic-compatible
provider, the overlap prevents startup. Overlap between Responses providers
(including within one provider) can pass startup validation but makes
`GET /admin/settings/mapping` return `500` and the affected provider report a
binding error in `/health`.

Custom providers are edited in `settings.json` only; the dashboard does not
provide provider CRUD. Restart the daemon after changing a provider definition.
`CLAUDEX_CUSTOM_PROVIDERS` accepts the same `custom_providers` object as
JSON-encoded text and, when set, replaces the `settings.json` value.
`CLAUDEX_CUSTOM_PROVIDERS=''` disables all custom providers. Startup fails if
`model_map`, `model_policies`, or `compaction.model` still references a
disabled provider.

## OpenAI-compatible schema

Each `custom_providers.openai_compatible` entry supports these fields:

- `wire_api`: required; must be exactly `"responses"`. Chat Completions
  upstreams are not supported.
- `base_url`: required; an HTTPS URL, except that plain HTTP is allowed for loopback
  hosts. It may contain a path prefix. The gateway appends `/responses` for
  inference and `/models` for catalog discovery.
- `api_key`: optional; a non-empty static credential when provided. Omit it for
  an upstream that does not require authentication. Without it, inference and
  catalog requests carry no gateway-supplied authentication header. The gateway
  does not perform OAuth or credential refresh for this family.
- `reasoning_effort_map`: optional; a JSON object mapping Responses effort
  strings to effort strings for an upstream that supports only a subset. Keys
  and values must be exactly `none`, `minimal`, `low`, `medium`, `high`, `xhigh`,
  or `max`. Invalid values, including integers and `null`, abort startup.

For example, add this field to an OpenAI-compatible provider entry whose
upstream rejects `minimal` and `medium` but accepts `low`:

```json
{
  "reasoning_effort_map": {
    "minimal": "low",
    "medium": "low"
  }
}
```

The map applies to every model routed through that provider unless overridden
for a specific target by `reasoning.effort_map` in `model_policies` (see
[Target-scoped reasoning policies](#target-scoped-reasoning-policies)). Each
outgoing `reasoning.effort` is looked up once immediately before transmission.
For inference, the input is the translated effort or the global
`reasoning_effort` override. Connection tests use the same mapping but start
from `low`, regardless of that override. Only explicit matches are replaced;
mappings are not chained. Unlisted values, missing reasoning fields, and other
request fields are preserved. An omitted map or `{}` preserves the default
behavior. This setting does not select a vendor, infer model capabilities, or
send vLLM-specific template parameters. It is not supported by the
Anthropic-compatible family.

A mapped request uses the Claude-to-Responses translation path. Apart
from the optional effort mapping and target-scoped summary omission, the
translated payload is sent as produced:
custom providers do not receive the built-in Codex or Grok payload sanitizers,
`max_output_tokens` injection, or automatic reasoning-effort clamping.
Context-overflow phrase detection may not recognize
an upstream's wording. Set `context_window` for the exact target in
[`model_policies`](configuration.md#model-policies) when catalog metadata is
unavailable or insufficient.

Streaming requests share the [Responses stream liveness](providers.md#responses-stream-liveness)
behavior: 10-second SSE pings after first-event prefetch and a 600-second
translated-output inactivity limit, including while function arguments are
buffered. These are fixed relay intervals, not custom-provider settings.

An upstream `401` is returned as an upstream error. The gateway does not refresh
or retry a custom OpenAI-compatible credential.

This family preserves regex syntax in function schemas. Codex-only regex
rewriting does not apply, and `tool_schema_regex_compat` is not a valid key
for this family. As on other Responses routes, the gateway omits the root
`$schema` from outbound `parameters`, defaults a missing `type` to `"object"`,
and adds `properties: {}` to object schemas missing `properties`. It restores
the declared root dialect for local validation. For root function definitions,
a missing or non-object `input_schema` (including `false`) becomes an object
schema that accepts arbitrary keys. Inline custom tool definitions require an
object schema with `type: "object"`.

The same [Responses checks](providers.md#mcp-tool-search-and-context-usage) apply:

- Before ordinary Responses inference and during token counting, an invalid
  prepared function schema, an unsupported root `$schema` dialect, or a `$ref`
  that cannot be resolved within the schema returns `400 invalid_request_error`
  on `/v1/messages` and `/v1/messages/count_tokens`. Catalog lookups can run
  first, and a native Messages compaction reroute can bypass this check.
- Each completed upstream function call is validated against the latest
  definition of that tool before a `tool_use` block is emitted. Arguments that
  fail validation produce an API error instead of that call: an SSE `error`
  event, or `502` for a non-streaming request. A streaming error cannot retract
  valid calls already sent to the client.
- `pattern` and `patternProperties` regexes use ECMAScript semantics, as a
  JavaScript schema validator would apply them; for example, `^\p{Lu}+$`
  matches uppercase letters in any script. The gateway evaluates them with the
  Node.js runtime bundled in its `playwright` dependency. If that runtime is
  missing, a request whose active tool schemas contain a regex is rejected with
  `400`.

### Target-scoped reasoning policies

Use the top-level [`model_policies`](configuration.md#model-policies) object
when models on one custom `openai_compatible` provider need different reasoning
settings. `model_map` still chooses the route. Policies apply to the final
upstream target for ordinary `/v1/messages` requests, compaction reroute
destinations, and `/admin/test` probes.

For example, this provider maps `xhigh` to `high` by default. One model accepts
summaries, but the rest of its family rejects them:

```json
{
  "model_map": {
    "sonnet": "custom:vendor/model.v1-a",
    "haiku": "custom:vendor/model.v1-b"
  },
  "custom_providers": {
    "openai_compatible": {
      "custom": {
        "wire_api": "responses",
        "base_url": "https://responses.example/api/v1",
        "reasoning_effort_map": {"xhigh": "high"}
      }
    }
  },
  "model_policies": {
    "custom:vendor/model.v1-a": {
      "context_window": 128000,
      "reasoning": {"summary": true}
    },
    "^custom:vendor/model\\.v1-.*$": {
      "reasoning": {"effort_map": {"medium": "low", "max": "high"}, "summary": false}
    }
  }
}
```

**Order and matching.** For each property, the first matching selector that
**defines that property** wins. In the example, both models map `medium` to
`low` and `max` to `high`. Model `v1-a` keeps its summary because the exact
entry sets `summary` first, but that entry leaves `effort_map` to the pattern.
Model `v1-b` omits the summary. Moving the pattern first would omit the summary
for both models, without changing the exact context window.

- Exact keys match the literal `<provider>:<model-id>`. Only the first colon
  separates the provider. Dots and additional colons in the model ID are literal.
- Keys starting with `^` are Python regular expressions matched against the
  **entire** final `<provider>:<model-id>`, never a Claude alias or a substring.
  Use `\\.` in JSON to match a literal dot. The provider between `^` and the
  first colon must be one literal registered `openai_compatible` name. Provider
  wildcards and groups are invalid; an alternation cannot cross providers.
- Exact keys have no implicit priority over patterns. Place exceptions first
  and avoid sorting the object when formatting the file. Unrelated settings
  updates preserve its order.

**Effort.** `reasoning.effort_map` uses the same effort names as the provider's
`reasoning_effort_map`: `none`, `minimal`, `low`, `medium`, `high`, `xhigh`, or
`max`. Requests and compaction reroutes start with the translated effort or the
global `reasoning_effort` override. Probes start with `low`. The gateway looks
up the original effort in the selected map. If the map is absent, empty (`{}`),
or lacks that effort, it uses the provider-wide mapping or leaves the effort
unchanged. A selected map never falls through to another selector. Mappings do
not chain. For example, adding `"effort_map": {}` next to `"summary": true`
above would leave `medium` unchanged on `v1-a` but still map `xhigh` to `high`.

**Summary.** `reasoning.summary` must be a JSON boolean. `false` drops only the
outbound `reasoning.summary` field. `true` or no matching definition preserves
it. Neither setting adds missing fields or changes `include` or reasoning items
in `input`.

**Validation and loading.** Reasoning settings are invalid for built-in and
`anthropic_compatible` providers. Unknown fields or providers, empty policy or
reasoning objects, `null`, and malformed targets or regexes stop startup.
Startup also fails if two distinct exact keys name the same target after
trimming whitespace around the provider and model ID. Model IDs are not
checked against a live catalog. The optional `CLAUDEX_MODEL_POLICIES`
environment variable replaces the whole ordered object with JSON text; an
empty string clears it. Restart to apply changes.

## Anthropic-compatible schema

Each `custom_providers.anthropic_compatible` entry requires `base_url` and
accepts optional authentication and compatibility fields:

- `base_url`: a versioned API prefix, such as an installation's documented
  `/v1` prefix. The gateway strips trailing slashes and appends exactly
  `/messages` for inference. A query string or fragment is invalid. As for the
  OpenAI-compatible family, HTTPS is required except for loopback HTTP hosts.
- `api_key`: optional; a non-empty static credential when provided. Omit it for
  an upstream that does not require authentication. Explicit empty strings,
  whitespace-only strings, and non-string values are invalid in both families.
- `tool_schema_regex_compat`: an optional JSON boolean, defaulting to `false`.
  Set it to `true` only when the configured upstream is known to reject
  ECMAScript Unicode property escapes in tool input schemas and accept the
  gateway's Python-compatible form. The setting is explicit per provider;
  provider names, URLs, and model IDs never enable it automatically.

When enabled, the gateway rewrites supported `\p{Cc}`, `\p{Cf}`, `\p{Zl}`,
and `\p{Zp}` escapes only at JSON Schema regex positions within
`tools[*].input_schema`. It preserves the surrounding native schema, including
`$schema`, defaults, examples, constraints, extension keywords, tool fields,
and all non-tool request content. Literal default/example data is not scanned.
Boolean schemas and schemas without a real property escape pass through
unchanged. The bounded translator rejects unsupported or semantically divergent
patterns, pattern-key collisions, and unsafe reference-plus-renamed-key
combinations with a local `400 invalid_request_error` before transport in both
streaming and non-streaming modes. With the option absent or `false`, every
native tool schema retains the default verbatim behavior.

There is no `wire_api` field for this family. The transport does not infer or
probe `/models` or `/messages/count_tokens`, and those operations must not be
added to `base_url`.

For each Messages request, the gateway removes caller `Authorization` and
`X-API-Key` credentials, removes connection-specific headers, removes the
Claude OAuth beta marker, and sends the configured credential as
`Authorization: Bearer <configured value>` only when `api_key` is provided.
Without it, the request carries neither authentication header. **Do not send
secrets in other headers**: headers such as `Cookie` can reach the provider.
Configured authentication is static: there is no browser or CLI OAuth flow,
refresh, or automatic retry after `401` or `429`.

The generic Messages relay supports streaming and non-streaming requests. It
changes the outgoing top-level model to the mapped upstream model, then restores
the Claude model requested by the caller in a non-streaming JSON response or the
streaming `message_start` event. Incompatible provider-internal tool history,
such as `analyze_image` calls with assistant-side results, and unsigned Responses
search history are [replayed as text](model-mapping.md#server-tool-history-across-backends).
This also repairs histories created before a backend switch. Other request
content remains structurally unchanged, except for the explicit
`tool_schema_regex_compat` adaptation described above when enabled. Normal
client tool calls and results, native thinking, and signature blocks pass
through without interpretation. Other streaming events are relayed unchanged
apart from normal response-header filtering and error handling.

The transport returns an open successful response to the generic relay. The
relay then owns and closes that response on normal completion, cancellation,
or stream failure. This ownership boundary is shared with Kimi, but the
transport capabilities are not: Kimi has CLI-derived
authentication, live catalog, and native token counter, while a static
Anthropic-compatible provider has only the configured Bearer credential and
`/messages` transport.

`POST /v1/messages/count_tokens` for this family never contacts a guessed
upstream token-count endpoint. It returns the gateway's local approximate
`max(characters / 4, 1)` count, which is suitable for a context-usage display,
not billing or hard context-limit decisions.

## Catalog, health, and dashboard semantics

`GET /admin/settings/mapping` lists each custom provider's `name`, `family`,
`wire_kind`, `base_url`, and `catalog_available`, plus
`tool_schema_regex_compat` for Anthropic-compatible entries. It never includes
`api_key`.

- Responses-family metadata uses `wire_kind: "responses"`, which the dashboard
  labels **Responses API**. Its current backend provides a catalog, so
  `catalog_available` is `true`. A successful health catalog lookup is shown as
  **connected**.
- Messages-family metadata uses `wire_kind: "anthropic_messages"`, which the
  dashboard labels **Anthropic Messages**. Static custom providers have no
  catalog, so `catalog_available` is `false`. The dashboard does not call the
  custom catalog endpoint and shows a healthy local binding as **configured**,
  not connected.

A configured state means the definition and route binding are ready. It does
not prove that the remote provider accepts the credential, model, Messages
shape, tools, thinking blocks, or streaming behavior. `GET /health` performs no
remote I/O for a catalog-less static Messages provider, even when that provider
is required by the model map.

Enter model IDs manually in the Router for catalog-less providers. For
Responses providers, the catalog suggests IDs but does not restrict manual
entry. **Readiness is separate**: `/health` requires a successful catalog
lookup for each mapped custom Responses provider, even with a manual model ID.
Overall [gateway readiness](getting-started.md#check-it-is-running) also
requires Codex credentials even if no model maps to Codex.

To verify a Messages provider before mapping a model, use the dashboard
connection test or call `POST /admin/test` with a complete `provider:model`
target. This sends a non-streaming `ping` request to the provider and can
consume allowance. Success verifies that request, not tools, streaming, or
future entitlement.

Custom providers do not appear in subscription usage or billing views.

## Compatibility and validation scope

The repository's deterministic tests cover generic dispatch independent of a
provider's name, streaming events outside `message_start`, streaming and
non-streaming model restoration, response ownership, header and credential
policy, and the local token-count fallback. The relay's top-level model-only
request rewrite is the basis for the tool, thinking, and signature preservation
described above. For the Responses family, deterministic tests also cover
schema normalization, preservation of regex syntax, local dialect checks, and
ECMAScript pattern enforcement on streamed and non-streamed function calls.
This coverage is not a live external-provider end-to-end validation, and whether
Claude Code retries after an argument-validation error has not been verified.

Z.AI is a possible use case for the generic Anthropic-compatible family only if
the exact provider surface is tested against this contract. It is not a
built-in provider: the gateway has no Z.AI default URL, constant,
vendor-specific branch, or model allowlist. Do not guess a versioned operation
URL. Test the exact provider endpoint, model, and operations you plan to use.
