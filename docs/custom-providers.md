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
abort startup. Startup also fails when an Anthropic-compatible provider's
`api_key` appears inside any custom provider name or `base_url`, or when any
custom provider's `api_key` appears inside an Anthropic-compatible provider's
name or `base_url`.

Custom providers are edited in `settings.json` only; the dashboard does not
provide provider CRUD. Restart the daemon after changing a provider definition.
`CLAUDEX_CUSTOM_PROVIDERS` accepts the same `custom_providers` object as
JSON-encoded text and, when set, replaces the `settings.json` value.
`CLAUDEX_CUSTOM_PROVIDERS=''` disables all custom providers; a `model_map`,
`context_window_map`, `model_reasoning_effort_map`, or
`model_reasoning_summary_map` target that still names one of them then fails
startup as an unknown or non-applicable provider prefix.

## OpenAI-compatible schema

Each `custom_providers.openai_compatible` entry supports these fields:

- `wire_api`: required; must be exactly `"responses"`. The backward-compatible
  `wire_api="responses"` contract remains required; Chat Completions upstreams
  are not supported.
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
for a specific target by `model_reasoning_effort_map` (see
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

A mapped request uses the existing Claude-to-Responses translation path. Apart
from the optional effort mapping and target-scoped summary omission, the
translated payload is sent as produced:
custom providers do not receive the built-in Codex or Grok payload sanitizers,
`max_output_tokens` injection, or automatic reasoning-effort clamping.
Context-overflow phrase detection may not recognize
an upstream's wording; use an exact provider-prefixed
`context_window_map` override when catalog metadata is unavailable or
insufficient.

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
the declared root dialect for local validation.

The same [Responses checks](providers.md#mcp-tool-search-and-context-usage) apply:

- Before ordinary Responses inference and during token counting, an invalid
  active function schema, an unsupported root `$schema` dialect, or a `$ref`
  that cannot be resolved within the schema returns `400 invalid_request_error`
  on `/v1/messages` and `/v1/messages/count_tokens`. Catalog lookups can run
  first, and a native Messages compaction reroute can bypass this check.
- Each completed upstream function call is validated against the latest
  definition of that tool before a `tool_use` block is emitted. Arguments that
  fail validation end the response with an API error instead of a tool call: a
  stream `error` event, or `502` for a non-streaming request.
- `pattern` and `patternProperties` regexes use ECMAScript semantics, as a
  JavaScript schema validator would apply them; for example, `^\p{Lu}+$`
  matches uppercase letters in any script. The gateway evaluates them with the
  Node.js runtime bundled in its `playwright` dependency. If that runtime is
  missing, a request whose active tool schemas contain a regex is rejected with
  `400`.

### Target-scoped reasoning policies

When a single custom `openai_compatible` provider serves models with different
reasoning requirements, two top-level settings override reasoning transmission
for `<provider>:<upstream-model-id>` targets using ordered exact keys and
opt-in regular expressions:

- `model_reasoning_effort_map` (`CLAUDEX_MODEL_REASONING_EFFORT_MAP`): optional;
  defaults to `{}`. Ordered JSON object mapping exact targets or `^`-prefixed
  regex selectors to JSON objects that remap effort strings, using the same
  vocabulary as `reasoning_effort_map` (`none`, `minimal`, `low`, `medium`,
  `high`, `xhigh`, or `max`).
- `model_reasoning_summary_map` (`CLAUDEX_MODEL_REASONING_SUMMARY_MAP`):
  optional; defaults to `{}`. Ordered JSON object mapping exact targets or
  `^`-prefixed regex selectors to strict JSON booleans (`true` or `false`).

Both settings are read at startup only; restart the gateway after editing
`settings.json` or changing the environment variables. Setting either
environment variable replaces the corresponding `settings.json` object, and an
empty environment string (`""`) clears it to `{}`.

**Selector syntax and provider scoping.** Each key is either an exact target or
an explicit regex selector:

- **Exact keys** (keys not starting with `^`) match the literal
  `<provider>:<upstream-model-id>` target. Punctuation such as `.` is treated
  literally and never interpreted as a regular expression.
- **Regex keys** (keys starting with `^`) explicitly opt into Python regular
  expressions, such as `^wrtn:vendor/model-[ab]$`. The pattern source and
  escapes are preserved intact and evaluated with full-match semantics against
  the complete final routed upstream target `<provider>:<upstream-model-id>` —
  never against Claude-facing aliases or substrings.
- The provider segment immediately after `^` and before the first `:` must be
  one literal configured `custom_providers.openai_compatible` provider name;
  provider wildcards and alternations (such as `^.*:model` or
  `^(wrtn|other):model`) are rejected. Each regex rule is also bound to that
  declared provider at runtime, so an alternation inside the model expression
  cannot match a different provider.

**Validation.** Unknown providers, built-in providers (`codex`, `kimi`, `grok`,
`claude`, `anthropic`), `anthropic_compatible` custom providers, missing
prefixes, empty model IDs or model patterns, duplicate canonical exact targets,
invalid Python regex syntax, invalid effort names, non-boolean summary values
(such as `null`, `0`, `1`, `"true"`, or `"false"`), and non-object values
(including JSON `null` in `settings.json`) abort startup. Model IDs remain
open-ended and are not checked against a live `/models` catalog.

**Declaration order and key-order preservation.** Both exact and regex entries
are scanned together in declaration order. The first matching selector chooses
its entire value and stops the scan; later entries are never consulted or
merged. Exact keys have no special priority over an earlier matching regex, and
overlapping or shadowed later rules are allowed intentionally, so place
specific exceptions before broader patterns. Declaration order is preserved
from `settings.json` and environment JSON through validation, client snapshots,
and settings-file persistence — do not sort keys in these objects when editing
or formatting `settings.json` (for example, avoid `jq -S`).

**Transport boundary.** Both policies run in the shared OpenAI-compatible
Responses client immediately before transmission, so ordinary `/v1/messages`
calls, custom compaction reroute destinations, and `/admin/test` probes all
apply the same rules to their final upstream target. Built-in providers and
native Messages routes are unaffected.

**Effort precedence and one-pass lookup.** For ordinary requests and compaction
reroutes, the original effort comes from Claude-to-Responses translation or the
global `reasoning_effort` override. For `/admin/test` it is always `low` before
mapping. The gateway selects the first matching `model_reasoning_effort_map`
entry, if any, then looks up that original `reasoning.effort` once:

1. If the selected rule's map contains that original effort, its mapped value
   is sent.
2. Otherwise — including when the selected rule's map is `{}` or when no model
   rule matches — if the provider's `reasoning_effort_map` contains that
   original effort, the provider's mapped value is sent.
3. Otherwise, the original effort is sent unchanged.

A missing effort in the first matching rule never falls through to a later
matching model rule, and mappings are never chained: a selected result is not
re-looked up in any map.

**Independent summary control.** `model_reasoning_summary_map` selects its
first matching rule independently of effort mapping:

- A first match of `false` is terminal and removes only `reasoning.summary`
  when it is present in the outbound `reasoning` object (it does not fall
  through to later rules).
- A first match of `true` is terminal and preserves existing behavior (for
  example, exempting a specific model placed before a broader `false` pattern).
- No matching rule preserves existing behavior.
- Neither value creates a missing `reasoning` or `reasoning.summary` field, and
  neither removes `include`, `input` reasoning items, or any other request
  field.

For example, when a provider-wide fallback maps `xhigh` to `high`, most models
under `wrtn:vendor/model-*` reject `reasoning.summary` and remap `medium` to
`low`, while `wrtn:vendor/model-a` supports summaries and needs only the
provider-wide fallback:

```json
{
  "model_map": {
    "sonnet": "wrtn:vendor/model-a",
    "haiku": "wrtn:vendor/model-b"
  },
  "custom_providers": {
    "openai_compatible": {
      "wrtn": {
        "wire_api": "responses",
        "base_url": "https://responses.example/api/v1",
        "api_key": "replace-with-static-key",
        "reasoning_effort_map": {
          "xhigh": "high"
        }
      }
    }
  },
  "model_reasoning_effort_map": {
    "wrtn:vendor/model-a": {},
    "^wrtn:vendor/model-[ab]$": {
      "medium": "low"
    }
  },
  "model_reasoning_summary_map": {
    "wrtn:vendor/model-a": true,
    "^wrtn:vendor/model-.*": false
  }
}
```

With this configuration, requests routed to `wrtn:vendor/model-a` hit the exact
first rules (`{}` for effort, `true` for summary), so they keep `medium`, fall
back to the provider-wide `xhigh` -> `high` mapping, and preserve
`reasoning.summary` without consulting the later regex rules. Requests routed
to `wrtn:vendor/model-b` match the regex rules, mapping `medium` to `low`,
falling back to `xhigh` -> `high`, and omitting `reasoning.summary`. Placing
the regex entries before `"wrtn:vendor/model-a"` would shadow the exact rules.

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
Without it, the request carries neither authentication header; caller credentials
are never forwarded. Configured authentication is static: there is no browser or
CLI OAuth flow, refresh, or automatic retry after `401` or `429`.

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
transport capabilities are not: Kimi has its existing CLI-derived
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

Model IDs for catalog-less providers must be entered manually in the Router's
existing model field. Catalogs are autocomplete only for providers that expose
one; manual IDs remain valid for every custom provider.

Use the dashboard connection test or call `POST /admin/test` with a complete
`provider:model` target to perform one remote Messages verification before
wiring a model. The test does not turn health readiness into a persistent remote
entitlement guarantee.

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
URL. Live compatibility is guaranteed only for the exact provider surfaces and
operations that have been validated live.
