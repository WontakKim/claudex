# Providers

The built-in Codex, Kimi, and Grok providers reuse their CLI authentication:
the Codex CLI's `~/.codex/auth.json`, the Kimi Code CLI's `~/.kimi-code`
credential store, and the Grok CLI's `~/.grok/auth.json`, each refreshed in
place like the CLI itself does. Custom providers are different: they use static
credentials from gateway configuration and do not participate in CLI login,
OAuth, or refresh flows.

## Codex

- For Codex targets: a logged-in [Codex CLI](https://github.com/openai/codex)
  (`codex login`)

Launch Claude Code through the gateway:

```sh
ENABLE_TOOL_SEARCH=true ANTHROPIC_BASE_URL=http://127.0.0.1:8787 claude
```

A logged-in Claude Code needs no token setup: it attaches its own credentials,
which the Codex path never uses and the passthrough path forwards to Anthropic
untouched.

A shell alias covers the launch part:

```sh
alias claudex='ENABLE_TOOL_SEARCH=true ANTHROPIC_BASE_URL=http://127.0.0.1:8787 claude'
```

To run only some Claude models on Codex and keep the rest on the real
Anthropic API, see
[Mixing Claude and Codex models](model-mapping.md#mixing-claude-and-codex-models).

### Behavior

Supports streaming and non-streaming responses.

Translates text, images, PDF documents (base64 `application/pdf` blocks in
user messages — other document forms are rejected with a clear error rather
than silently dropped), thinking/reasoning blocks, function calls and
results (with 64-char-safe names for long MCP tool namespaces), usage,
stop reasons, and native web search; mid-conversation `system` messages
keep operator authority as Responses `developer` messages.

### MCP tool search and context usage

Claude Code disables tool search by default for a non-Anthropic base URL. With
many MCP tools, that loads their full schemas into the first request even when
the prompt is short. The bundled `claudex` launcher (see
[From the macOS release](getting-started.md#from-the-macos-release)) enables
tool search unless `ENABLE_TOOL_SEARCH` is already set. For a shell alias or a
source installation, include the variable as shown above. Changing a gateway
request cannot enable a tool that the running Claude Code client has disabled.

Claude Code searches its catalog locally and sends the discovered definitions.
Responses routes preserve the selected names in search results, use stable
callable aliases for long names, and replay ordered tool additions, schema
redefinitions, removals, and explicit re-additions. Only the final active
functions are callable. Historical definitions and change records retain their
original order; historical references do not reactivate functions withdrawn by
explicit removal events. Classic clients can retain disconnected tools in their
catalog without a removal event, so live availability and permissions still
belong to the client's executor. Tool errors remain errors in the translated
conversation.

Responses routes validate callable function schemas locally before ordinary
Responses inference and when estimating tokens. An invalid parameter schema,
an unsupported root `$schema` dialect, or a `$ref` that cannot be resolved
within the schema returns HTTP 400 `invalid_request_error` on `/v1/messages`
and `/v1/messages/count_tokens`. Catalog lookups can precede validation. A
[compaction reroute](compaction.md#compaction-reroute) to native Messages can
succeed without the source route running this check.

The error names the function (a name that is not a valid Responses function
name appears as its `mcp__gw_` alias). The gateway never retrieves remote
schemas, so fix that MCP server's tool schema or disconnect the server.
With tool search disabled, every connected MCP tool is callable and therefore
checked.

The gateway also validates completed function arguments against the current
schema before emitting an executable call. Text and reasoning still stream,
while function calls wait for validation. If the arguments fail validation,
regex checks during argument validation exceed the 2-second budget for that
call, or the backend stream cannot be matched to one complete call, including a
stream that ends without a terminal event, no tool call is emitted. The gateway returns an API error
instead: an `error` event on a streaming response, or HTTP 502 on a
non-streaming one.

On the Codex route, a client `ToolSearch` call containing only `query` can omit
`max_results` when the active client schema requires it and declares a numeric
default for it. The gateway supplies that client default before validation; it
does not use the native Codex `tool_search` default or translate its `limit` key.
Explicit values, including `null`, are validated as supplied. Other tools and
providers do not receive defaults.

For a missing required argument, the error names the missing keys at the failing
object, including nested objects. It does not guess which branch of `anyOf` or
`oneOf` should have matched. For schema mismatches or invalid JSON/object
arguments, find the `tool_validation_failure` warning in the gateway logs or
dashboard **Log** tab.
The warning contains a JSON object with the routed `provider`, the final
transmitted `upstream_model` target (not the Claude-facing requested alias), the
triggering Responses `event_type`, and `item_type`. A terminal snapshot failure
is labeled `response.completed` or `response.incomplete`, not as a separate item
event. The target identifies what the gateway sent, not independent confirmation
of which model the provider executed.

The diagnostic includes the validation rule and, for a `required` failure,
`required`, `present`, and `missing` key metadata for that object. Each contains
`names`, `count`, `redacted_count`, and `omitted_count`. Only ordinary declared
key names are shown: at most 16 names per list, each at most 64 ASCII identifier
characters. Unknown or unsafe names are counted but redacted; additional safe
names are counted as omitted. Paths include only bounded, declared safe property
names, with other segments redacted. Unavailable or inapplicable key metadata is
`null`; absent route or event context is `unavailable`, never inferred from the
requested alias.
Unsafe route labels are `redacted`.

Argument values, prompts, conversation content, authentication data, raw schemas
or payloads, and validation-library exception messages or tracebacks are
deliberately absent from these diagnostics. Successful responses are unchanged.
Diagnostics do not repair arguments, inject defaults, retry a call, or relax the
schema. They describe newly observed failures only; they cannot recover an
unrecorded field or model from a past failure.

This bridge uses ordinary Responses functions. It does not reproduce Anthropic's
position-specific schema rendering or guarantee the same prompt-cache behavior.
Mapped token counting estimates the prepared prompt, while response usage remains
the backend's reported usage. A Claude-facing model name or `[1m]` suffix does not
establish the actual mapped backend's context capacity.

Unmapped Anthropic requests keep their original tool protocol. Native
Anthropic-compatible providers remain responsible for accepting that protocol;
use `ENABLE_TOOL_SEARCH=false` if a particular upstream does not support it.
Anthropic's hosted `tool_search_tool_*` API tools are a different protocol from
Claude Code's client `ToolSearch`; Responses routes reject them with HTTP 400
instead of converting them into functions.

### Model suggestions

The dashboard's Codex add-node suggestions come from the live catalog when
`codex --version` is available. The gateway uses the newer of the installed
CLI version and its verified bundled client version (0.157.1) for both the
catalog request and its User-Agent. After a 60-second cache expires, the
next suggestion or capability request checks the installed version again, so
updating Codex does not require restarting the gateway. If the CLI is not
installed, suggestions use a short built-in list, including `gpt-6.1-sol`,
without fetching the catalog or requiring Codex credentials. A CLI that cannot
report its version or a failed live catalog request produces a visible dashboard
error rather than falling back to that list. Manual and live model IDs remain
open-ended; suggestions are not a model allowlist. These presets do not establish
context windows, accelerated-tier availability, or account entitlement; that
metadata comes from the authenticated catalog.

### Fast mode

Codex has three gateway selections:

| Selection | Setting/API value | Outbound `service_tier` |
| --- | --- | --- |
| Standard | unset, empty environment value, or runtime `null` | omitted |
| Fast | `fast` | `priority` |
| Ultrafast | `ultrafast` | `ultrafast` |

Opt in through `codex.service_tier` in `settings.json`,
`CLAUDEX_CODEX_SERVICE_TIER`, or the [runtime settings API](configuration.md#codex-service-tier).
Accelerated requests can consume your allowance differently under the provider's
policy. Neither the selection nor a plan label such as ProMax establishes
entitlement, a fixed usage multiplier, or an actual speedup.

The authenticated catalog must advertise the exact wire tier ID for each model.
A model that does not advertise the selected tier uses Standard. Missing,
incomplete, or unavailable metadata cannot prove that a missing tier is
unsupported; its support is **unknown**. Valid advertised IDs remain usable even
if another catalog entry is malformed. Both fallbacks emit a warning and remain
visible in capability status. One unsupported model does not disable accelerated requests for another
supported model under the same global setting. Kimi, Grok, and custom providers
are unaffected.

#### Capability status and refresh

These admin endpoints retain the local Host and `CLAUDEX_LOCAL_TOKEN` guards.
If `CLAUDEX_LOCAL_TOKEN` is set, add `Authorization: Bearer <local-token>` to the
requests below. Reading or refreshing capabilities fetches metadata only;
neither endpoint runs inference or a speed probe:

```sh
curl http://127.0.0.1:8787/admin/providers/codex/capabilities
curl -X POST http://127.0.0.1:8787/admin/providers/codex/capabilities/refresh \
  -H 'Content-Type: application/json' -d '{}'
```

The existing model-suggestion endpoint keeps its `{"models": ["model-id", ...]}`
shape. The capability response is separate; this is an illustrative snapshot,
not evidence of your account's support:

```json
{
  "configured_tier": "ultrafast",
  "env_locked": false,
  "status": "ok",
  "reason": null,
  "fetched_at": 1790000000.0,
  "models": {
    "gpt-6.1-sol": {
      "supported_tiers": ["standard", "fast", "ultrafast"],
      "advertised_tier_ids": ["priority", "ultrafast"],
      "status": "supported",
      "reason": null,
      "applicable_tier": "ultrafast",
      "wire_tier": "ultrafast"
    }
  }
}
```

- `configured_tier` is the global `null`/`fast`/`ultrafast` selection.
  `env_locked` mirrors the runtime settings lock.
- Top-level `status` is `ok`, `stale`, or `unknown`; `reason` explains failures.
  `fetched_at` is the last successful snapshot's Unix timestamp in seconds, or
  `null` when none is available for the current identity.
- `models` includes catalog entries and mapped Codex IDs. `supported_tiers` lists
  known selections, including `standard`, or is `null` when no usable tier
  metadata is available. A partial catalog can retain known Fast support while
  Ultrafast remains unknown. `advertised_tier_ids` preserves valid catalog wire
  IDs, including IDs the gateway does not offer as settings.
- A model's `status` is `supported`, `unsupported`, or `unknown` for the configured
  selection. Standard is always applicable without accelerated metadata.
  `applicable_tier` is the tier request preflight can apply; `null` means Standard.
  `wire_tier` is its outbound value, not backend confirmation. Model `reason`
  explains why an accelerated selection cannot be applied.

Ordinary lookups cache successful metadata for 15 minutes and back off for
5 minutes after a fetch failure. Explicit refresh bypasses both timers and
updates the **same snapshot used by requests**, so an account upgrade can become
visible even with an unchanged token. Same-identity catalog failures preserve
last-known metadata with `status: "stale"` and its original timestamp. Effective
credentials, account, auth mode, or client-version changes invalidate it; an
unresolvable identity cannot reuse another login's metadata. An old in-flight
fetch cannot publish its snapshot or error into the new identity. Dispatch also
checks the current per-model snapshot. If auth or support changes after selection,
including a 401 retry, an unverified prior selection is dropped and the request
sends Standard until applicable capabilities are available.

#### Explicit tier diagnostics

`POST /admin/test` with only `{"target": "codex:gpt-6.1-sol"}` keeps the ordinary
lightweight, untiered connection check, regardless of the global tier setting.
It reads only the first event and fails if that event is an `error` or
`response.failed` rejection. A first `response.created` can still count as
connectivity even if an unread later event fails; `response.incomplete` alone is
not a definitive rejection. Ordinary success does not guarantee completed
inference. This first-event rule also applies to custom Responses routes.

Adding `service_tier` explicitly opts into a Codex tier probe; `null`, `fast`, and
`ultrafast` are accepted. This **runs inference and can consume allowance**. No
probe runs automatically on settings load, capability reads, or refresh. The
prompt is small, but Codex's output length cannot be capped by `max_tokens`; see
[Limitations](#limitations). The same admin guards apply; include the local-token
Bearer header when configured.

```sh
curl -X POST http://127.0.0.1:8787/admin/test \
  -H 'Content-Type: application/json' \
  -d '{"target": "codex:gpt-6.1-sol", "service_tier": "ultrafast"}'
```

The normal `{ok, status, latency_ms, target, response_model, detail}` result gains
`tier_diagnostic` only for an opted-in probe:

| Field | Meaning |
| --- | --- |
| `requested_tier` | Explicit selection: `null`, `fast`, or `ultrafast`; not the global setting |
| `sent_tier` | Final outbound payload's wire tier: `priority`, `ultrafast`, or `null` for omitted/Standard |
| `backend_confirmed_tier` | Exact `service_tier` reported in a backend response event, or `null`; never inferred from the request, a plan, or timing |
| `capability_status`, `capability_reason` | Per-model support decision and any unknown, unsupported, stale, or dispatch-identity explanation |
| `confirmation_status`, `confirmation_reason` | After a successful `response.completed`, `confirmed` when backend evidence matches the requested accelerated tier; `different` when it reports another tier; `reported` for a Standard probe with a reported backend tier; otherwise `unconfirmed` |

Opted-in tier probes require `response.completed` before reporting success. EOF
or a `[DONE]` marker without that event returns a failed connection test with
`confirmation_status: "unconfirmed"`, even if `response.created` reported the
requested tier. Observed reports remain in `backend_confirmed_tier`; they alone
do not prove successful completion. The latest backend tier through completion
overrides earlier reports. Explicit failed, incomplete, or error events also
return failed connection tests.
Unsupported/unknown selections can still run a Standard probe, with an explicit
capability explanation. `ok: true` means the connection worked, not that the
requested acceleration was confirmed. Probe `latency_ms` includes metadata and
stream processing; it is not a guaranteed speed measurement or billing estimate.

## Kimi

- For Kimi targets: a logged-in Kimi Code CLI (`kimi login`)

The gateway reuses the Kimi Code CLI login — no gateway-side login step.
With the CLI logged in (`kimi login`, tokens at
`~/.kimi-code/credentials/kimi-code.json`), route models to Kimi with a
`kimi:` prefix in the map:

```json
{
  "model_map": {"opus": "kimi:k3", "haiku": "codex:gpt-5.6-luna"}
}
```

Every value names its provider (`codex:`, `kimi:`, `grok:`, or a configured
custom prefix); a bare model name is rejected at boot and on `PUT`, so an entry
always says which backend serves it. Kimi's coding endpoint speaks the
Anthropic Messages API natively, so requests and responses — streaming and
non-streaming, thinking, tool use — use a near-verbatim relay. The gateway
swaps the upstream model name and credentials, restores the requested model
name in responses, and replays incompatible server-tool history as text; see
[Server-tool history across backends](model-mapping.md#server-tool-history-across-backends).

The model ID after `kimi:` bypasses the gateway untouched: it is sent to Kimi
exactly as written and never validated against a model list, so a newly
released model works the moment Kimi ships it — no gateway update needed. The
authoritative list of valid IDs is Kimi's own live catalog, which the gateway
exposes for map authoring and the Router's add-node suggestions:

```sh
curl http://127.0.0.1:8787/admin/providers/kimi/models
```

The endpoint requires a logged-in Kimi Code CLI and honors the same
`CLAUDEX_LOCAL_TOKEN` and Host guard as the other admin routes; the response
is Kimi's catalog verbatim, unshaped by the gateway. Copy the `id` exactly —
the catalog mixes naming styles (e.g. `kimi-for-coding` next to `k3`), which
is precisely why the gateway refuses to normalize them.

Kimi and static Anthropic-compatible custom providers share the generic native
Messages relay, including streaming and non-streaming response ownership and
requested-model restoration. Their transport policies remain separate. Kimi
keeps its existing CLI-derived authentication, live model catalog, and native
token counter. A static custom provider strips caller credentials, applies one
configured Bearer credential, has no catalog or remote token counter, and does
not refresh or retry authentication. See [Custom providers](custom-providers.md#anthropic-compatible-schema).

## Grok

- For Grok targets: a logged-in [Grok CLI](https://github.com/xai-org/grok-build)
  (`grok login`)

The gateway reuses the Grok CLI login — no gateway-side login step. With the
CLI logged in (`grok login`, tokens at `~/.grok/auth.json`, or
`grok login --api-key` for a plain Grok API key), route models to Grok with a
`grok:` prefix in the map:

```json
{
  "model_map": {"opus": "grok:grok-4.5", "haiku": "codex:gpt-5.6-luna"}
}
```

Grok speaks the same Responses API family as the Codex backend, so requests
reuse the full Claude → Responses translation (streaming and non-streaming,
thinking, tool use); only the wire quirks differ. On the way out the gateway
drops the fields Grok rejects (`previous_response_id`, `stream_options`,
`stop`, …) and adapts reasoning: models with thinking levels
(`grok-4.5`, `grok-4.3`, `grok-3-mini`, `grok-3-mini-fast`,
`grok-4.20-multi-agent-0309`) keep the effort, clamped to Grok's
`low`/`medium`/`high` vocabulary, while every other model runs without a
reasoning config — sending one to a non-thinking model fails upstream.
A newly released thinking model simply runs at its default effort until the
gateway's list catches up.

The gateway uses the newer of the installed `grok --version` and its verified
bundled client version (0.2.93) for both `x-grok-client-version` and User-Agent
on Responses and model catalog requests. After a 60-second cache expires, the
next request checks the installed version again, so updating Grok does not
require restarting the gateway. If the CLI is absent or cannot report its
version, the gateway falls back to the bundled version.

## Custom providers

Named custom routes can use either the OpenAI Responses wire family or the
Anthropic Messages wire family. Provider names do not select behavior; the
configured family and its `wire_kind` do. Static Messages providers support
only the configured versioned prefix plus `/messages`, require manually entered
model IDs, and use local approximate token counting. Health confirms their
configuration and route binding without contacting the remote service;
`POST /admin/test` performs the explicit remote Messages verification.

The complete schemas, authentication boundaries, dashboard semantics, and
validation scope are in [Custom providers](custom-providers.md#custom-providers).
No custom provider is added to built-in usage or billing views.

## Responses stream liveness

Streaming Codex, Grok, and custom Responses routes, including custom Responses
compaction destinations, emit SSE `ping` events every 10 seconds while no
translated event is ready. Pings begin only
after the first upstream event has been received; earlier failures keep their
normal HTTP status. A ping keeps the connection active without reporting
content, usage, model progress, or success.

After 600 seconds without a translated event, the gateway sends an `error`
event with type `api_error`, closes the upstream stream, and stops pinging.
Upstream comments, unknown events, and buffered function arguments do not reset
this timer. Real translated output resets it, so actively delivering streams
can run longer than 600 seconds. Arguments held for schema validation remain
subject to the same inactivity bound.

These intervals are fixed, not configurable. They do not apply to non-streaming
aggregation, native Messages or Anthropic passthrough, native Claude or custom
Messages compaction destinations, or admin diagnostics. The limit bounds the
gateway's wait, not the provider's compute time.

## Limitations

Two Anthropic contract points cannot be preserved on the Codex path and are
explicit choices, not bugs:

- `max_tokens` is validated but not enforced: the Codex backend rejects the
  Responses `max_output_tokens` parameter, so mapped requests cannot cap
  output length upstream and the gateway does not enforce a local token limit.
- `POST /v1/messages/count_tokens` for Codex-mapped models returns a
  characters/4 estimate. Mapped prompts are never sent to Anthropic just to
  be counted and no Codex tokenizer is available, so treat the number as a
  rough gauge for context-usage display, not an exact count for billing or
  hard limits. Kimi-mapped models use Kimi's native counter (falling back to
  the same estimate when it is unavailable), and unmapped models pass through
  to Anthropic's real counter.
