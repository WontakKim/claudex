# Dashboard

The gateway serves a runtime dashboard at `GET /` for editing the model map,
selecting Codex request speed, managing Claude accounts, checking provider
readiness, and testing model connections before wiring them.

Opening `http://127.0.0.1:8787/` uses the same guarded admin API as the CLI:

- **Settings** contains the [compaction reroute](compaction.md#compaction-reroute),
  [Codex speed](#codex-speed-and-serving-capabilities), Claude account routing,
  and registered-account management. The speed selector lives in **General**.
  See [Claude accounts](#claude-accounts) below.
- **Status** shows built-in login and subscription usage plus custom-provider
  readiness. Kimi and Grok cards remain cosmetically hidden until a login or
  mapped route makes them relevant; this never affects routing or settings.
  Custom providers do not receive usage or billing cards. Codex plan labels
  show **Pro 200** for `pro`, **Pro 100** for `prolite`, **Pro 500** for
  `promax`, and **Plus** for `plus`. Unknown plan names remain escaped raw
  provider values; the usage API retains its original `plan_type`.
  ChatGPT Work and Codex share provider-reported usage and credits, including
  activity outside this gateway. Only reported usage windows are shown; a
  missing session window does not imply zero usage or an unlimited allowance.
  When the Codex account has reset credits, the Codex card can spend one to
  reset its usage windows immediately (`POST /admin/providers/codex/reset-credit`).
  Spending is irreversible. Only confirming in the dialog sends the request.
  If the request times out or the response is lost, **refresh the Codex card
  and check the credits and usage windows before confirming again**. The credit
  may already be spent. A retry can spend another credit if the gateway received
  a definitive outcome or restarted.
- **MCP** keeps gateway-wide Claude Code connection setup above per-backend
  sections, with GPT Pro session, ask concurrency, and diagnostics controls
  in the first backend card. See [GPT Pro MCP](#gpt-pro-mcp) below.
- **Log** reads `GET /admin/logs` and changes the persisted runtime log level
  through `PUT /admin/settings/log-level`.
- **Router** contains the **Router mapping** canvas and a shared
  [model connection test](#model-connection-test) for provider-prefixed targets.
  Targets are added through an in-canvas quick-add chooser.

Open the chooser with **Add node** at the board's bottom-right corner or
press Shift+A while the board itself has keyboard focus. Both stack new
nodes below the existing ones. To choose a lane instead, double-click or
right-click empty canvas. Nodes, ports, wires, and the
zoom controls never open it — right-clicking them keeps the native menu — and
the shortcut only fires while the board itself is focused, so typing in any
field cannot trigger it.

The chooser lists the providers the dashboard currently shows. Switching
providers clears the search and refocuses it. Enter adds the highlighted
option, initially the first matching catalog suggestion. If your ID isn't an
exact match, click **Manual entry** or use the arrow keys to highlight it and
press Enter. This preserves case and extra colons but trims surrounding
whitespace. Manual entry also works while the catalog is loading, after a
failure, or without a catalog.

The chooser closes on Escape, the **Close** button, an outside click, or leaving
the Router tab. It opens right-aligned above the add button with an 8px gap
between its bottom edge and the button's top edge, clamped inside the visible
canvas and viewport; the footer hint's own bottom padding is a separate 8px.

Committing stages the target as an unwired node; adding alone never wires,
marks the draft dirty, saves, or contacts a provider. Use the node's × to
remove it or wire it to a source to change the draft. Once the mapping differs
from the live map, **Discard** restores the live map and clears staged nodes;
**Apply** sends the complete draft to `PUT /admin/settings/mapping`. Duplicate
targets appear only once, and a duplicate commit keeps the chooser open. Contextually
placed nodes land at the clicked height, nudged down past any node already
occupying that lane; every other node keeps its position.

The Router board becomes view-only when `CLAUDEX_MODEL_MAP` overrides the
persisted map. The add button, the chooser, and every creation gesture are
disabled while this lock is active, and an open chooser closes when the lock
engages. This lock does not lock the independent Codex speed setting or tests.

## Codex speed and serving capabilities

The **Codex speed** row lives in **Settings > General**. Enter the local-token
prompt when authentication is required.

Before applying Ultrafast, read its contextual consumption notice: under the
current provider policy, **Ultrafast consumes included allowance at 8x Standard
and purchased credits at 6x Standard**. These are consumption ratios, not latency
or output-speed multipliers. A Pro 500 label does not establish entitlement, and
the dashboard never enables Ultrafast automatically. The notice stays visible
while Ultrafast is selected or still configured, even with a different draft.

1. Choose **Standard**, **Fast**, or **Ultrafast**. The selection is a draft until
   you press its **Apply** button; a changed draft shows the configured and
   not-yet-applied speeds. Standard saves `null` and omits the outbound tier;
   Fast uses `priority`; Ultrafast uses `ultrafast`, subject to each model's
   advertised support. Unknown or unsupported acceleration uses Standard.
2. Press the speed row's **Apply** to persist and apply the speed live. The
   loaded row returns to its compact selector, Apply, and contextual hint.
   Selecting or saving a speed does not run a model request.
3. **Reload settings** appears after a settings error. It reads the actual
   server selection and replaces the selector draft. A failed or invalid save
   keeps the draft and does not claim success: the server may already have
   persisted a change if its response was lost, so reload before retrying.

Failed settings reads disable the selector until a valid reload. With
`CLAUDEX_CODEX_SERVICE_TIER` set, the selector and Apply are read-only behind a
LOCKED band. A `409` conflict locks editing immediately and adopts state only
from a fresh settings GET. A failed conflict refresh stays locked until a valid
reload. The independent Router connection test remains available.

The speed setting does not establish model support or confirm the tier used by
a provider. To inspect or refresh serving metadata, including after an account
upgrade, use the guarded [capability status and refresh API](providers.md#capability-status-and-refresh).
The dashboard does not request this capability list on load or after settings
or mapping saves. The backend API remains separate from the model-suggestion
catalog used by the Router chooser; manual model IDs remain usable.

### Model connection test

In **Router**, enter a provider-prefixed target (`provider:model`) in **Model
connection test** below the board, then click **Test** or press Enter. The shared
action accepts built-in and configured custom-provider targets, including manual
model IDs and model suffixes with additional colons. It sends `POST /admin/test`
with only `target`, never `service_tier`, regardless of the configured Codex speed
or an unsaved General draft.

Test runs a real model probe; provider usage limits apply. A small prompt
does not bound Codex output length; see [Codex limitations](providers.md#limitations).
The button is disabled while a request is pending. Success shows latency and
`response.model`. For Responses providers, if the first event omits the model,
the displayed value falls back to the requested model ID. It does not confirm
which model served the request. Errors allow a retry. A local-token rejection
uses the dashboard's normal authentication prompt and retry path.
Connection success and latency do not confirm accelerated service or completed
inference; see the [ordinary connection-check semantics](providers.md#explicit-tier-diagnostics).

Explicit Codex tier probes remain available through the guarded
[diagnostic API](providers.md#explicit-tier-diagnostics), not through a separate
dashboard action. These opt-in requests run inference and can consume allowance.

## GPT Pro MCP

The MCP tab leads with gateway-wide connection setup, followed by one card per
MCP backend. GPT Pro is the first backend section:

- **Connect Claude Code** runs `claude mcp add` on the gateway host through
  **Add to Claude Code**, so the `claude` CLI must be on that process's `PATH`.
  Registration changes the user-scope MCP settings of the operating-system
  user running the gateway, not those of a user viewing the dashboard from
  another machine. When local authentication is enabled, registration stores
  the configured local token as a bearer header in that user's Claude Code MCP
  settings. A copyable user-scope command remains available as a manual
  fallback; replace its `<CLAUDEX_LOCAL_TOKEN>` placeholder when present and
  run it on the machine and as the user whose Claude Code should connect.
  The endpoint must be reachable from that machine. Restart Claude Code
  sessions after registration to load the tools.
- **GPT Pro** shows the saved ChatGPT Pro session and refreshes it once per
  minute while the tab is visible. It can start, monitor, and cancel an
  interactive ChatGPT sign-in. Its Diagnostics subsection runs the server-side
  doctor and displays the output. Sign-in opens a visible browser window on
  the gateway host, as `claudex-gateway gptpro login` does from a terminal,
  so either path needs a graphical session on that host.
- **Ask concurrency** limits how many GPT Pro ask tabs can run at once (1–10,
  default: 2). Selecting a value saves and applies it to the running daemon
  immediately; there is no Apply button. Editing pauses while saving or while
  settings are unavailable. A failed save restores the displayed last confirmed
  value; this does not roll back a change already accepted by the server. If
  the response is lost or invalid, leave and reopen the MCP tab to read the
  actual setting before retrying. The control is read-only with a LOCKED band
  while `GPTPRO_MAX_CONCURRENT_ASKS` is set in the gateway environment. Raising
  concurrency does not lift ChatGPT-side rate limits.

The tab uses these guarded admin API operations:

- `GET /admin/settings/gptpro` reads the concurrency limit and environment lock.
- `PUT /admin/settings/gptpro` persists and applies the concurrency limit live.
- `GET /admin/gptpro/session` reads the saved session state.
- `GET /admin/gptpro/login` reads the current login state.
- `POST /admin/gptpro/login` starts a login.
- `DELETE /admin/gptpro/login` cancels an active login or clears a completed one.
- `POST /admin/gptpro/doctor` runs the diagnostic.
- `GET /admin/gptpro/mcp` returns the endpoint and authentication requirement.
- `POST /admin/gptpro/connect` runs the user-scope Claude Code MCP registration.

A login temporarily owns the shared browser profile. GPT Pro asks are
unavailable while sign-in is starting, running, or being cancelled.

## Claude accounts

The Settings tab's **Claude accounts** category manages the accounts described in
[Claude accounts](claude-accounts.md). The routing mode selector lives in the
**General** category and is read-only while `CLAUDEX_CLAUDE_ACCOUNT_ROUTING` is
set.

**Compact Reroute** selects a destination provider explicitly: native Claude,
configured/available built-in providers (Codex, Kimi, Grok), or registered custom
providers. Claude retains curated models and a **Custom** model-ID field.
Built-in and custom providers offer catalog models when available, with
**Custom** for unlisted IDs or missing or failed catalogs. Manual non-Claude
model IDs may include colons. Enter only the model ID—the selected provider
supplies its prefix. **Disabled** is available for every provider. If the
running gateway returns an unknown provider or invalid Claude model ID, the
card shows it for correction rather than silently switching providers.
An invalid target in the effective startup configuration prevents the gateway
from starting. [Correct the file or environment setting](compaction.md#correcting-invalid-targets)
before restarting; the dashboard cannot repair a startup failure.

Native Claude targets use eligible client credentials, not registered-account
credentials. Non-Claude targets use their provider's configured authentication.
Selection does not probe the model; **Apply** saves the target and adopts the
server's response. A successful save applies to the next request, and
in-flight requests retain their target. A server-rejected change leaves the
active target unchanged. A network error or lost response does not establish
whether the save was applied; reload the dashboard to read the current target
before retrying. Provider registration itself requires configuration and
restart; this control does not create providers. Reroute diagnostics remain
available through the API and CLI, not this card. See
[Compaction](compaction.md#compaction-reroute) for trigger conditions.

Compaction reroute and account routing each allow one pending save. Apply
shows `…` and stays disabled until the save, including any `409` refresh,
settles; changing a draft does not submit another request. On success,
the controls adopt the server-returned value. If a lock refresh fails,
the setting stays locked. Apply a later draft only after the pending
operation finishes and the setting is unlocked.

- The local CLI login card shows this machine's own Claude Code login and its
  usage. The card is informational: the login serves traffic only when
  balanced routing includes it (see
  [Balanced routing](claude-accounts.md#balanced-routing-across-the-pool)).
- Each registered account shows its plan, usage windows, and routing state:
  ready, cooling down until a time, or unavailable because it needs a new
  login.
- **Add account** and an account's **Sign in again** run
  `claude auth login --claudeai` on the gateway host, so the `claude` CLI must
  be installed there. The dialog shows the authorization URL to open in a
  browser and accepts the pasted code. If the login matches an already
  registered identity, the dialog asks before it replaces the stored
  credentials.
- **Serving pin set** marks the pinned account. On ready accounts,
  **Set serving pin** and **Clear serving pin** are read-only while
  `CLAUDEX_CLAUDE_ACCOUNT_ID` is set. To unlock the pin, unset the variable
  in the gateway environment and restart the gateway. Clearing the pin restores
  client credentials for passthrough except in balanced mode, which still uses
  the pool and can still select the account.
- **Remove** requires a second click to confirm. It is disabled for the pinned
  account, even in balanced mode. Clear the pin first. If the account needs a
  new login, **Sign in again** replaces **Clear serving pin**. To clear an
  unlocked pin without signing in, run `claudex-gateway account use off` or
  send a guarded `DELETE /admin/providers/claude/pool/serving`, then reload
  the dashboard.
- While balanced routing is active, a pool usage freshness badge and a
  **Refresh usage** button appear. The button queues a rate-limited usage poll
  instead of fetching inline.

The panel uses these guarded admin API operations:

- `GET /admin/providers/claude/accounts` lists registered accounts without
  secrets.
- `GET /admin/providers/claude/local` reads the local CLI login's identity,
  and `GET /admin/usage?provider=claude` reads its usage.
- `DELETE /admin/providers/claude/accounts/{account_id}` removes an account and
  returns `409` for the serving account.
- `GET`, `PUT`, and `DELETE /admin/providers/claude/pool/serving` read, set,
  and clear the serving account.
- `GET` and `PUT /admin/providers/claude/pool/routing` read and set the routing
  mode.
- `GET /admin/providers/claude/pool/status` reads each account's routing state.
- `GET /admin/providers/claude/pool/usage` reads per-account usage. Add
  `?refresh` to queue a poll in balanced mode.
- `GET`, `POST`, and `DELETE /admin/providers/claude/login`, plus
  `POST /admin/providers/claude/login/code` and
  `POST /admin/providers/claude/login/replace`, drive the browser login.

Starting a dashboard login returns `409` if a login is already active or
an interactive CLI `account add` holds the same `~/.claudex/claude-capture.lock`.
The lock is shared by processes using the same gateway runtime directory.

## Custom-provider metadata and status

`GET /admin/settings/mapping` supplies custom-provider metadata without API
keys. The dashboard uses metadata rather than provider names to choose behavior:

| `wire_kind` | Dashboard label |
| --- | --- |
| `responses` | Responses API |
| `anthropic_messages` | Anthropic Messages |

`catalog_available` controls catalog loading. When it is `true`, the dashboard
may call `GET /admin/providers/custom/{name}/models` for autocomplete. When it
is `false`, the dashboard never calls that endpoint. A missing catalog is a
capability boundary, not a connection failure.

The custom-provider status terms are intentionally different:

- **Connected** means the Responses-family remote catalog verification used by
  health succeeded.
- **Configured** means the provider definition and route binding are ready, but
  no catalog or remote connection was inferred. Static Anthropic-compatible
  providers use this state because their health check performs no remote I/O.
- **Unused** means a Responses-family provider's check failed while no
  `<name>:` target is mapped, so the failure does not affect readiness.
- **Error** means the applicable local binding or remote catalog check failed.

Neither configured nor general gateway health proves remote model entitlement
or full Messages compatibility. Enter a complete `provider:model` target in the
connection test, or call `POST /admin/test`, to issue one minimal remote request.
For an Anthropic-compatible provider this is the explicit remote Messages
verification path.

## Model catalogs and manual entry

Built-in quick-add suggestions use:

- `GET /admin/providers/codex/models`
- `GET /admin/providers/kimi/models`
- `GET /admin/providers/grok/models`

Catalog-capable custom providers use
`GET /admin/providers/custom/{name}/models`. Catalogs supply suggestions, not a
model allowlist. A browser transport failure for an optional Kimi or Grok catalog
shows a **Suggestions unavailable** notice without stopping successful saved
mapping, settings, and health responses from loading. When suggestions are
unavailable, type the model ID and press Enter. If suggestions appear but none
matches your ID exactly, highlight **Manual entry** before pressing Enter to
stage your ID instead of the first suggestion.

Catalog-less Anthropic-compatible providers require manual model
IDs; the chooser shows a short notice for them instead of an empty list.

Custom provider names can be arbitrary valid configured names, including names
that sound like another API family. Names never determine wire labels, catalog
behavior, or status semantics.

## Local dashboard authentication

When `/api/hello` reports that local authentication is required, the dashboard
prompts for `CLAUDEX_LOCAL_TOKEN`. It keeps the entered token in memory as a
page-global variable accessible to scripts on that page. It does not save the
token in browser storage, so reloading prompts again. The dashboard sends the
token as a bearer header on `/admin/` requests and on `/health` to obtain
account details.

With local authentication enabled, only an `/admin/` response with `401` and
`error.code: invalid_api_key` triggers a token retry. The dashboard prompts
again and retries the request once if you enter a token. Cancelling leaves the
token unset. If another request has already replaced the rejected token, the
dashboard retries once with the current token instead of prompting again.
For a provider `401` without that code, the dashboard keeps the local token
and does not retry. Check the provider's login instead.

With local authentication enabled, registering the MCP server saves the
gateway's configured token in Claude Code's MCP settings. The gateway redacts
matches for that token in the registration command's output and launch errors
before returning them to the dashboard.
