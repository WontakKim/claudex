# Claude accounts

`claudex-gateway account add` launches the `claude` CLI (`claude auth login
--claudeai`) in a temporary config directory and captures the resulting
login into the local account registry. `account add --from <dir>` does not
launch `claude`: it instead imports an already-completed login from `<dir>`,
which must be the exact config-directory string used at that login (on
macOS this selects a Keychain item scoped to that exact string — no `~`
expansion, trailing-slash cleanup, or other path canonicalization).

**Before starting a login on macOS**, use a Claude Code build that stores
credentials in a Keychain item scoped to the config directory. An incompatible
build can replace the machine's existing Claude Code login even if capture
fails. The gateway checks for this change on a best-effort basis after a
failed capture and cannot restore the previous login. Check your account even
if you see no warning; if it changed, run `claude` in a terminal and sign in
again with the original account.

Interactive `account add` requires a POSIX terminal. On native Windows,
`--from <dir>` skips the interactive step but is not a workaround: saving
the account requires `os.fchmod`, which is unavailable there.

`account add --from` copies the source login credentials; future refreshes of
that copy are not coordinated with the source CLI. Avoid independently using
both credential copies. Prefer interactive `account add` for isolated
gateway-owned credentials. To retain an active local Claude Code login, use
balanced routing's [local-login participation](#local-claude-code-login), which
leaves token refresh to the CLI.

The [dashboard](dashboard.md#claude-accounts) offers **Add account**,
**Sign in again**, **Set serving pin**, **Clear serving pin**,
[**Reset**](#resetting-a-local-cooldown), and **Remove**.
Its add flow runs the same
`claude auth login --claudeai` capture on the gateway host and takes the
pasted login code in the browser. Gateway processes sharing the same
`~/.claudex` directory allow only one interactive CLI or dashboard login at a
time. The lock does not cover `--from` imports or independent `claude` logins.

Adding an account whose `(email, organization)` identity is already
registered replaces that account's stored credentials in place after a
confirmation prompt — the account keeps its id, so an `account use`
selection keeps working. This doubles as the re-auth flow for an account
whose refresh token has gone stale. Non-interactive runs (piped stdin with
`--from`) require `--yes` to confirm the replacement.

Run the command for your task, not the whole block. Set `config_dir` to the
login directory and `account_id` to an ID from `account list` where needed.
`account use` also accepts an unambiguous registered email address.

```sh
uv run claudex-gateway account add                       # interactive login
uv run claudex-gateway account add --from "$config_dir"   # import an existing login
uv run claudex-gateway account list
uv run claudex-gateway account use "$account_id"         # set the serving pin
uv run claudex-gateway account use off                   # clear the pin, keep the routing mode
uv run claudex-gateway account use                       # show the current pin
uv run claudex-gateway account remove "$account_id"      # prompts for confirmation
uv run claudex-gateway account remove "$account_id" --yes  # skips confirmation
```

Captured credentials are stored under `~/.claudex/accounts/claude/`: one
directory per account (mode `0700`, POSIX file permissions) holding
`credentials.json` and `oauth-account.json` (mode `0600` each), plus a
shared `registry.json` (also mode `0600`) that lists accounts without
secrets. `claudex-gateway` never prints captured credential payloads.

Duplicate detection is keyed on normalized email + `organizationUuid`,
where missing matches missing: an account with no `organizationUuid`
collides only with another account that also has none, never with one
that has an `organizationUuid` set. `account remove <id>` deletes that
account's local copy only — it does not revoke the OAuth grant at
Anthropic, which stays valid until revoked from Anthropic's own account
settings. The dashboard refuses to remove the pinned account (`409`) until
you clear the pin. The CLI can remove it without clearing the pin. With
routing disabled, that stale pin causes `503` responses. `fallback` can
still use other ready registered accounts, and `balanced` does not depend
on the pin.

## Serving with a registered account (`account use`)

`claudex-gateway account use <id|email>` sets the serving pin for Anthropic
passthrough traffic (`/v1/messages` for unmapped models and `count_tokens`).
With routing disabled, this registered account serves all passthrough traffic;
`fallback` and `balanced` use the pool policies described below. For a request
served by a registered account, the gateway consumes the
client's `Authorization`/`x-api-key` headers and serves upstream with that
account's OAuth token instead. For these requests, Claude Code can use
`ANTHROPIC_AUTH_TOKEN` set to the gateway local token, or any placeholder
when no local token is configured. The gateway checks for expiry when it
loads credentials, refreshes within five minutes of expiry, and persists
rotated tokens atomically before use. A 401 triggers one refresh-and-retry.
For Claude Code's JSON-encoded `metadata.user_id`, the gateway replaces an
existing `account_uuid` with the serving account's UUID or removes it if
none was captured. Other `user_id` formats pass through unchanged.

The pin is `claude_account.id` in settings (env override:
`CLAUDEX_CLAUDE_ACCOUNT_ID`). `account use` updates a confirmed daemon live
through `/admin/providers/claude/pool/serving`. It writes `settings.json`
directly if no gateway is listening or the daemon lacks that endpoint
(`404` or `405`). In the latter case, restart the gateway for the change to
take effect. An ambiguous probe refuses to apply changes.
`account use off` clears the pin (`DELETE` on a running daemon) without
unregistering the account. With no pin, `disabled` and `fallback` forward
the client's credentials. [Balanced routing](#balanced-routing-across-the-pool)
continues to use the pool, which can still include the previously pinned
account and the [local Claude Code login](#local-claude-code-login).

```sh
curl http://127.0.0.1:8787/admin/providers/claude/pool/serving
curl -X PUT http://127.0.0.1:8787/admin/providers/claude/pool/serving \
  -H 'Content-Type: application/json' \
  -d '{"account_id": "<registered-account-id>"}'
curl -X DELETE http://127.0.0.1:8787/admin/providers/claude/pool/serving
```

The endpoint honors the same `CLAUDEX_LOCAL_TOKEN` and Host guard as the
other admin routes; a `PUT` requires a registered id (clearing is `DELETE`,
never a null `PUT`), persists the change to `settings.json`, and both
writes are refused with `409` when `CLAUDEX_CLAUDE_ACCOUNT_ID` is set in
the environment.

Caveats to accept consciously:

- Quota, billing, and Anthropic's rate-limit headers follow the account that
  serves the request, not necessarily the pin or the client's own login.
  This can be another registered account or, in `balanced` mode, the local
  Claude Code login. The CLI's usage display is not a pool-wide reading.
- With routing disabled and a pin set, a missing account or one that needs
  a new login returns `503`. If Anthropic rejects the token after a refresh,
  the client sees `401` for that request. Sign in again, select another
  account, or clear the pin and supply valid client credentials. Neither
  `fallback` with a pin nor `balanced` silently switches to client
  credentials if the pool fails.
- Native Claude destinations for the
  [compaction reroute](compaction.md#compaction-reroute) use only eligible
  credential headers sent by the client; registered-account OAuth credentials
  are not substituted. It records `skipped_no_credentials` only when its header
  filter leaves no credential—for example, a Bearer matching the configured
  gateway-local token with no nonblank `x-api-key`. A dummy Bearer when no local
  token is configured can instead trigger one direct Anthropic attempt; an
  upstream non-2xx response records `fallback_mapped`, not
  `skipped_no_credentials`. Custom compaction destinations instead use their
  registered provider configuration and authentication; they do not require
  client Anthropic credentials or use the registered Claude account pool.
- Subscription OAuth tokens are licensed for the holder's own Claude Code
  use; serving other clients with them is a gray zone.

## Ordered fallback across registered accounts

Multi-account routing is off by default. In `disabled` mode, a pinned
account serves alone and the gateway relays a `429` to the client.
`fallback` needs a configured pin; without one, passthrough keeps forwarding
client credentials. With a pin, the gateway tries ready registered accounts
that are not cooling down, starting with the pinned account if available,
then continuing in registration order. If an account returns `429`, the
gateway puts it on an in-memory cooldown and retries with the next eligible
account, if any. The pinned account regains priority once its cooldown expires.

The mode is the `claude_account.routing` settings key — a policy document
such as `{"mode": "fallback"}` with `mode` set to `disabled`, `fallback`, or
`balanced` — managed at runtime through
`/admin/providers/claude/pool/routing` or the dashboard's routing selector.
The endpoint accepts only the `mode` key.

```sh
curl http://127.0.0.1:8787/admin/providers/claude/pool/routing
curl -X PUT http://127.0.0.1:8787/admin/providers/claude/pool/routing \
  -H 'Content-Type: application/json' \
  -d '{"mode": "fallback"}'
```

The env override `CLAUDEX_CLAUDE_ACCOUNT_ROUTING` holds the same document
JSON-encoded (empty string = disabled) and locks the endpoint with `409`
while set.

How long a rate-limited account sits out is taken from the best signal the
429 offers: a `Retry-After` header or a reset timestamp when present,
otherwise the account's cached usage window resets (as shown in the
dashboard), otherwise a 60-second default. Cached usage supplies a reset
estimate when the rejection has no machine-readable reset signal. Each
account's routing state is visible at
`GET /admin/providers/claude/pool/status` (`ready`, `cooldown` with a
`cooldown_until` epoch-ms deadline, or `unavailable`). In fallback mode,
cooldowns live in daemon memory only and a restart clears them; a later
request may receive another upstream rejection. Balanced cooldowns are
persistent, as described below.

Boundaries to know:

- `fallback` can try another registered account on a `429` or an
  account-specific authentication failure, including for `count_tokens`.
  `balanced` can also switch accounts for messages, but not for token
  counts. Other upstream errors and network failures do not trigger failover.
- When a registered account needs a new login or still receives `401` after
  a forced refresh, the gateway tries to mark it `needs-reauth`. Accounts
  in that state are excluded from fallback and balanced message routing
  until you sign in again. Balanced token counts can still follow an
  [existing assignment](#balanced-routing-across-the-pool).
- When every fallback account is rate-limited, the client sees the last
  upstream `429` while probing, or a synthesized `429` with `Retry-After`
  if all ready accounts are already cooling and no probe is made.
- Failover only happens before any response byte is relayed; a stream that
  dies midway is reported in-band.
- Provider limits include shared account windows and model-specific windows,
  but the fallback pool's cooldown is per account: a Fable-scoped weekly limit
  cools the whole account even for requests other models could still serve.
  Balanced routing can limit such a cooldown to Fable models.
- The CLI's own usage display remains unreliable under pooling: its usage
  query authenticates with the placeholder token and fails, and response
  rate-limit headers reflect whichever account served. Use the dashboard's
  per-account usage view instead.

## Resetting a local cooldown

**Reset permits a retry; it does not restore provider quota.** It clears only
the selected registered account's local execution cooldowns. Usage readings,
usage-API backoff, credentials, serving pins, session assignments, and other
accounts are unchanged. A remaining Fable weekly allowance does not guarantee
that shared five-hour or seven-day limits allow a request.

1. Open **Settings → Claude accounts** in the dashboard and expand the cooling
   account's details.
2. Select **Reset** on the right of the cooldown notice. The button shows
   **Resetting…** while the operation is pending.
3. Wait for the result and refreshed routing status. A successful reset confirms
   the local cooldown deletion, including durable storage where present. A
   concurrent or subsequent `429` can retain or reapply a cooldown, so success
   does not guarantee a **Ready for routing** badge or a successful model request.

API clients must satisfy the same Host guard and configured
`CLAUDEX_LOCAL_TOKEN` bearer authentication as other admin routes. Send a
bodyless `DELETE /admin/providers/claude/accounts/{account_id}/cooldown` for a
registered account: success returns `204`, and an unknown account returns `404`.
The action works without changing the routing mode or serving pin.

A storage failure returns `500` without confirming a complete reset. Resolve
storage availability and retry. A timeout or lost response can leave the result
unconfirmed, and queued writes may still settle later; do not assume rollback.
If the reset succeeds but the status endpoint returns an error, the dashboard
reports the reset separately from the refresh failure rather than claiming the
account is ready.

## Balanced routing across the pool

The `balanced` mode spreads Claude Code sessions across eligible registered
accounts and, by default, the [local Claude Code login](#local-claude-code-login)
instead of waiting for a `429`. It does not need a serving pin and never
forwards client credentials, even after `account use off`. The serving pin
does not give an account priority for initial balanced placement or ties.

Account affinity is maintained per session and quota family: one assignment
for Fable models and another for all other models. A mixed-model session can
therefore use different accounts. The session is identified by Claude Code's
session id, or by a hash of the first user message when the request has none.
A new assignment goes to an account picked at random, weighted toward accounts
with more remaining quota for that family in their latest usage readings.

The background poller schedules at most one account usage probe every five
minutes across the pool. A probe can retry once after a `401`. Accounts
without usage readings go first, so repeated failures can delay other
accounts indefinitely.

When the assigned account answers `429`, is already cooling down, was removed
or needs a new login, or fails authentication, the gateway tries to move that
assignment to another eligible account. A family-specific migration does not
by itself move the other family's assignment; account-wide failures or
cooldowns can affect both families. As in fallback mode, migration happens
only before any response byte reaches the client.

An upstream `429` on a Fable message cools only that account's Fable models
until the Fable weekly reset if **all** of these conditions hold:

- The Fable weekly, shared five-hour, and shared seven-day readings are all
  present and at most 15 minutes old. The Fable weekly reset time must be
  known. Every known reset time must still be in the future.
- Adjusted usage is **at least 99%** for Fable weekly and **at most 70%**
  for each shared window. For this check the gateway uses readings up to
  five minutes old as reported and adds five percentage points to older
  readings, capped at 100%.

Otherwise the cooldown applies to the whole account.

Quota exhaustion returns the last real upstream `429`, or a synthesized
`429` with `Retry-After` when every eligible account is already cooling.
If accounts were attempted but all failed without a real quota `429`, the
client gets the first actionable account failure unchanged: for example,
`503` for unavailable authentication or `401` for rejection after a token
refresh. If no account is ready to attempt, the client gets `503`.

**Token counting is an exception.** If the assigned account for the request's
quota family is still in the pool, `count_tokens` tries it even when it is
cooling down or marked `needs-reauth`. Without a matching assignment it
selects an eligible account. It never migrates a session or retries another
account.

Enable balanced routing like the other modes. If `balanced` is already
configured but the pool failed to start, check the recovery options below
before sending this request: **retrying can clear stored assignments**.

```sh
curl -X PUT http://127.0.0.1:8787/admin/providers/claude/pool/routing \
  -H 'Content-Type: application/json' \
  -d '{"mode": "balanced"}'
```

The gateway prepares the pool before switching, and the previous mode keeps
serving until then. Enabling fails with `400` when a ready account's
captured profile has no valid account UUID; re-add that account with
`account add`.

A daemon restart restores valid, committed session assignments, cooldowns,
and usage readings from
`~/.claudex/claude-account-pool/claude-account-pool-runtime.sqlite3`.
Switching away from active balanced routing discards session assignments.

If the pool cannot be restored at startup, the daemon logs the error and
passthrough returns `503` (`balanced routing is not active`). Fix the cause,
then choose how to recover:

- **To preserve valid stored assignments**, restart with `balanced` still
  configured. If `CLAUDEX_CLAUDE_ACCOUNT_ROUTING` is set, routing changes
  through the endpoint return `409`; change or unset the override and restart
  to change modes.
- **To recover without restarting when routing is unlocked**, retry the
  `PUT` above. This starts a fresh assignment pool: once the store opens,
  the gateway clears stored assignments before validating account profiles.
  Even a failed retry can therefore discard assignments. An invalid profile
  returns `400`, an unavailable runtime dependency `503`, and a settings
  write failure `500`. Alternatively, switch to `disabled` or `fallback`
  through the same endpoint.

While balanced routing is active, `GET /admin/providers/claude/pool/status`
reflects the active router's cooldowns, including valid cooldowns restored after
a restart. A cooling member has `cooldown_until` in epoch milliseconds and
`cooldown_scope: "account"` for an account-wide gate, or
`cooldown_scope: "family"` with `model_family: "fable"` for a Fable-only gate.
A family-only gate does not block other model families. The endpoint also adds
a pool-wide `usage_freshness` value: `fresh`, `partial`, or `degraded`.

`GET /admin/providers/claude/pool/usage` answers from cached readings only.
Startup restores valid stored usage for the current account identity and profile
with its original observation age, source, and reset time; restoration is not a
new usage check. Existing in-process cache results remain authoritative when
balanced routing is re-enabled. An account awaiting its first usage result returns
`status: "pending"`, displayed as **Waiting for first usage observation**, rather
than a fetch failure. Actual probe failures remain errors. Add `?refresh` to
request a rate-limited poll. Check `queued` for each ready account: an
already pending request stays queued, but the global rate limit can block
new requests. Refresh does not fetch inline or bypass the shared usage-API
cooldown. Reopen the account view to check for updated readings; the page
does not automatically poll for updates.

### Local Claude Code login

In balanced mode, the machine's own Claude Code login also joins the pool.
The gateway reads its current credential without modifying or refreshing it,
leaving the CLI as the sole token refresher and avoiding the single-use
refresh-token race that could log one process out. The login drops out while
its access token is expired, and a registered account with the same identity
takes precedence. The local login has no entry in `account list` or the
routing status `members` array. Its ID can appear in the poll coordinator's
`last_fetched_account_id` diagnostic.

To opt out, set `"include_local_login": false` in the policy document, for
example `{"mode": "balanced", "include_local_login": false}`, in
`settings.json` or `CLAUDEX_CLAUDE_ACCOUNT_ROUTING`, then restart the daemon.
The key defaults to `true` and affects only balanced routing. The routing
endpoint and dashboard selector accept only `mode` and preserve this key
when changing modes, including across disable/re-enable. Disabling routing
keeps a policy document with `"mode": "disabled"` when it carries this key,
so the opt-out also survives a restart while routing is disabled.
