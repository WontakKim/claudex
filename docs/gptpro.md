# GPT Pro

GPT Pro lets Claude Code ask ChatGPT Pro through the gateway's MCP endpoint at
`http://127.0.0.1:8787/mcp` by default. GPT Pro is an MCP tool backend,
not a model-mapping provider.

The integration automates a saved ChatGPT web session. It returns background
job handles instead of holding an MCP call open while ChatGPT generates an
answer.

## Setup

The macOS release tarball includes the MCP and Playwright dependencies. From
the extracted release directory, run:

```sh
./bin/claudex-gateway gptpro login
./bin/claudex-gateway gptpro status
./bin/claudex-gateway gptpro doctor
```

In a source checkout, sync the project dependencies first:

```sh
uv sync
uv run claudex-gateway gptpro login
uv run claudex-gateway gptpro status
```

`login` opens a visible browser on the gateway host; complete ChatGPT sign-in
there within five minutes. It then saves the session and verifies it with a
headless ChatGPT check. `status` and `doctor` inspect only local state and do
not contact ChatGPT, so a valid `status` does not prove that ChatGPT still
accepts the session. `claudex-gateway gptpro ask "<question>"` runs one
foreground ask in a new conversation, without attachments or MCP job handles.

Each ask checks the browser profile's cookies before entering the prompt and
rechecks while waiting for the submitted turn to appear. If the gateway reads
them and finds no ChatGPT authentication cookie, the ask fails with
`session_expired`. If Playwright cannot read the cookies, the gateway logs a
warning and continues. A login page or a rejected session still triggers
`session_expired`. Run `login` again after `session_expired`, even if `status`
reports a valid saved session: the session file is written at sign-in and does
not follow later changes to the profile's cookies.

The dashboard MCP tab leads with gateway-wide Claude Code connection setup,
including the MCP endpoint and a copyable command. Its GPT Pro backend card
shows the saved session status, starts and monitors interactive ChatGPT sign-in,
and runs the same doctor diagnostic.

When `CLAUDEX_LOCAL_TOKEN` is set, `/mcp` requires it as an
`Authorization: Bearer` header, and like the admin routes it answers only
requests whose `Host` names the gateway. The dashboard's one-click registration
adds that header; its copyable command contains a `<CLAUDEX_LOCAL_TOKEN>`
placeholder to replace.

Run `uv run claudex-gateway gptpro doctor` to diagnose the
saved session, Chrome profile and lock, and Playwright dependency.

Session state, the persistent Chrome profile, and its lock live under
`~/.claudex/gptpro/`. The session file is
`~/.claudex/gptpro/session.json`, and the browser profile is
`~/.claudex/gptpro/chrome-profile/`. Sign-in tries system Chrome first, then the
matching Playwright Chromium. If neither is available, sign-in
downloads the matching Playwright Chromium automatically with the same Python
executable that runs the gateway, then retries once. Source installs therefore
use the project virtual environment, while release installs use the bundled
Python and do not depend on `uv` or a system Python. Playwright stores the
download in its normal per-user cache, honors `PLAYWRIGHT_BROWSERS_PATH`, and
does not write a browser
into the extracted release directory. Generic gateway startup, status, doctor,
and asks never download a browser. If a release installation reports that
Playwright itself is missing, reinstall the latest release tarball; in a source
checkout, rerun `uv sync`.

The ask runtime lazily starts one warm, headless persistent browser context and
reuses it. Login uses the same profile in a visible browser. A profile lock
prevents login and an ask runtime, or two ask runtimes, from using that profile
at the same time, and a CLI ask fails while the gateway's runtime holds the
profile. If login reports that another gptpro ask is using the browser
profile, stop the gateway process that owns the runtime before logging in again.
Starting sign-in from the dashboard instead releases the gateway's idle ask
runtime itself; the dashboard refuses to start sign-in while any GPT Pro ask is
queued, running, or detached. The daemon rejects new MCP asks and recoveries,
without creating jobs, while releasing the warm runtime and until sign-in cleanup
finishes, including cancellation. Completed job status and results remain
available.

The headless runtime does not rely on Cloudflare clearance from the visible
login browser. Each time it launches the profile, it clears known Cloudflare
cookies so the browser can obtain its own clearance. It also tries to remove
the `Headless` marker from the user agent, but a failed user-agent probe or
header update does not stop the ask. While waiting for the ChatGPT composer,
an ask tolerates Cloudflare challenge markup for up to 10 seconds, within its
deadline, before failing with `challenge`. There is no such grace period for
challenges or blocks recognized in error responses to conversation submissions
or completion reports. The page listener ignores 2xx and 3xx responses.

## Release build hosts

Run `./scripts/build-darwin-asset.sh` to assemble
`build/claudex-gateway-<version>-darwin-arm64.tar.gz`. The build supports macOS
arm64 and cross-build hosts such as Linux arm64. It requires `uv`, `curl`, and
the standard shell/archive tools; cross-builds also use a host CPython matching
the bundled series (currently 3.12), located or downloaded by `uv`. The build
host does not change the target: the extracted release still runs on macOS
arm64, with the same `bin/` and `python/` layout and bundled dependencies.

All builds verify the checksum-pinned runtime and require Mach-O arm64 support
in bundled Python, every `.so`/`.dylib`, and Playwright's `driver/node`.
Universal binaries are accepted when they contain an arm64 slice.

- **macOS arm64:** requires `lipo` from the Xcode command line tools and runs the
  bundled launcher usage check, MCP server construction, and Playwright driver
  startup. These checks do not launch or download a browser.
- **Cross-build hosts:** validate Mach-O headers without macOS tools, then use
  host CPython with the bundled site-packages to check the platform-independent
  CLI usage error. The build explicitly logs that bundled Darwin runtime
  verification was skipped. This does not verify native-library loading, the
  bundled launcher, or MCP/Playwright execution on macOS.

Smoke tests use an isolated home and do not write Python bytecode into the
bundle. A Linux-assembled asset can receive full runtime verification on an
arm64 Mac; successful cross-assembly alone does not provide that guarantee.

Forks can choose their own CI runner. The [test suite](getting-started.md#development)
requires Node.js (`node`) on `PATH`. Before building, run `uv sync --frozen`
and `uv run --frozen pytest`. MCP and Playwright are default Python dependencies,
but some browser tests skip when Chromium is unavailable. For the Linux CI
browser checks, run these commands after syncing:

```sh
uv run --frozen python -m playwright install --with-deps chromium
GPTPRO_REQUIRE_BROWSER=1 uv run --frozen pytest
```

## MCP tool contract

The gateway exposes four tools. Each schema rejects keys other than those
listed below.

| Tool | Arguments | Behavior |
| --- | --- | --- |
| `ask_gpt_pro` | `question` (required string), `thread` (optional string), `attachments` (optional array of strings) | Starts a background ask and returns immediately with `{"ask_id": ..., "thread_ref": ...}`. A fresh ask can initially have a null `thread_ref`. |
| `ask_gpt_pro_status` | `ask_id` (required string) | Returns `ask_id`, `state`, nullable `status_message`, `thread_ref`, `nonce_marker`, `failure`, and `error_message`, plus `evidence`, nullable `source_ask_id`, and `recovery_guidance`. Unknown or expired IDs are tool errors. |
| `ask_gpt_pro_result` | `ask_id` (required string) | After `succeeded`, returns `ask_id`, the Markdown `answer`, `thread_ref`, `nonce_marker`, `evidence`, nullable `source_ask_id`, `files`, and `files_complete` (see [Generated files](#generated-files)). After `failed`, returns an MCP tool error with a readable explanation and structured diagnostics. Calling it while `queued`, `running`, or `detached` is an error. |
| `recover_gpt_pro` | Either `ask_id` (a retained failed job) or `thread_ref` (conversation UUID) and `nonce_marker` | For a turn whose outcome is still uncertain, starts a separate, bounded, read-only recovery job and returns its `ask_id`, nullable `source_ask_id`, and `thread_ref`. Poll its status and result as usual. It never sends a prompt or attaches files. |

Use `ask_gpt_pro` when the user explicitly requests ChatGPT Pro or when a
consequential judgment would materially benefit from a second opinion, not for
routine delegation.

Only send material you are authorized to share with ChatGPT. Redact secrets
from questions, logs, and attachments first. At `info` or `debug` level the
gateway logs the first 40 characters of the whitespace-normalized question,
even when the question is sent as an attachment. Attachment paths are not
restricted to a workspace: the gateway opens them with its own host account's
permissions.

The normal caller flow is:

1. Call `ask_gpt_pro` once and retain its `ask_id` and any `thread_ref`.
2. Poll `ask_gpt_pro_status` while the state is `queued`, `running`, or
   `detached`.
3. Call `ask_gpt_pro_result` only after the state is `succeeded` or `failed`.
4. If a failed ask might have submitted and its outcome is still uncertain,
   retain its `ask_id`, `thread_ref`, and `nonce_marker`. Use `recover_gpt_pro` to
   look for that turn without sending a second prompt. A recovery job has its
   own `ask_id` and does not rewrite the failed source job.
5. After manual recovery succeeds, pass its `thread_ref` explicitly as `thread`
   in the next `ask_gpt_pro` call to continue the recovered conversation.

Send a self-contained `question` with the code, logs, and context needed for the
answer. If an answer begins with `GPTPRO_CONTEXT_REQUEST_V1`, review what it
requests. The request does not authorize sharing more data. If appropriate,
call `ask_gpt_pro` again with the approved context. Omitting `thread` continues the
conversation from the last successful ordinary ask; if the answer came from
manual recovery, pass the recovered `thread_ref` explicitly as `thread`.

### Thread selection

`thread` has three modes:

- Omit it to continue the conversation from this MCP session's most recent
  successful `ask_gpt_pro` job. If the session has no binding, the ask starts a
  new conversation.
- Pass `"new"` to force a fresh conversation.
- Pass a conversation UUID from an earlier `thread_ref` to revisit that
  conversation explicitly.

A `thread_ref` can become visible while a job is in progress, but the MCP
session binding changes only when an ordinary `ask_gpt_pro` job succeeds,
including after automatic detached polling or recovery. Failed asks and manual
`recover_gpt_pro` jobs leave the binding unchanged. To follow up on a manually
recovered answer, pass its `thread_ref` explicitly as `thread`; omitting it uses
the previous binding or starts a new conversation if there is none. Separate
MCP sessions share a conversation only when callers explicitly pass the same
UUID.

### Attachments and large questions

`attachments` contains file paths on the gateway host. Files must be UTF-8
plain text without NUL bytes. An ask accepts at most 10 files and 1,200,000
bytes in total. Each create receipt must identify a distinct file and match its
requested filename exactly. A completed create response is not processing
completion, composer readiness, or submission confirmation.

Each ask opens a fresh page, even for an existing conversation. A current,
visible composer form does not establish that its application drop handlers
have initialized. Before attempting a drop, the gateway waits within the same
120-second attachment budget used for settlement for the supported capture path:
a form-level drop-capture hook and exactly one ancestor with callable drag-enter,
drag-over, and drop-capture handlers in React host metadata. Inspection is bounded
to 128 ancestors and 512 form descendants. Missing initialization waits; ambiguous,
uninspectable, replaced, or changed receivers fail closed. An unsupported UI
contract is not bypassed with a fallback target.

Preflight also checks the browser-side File/DataTransfer counts, original File
identities, filenames, MIME types, and byte sizes. It rechecks the pinned form,
composer, receiver, and handler identities before each event in the synthetic
drop sequence. The gateway dispatches at most one drop per browser attempt and
does not rename the input files. Handler presence, event cancellation, and a
returned dispatch are not upload receipts. Upload success still requires the
receipt, processing, and current-card checks below; any attachment failure
blocks Send.

ChatGPT may rename an attachment. The gateway accepts a validated
`extra.library_file_name` from `file.indexing.completed`, or from
`file.indexing.started` when `extra.retrieval_indexing_deferred` is exactly
`true`. Indexing-started supplies a name, never completion: an observed file
still needs `file.processing.completed` for the same receipt ID. A genuinely
absent name may use the requested name after that completion; empty, invalid,
conflicting, or unsupported present metadata is not absence. With no per-file
processing observation, the requested name remains eligible, but pending or
unattributed processing evidence cannot be treated as no observation.

Every naming path also requires a current, visible, ready card whose name and
`memoizedProps.attachment.id` match that receipt in the pinned composer form.
The bounded renderer check resolves the current branch through its root and
verifies that the current file owner actually owns the selected card wrapper.
A marker, matching host node, filename, or ready count alone is insufficient.
Unknown, malformed, stale, unrelated, or over-budget identity cannot qualify.
Pre-existing cards in any state are excluded across renames and rerenders.
Presentation-only UI tooltips (`role="tooltip"`), including their nested text,
are not attachment content and do not invalidate the attachment baseline or
current-card checks. Other unclassifiable non-control composer content still
blocks attachment validation; before the drop, it is not treated as an empty
attachment baseline.
Same-name files require distinct receipt IDs and distinct new cards; repeated
ID witnesses within one card count once, while conflicting ID/card assignments
block settlement.

The observer stays live through prompt fill and revalidates the current per-card
ID, name, visibility, and state together immediately before Send. Pending work,
late failures, form replacement, or lost readiness block submission. Inspection
is deliberately bounded, including 512 renderer-return links and a 512-node,
64-level owner subtree; a changed UI schema or exhausted bound fails closed
rather than forcing Send. These checks establish attachment/card readiness, not
that ChatGPT read every byte. An uncertain submission is never resubmitted.

Failure details distinguish receipts, processing completion, name sources,
current binding, and observed composer states. File IDs are shown as
attempt-local aliases such as `upload-1`, not raw IDs. Per-name composer-ready
counts are diagnostic only: a ready card from one snapshot cannot lend readiness
to another card or ID from a later snapshot.

Questions larger than 35,000 UTF-8 bytes are automatically moved into a
temporary text attachment, so callers should send the complete question rather
than truncate it. The generated spill file consumes one attachment slot and
counts toward the total byte limit.

If preparing an inline question fails with `submit_failed` at the `composer`
stage, the gateway can make one fallback attempt with the question in a
temporary text attachment. This requires `submission: not_attempted` and time
left in the browser-stage budget. The gateway has not clicked Send, but it may
already have uploaded the original attachments. The fallback opens a fresh page
and can upload files from the same paths again. The status message reports the
fallback.

### Generated files

The gateway looks for inline Markdown links such as
`[Report](sandbox:/mnt/data/report.pdf)` in the final answer and tries to save
the linked files on the gateway host. The destination (`sandbox:` or
`<sandbox:...>`) must immediately follow `](` without whitespace. The gateway
does not resolve reference-style links. It skips backtick spans and code fences
that start a line after at most three spaces. Indentation or a fence nested in
a blockquote may not prevent a download.

Links in commentary, tool calls, or an unfinished turn are never downloaded.
This applies to direct, detached, and recovered answers, and to
`claudex-gateway gptpro ask`.

`files` has one entry per distinct detected sandbox path, in link order:

| Field | Meaning |
| --- | --- |
| `name` | Local file name, derived from the link's last path segment. |
| `sandbox_path` | The decoded `/mnt/data/...` path from the link. |
| `message_id` | The ChatGPT message that linked the file. |
| `status` | `saved` or `failed`. |
| `path` | Absolute path of the saved file on the gateway host; null when failed. |
| `size_bytes`, `mime_type`, `sha256` | Saved file size, type, and SHA-256 digest; null when failed. |
| `error` | Why a failed file was not saved; null when saved. |

`files_complete` is `true` when every detected file was saved, including when
no links were detected (`files` is then empty). If you expected a file, check
that its path appears in `files`. A failed download sets `files_complete` to
`false` without truncating `answer`; read the per-file `error` values.

`path` is a filesystem path on the gateway host, not a URL, and the
`sandbox:` link in the answer is not downloadable by the caller. Read saved
files on the gateway host. A client on another machine needs a shared
filesystem or other out-of-band access to that host; the gateway does not
serve these files over HTTP. The CLI prints the answer to stdout unchanged
and reports saved paths and failures on stderr.

Each answer's files are saved in a new private directory (mode 0700) under
`~/.claudex/gptpro/outputs/`. Files are written completely before they
appear under their final name, never overwrite an existing file, and are
not extracted or executed; archives stay as downloaded. The gateway never
deletes saved files, so remove old output directories manually.

Downloads use the authenticated ChatGPT browser page. The access token is
sent only to the `chatgpt.com` download lookup; the returned download URL
must be a `https://chatgpt.com/backend-api/estuary/content` URL and is
fetched without the token, and redirects are refused. Errors never include
tokens or signed download URLs. Fixed limits bound each answer: at most 20
files, 20 MiB per file, 50 MiB in total, 60 seconds per request, and 300
seconds for all of the answer's files. A file beyond a limit is reported as
failed rather than silently omitted. File saving must also finish within the
job's execution deadline; it does not add time to that deadline. Expiry of the
execution deadline fails the job even if the answer text was already observed.

## Job lifecycle

| State | Meaning | Next states and recovery |
| --- | --- | --- |
| `queued` | The job is waiting for admission, normally behind an in-flight ask on the same conversation. | Becomes `running` (a recovery job becomes `detached`), or `failed` with `expired` if same-conversation admission exceeds the 900-second queue TTL. |
| `running` | The job is admitted but may still be waiting for a browser tab. Check `evidence.submission` to determine whether it attempted Send. | Becomes `detached` during read-only polling, or `succeeded` or `failed`. |
| `detached` | The gateway polls the server for an existing answer; ChatGPT may still be generating, or extraction may have failed. | Remains observable through normal status polling, then becomes `succeeded` or `failed`. |
| `succeeded` | The completed answer is verified as Pro and available from `ask_gpt_pro_result`. | Terminal. An ordinary `ask_gpt_pro` job binds its `thread_ref` to this MCP session; a manual `recover_gpt_pro` job leaves the binding unchanged. |
| `failed` | The queue or provider execution ended with a classified failure. | Terminal. Fetch the result for the error and follow its recovery guidance. |

`status_message` is supplemental progress. In particular, `waiting for the
in-flight answer` identifies same-conversation queueing, while `detached; polling
for the answer` identifies server-side recovery. State remains authoritative.

A post-click `no_raw_turn`, `echo_timeout`, `timeout`, `navigation_failed`,
`submit_failed`, or `error` failure can move a job to `detached` for up to
`GPTPRO_RAW_TURN_RECOVERY_SECONDS` (5400 seconds by default), but only within
the original ask's remaining 90-minute execution window, provided its
conversation ID and nonce are known. Pre-click failures and `session_expired`,
`challenge`, and `rate_limited_timeout` failures do not trigger this polling.
A non-positive window disables it. A recovered answer has the same completion
and model verification requirements as a direct answer. The job
retains conversation ownership while polling, so follow-up asks for the same
conversation remain queued until it settles. `recover_gpt_pro` uses the same
ownership rule to inspect an existing turn after a failure, with a new execution
window of at most 90 minutes starting after its own admission. It creates a new
recovery job and does not change the source failed job. A shorter configured
polling window retains the bounded file-saving allowance for an answer found
in time, but neither automatic nor manual recovery can save files beyond its
90-minute execution deadline.

`expired` specifically means the 900-second same-conversation queue wait ended
before this job ran. A queued ordinary ask did not submit; a queued recovery
job may still refer to an earlier server turn and retains its thread and nonce
for another read-only lookup. An execution timeout or lost echo, by contrast,
does not establish that submission failed.

### Pro selection before Send

For ordinary asks, including existing conversations and fallback attempts, the
saved account must offer **Pro** in ChatGPT's **Thinking effort** picker. Before
attaching files or entering the prompt, the gateway opens the composer's picker
and reads the **Power** control in its linked menu. If Power already reports
Pro, the gateway leaves it unchanged. Otherwise, on a slider it uses
`ArrowRight` and checks for a one-position advance on the same range.
After Power reports Pro, it closes the menu and checks that the picker still
shows Pro. It does not infer Pro from the picker's
label alone, the GPT model name, an account badge, or the highest available
effort, and it does not open an upgrade flow.

The supported display is English. The picker button must have the literal
`aria-label="Select ChatGPT model"` or show **Thinking effort** as its first
nonempty line of visible text. For a slider, the enclosing **Power** menu item
(`role="menuitem"`) must list `ArrowRight` in `aria-keyshortcuts`; `ArrowLeft`
is optional. The gateway checks status text such as `Pro, 4 of 5`,
`Pro (4 of 5)` or `Pro, 4/5` against the slider's position and range.
The notice in `Pro, 6 of 6. Consumes usage faster` does not
change those checks. Without a status link, the gateway can use the menu's sole
status if it is visible and names a recognized effort. It rejects a status
inside another menu item, button or link, or one that another element in the
menu references via `aria-describedby`. If the status is absent or shows just
the level, the slider itself must explicitly name a recognized effort. These
checks run locally.

If local checks cannot read Power and there is no eligible slider to
rediscover, the gateway can ask the [locator recovery](#locator-recovery)
model for one step at a time in the open menu. This option is unavailable once
Power rediscovery has been attempted, even if it failed. Falling back to the
built-in selector does not count as that attempt. Two cases are supported:

- A linked slider status rearranges the level and ordinal or adds a short usage
  notice, such as `Power: Pro — level 6 of 6. Higher usage applies`. The model
  identifies which tokens describe the level, position and total. The gateway
  checks these against the slider. If the format changed after a key press, the
  position must have advanced exactly once on the same range; the key isn't replayed.
- A **Power** or **Thinking effort** group offers explicit radio choices in the
  linked menu or one linked submenu. The model can suggest opening the submenu.
  The gateway then verifies its link to the trigger and reads its choices before
  asking about a selection. It must observe Pro checked before closing the
  menu. A click alone isn't proof.

Before each action the gateway rechecks the original composer, the menu link
and the relevant control state. It does not accept selectors or scripts from
the model. If the menu is ambiguous, the advice is invalid, or the change
can't be verified, the ask stops with `locator_unresolved` before attachments
or prompt entry.

After the menu closes, the picker must still show Pro. When ChatGPT marks the
model name separately, the gateway checks that the adjacent effort reads `Pro`
and the picker's selected effort is `ultra`. If these disagree, the ask stops
without sending the label to a model.

For pickers without a separate model marker, the gateway recognizes `Pro` alone
or under the **Thinking effort** caption. For other labels containing `Pro`,
such as `6 Pro`, it asks the model used for
[locator rediscovery](#locator-recovery) whether the label states Pro as the
selected effort level. The level name and the picker's label are the only page
content in that request, which goes to whichever provider serves that model. It
never includes conversation text or composer contents, and a label longer than
80 characters is not sent. A confirmed label is accepted, for that exact text
and UI language, until the gateway restarts, so later asks compare the label
without another request. The ask stops before attaching files or entering the
prompt, with `locator_unresolved`, if the label does not contain `Pro` or
exceeds that limit, the request fails or times out, or the model does not
confirm the label.

After the final readiness and attachment checks, the gateway reads the closed
picker again without reopening its menu or asking the model. If the setting
changed or cannot be verified, it stops without clicking Send, changing the
setting again, or re-entering the prompt. A failure at this point has
`evidence.submission: not_attempted`. Read-only recovery does not use the
picker or change effort.

### If a dialog interrupts Send

Before Send, the gateway stops at a blocking dialog without dismissing it or
submitting the question (`evidence.submission: not_attempted`). After Send, it
can acknowledge **Pro consumes usage faster** by clicking **Got it** once while
the original draft is still in place. This warning says Pro may use up the
allowance sooner, not that the limit has been reached. The gateway waits for
the original turn. It never chooses **Adjust effort** or clicks Send again.

A recognized sign-in prompt means `session_expired`; run
`claudex-gateway gptpro login` again. If the gateway recognizes a dialog saying
that the usage limit has been reached, it reports `rate_limited_timeout`.
Wait for the reset. Check `error_message` for a reset time or consult ChatGPT
if it isn't shown.

An unrecognized or persistent dialog after Send, or no sign of continuation
after **Got it**, can cause `echo_timeout`. Neither a retained draft nor a
missing turn proves that ChatGPT did not receive the question. If submission
is `uncertain`, use [read-only recovery](#evidence-and-failed-turn-recovery)
when the thread and nonce are known. Otherwise, inspect the conversation in
ChatGPT rather than resending the question.

### Completed answer verification

For direct answers and both automatic and manual recovery, the gateway returns
only a finished, nonempty answer matching the submitted nonce. It checks the
server metadata of every assistant message that contributes text or linked files.
Each message must have a valid `metadata.model_slug` or `metadata.resolved_model_slug`.
If both IDs are present, they must agree.

- `gpt-6-pro` identifies Pro without a separate effort field.
- `gpt-6.3-astra-wm` is shared by all six GPT-6.3 Astra presets. Only
  `metadata.thinking_effort: ultra` on that same message identifies Pro.
  `max` is one step below Pro.

The picker, default model, status, answer text, `reasoning_effort`, and metadata
from other messages cannot supply this proof. A Pro terminal message does not
validate earlier answer messages.

- `model_mismatch`: A contributing message identifies an unsupported model or
  a lower Astra effort (`min`, `standard`, `extended`, `xhigh`, or `max`).
- `model_unverified`: A contributing message has no model ID, a malformed ID,
  or conflicting IDs. For Astra, a missing, malformed, or unknown effort also
  produces this failure.

Both failures mean the gateway found a completed answer but rejected it. It does
not return the answer, download its files, bind the thread, continue polling, or
resubmit the prompt. Do not retry recovery for either failure. While the failure
record is retained, the gateway rejects recovery lookups for that thread and
nonce, and status/result guidance for earlier failed asks targeting the same
turn also says not to recover or resubmit. After a restart or expiry, any
read-only lookup still has to verify all contributing answer messages.

### Evidence and failed-turn recovery

Status and result snapshots include independent observations in `evidence`.
Read `submission` as follows:

- `not_attempted`: The gateway did not attempt to click Send.
- `uncertain`: The prompt may have reached ChatGPT, but the gateway lacks
  confirmation.
- `confirmed`: The gateway found exactly one top-level user message in the
  page's DOM with the nonce and an ID not seen before Send, or it recovered
  an answer matching the nonce from the server.

A DOM echo is not a server acknowledgment. An upload response, a click, or an
outgoing request alone cannot establish `confirmed`. If the outcome is unclear,
use read-only recovery rather than resubmitting the prompt blindly.

`upload_receipts` counts completed successful (2xx)
file-create responses. During upload, `ready_attachments` uses the
processing-qualified readiness count described above, not the diagnostic-only
observed composer-ready count. A visible ready chip can therefore leave
`ready_attachments` at zero while receipt attribution, processing completion,
a supported name, or current card binding is missing.

Job snapshots retain the highest counts observed **within the current attempt**.
A composer fallback resets both counters. Check `evidence.attempt_failures`
for the initial attempt's counts and diagnostics. Either counter may be null
when unobserved. The counts do not establish current readiness, submission,
or content consumption.

`attachment_diagnostics` separates preflight state/reason, receiver relationship,
measured payload counts/sizes, dispatch outcomes, and bounded request-lifecycle
observations from attachment readiness. A preflight failure occurs before any
drop; a returned drop with no observed upload initiation is different from a
create request that started but stalled, incomplete processing, or readiness
that was not established. These observations do not trigger an automatic retry.

`elapsed_ms` measures elapsed observer lifetime at each snapshot, including
pre-submit observation and cleanup; it is not upload settlement duration. Use the
`settled` event's timestamp for settlement time, if that event was retained.
`poll_attempts` and `poll_completions` count internal post-drop probes, not caller
status requests. `binding_valid` can be true for an empty binding set; it is not
a ready attachment count.

Request observation covers only this ask's Page and the trusted file-create and
file-processing POST endpoints. Other pages, context-only/service-worker
activity, and different endpoints are outside that scope. No observed request
therefore does not prove that no network activity occurred. Observed requests
are counted before receipt/filename eligibility filtering, but observation alone
never qualifies a receipt or a ready card. Diagnostics retain bounded metadata,
not request bodies, headers, raw file IDs, or attachment content.

`conversation_id` is the known thread ID, either explicitly selected or
observed from a correlated ChatGPT event. `generation_observed` and
`answer_seen` do not imply `raw_extracted`: only a completed, correlated raw
answer establishes that. `failure_stage` identifies where execution stopped;
`recovery_failure` and `recovery_detail` report why read-only recovery failed.
During automatic recovery, the original failure normally remains primary; if a
completed answer fails model verification, the model failure becomes primary.
Manual recovery reports its own failure on a separate job and leaves the source
job's failure and evidence unchanged, even when its recovery guidance changes
because that turn was rejected. `recovery` is `not_attempted`, `polling`,
`unavailable`, `exhausted`, or `recovered`. Null and false fields mean the
observation was not made, not that
ChatGPT definitely did nothing.

If the outcome is still uncertain and the failed ask retains a `thread_ref`
and `nonce_marker`, call `recover_gpt_pro` with its `ask_id`. After a gateway
restart, use the saved `thread_ref` and `nonce_marker` instead. Poll the new
recovery job. On success,
pass its `thread_ref` explicitly as `thread` in any follow-up `ask_gpt_pro` call:
manual recovery does not update the implicit session binding, even after a
restart. A recovery timeout means no verified answer was obtained within the
window, not proof that no answer exists. If either identifier is missing,
this read-only lookup cannot identify the turn: inspect the ChatGPT conversation
before considering any new submission. Re-run login for `session_expired` or
`challenge`; for `rate_limited_timeout`, wait, then recover if the ask may have
submitted. Do not blindly resubmit a prompt whose submission outcome is
uncertain.

Poll status every 30-60 seconds or longer rather than in a tight loop. Detached
answer recovery uses a separate server-side polling interval and does not
require frequent client polling.

### Locator recovery

The composer, Send button, model picker, and Power control can each be
rediscovered at most once per browser attempt. A fallback attempt that sends
the question as an attachment has its own limit. Composer and Send faults must
persist for about four seconds; the picker and Power control must be uniquely
identifiable in the intended composer or its linked menu.

Falling back from a saved Power selector to the built-in one does not use up
that recovery. If the selector stops matching after a key press, the gateway
can rediscover Power and resume from its newly verified position and range.
It does not retry a stalled, still-matching control.
Rediscovery replaces selectors only. The separate menu recovery and closed
picker label checks described under [Pro selection before Send](#pro-selection-before-send)
cannot add access to Pro.

The gateway asks `claude-sonnet-5-5` through its own `/v1/messages` endpoint.
As for any client request, `model_map` checks the exact model name first,
then uses the longest matching substring key, such as `sonnet`. With no
match, the request passes through to Anthropic. Menu recovery and label
judgment use the same route and setup as rediscovery.

Rediscovery needs a model route that works without Claude Code's client
credentials. Map `sonnet` to a configured backend with any authentication it
requires, or enable [registered Claude-account serving](claude-accounts.md#serving-with-a-registered-account-account-use)
or [balanced routing](claude-accounts.md#balanced-routing-across-the-pool)
with an eligible Claude account. The healer supplies only the configured
gateway-local token, if any; it does not attach Claude Code's Anthropic
credentials. With the default empty map or the README's Opus/Haiku-only map,
configure gateway-managed Claude-account serving before relying on rediscovery.
Ordinary ChatGPT asks can still work without this setup while their existing
locators remain valid.

The structure-only candidate description, including tags, roles, UI labels,
data attribute names (not values), and positions, is sent to whichever provider handles that
request. Picker and Power candidates contain only fixed structural descriptors,
not arbitrary labels, IDs, classes, or text from the page. No candidates include
conversation text or composer contents. Label judgment is the exception for
picker text: it sends the closed picker's label, as described under
[Pro selection before Send](#pro-selection-before-send). The gateway must be running and
reachable at its configured host and port. If it is unreachable, for example
when running `claudex-gateway gptpro ask` while the gateway is stopped,
rediscovery is unavailable and a locator fault ends the ask with
`locator_unresolved`.

The selected candidate's structural selector is compiled locally and checked
again against the control contract. It is used first and saved in
`~/.claudex/gptpro/locators.json`, keyed by UI language, only after that use
succeeds: retained prompt text proves the composer, and a nonce-matched user echo
proves Send. For the picker and Power control, the gateway must verify Pro on
the current picker before saving the locator. While a rediscovered locator awaits
its first successful use, other asks reuse it when it matches their page;
otherwise they end with `locator_unresolved` without another rediscovery. A
rediscovery that cannot finish within the control's wait budget ends the ask
with `locator_unresolved` and does not count as a failed rediscovery.
`locator_unresolved` means the gateway did not click Send for the prompt.
It may already have uploaded attachments, and retrying can upload them again.

After a failed rediscovery, a 60-second backoff prevents another rediscovery.
Three consecutive failures suspend rediscovery for one hour. Asks do not wait
for either window to expire: if the recorded and built-in locators still fail
the contract, the ask ends immediately with `locator_unresolved` without
calling the LLM; if either locator matches again, the ask proceeds normally.
After the hour, one ask may rediscover again; a failure restarts the one-hour
suspension. An unreachable gateway or rejected Messages request does not count
as a failed rediscovery. Deleting `locators.json` returns to the built-in
locators and clears the suspension.

Open-menu recovery runs at most once per browser attempt, only before attaching
files or entering the prompt. It needs at least 10 seconds left and respects
picker and Power backoffs and suspensions. Within the ask deadline it has at
most 60 seconds, three model requests and five actions, including each Escape.
The provider receives the Pro goal, a failure code, the previous action and a
summary of the control. For a collapsed submenu trigger the summary contains
only the control kind and whether it is nested. A choice group adds recognized
level names and the checked choice; a slider adds numbers and filtered status
tokens. The request contains no raw HTML, identifiers, conversation or prompt
text. The gateway does not save a menu strategy or use it to prove a new
Power selector.

Label judgment has no backoff or suspension. An ask whose closed picker label
is not yet confirmed makes one request, bounded by 30 seconds.

## Scheduling behavior

Asks that target the same conversation are serialized with one conversation
owner. A job with an explicit `thread_ref` waits for the current owner. A fresh
job begins owning its conversation as soon as the gateway discovers and
latches the conversation ID, so an explicit follow-up cannot submit before the
fresh turn finishes. Other conversations remain eligible to run in parallel.

Browser submission concurrency is bounded by a tab semaphore. The default is
two active ask tabs. When another submitter is waiting for a tab, an in-flight
ask may detach only after both its submitted user echo and conversation ID are
known. Detaching closes that ask tab, releases admission capacity, and moves
answer recovery to one resident polling tab.

The detached poller checks every 45 seconds. An HTTP 429 doubles the interval,
up to 300 seconds. A successful fetch restores the 45-second interval, and an
idle poller also resets it. While a longer backoff is active, the same delay is
added before each newly admitted ask submits so new submissions do not worsen
provider contention.

Waiting for the current owner of the same conversation has a fixed 900-second
queue TTL. Neither that wait nor waiting for a browser tab consumes the
90-minute execution window. Each browser admission starts a fresh window,
including admission for an attachment fallback. It covers submission jitter,
page setup, browser interaction, detached polling, automatic recovery, and
generated-file saving. Polling and automatic recovery do not restart the
window. A ready result returns immediately.

The fallback does not get a fresh browser-stage budget. The gateway subtracts
the time since the job entered `running`, including the initial wait for a tab,
from the original budget. If no time remains, it skips the fallback.

The watchdog controls a separate initial browser-stage budget, not the total
90-minute window. Before five successful duration samples exist, that initial
budget is the configured ceiling. After that, the gateway uses the p95 of up to
64 recent successful durations plus 50 percent. The measured budget is clamped to the
configured minimum and ceiling; if the minimum exceeds the ceiling, the ceiling
wins. Only successful ask durations update these measurements; failed asks do
not.

## Operations

Ask-tab concurrency is the `gptpro.max_concurrent_asks` setting (integer 1–10,
default 2), read from `settings.json` or `GPTPRO_MAX_CONCURRENT_ASKS`. See
[Configuration](configuration.md) for source precedence and startup validation.
If `GPTPRO_MAX_CONCURRENT_ASKS` is set in the daemon's environment,
`PUT /admin/settings/gptpro` rejects valid updates with HTTP 409. Unset the
variable and restart the daemon to allow live updates. Otherwise, changes apply
without a restart: raising the limit admits waiting asks immediately, while
lowering it lets in-flight asks finish.

The gptpro scheduler reads these environment variables directly:

| Variable | Default | Behavior |
| --- | --- | --- |
| `GPTPRO_OVERALL_TIMEOUT_SECONDS` | `900` | Positive floating-point initial browser-stage budget ceiling in seconds. It cannot extend the fixed 90-minute total execution limit. Missing, non-numeric, zero, and negative values use the default. This is only a ceiling: increasing it does not raise a lower measured budget (`p95 × 1.5`); use `GPTPRO_MIN_EXECUTION_BUDGET_SECONDS` to raise that floor. Only successful ask durations affect the measurement; failures do not. |
| `GPTPRO_MIN_EXECUTION_BUDGET_SECONDS` | `60` | Positive floating-point floor for the execution budget reduced by watchdog measurements. Missing, non-numeric, zero, and negative values use the default. Values above `GPTPRO_OVERALL_TIMEOUT_SECONDS` are clamped to that ceiling. |
| `GPTPRO_RAW_TURN_RECOVERY_SECONDS` | `5400` | Polling window in seconds, for eligible uncertain or incomplete turns and explicit read-only recovery. Automatic recovery and file saving are capped by the original execution deadline. A shorter polling window retains the existing bounded file-saving allowance within the total limit. Positive values are capped at 5400; zero or negative values disable recovery. Missing, non-numeric, and nonfinite values use the default. |

Set overrides in the environment that starts the gateway. A background daemon
inherits that launch environment, so stop and start it to apply changes. If the
new start omits an override, the new daemon returns to the default; these
variables are not persisted in `~/.claudex/settings.json`.

For conservative operation, keep sustained use at about eight asks per 15
minutes or less. This is an operating recommendation, not a gateway-enforced
quota. Increasing tab concurrency does not remove ChatGPT-side rate limits.

Job records and MCP-session thread bindings are in memory. Terminal job records
are retained for about 24 hours, and successful session bindings expire after
23 hours while the process remains alive. A gateway restart loses ask IDs, job
records, pending recovery work, and implicit session bindings. Save both
`thread_ref` and `nonce_marker` before restarting if an uncertain turn may need
read-only recovery afterward. A saved `thread_ref` alone can select the
conversation as `thread`, but cannot identify which turn to recover.
