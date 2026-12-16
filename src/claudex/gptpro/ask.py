"""Network-first ChatGPT ask execution over an injected Playwright page."""

from __future__ import annotations

import asyncio
import inspect
import json
import logging
import math
import os
import re
import time
from collections import deque
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any, Literal
from urllib.parse import urlsplit
from uuid import uuid4

from claudex.gptpro import attachments, generated_files, locators
from claudex.gptpro.browser import COMPOSER_TIMEOUT_MS, NAVIGATION_TIMEOUT_MS
from claudex.gptpro.conversation import (
    CHATGPT_URL,
    TRUSTED_ORIGIN,
    AssistantTurn,
    build_conversation_url,
    build_nonce_marker,
    extract_assistant_turn,
    extract_conversation_id_from_body,
    is_completion_report_url,
    is_conversation_id,
    is_conversation_stream_url,
    is_trusted_origin_url,
)
from claudex.gptpro.locators import LocatorCheck, check_locator
from claudex.gptpro.power_recovery import recover_power
from claudex.gptpro.power_snapshot import POWER_SNAPSHOT_JS, POWER_TARGET_JS
from claudex.gptpro.retry import (
    RetryAction,
    classify_backend_response,
    rate_limit_delay_ms,
)
from claudex.gptpro.selectors import (
    ASSISTANT_MESSAGE_SELECTOR,
    CHALLENGE_DOM_PROBE_JS,
    MESSAGE_ID_ATTRIBUTE,
    MODAL_SELECTOR,
    PAGE_FETCH_PROBE_JS,
    PRO_CONTROLS_JS,
    RELOCK_USER_ECHO_PROBE_JS,
    SEND_BUTTON_READY_PROBE_JS,
    SEND_DIALOG_PROBE_JS,
    STOP_BUTTON_SELECTOR,
    TOP_LEVEL_USER_IDS_PROBE_JS,
    TURN_STATE_PROBE_JS,
    USER_ECHO_PROBE_JS,
    USER_MESSAGE_SELECTOR,
    VISIBLE_MODAL_PROBE_JS,
)
from claudex.gptpro.session import find_auth_cookie


def _pro_control_probe(result: str) -> str:
    return """(form, args) => {
      if (!(__CURRENT__)(form, args.composerSelector)) return null;
      const ui = (__CONTROLS__)(form, args.pickerSelector, args.powerSelector);
      return __RESULT__;
    }""".replace("__CURRENT__", attachments.COMPOSER_FORM_CURRENT_JS).replace(
        "__CONTROLS__", PRO_CONTROLS_JS,
    ).replace("__RESULT__", result)


PRO_STATE_JS = _pro_control_probe(
    "{picker: !!ui.picker, expanded: ui.expanded, linkedMenu: !!ui.menu, "
    "level: ui.pickerLevel, label: ui.pickerLabel, feedback: ui.feedback, powerIssue: ui.powerIssue}"
)
PRO_PICKER_HANDLE_JS = _pro_control_probe("ui.expanded ? null : ui.picker")
PRO_POWER_HANDLE_JS = _pro_control_probe(
    "ui.feedback && Object.keys(args.feedback).every(key => args.feedback[key] === ui.feedback[key]) "
    "? ui.power : null"
)

COMPOSER_ELEMENT_HANDLE_JS = """(form, selector) => {
  const composers = Array.from(document.querySelectorAll(selector))
    .filter((composer) => composer.closest('form') === form);
  return composers.length === 1 ? composers[0] : null;
}"""

SEND_BUTTON_ELEMENT_HANDLE_JS = """(form, selector) => {
  const buttons = Array.from(document.querySelectorAll(selector))
    .filter((button) => button.form === form || button.closest('form') === form);
  return buttons.length === 1 ? buttons[0] : null;
}"""

COMPOSER_ELEMENT_READBACK_PROBE_JS = r"""
(composer) => {
  if (!composer) return null;
  if (typeof composer.value === 'string') return composer.value;
  if (typeof composer.innerText === 'string') return composer.innerText;
  return composer.textContent;
}
"""

# Watchdog bound from ask submission.
# Long-running workloads raise it via GPTPRO_OVERALL_TIMEOUT_SECONDS.
OVERALL_TIMEOUT_SECONDS = 900.0
HEARTBEAT_INTERVAL_SECONDS = 30.0

AUTH_PATH_FRAGMENT = "/auth/login"
BACKEND_API_PATH_FRAGMENT = "/backend-api/"
CHALLENGE_PROBE_TIMEOUT_SECONDS = 5.0
# Non-interactive Cloudflare interstitials usually self-resolve; wait them out
# before failing the ask.
CHALLENGE_GRACE_SECONDS = 10.0

# Browser navigation and composer budgets come from gptpro.browser.
COMPOSER_SLICE_SECONDS = 2.0
SEND_READY_TIMEOUT_SECONDS = 30.0
# Allow hydration and re-renders to settle before treating a locator fault as drift.
LOCATOR_SETTLE_SECONDS = 4.0
PRO_CONTROL_WAIT_SECONDS = 2.0
PRO_CONTROL_RECOVERY_SECONDS = 30.0
MAX_POWER_STEPS = 10
PRE_SUBMIT_STABILITY_TIMEOUT_SECONDS = 10.0
PRE_SUBMIT_POLL_INTERVAL_SECONDS = 0.2
PRE_SUBMIT_STABLE_TICKS = 3
MODAL_SETTLE_SECONDS = 1.0

ECHO_PROBE_TIMEOUT_SECONDS = 15.0
ECHO_RENDER_TIMEOUT_SECONDS = 300.0
ANCHOR_LOST_TIMEOUT_SECONDS = 60.0
RECOVERY_SETTLE_SECONDS = 15.0
RECOVERY_OBSERVE_SECONDS = 8.0
RELOCK_POLL_INTERVAL_SECONDS = 0.5

POLL_INTERVAL_SECONDS = 0.120
STABLE_POLLS_REQUIRED = 3
API_FETCH_TIMEOUT_MS = 15_000
API_TURN_ATTEMPTS = 3
API_TURN_RETRY_SECONDS = 3.0
PAGE_FETCH_TRANSIENT_BACKOFF_SECONDS = (1.0, 2.0)
PAGE_FETCH_NAVIGATION_RETRIES = 2
IDLE_GRACE_SECONDS = 300.0

FailureClassification = Literal[
    "session_expired",
    "challenge",
    "rate_limited_timeout",
    "navigation_failed",
    "locator_unresolved",
    "submit_failed",
    "echo_timeout",
    "no_raw_turn",
    "model_mismatch",
    "model_unverified",
    "timeout",
    "error",
]


MODEL_VERIFICATION_FAILURES = frozenset({"model_mismatch", "model_unverified"})


@dataclass(frozen=True)
class AskOutcome:
    """A settled answer and the files its final messages linked to.

    ``files_complete`` is False when any linked file was not saved.
    """

    text: str
    marker: str
    conversation_id: str | None
    files: tuple[generated_files.GeneratedFile, ...] = ()
    files_complete: bool = True


@dataclass(frozen=True)
class AskSubmission:
    marker: str
    conversation_id: str | None


@dataclass(frozen=True)
class ComposerDiagnostics:
    category: Literal[
        "fill_failed", "readback_failed", "readback_unavailable", "retention_mismatch"
    ]
    prompt_length: int | None = None
    readback_length: int | None = None
    first_difference: int | None = None


@dataclass(frozen=True)
class AskEvidence:
    submission: Literal["not_attempted", "uncertain", "confirmed"] = "not_attempted"
    conversation_id: str | None = None
    upload_receipts: int | None = None
    ready_attachments: int | None = None
    attachment_diagnostics: attachments.AttachmentDiagnostics | None = None
    composer_diagnostics: ComposerDiagnostics | None = None
    attempt_failures: tuple[AskAttemptFailure, ...] = ()
    generation_observed: bool = False
    answer_seen: bool = False
    raw_extracted: bool = False
    failure_stage: str | None = None
    recovery_failure: str | None = None
    recovery_detail: str | None = None
    recovery: Literal[
        "not_attempted", "polling", "unavailable", "exhausted", "recovered"
    ] = "not_attempted"


@dataclass(frozen=True)
class AskAttemptFailure:
    """One attempt's evidence snapshot, with its own attempt history empty."""

    attempt: Literal["initial", "fallback"]
    failure: str
    nonce_marker: str | None
    evidence: AskEvidence


@dataclass(frozen=True)
class AskCallbacks:
    """Observation callbacks for one ask execution.

    Providers thread the whole bundle so adding a future callback touches
    the bundle instead of every signature. `on_detached` is observed by the
    runtime layer only; execute_ask_outcome ignores it.
    """

    on_status: Callable[[str], None] | None = None
    on_conversation_id: Callable[[str], None] | None = None
    on_marker: Callable[[str], None] | None = None
    on_detached: Callable[[], None] | None = None
    on_evidence: Callable[[AskEvidence], None] | None = None


class GptProAskError(Exception):
    """Base error for classified gptpro ask failures."""

    def __init__(self, failure: FailureClassification, message: str) -> None:
        super().__init__(message)
        self.failure = failure
        self.evidence: AskEvidence | None = None


def require_verified_pro(turn: AssistantTurn) -> None:
    """Reject a completed turn before releasing its answer or files."""
    if turn.model_verification == "verified_pro":
        return
    if turn.model_verification == "model_mismatch":
        raise GptProAskError(
            "model_mismatch", "the completed answer was not a verified Pro model response"
        )
    raise GptProAskError(
        "model_unverified", "the completed answer has missing or unusable model metadata"
    )


class GptProSessionExpiredError(GptProAskError):
    """The stored ChatGPT session no longer authorizes backend requests."""

    def __init__(
        self, message: str = "the ChatGPT session has expired; sign in again"
    ) -> None:
        super().__init__("session_expired", message)


class GptProChallengeError(GptProAskError):
    """Cloudflare challenged or blocked the browser page."""

    def __init__(self, message: str) -> None:
        super().__init__("challenge", message)


class _DeadlineExpired(Exception):
    pass


@dataclass
class _NetworkState:
    conversation_id: str | None = None
    weak_signal_serial: int = 0
    strong_signal_serial: int = 0
    actions: deque[RetryAction] = field(default_factory=deque)
    saw_rate_limit: bool = False


@dataclass(frozen=True)
class _TurnState:
    anchor_present: bool
    assistant_exists: bool
    assistant_text_length: int
    assistant_mutation_key: str
    has_stop: bool


logger = logging.getLogger(__name__)
_monotonic: Callable[[], float] = time.monotonic
_sleep: Callable[[float], Awaitable[None]] = asyncio.sleep


def overall_timeout_seconds() -> float:
    raw_value = os.environ.get("GPTPRO_OVERALL_TIMEOUT_SECONDS")
    if raw_value is None:
        return OVERALL_TIMEOUT_SECONDS
    try:
        configured_value = float(raw_value)
    except ValueError:
        return OVERALL_TIMEOUT_SECONDS
    if configured_value <= 0:
        return OVERALL_TIMEOUT_SECONDS
    return configured_value


def _read_member(value: object, name: str, default: Any = None) -> Any:
    member = getattr(value, name, default)
    if callable(member):
        try:
            return member()
        except TypeError:
            return default
    return member


def _page_url(page: object) -> str:
    value = _read_member(page, "url", "")
    return value if isinstance(value, str) else ""


def _is_backend_api_url(url: str) -> bool:
    if not is_trusted_origin_url(url):
        return False
    try:
        return BACKEND_API_PATH_FRAGMENT in urlsplit(url).path
    except ValueError:
        return False


def _is_navigation_destroyed_error(exc: BaseException) -> bool:
    message = str(exc).lower()
    return (
        "execution context was destroyed" in message
        or "cannot find context with specified id" in message
    )


def _string_headers(value: object) -> dict[str, str]:
    if not isinstance(value, Mapping):
        return {}
    return {
        str(key): str(header_value)
        for key, header_value in value.items()
        if isinstance(key, str) and isinstance(header_value, str)
    }


class _AskExecution:
    """Drive one ask through its linear execution pipeline.

    The pipeline runs listeners, deadline setup, navigation and authentication,
    composer fill with attachments, pre-submit stability, send, nonce echo lock,
    completion monitoring, and classification. Methods group callback emission
    (`_status` and `_notify_*`), deadline/time helpers, network listeners and
    retry classification, navigation/challenge checks, the submit sequence,
    nonce echo locking with anchor recovery, and backend turn polling.
    Raw-server-markdown answers, the nonce-anchored turn, network-first
    completion, and retry/failure classification are frozen behavior contracts.
    Callers rely on them, so behavioral changes require live verification.
    """

    def __init__(
        self,
        page: Any,
        question: str,
        callbacks: AskCallbacks | None,
        *,
        conversation_id: str | None = None,
        timeout_seconds: float | None = None,
        attachment_paths: Sequence[str] | None = None,
        should_detach: Callable[[], bool] | None = None,
        on_detach: Callable[[AskSubmission], Awaitable[AskOutcome]] | None = None,
        locator_book: locators.LocatorBook | None = None,
    ) -> None:
        if conversation_id is not None and not is_conversation_id(conversation_id):
            raise GptProAskError(
                "error",
                "conversation_id must be a canonical ChatGPT conversation UUID",
            )
        self.page = page
        self.locator_book = (
            locator_book if locator_book is not None else locators.default_book()
        )
        self.locator_environment: str | None = None
        self.locator_selectors: dict[str, str] = {}
        self.unproven_locators: dict[str, locators.RediscoveredLocator] = {}
        self.rediscovered_targets: set[str] = set()
        self.has_attempted_power_recovery = False
        self.callbacks = callbacks if callbacks is not None else AskCallbacks()
        timeout_budget = (
            overall_timeout_seconds()
            if timeout_seconds is None
            else timeout_seconds
        )
        self.deadline = _monotonic() + timeout_budget
        self.marker = build_nonce_marker(str(uuid4()))
        self._notify_marker(self.marker)
        self.prompt = f"{self.marker}\n\n{question}\n\n{self.marker}"
        self.attachment_paths = tuple(attachment_paths or ())
        self.attachment_ready_counts: dict[str, tuple[int, int]] = {}
        self.attachment_observation: attachments.AttachmentObservation | None = None
        self.composer_form_handle: Any | None = None
        self.composer_selector: str | None = None
        self.should_detach = should_detach
        self.on_detach = on_detach
        self.network = _NetworkState(conversation_id=conversation_id)
        self.evidence = AskEvidence(conversation_id=conversation_id)
        self.stage = "navigation"
        self.has_correlated_request = False
        self.observed_requests: dict[int, Any] = {}
        self._notify_evidence()
        self.listener_tasks: set[asyncio.Task[None]] = set()
        self.request_listener: Callable[[Any], None] | None = None
        self.response_listener: Callable[[Any], None] | None = None
        self.completion_candidate_seen = False
        self.response_wait_started_at: float | None = None
        self.last_heartbeat_at: float | None = None
        self.has_seen_assistant_text = False
        self.handled_weak_signal = 0
        self.handled_strong_signal = 0
        self.active_page_fetch_url: str | None = None
        self.has_submitted = False
        self.advisory_attempted_at: float | None = None
        self.has_locked_user_echo = False
        self._is_detach_requested = False
        self.finished_turn: AssistantTurn | None = None

    def request_detach(self) -> None:
        self._is_detach_requested = True

    def _status(self, message: str) -> None:
        if self.callbacks.on_status is None:
            return
        try:
            self.callbacks.on_status(message)
        except Exception:
            return

    def _notify_marker(self, marker: str) -> None:
        if self.callbacks.on_marker is None:
            return
        try:
            self.callbacks.on_marker(marker)
        except Exception:
            return

    def _notify_conversation_id(self, conversation_id: str) -> None:
        if self.callbacks.on_conversation_id is None:
            return
        try:
            self.callbacks.on_conversation_id(conversation_id)
        except Exception:
            return

    def _notify_evidence(self) -> None:
        if self.callbacks.on_evidence is not None:
            try:
                self.callbacks.on_evidence(self.evidence)
            except Exception as exc:
                logger.warning(
                    "evidence observer failed at %s (%s)",
                    self.stage,
                    type(exc).__name__,
                )

    def _record_evidence(self, **changes: Any) -> None:
        updated = replace(self.evidence, **changes)
        if updated != self.evidence:
            self.evidence = updated
            self._notify_evidence()

    def _latch_conversation_id(self, conversation_id: str) -> None:
        if self.network.conversation_id is not None:
            return
        self.network.conversation_id = conversation_id
        self._record_evidence(conversation_id=conversation_id)
        self._notify_conversation_id(conversation_id)

    def _capture_trusted_page_conversation(self) -> None:
        if not (self.has_correlated_request or self.has_locked_user_echo):
            return
        url = _page_url(self.page)
        if not is_trusted_origin_url(url):
            return
        try:
            path = urlsplit(url).path
        except ValueError:
            return
        if not path.startswith("/c/"):
            return
        conversation_id = path.removeprefix("/c/").strip("/")
        if is_conversation_id(conversation_id):
            self._latch_conversation_id(conversation_id.lower())

    def _remaining(self) -> float:
        return self.deadline - _monotonic()

    def _ensure_deadline(self) -> None:
        if self._remaining() <= 0:
            raise _DeadlineExpired

    def _timeout_ms(self, maximum_seconds: float) -> int:
        self._ensure_deadline()
        return max(1, math.ceil(min(maximum_seconds, self._remaining()) * 1_000))

    async def _await_page_operation(
        self,
        operation: Awaitable[Any],
        *,
        maximum_seconds: float | None = None,
    ) -> Any:
        remaining = self._remaining()
        if remaining <= 0:
            if inspect.iscoroutine(operation):
                operation.close()
            raise _DeadlineExpired
        timeout = (
            remaining
            if maximum_seconds is None
            else min(remaining, maximum_seconds)
        )
        reaches_deadline = maximum_seconds is None or remaining <= maximum_seconds
        try:
            return await asyncio.wait_for(operation, timeout=timeout)
        except TimeoutError as exc:
            if reaches_deadline:
                raise _DeadlineExpired from exc
            raise

    async def _pause(self, seconds: float) -> None:
        self._ensure_deadline()
        duration = min(max(seconds, 0.0), self._remaining())
        await _sleep(duration)
        if duration < seconds or self._remaining() <= 0:
            raise _DeadlineExpired

    def _maybe_heartbeat(self) -> None:
        if self.response_wait_started_at is None:
            return
        now = _monotonic()
        last = self.last_heartbeat_at or self.response_wait_started_at
        if now - last < HEARTBEAT_INTERVAL_SECONDS:
            return
        elapsed = round(now - self.response_wait_started_at)
        if self.has_seen_assistant_text:
            self._status(f"ChatGPT is still generating ({elapsed}s elapsed)")
        else:
            self._status(
                f"still waiting for the ChatGPT response ({elapsed}s elapsed)"
            )
        self.last_heartbeat_at = now

    def _mark_completion_candidate(self) -> None:
        if self.completion_candidate_seen:
            return
        self.completion_candidate_seen = True
        self._status("completion observed; fetching the server answer")

    async def _pause_while_waiting(self, seconds: float) -> None:
        end = _monotonic() + seconds
        while _monotonic() < end:
            self._maybe_heartbeat()
            heartbeat_remaining = HEARTBEAT_INTERVAL_SECONDS
            if self.response_wait_started_at is not None:
                last = self.last_heartbeat_at or self.response_wait_started_at
                heartbeat_remaining = max(
                    0.001, HEARTBEAT_INTERVAL_SECONDS - (_monotonic() - last)
                )
            await self._pause(min(end - _monotonic(), heartbeat_remaining))
        self._maybe_heartbeat()

    def _append_action(self, action: RetryAction) -> None:
        if action.action == "ok":
            return
        if action.action == "rate_limit":
            self.network.saw_rate_limit = True
        self.network.actions.append(action)

    def _capture_request(self, request: Any) -> None:
        try:
            url = _read_member(request, "url", "")
            if not isinstance(url, str) or not is_trusted_origin_url(url):
                return
            if not self.has_submitted or id(request) in self.observed_requests:
                return
            self.observed_requests[id(request)] = request
            method = _read_member(request, "method", "")
            is_stream = method == "POST" and is_conversation_stream_url(url)
            post_data = _read_member(request, "post_data", None)
            is_correlated = (
                is_stream and isinstance(post_data, str)
                and self.marker in post_data
            )
            if is_correlated:
                self.has_correlated_request = True
                conversation_id = extract_conversation_id_from_body(post_data)
                if conversation_id is not None:
                    self._latch_conversation_id(conversation_id)
            if is_completion_report_url(url) and (
                self.has_correlated_request or self.has_locked_user_echo
            ):
                self.network.strong_signal_serial += 1
            if is_stream and is_correlated:
                self.network.weak_signal_serial += 1
        except Exception:
            return

    async def _classify_response_body(
        self,
        response: Any,
        status: int,
        headers: dict[str, str],
    ) -> None:
        body = ""
        try:
            text_result = _read_member(response, "text", "")
            if inspect.isawaitable(text_result):
                text_result = await text_result
            if isinstance(text_result, str):
                body = text_result
        except Exception:
            body = ""
        self._append_action(classify_backend_response(status, headers, body))

    def _capture_response(self, response: Any) -> None:
        try:
            url = _read_member(response, "url", "")
            status = _read_member(response, "status", 0)
            headers = _string_headers(_read_member(response, "headers", {}))
            if not isinstance(url, str) or not isinstance(status, int):
                return
            if url == self.active_page_fetch_url or not is_trusted_origin_url(url):
                return
            if 200 <= status < 400:
                return

            request = _read_member(response, "request", None)
            method = _read_member(request, "method", "")
            is_stream_post = method == "POST" and is_conversation_stream_url(url)
            if not is_stream_post and not is_completion_report_url(url):
                return

            without_body = classify_backend_response(status, headers, "")
            if status != 403 and status < 500:
                self._append_action(without_body)
                return
            if without_body.action in ("challenge", "blocked"):
                self._append_action(without_body)
                return

            task = asyncio.create_task(
                self._classify_response_body(response, status, headers)
            )
            self.listener_tasks.add(task)
            task.add_done_callback(self.listener_tasks.discard)
        except Exception:
            return

    def _install_listeners(self) -> None:
        self.request_listener = self._capture_request
        self.response_listener = self._capture_response
        try:
            self.page.on("request", self.request_listener)
            self.page.on("requestfinished", self.request_listener)
            self.page.on("response", self.response_listener)
        except Exception as exc:
            raise GptProAskError(
                "error", "the browser page does not support network listeners"
            ) from exc

    async def _remove_listeners(self) -> None:
        for event, listener in (
            ("request", self.request_listener),
            ("requestfinished", self.request_listener),
            ("response", self.response_listener),
        ):
            if listener is None:
                continue
            try:
                remove_listener = getattr(self.page, "remove_listener", None)
                if not callable(remove_listener):
                    remove_listener = getattr(self.page, "off", None)
                if not callable(remove_listener):
                    continue
                result = remove_listener(event, listener)
                if inspect.isawaitable(result):
                    await result
            except Exception:
                continue
        tasks = tuple(self.listener_tasks)
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)

    async def _yield_listener_tasks(self) -> None:
        await asyncio.sleep(0)

    async def _process_network_actions(self) -> None:
        await self._yield_listener_tasks()
        while self.network.actions:
            action = self.network.actions.popleft()
            if action.action == "session_expired":
                raise GptProSessionExpiredError(action.reason)
            if action.action in ("challenge", "blocked"):
                disposition = (
                    "blocked" if action.action == "blocked" else "challenged"
                )
                raise GptProChallengeError(
                    f"Cloudflare {disposition} the ChatGPT request: {action.reason}"
                )
            if action.action == "rate_limit":
                delay_seconds = rate_limit_delay_ms(action.retry_after_ms) / 1_000
                self._status(
                    f"ChatGPT rate limited the request; waiting {delay_seconds:.1f}s"
                )
                try:
                    await self._pause_while_waiting(delay_seconds)
                except _DeadlineExpired as exc:
                    raise GptProAskError(
                        "rate_limited_timeout",
                        "the ask deadline expired while waiting for a ChatGPT "
                        "rate limit",
                    ) from exc
                continue
            if action.action == "origin_retry":
                continue
            if action.action in ("entitlement", "fatal"):
                raise GptProAskError("error", action.reason)

    async def _check_authenticated(self) -> None:
        from playwright.async_api import Error as PlaywrightError

        if AUTH_PATH_FRAGMENT in _page_url(self.page):
            raise GptProSessionExpiredError()
        try:
            cookies = await self._await_page_operation(
                self.page.context.cookies(TRUSTED_ORIGIN)
            )
        except PlaywrightError as exc:
            # An unreadable cookie jar is not evidence of a signed-out browser.
            logger.warning(
                "Could not read the browser cookies to check the ChatGPT sign-in: %s", exc
            )
            return
        # ChatGPT can serve a signed-out browser a page with a composer and no Pro
        # controls instead of its login page; only the cookie tells that page
        # apart from one whose locators drifted.
        if find_auth_cookie(cookies) is None:
            raise GptProSessionExpiredError(
                "the gptpro browser is not signed in to ChatGPT; "
                "run claudex-gateway gptpro login"
            )

    async def _navigate(self) -> None:
        target_url = (
            CHATGPT_URL
            if self.network.conversation_id is None
            else build_conversation_url(self.network.conversation_id)
        )
        try:
            await self._await_page_operation(
                self.page.goto(
                    target_url,
                    wait_until="domcontentloaded",
                    timeout=self._timeout_ms(NAVIGATION_TIMEOUT_MS / 1_000),
                )
            )
        except _DeadlineExpired:
            raise
        except Exception as exc:
            if self._remaining() <= 0:
                raise _DeadlineExpired from exc
            raise GptProAskError(
                "navigation_failed", "could not navigate to chatgpt.com"
            ) from exc
        await self._check_authenticated()
        await self._process_network_actions()

    async def _probe_challenge(self) -> list[str]:
        try:
            result = await self._await_page_operation(
                self.page.evaluate(CHALLENGE_DOM_PROBE_JS),
                maximum_seconds=CHALLENGE_PROBE_TIMEOUT_SECONDS,
            )
        except _DeadlineExpired:
            raise
        except Exception:
            return []
        if not isinstance(result, list):
            return []
        return [marker for marker in result if isinstance(marker, str) and marker]

    def _selector(self, target: locators.LocatorTarget) -> str:
        if target in self.locator_selectors:
            return self.locator_selectors[target]
        if self.locator_environment is None:
            return locators.SEED_SELECTORS[target]
        selector = self.locator_book.selector_for(self.locator_environment, target)
        self.locator_selectors[target] = selector
        return selector

    async def _check_locator(
        self, target: locators.LocatorTarget, selector: str | None = None,
    ) -> LocatorCheck:
        selector = self._selector(target) if selector is None else selector
        scope = {"picker_selector": self._selector("picker")} if target == "power" else {}
        check = await self._await_page_operation(
            check_locator(
                self.page.evaluate, target, selector,
                composer_selector=(self.composer_selector or self._selector("composer")),
                **scope,
            )
        )
        if self.locator_environment is None and check.lang:
            self.locator_environment = locators.environment_key(check.lang)
        return check

    async def _rediscover(
        self, target: locators.LocatorTarget, check: LocatorCheck, end: float,
    ) -> None:
        end = min(self.deadline, end)
        self._ensure_deadline()
        if _monotonic() >= end:
            self._settle_rediscovered(target, "abandon")
            raise GptProAskError(
                "locator_unresolved",
                f"rediscovery did not finish within the {target} wait budget",
            )
        if target in self.rediscovered_targets:
            self._settle_rediscovered(
                target, "failure", "the rediscovered locator failed the contract again",
            )
            raise GptProAskError(
                "locator_unresolved",
                f"the ChatGPT {target} locator still fails after rediscovery ({check.describe()})",
            )
        self.rediscovered_targets.add(target)
        self._status(f"the ChatGPT {target} locator stopped matching; rediscovering it")

        async def evaluate(expression: str, args: Any) -> Any:
            return await self._await_page_operation(self.page.evaluate(expression, args))

        scope = {"picker_selector": self._selector("picker")} if target == "power" else {}
        try:
            result = await self._await_page_operation(
                self.locator_book.rediscover(
                    evaluate, target, self.locator_environment or "unknown",
                    failed_selector=self._selector(target),
                    composer_selector=self._selector("composer"), deadline=end,
                    **scope,
                ),
                maximum_seconds=end - _monotonic(),
            )
        except TimeoutError as exc:
            self._ensure_deadline()
            raise GptProAskError(
                "locator_unresolved",
                f"rediscovery did not finish within the {target} wait budget",
            ) from exc
        except locators.LocatorHealingError as exc:
            raise GptProAskError(
                "locator_unresolved", f"the ChatGPT {target} locator failed ({check.describe()}) "
                f"and rediscovery did not recover it: {exc}",
            ) from exc
        # Falling back from a stale saved selector to the built-in Power selector
        # leaves one structural recovery available if that marker drifts on a key.
        if target == "power" and result.attempt_id is None and result.selector == locators.SEED_SELECTORS[target]:
            self.rediscovered_targets.remove(target)
        self.locator_selectors[target] = result.selector
        self.unproven_locators[target] = result

    def _settle_rediscovered(
        self, target: locators.LocatorTarget,
        outcome: Literal["success", "failure", "abandon"], reason: str = "",
    ) -> None:
        result = self.unproven_locators.pop(target, None)
        if result is None:
            return
        env = result.environment
        try:
            if outcome == "success":
                self.locator_book.record_success(
                    self.locator_environment or env, target, result.selector,
                    result.attempt_id, attempt_env=env,
                )
            elif outcome == "failure":
                self.locator_book.record_failure(env, target, reason, result.attempt_id)
            else:
                self.locator_book.abandon(env, target, result.attempt_id)
        except OSError as exc:
            logger.warning("Could not record optional %s locator result: %s", target, exc)

    async def _bind_composer_form(self, selector: str) -> None:
        self._ensure_deadline()
        try:
            raw_handle = await self._await_page_operation(
                self.page.evaluate_handle(
                    attachments.CAPTURE_COMPOSER_FORM_HANDLE_JS, selector,
                )
            )
        except _DeadlineExpired:
            raise
        except Exception as exc:
            raise GptProAskError(
                "locator_unresolved", "could not capture the intended composer form",
            ) from exc
        form_handle = raw_handle.as_element()
        if form_handle is None:
            await attachments._dispose_handle(raw_handle)
            raise GptProAskError(
                "locator_unresolved", "could not bind the intended composer form",
            )
        try:
            is_current = await self._await_page_operation(
                form_handle.evaluate(attachments.COMPOSER_FORM_CURRENT_JS, selector)
            )
        except _DeadlineExpired:
            await attachments._dispose_handle(form_handle)
            raise
        except Exception as exc:
            await attachments._dispose_handle(form_handle)
            raise GptProAskError(
                "locator_unresolved", "could not verify the intended composer form",
            ) from exc
        if is_current is not True:
            await attachments._dispose_handle(form_handle)
            raise GptProAskError(
                "locator_unresolved",
                "the intended composer form is not current and visible",
            )
        self.composer_form_handle = form_handle
        self.composer_selector = selector

    async def _ensure_composer_form_current(self) -> None:
        if self.composer_form_handle is None:
            await self._bind_composer_form(self._selector("composer"))
        if self.composer_form_handle is None or self.composer_selector is None:
            raise GptProAskError(
                "error", "the active composer form binding is unavailable",
            )
        try:
            is_current = await self._await_page_operation(
                self.composer_form_handle.evaluate(
                    attachments.COMPOSER_FORM_CURRENT_JS,
                    self.composer_selector,
                )
            )
        except _DeadlineExpired:
            raise
        except Exception as exc:
            raise GptProAskError(
                "error", "could not verify the active composer form",
            ) from exc
        if is_current is not True:
            raise GptProAskError(
                "error", "the active composer form changed",
            )

    async def _element_in_composer_form(
        self, expression: str, selector: str, failure_message: str,
    ) -> Any:
        await self._ensure_composer_form_current()
        if self.composer_form_handle is None:
            raise GptProAskError(
                "error", "the active composer form binding is unavailable",
            )
        try:
            raw_handle = await self._await_page_operation(
                self.composer_form_handle.evaluate_handle(expression, selector)
            )
        except _DeadlineExpired:
            raise
        except Exception as exc:
            raise GptProAskError("error", failure_message) from exc
        element_handle = raw_handle.as_element()
        if element_handle is None:
            await attachments._dispose_handle(raw_handle)
            raise GptProAskError("error", failure_message)
        return element_handle

    async def _wait_for_composer(self) -> None:
        end = min(self.deadline, _monotonic() + COMPOSER_TIMEOUT_MS / 1_000)
        # One bounded grace window per invocation: markers that vanish and
        # later reappear do not restart the window.
        challenge_grace_deadline: float | None = None
        check: LocatorCheck | None = None
        last_error: Exception | None = None
        fault_since: float | None = None
        while _monotonic() < end:
            await self._process_network_actions()
            await self._check_authenticated()
            slice_seconds = min(COMPOSER_SLICE_SECONDS, end - _monotonic())
            try:
                await self._await_page_operation(
                    self.page.wait_for_selector(
                        self._selector("composer"),
                        state="visible",
                        timeout=self._timeout_ms(slice_seconds),
                    )
                )
            except _DeadlineExpired:
                raise
            except Exception as exc:
                last_error = exc
            try:
                selector = self._selector("composer")
                check = await self._check_locator("composer", selector)
            except _DeadlineExpired:
                raise
            except Exception as exc:
                last_error = exc
                check = None
            await self._process_network_actions()
            await self._check_authenticated()
            if check is not None and check.verdict == "valid":
                fault_since = None
                # Learning the language can select a different recorded locator.
                if selector != self._selector("composer"):
                    continue
                self.locator_selectors["composer"] = selector
                await self._bind_composer_form(selector)
                return
            markers = await self._probe_challenge()
            if markers:
                fault_since = None
                if challenge_grace_deadline is None:
                    challenge_grace_deadline = (
                        _monotonic() + CHALLENGE_GRACE_SECONDS
                    )
                elif _monotonic() >= challenge_grace_deadline:
                    raise GptProChallengeError(
                        "Cloudflare challenge markup was detected: "
                        + ", ".join(markers)
                    )
            elif check is not None and check.verdict == "fault" and check.candidates > 0:
                if fault_since is None:
                    fault_since = _monotonic()
                if _monotonic() - fault_since >= LOCATOR_SETTLE_SECONDS:
                    await self._rediscover("composer", check, end)
                    fault_since = None
                    continue
            else:
                fault_since = None
            if _monotonic() < end:
                await self._pause(min(POLL_INTERVAL_SECONDS, end - _monotonic()))
        self._ensure_deadline()
        if check is not None and check.verdict == "fault":
            raise GptProAskError(
                "locator_unresolved", "the ChatGPT composer locator matches no "
                f"usable composer ({check.describe()})"
            ) from last_error
        detail = (
            check.describe() if check is not None
            else "the locator check did not complete"
        )
        raise GptProAskError(
            "navigation_failed", f"the ChatGPT composer did not become visible ({detail})"
        ) from last_error

    def _pro_probe_args(self) -> dict[str, str | None]:
        return {
            "composerSelector": self.composer_selector,
            "pickerSelector": self._selector("picker"),
            "powerSelector": self._selector("power"),
        }

    async def _pro_state(self) -> dict[str, Any]:
        from playwright.async_api import Error as PlaywrightError

        if self.composer_form_handle is None:
            return {}
        try:
            state = await self._await_page_operation(
                self.composer_form_handle.evaluate(PRO_STATE_JS, self._pro_probe_args()),
            )
        except PlaywrightError:
            return {}
        return state if isinstance(state, dict) else {}

    async def _act_on_pro_control(
        self, target: Literal["picker", "power"], key: str | None = None,
        feedback: dict[str, Any] | None = None, *, recovery_action: str | None = None,
    ) -> None:
        from playwright.async_api import Error as PlaywrightError

        if recovery_action is not None:
            args = {**self._pro_probe_args(), "expected": feedback, "action": recovery_action}
            probe = POWER_TARGET_JS
        else:
            args = {**self._pro_probe_args(), "feedback": feedback}
            probe = PRO_PICKER_HANDLE_JS if target == "picker" else PRO_POWER_HANDLE_JS
        handle = None
        try:
            handle = await self._await_page_operation(
                self.composer_form_handle.evaluate_handle(probe, args),
            )
            element = handle.as_element()
            if element is None:
                raise GptProAskError("locator_unresolved", f"the ChatGPT {target} control changed")
            timeout = self._timeout_ms(PRO_CONTROL_WAIT_SECONDS)
            await self._await_page_operation(
                element.click(timeout=timeout) if key is None else element.press(key, timeout=timeout),
            )
        except PlaywrightError as exc:
            self._settle_rediscovered(target, "failure", "could not use the rediscovered Pro control")
            raise GptProAskError("locator_unresolved", f"could not use the ChatGPT {target} control") from exc
        finally:
            if handle is not None:
                await attachments._dispose_handle(handle)

    async def _wait_for_pro_state(
        self, predicate: Callable[[dict[str, Any]], bool],
    ) -> dict[str, Any]:
        end = min(self.deadline, _monotonic() + PRO_CONTROL_WAIT_SECONDS)
        while True:
            state = await self._pro_state()
            if predicate(state) or _monotonic() >= end:
                return state
            if not state and self.composer_selector is not None and not self.has_attempted_power_recovery:
                # Only deterministic selection can rebind before entering data. Advice
                # and the subsequent retention check belong to the original form.
                check = await self._check_locator("composer", self.composer_selector)
                if check.verdict == "valid":
                    previous_form = self.composer_form_handle
                    await self._bind_composer_form(self.composer_selector)
                    await attachments._dispose_handle(previous_form)
            await self._pause(min(POLL_INTERVAL_SECONDS, end - _monotonic()))

    async def _wait_for_pro_feedback(self, previous: dict[str, Any] | None = None) -> dict[str, Any] | None:
        state = await self._wait_for_pro_state(lambda state: state.get("feedback") not in (None, previous))
        feedback = state.get("feedback")
        return feedback if feedback != previous else None

    def _has_selected_pro(self, state: Mapping[str, Any]) -> bool:
        if state.get("picker") is not True or state.get("expanded") is not False:
            return False
        return state.get("level") == "Pro" or self.locator_book.accepts_label(
            self.locator_environment or "unknown", "Pro", state.get("label"),
        )

    async def _judge_closed_picker_label(self, state: Mapping[str, Any]) -> None:
        label = state.get("label")
        if state.get("picker") is not True or state.get("expanded") is not False or not isinstance(label, str):
            raise GptProAskError("locator_unresolved", "the ChatGPT composer did not retain Pro")
        self._status("the ChatGPT picker label is unrecognized; judging whether it shows Pro")
        end = min(self.deadline, _monotonic() + PRO_CONTROL_RECOVERY_SECONDS)
        try:
            await self._await_page_operation(
                self.locator_book.judge_label(
                    self.locator_environment or "unknown", "Pro", label, deadline=end,
                ),
                maximum_seconds=end - _monotonic(),
            )
        except (TimeoutError, locators.LocatorHealingError) as exc:
            self._ensure_deadline()
            reason = str(exc) or "the picker label judgment timed out"
            raise GptProAskError(
                "locator_unresolved", f"the ChatGPT composer did not retain Pro: {reason}",
            ) from exc
        # The judgment covers the label read before it; the picker may differ by now.
        if not self._has_selected_pro(await self._pro_state()):
            raise GptProAskError("locator_unresolved", "the ChatGPT composer did not retain Pro")

    async def _rediscover_pro_control(self, target: Literal["picker", "power"], check: LocatorCheck) -> bool:
        if check.verdict != "fault" or check.candidates != 1:
            return False
        await self._rediscover(target, check, _monotonic() + PRO_CONTROL_RECOVERY_SECONDS)
        return True

    @staticmethod
    def _power_advanced(previous: dict, current: dict) -> bool:
        return (
            current["position"] == previous["position"] + 1
            and current["min"] == previous["min"] and current["max"] == previous["max"]
        )

    async def _can_recover_power(self) -> bool:
        from playwright.async_api import Error as PlaywrightError

        await self._process_network_actions()
        await self._check_authenticated()
        if not is_trusted_origin_url(_page_url(self.page)):
            return False
        try:
            if await self._await_page_operation(self.page.evaluate(CHALLENGE_DOM_PROBE_JS)):
                raise GptProChallengeError("Cloudflare challenge markup was detected during Power recovery")
            if await self._await_page_operation(
                self.page.evaluate(VISIBLE_MODAL_PROBE_JS, {"modalSelector": MODAL_SELECTOR}),
            ):
                return False
        except PlaywrightError:
            return False
        env = self.locator_environment or "unknown"
        for target in ("picker", "power"):
            if self.locator_book.refusal(env, target):
                return False
            pending = self.locator_book.pending.get((env, target))
            if pending and (target == "power" or pending is not self.unproven_locators.get("picker")):
                return False
        return True

    async def _recover_power_menu(self, form: Any, reason: str | None, before_key: dict | None = None) -> bool:
        from playwright.async_api import Error as PlaywrightError

        if form is None or form is not self.composer_form_handle or not reason or self.has_attempted_power_recovery:
            return False
        if "power" in self.rediscovered_targets:
            return False
        if self._remaining() < locators.MINIMUM_REDISCOVERY_SECONDS:
            return False
        self.has_attempted_power_recovery = True
        previous = None

        async def read_snapshot() -> dict | None:
            return await self._await_page_operation(form.evaluate(POWER_SNAPSHOT_JS, self._pro_probe_args()))

        async def observe() -> dict | None:
            end = min(self.deadline, _monotonic() + PRO_CONTROL_WAIT_SECONDS)
            while _monotonic() < end and await self._can_recover_power():
                snapshot = await read_snapshot()
                if previous is None and before_key is not None:
                    if not snapshot or snapshot["kind"] != "slider" or not self._power_advanced(before_key, snapshot):
                        return None
                if previous is None or snapshot not in (None, previous):
                    return snapshot
                if snapshot is None and not (await self._pro_state()).get("linkedMenu"):
                    return None
                await self._pause(min(POLL_INTERVAL_SECONDS, end - _monotonic()))
            return None

        async def wait_for_close(nested: bool) -> bool:
            end = min(self.deadline, _monotonic() + PRO_CONTROL_WAIT_SECONDS)
            while _monotonic() < end and await self._can_recover_power():
                state = await self._pro_state()
                if state.get("picker") is True and state.get("expanded") is False:
                    # aria-expanded may flip before the portalled menu disappears.
                    if not await self._await_page_operation(
                        self.page.evaluate(VISIBLE_MODAL_PROBE_JS, {"modalSelector": '[role="menu"]'}),
                    ):
                        return True
                if nested and state.get("linkedMenu"):
                    parent = await read_snapshot()
                    if parent == {"kind": "submenu", "nested": False}:
                        # The first Escape closed only the child. Recheck the collapsed
                        # trigger just as for opening, but send Escape instead of clicking.
                        await self._act_on_pro_control("power", "Escape", parent, recovery_action="open_submenu")
                        nested = False
                        continue
                await self._pause(min(POLL_INTERVAL_SECONDS, end - _monotonic()))
            return False

        async def perform(action: str, snapshot: dict) -> bool:
            nonlocal previous
            if not await self._can_recover_power():
                return False
            key = {"advance": "ArrowRight", "close": "Escape", "select_pro": None, "open_submenu": None}[action]
            await self._act_on_pro_control("power", key, snapshot, recovery_action=action)
            previous = snapshot
            return action != "close" or await wait_for_close(snapshot["nested"])

        try:
            recovered = await self._await_page_operation(recover_power(
                healer=self.locator_book.healer, observe=observe, perform=perform,
                reason=reason, remaining_seconds=self._remaining(),
            ))
        except PlaywrightError:
            return False
        self._ensure_deadline()
        return recovered

    async def _recover_power_step(self, check: LocatorCheck) -> dict[str, Any]:
        """Re-establish Power feedback after a key press was not verified.

        Power can be rediscovered at most once per browser attempt, and only
        when its locator fails and exactly one candidate remains. A stalled
        control does not justify replacing a valid locator.
        """
        reason = "ChatGPT Power did not advance as verified"
        if check.verdict == "fault" and check.candidates == 1 and "power" not in self.rediscovered_targets:
            await self._rediscover("power", check, _monotonic() + PRO_CONTROL_RECOVERY_SECONDS)
            feedback = await self._wait_for_pro_feedback()
            if feedback is None:
                self._settle_rediscovered("power", "failure", reason)
                raise GptProAskError(
                    "locator_unresolved",
                    "the rediscovered ChatGPT Power control did not provide feedback",
                )
            return feedback
        self._settle_rediscovered("power", "failure", reason)
        raise GptProAskError("locator_unresolved", f"{reason} ({check.describe()})")

    async def _select_pro(self) -> None:
        # The Power status in the open menu establishes Pro. A closed picker shows a level
        # without naming its control, so its label only confirms that Pro stays selected.
        state = await self._wait_for_pro_state(lambda state: state.get("picker") is True)
        if not state.get("picker"):
            check = await self._check_locator("picker")
            if await self._rediscover_pro_control("picker", check):
                state = await self._pro_state()
        if not state.get("picker"):
            self._settle_rediscovered("picker", "failure", "the model picker could not be verified")
            raise GptProAskError("locator_unresolved", "the ChatGPT model picker is unavailable")
        if not state.get("expanded"):
            await self._act_on_pro_control("picker")
        await self._select_power_and_close()
        state = await self._wait_for_pro_state(self._has_selected_pro)
        if not self._has_selected_pro(state):
            await self._judge_closed_picker_label(state)
        if self.has_attempted_power_recovery:
            if not await self._can_recover_power() or not self._has_selected_pro(await self._pro_state()):
                raise GptProAskError("locator_unresolved", "the ChatGPT composer did not retain Pro")
        self._settle_rediscovered("picker", "success")
        # Menu recovery proves a selection without using the structural Power selector.
        self._settle_rediscovered("power", "abandon" if self.has_attempted_power_recovery else "success")

    async def _select_power_and_close(self) -> None:
        form = self.composer_form_handle
        feedback = await self._wait_for_pro_feedback()
        if feedback is None:
            check = await self._check_locator("power")
            rediscovered = await self._rediscover_pro_control("power", check)
            if rediscovered:
                feedback = await self._wait_for_pro_feedback()
            if feedback is None:
                state = await self._pro_state()
                if check.verdict == "wait" and await self._recover_power_menu(form, state.get("powerIssue")):
                    return
                logger.warning(
                    "ChatGPT Power unavailable: reason=%s expanded=%s linked_menu=%s "
                    "verdict=%s matched=%d eligible=%d candidates=%d rediscovery=%s",
                    state.get("powerIssue") or "feedback_unavailable", state.get("expanded"),
                    state.get("linkedMenu"), check.verdict, check.matched, check.eligible,
                    check.candidates, "rechecked" if rediscovered else "skipped",
                )
                if not state.get("linkedMenu"):
                    self._settle_rediscovered("picker", "failure", "the model picker did not open its linked menu")
                self._settle_rediscovered("power", "failure", "the Power control did not provide feedback")
                raise GptProAskError("locator_unresolved", "the ChatGPT Power control is unavailable")
        for _ in range(MAX_POWER_STEPS):
            if feedback["level"] == "Pro":
                break
            if feedback["position"] >= feedback["max"]:
                raise GptProAskError("locator_unresolved", "ChatGPT Power does not offer Pro")
            await self._act_on_pro_control("power", "ArrowRight", feedback)
            next_feedback = await self._wait_for_pro_feedback(feedback)
            if next_feedback is not None and self._power_advanced(feedback, next_feedback):
                feedback = next_feedback
                continue
            check = await self._check_locator("power")
            if next_feedback is None and check.verdict == "wait":
                if await self._recover_power_menu(form, "post_key", feedback):
                    return
            feedback = await self._recover_power_step(check)
        if feedback["level"] != "Pro":
            raise GptProAskError("locator_unresolved", "ChatGPT Power did not reach Pro")
        await self._act_on_pro_control("power", "Escape", feedback)

    async def _attach_files(self) -> None:
        self._ensure_deadline()
        await self._ensure_composer_form_current()
        timeout_seconds = min(
            attachments.ATTACH_SETTLE_TIMEOUT_SECONDS, self._remaining()
        )
        try:
            ready_counts = await attachments.attach_files(
                self.page,
                self.attachment_paths,
                timeout_seconds=timeout_seconds,
                composer_form_handle=self.composer_form_handle,
                composer_selector=self.composer_selector or self._selector("composer"),
                on_progress=lambda receipts, ready: self._record_evidence(
                    upload_receipts=receipts, ready_attachments=ready,
                ),
                on_diagnostics=lambda diagnostic: self._record_evidence(
                    attachment_diagnostics=diagnostic,
                ),
                on_settlement=lambda observation: setattr(
                    self, "attachment_observation", observation,
                ),
            )
            if not isinstance(ready_counts, dict) or not ready_counts or not all(
                isinstance(name, str) and isinstance(counts, tuple)
                and len(counts) == 2 and all(isinstance(n, int) for n in counts)
                and counts[0] >= 0 and counts[1] > 0
                for name, counts in ready_counts.items()
            ):
                raise RuntimeError("Attachment readiness counts were not returned")
            self.attachment_ready_counts = ready_counts
            self._record_evidence(ready_attachments=len(self.attachment_paths))
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            if isinstance(exc, attachments.AttachmentSettleTimeoutError):
                self._record_evidence(
                    upload_receipts=exc.completed_file_create_responses,
                    ready_attachments=exc.ready_attachments,
                )
            raise GptProAskError(
                "error", f"ChatGPT attachment upload failed: {exc}"
            ) from exc

    async def _stable_pre_submit_user_ids(self) -> list[str]:
        end = min(self.deadline, _monotonic() + PRE_SUBMIT_STABILITY_TIMEOUT_SECONDS)
        previous: list[str] | None = None
        stable_ticks = 0
        latest: list[str] = []
        while _monotonic() < end:
            self._ensure_deadline()
            result = await self._await_page_operation(
                self.page.evaluate(
                    TOP_LEVEL_USER_IDS_PROBE_JS,
                    {
                        "userSelector": USER_MESSAGE_SELECTOR,
                        "idAttribute": MESSAGE_ID_ATTRIBUTE,
                    },
                )
            )
            latest = (
                [value for value in result if isinstance(value, str)]
                if isinstance(result, list)
                else []
            )
            if latest == previous:
                stable_ticks += 1
                if stable_ticks >= PRE_SUBMIT_STABLE_TICKS:
                    return latest
            else:
                previous = latest
                stable_ticks = 0
            await self._pause(
                min(PRE_SUBMIT_POLL_INTERVAL_SECONDS, end - _monotonic())
            )
        self._ensure_deadline()
        return latest

    async def _fill_and_verify(self) -> None:
        selector = self.composer_selector or self._selector("composer")
        check = await self._check_locator("composer", selector)
        if check.verdict != "valid":
            self._ensure_deadline()
            self._settle_rediscovered(
                "composer", "failure" if check.verdict == "fault" else "abandon",
                "the rediscovered locator failed the contract again",
            )
            raise GptProAskError(
                "locator_unresolved",
                f"the ChatGPT composer locator failed before fill ({check.describe()})",
            )
        self.locator_selectors["composer"] = selector
        composer_handle = await self._element_in_composer_form(
            COMPOSER_ELEMENT_HANDLE_JS,
            selector,
            "the composer no longer belongs to the active form",
        )
        readback_handle: Any | None = None
        try:
            if not self._has_selected_pro(await self._pro_state()):
                raise GptProAskError("locator_unresolved", "ChatGPT Pro is no longer verified before input")
            try:
                await self._await_page_operation(composer_handle.fill(self.prompt))
            except _DeadlineExpired:
                raise
            except Exception as exc:
                self._ensure_deadline()
                self._settle_rediscovered(
                    "composer", "failure", "could not fill the ChatGPT composer",
                )
                self._record_evidence(
                    composer_diagnostics=ComposerDiagnostics("fill_failed")
                )
                raise GptProAskError(
                    "submit_failed", "could not fill the ChatGPT composer"
                ) from exc
            await self._ensure_composer_form_current()
            readback_handle = await self._element_in_composer_form(
                COMPOSER_ELEMENT_HANDLE_JS,
                selector,
                "the composer no longer belongs to the active form",
            )
            readback = await self._await_page_operation(
                readback_handle.evaluate(COMPOSER_ELEMENT_READBACK_PROBE_JS)
            )
        except _DeadlineExpired:
            raise
        except GptProAskError:
            raise
        except Exception as exc:
            self._settle_rediscovered("composer", "abandon")
            self._record_evidence(
                composer_diagnostics=ComposerDiagnostics("readback_failed")
            )
            raise GptProAskError(
                "submit_failed", "could not verify the ChatGPT composer contents"
            ) from exc
        finally:
            if readback_handle is not None:
                await attachments._dispose_handle(readback_handle)
            await attachments._dispose_handle(composer_handle)
        # Contenteditable can collapse blank lines and normalize line endings;
        # those changes are safe, but dropping prompt text is not.
        def normalize(value: str) -> str:
            lines = value.replace("\r\n", "\n").replace("\r", "\n")
            return re.sub(r"\n+", "\n", lines)

        normalized_prompt = normalize(self.prompt)
        normalized_readback = (
            normalize(readback) if isinstance(readback, str) else None
        )
        if normalized_readback is None or normalized_readback != normalized_prompt:
            self._ensure_deadline()
            self._settle_rediscovered(
                "composer", "failure",
                "the ChatGPT composer readback could not be verified",
            )
            if normalized_readback is None:
                self._record_evidence(
                    composer_diagnostics=ComposerDiagnostics("readback_unavailable")
                )
                raise GptProAskError(
                    "submit_failed", "the ChatGPT composer readback is unavailable"
                )
            prompt_length = len(normalized_prompt)
            readback_length = len(normalized_readback)
            first_difference = min(prompt_length, readback_length)
            for index, (expected, actual) in enumerate(
                zip(normalized_prompt, normalized_readback)
            ):
                if expected != actual:
                    first_difference = index
                    break
            self._record_evidence(composer_diagnostics=ComposerDiagnostics(
                "retention_mismatch", prompt_length, readback_length, first_difference,
            ))
            logger.warning(
                "gptpro composer readback diverged at char %d "
                "(prompt %d chars, readback %d chars)",
                first_difference,
                prompt_length,
                readback_length,
            )
            detail = (
                f"prompt {prompt_length} chars, readback {readback_length} chars, "
                f"first difference at char {first_difference}"
            )
            raise GptProAskError(
                "submit_failed",
                f"the ChatGPT composer did not retain the prompt ({detail})",
            )
        self._settle_rediscovered("composer", "success")

    async def _missing_ready_attachments(self) -> list[str]:
        if not self.attachment_ready_counts:
            return []
        try:
            await self._ensure_composer_form_current()
            if self.composer_form_handle is None:
                raise GptProAskError(
                    "submit_failed", "the active composer form binding is unavailable",
                )
            state = await self._await_page_operation(
                self.composer_form_handle.evaluate(
                    attachments.READ_COMPOSER_ATTACHMENT_STATE_FOR_FORM_JS,
                    list(self.attachment_ready_counts),
                )
            )
        except _DeadlineExpired:
            raise
        except GptProAskError:
            raise
        except Exception as exc:
            raise GptProAskError(
                "submit_failed", "could not inspect attachments in the active composer"
            ) from exc
        if not attachments._is_valid_composer_attachment_state(state):
            raise GptProAskError(
                "submit_failed", "active composer attachment probe returned invalid state"
            )
        self._record_evidence(
            ready_attachments=sum(
                min(requested, max(0, state["ready"].get(name, 0) - prior))
                for name, (prior, requested) in self.attachment_ready_counts.items()
            )
        )
        # Per-name counters are advisory; the observer checks one current per-card snapshot.
        await self._revalidate_attachment_observation()
        return []

    async def _wait_for_send_ready(self) -> None:
        end = min(self.deadline, _monotonic() + SEND_READY_TIMEOUT_SECONDS)
        missing_attachments: list[str] = []
        fault_since: float | None = None
        next_check_at = _monotonic()
        check: LocatorCheck | None = None
        while _monotonic() < end:
            await self._process_network_actions()
            await self._ensure_composer_form_current()
            selector = self._selector("send")
            readiness_error: Exception | None = None
            try:
                ready = await self._await_page_operation(
                    self.page.evaluate(
                        SEND_BUTTON_READY_PROBE_JS,
                        {"selector": selector},
                    )
                )
            except _DeadlineExpired:
                raise
            except Exception as exc:
                ready = False
                readiness_error = exc
            await self._ensure_composer_form_current()
            missing_attachments = await self._missing_ready_attachments()
            # Readiness alone cannot establish the contract. While waiting,
            # sample it once per second rather than on every readiness poll.
            if ready is True or _monotonic() >= next_check_at:
                try:
                    check = await self._check_locator("send", selector)
                except _DeadlineExpired:
                    raise
                except Exception as exc:
                    fault_since = None
                    raise GptProAskError(
                        "submit_failed", "could not inspect the ChatGPT send button locator"
                    ) from exc
                next_check_at = _monotonic() + 1.0
                if check.verdict == "fault" and check.candidates > 0:
                    if fault_since is None:
                        fault_since = _monotonic()
                    if (_monotonic() - fault_since >= LOCATOR_SETTLE_SECONDS
                            and not missing_attachments):
                        await self._rediscover("send", check, end)
                        fault_since = None
                        check = None
                        next_check_at = _monotonic()
                        continue
                else:
                    fault_since = None
                if ready is True and check.verdict == "valid" and not missing_attachments:
                    self.locator_selectors["send"] = selector
                    return
            if readiness_error is not None and (check is None or check.verdict != "fault"):
                raise GptProAskError(
                    "submit_failed", "could not inspect the ChatGPT send button"
                ) from readiness_error
            await self._pause(min(POLL_INTERVAL_SECONDS, end - _monotonic()))
        self._ensure_deadline()
        self._settle_rediscovered("send", "abandon")
        if missing_attachments:
            raise GptProAskError(
                "submit_failed", "attachments no longer ready in the active "
                "composer: " + ", ".join(repr(name) for name in missing_attachments)
            )
        raise GptProAskError(
            "submit_failed", "the ChatGPT send button did not become ready"
            + (f" ({check.describe()})" if check is not None else "")
        )

    async def _revalidate_attachment_observation(self) -> None:
        observation = self.attachment_observation
        if observation is None:
            if self.attachment_ready_counts or self.attachment_paths:
                raise GptProAskError(
                    "submit_failed", "the live attachment binding observer is unavailable",
                )
            return
        try:
            blocker = await self._await_page_operation(
                observation.revalidate_before_submit(),
                maximum_seconds=attachments._MAX_PRE_SUBMIT_REVALIDATION_SECONDS,
            )
        except _DeadlineExpired:
            raise
        except Exception as exc:
            raise GptProAskError(
                "submit_failed", "could not revalidate attachment settlement before send",
            ) from exc
        if blocker is not None:
            raise GptProAskError(
                "submit_failed",
                f"attachment settlement changed before send ({blocker}); "
                f"affected names: {', '.join(repr(name) for name in self.attachment_ready_counts)}",
            )

    async def _click_send(self) -> None:
        from playwright.async_api import TimeoutError as PlaywrightTimeoutError

        if self.has_submitted:
            raise GptProAskError(
                "submit_failed", "a client submission attempt is already reserved",
            )
        await self._check_send_dialog()
        await self._ensure_composer_form_current()
        await self._wait_for_send_ready()
        await self._process_network_actions()
        await self._ensure_composer_form_current()
        missing_attachments = await self._missing_ready_attachments()
        if missing_attachments:
            raise GptProAskError(
                "submit_failed", "attachments no longer ready in the active "
                "composer: " + ", ".join(repr(name) for name in missing_attachments)
            )
        await self._ensure_composer_form_current()
        selector = self._selector("send")
        check = await self._check_locator("send", selector)
        if check.verdict != "valid":
            self._ensure_deadline()
            self._settle_rediscovered(
                "send", "failure" if check.verdict == "fault" else "abandon",
                "the rediscovered locator failed the contract again",
            )
            raise GptProAskError(
                "locator_unresolved",
                f"the ChatGPT send locator failed before click ({check.describe()})",
            )
        self.locator_selectors["send"] = selector
        send_handle = await self._element_in_composer_form(
            SEND_BUTTON_ELEMENT_HANDLE_JS,
            selector,
            "the send button no longer belongs to the active form",
        )
        try:
            await self._revalidate_attachment_observation()
            if self.has_submitted:
                raise GptProAskError(
                    "submit_failed", "a client submission attempt is already reserved",
                )
            await self._check_send_dialog()
            pro_state = await self._pro_state()
            if self.has_submitted:
                raise GptProAskError(
                    "submit_failed", "a client submission attempt is already reserved",
                )
            if not self._has_selected_pro(pro_state):
                raise GptProAskError("submit_failed", "ChatGPT Pro is no longer verified before Send")
            self.has_submitted = True
            self._record_evidence(submission="uncertain")
            await self._await_page_operation(
                send_handle.click(
                    timeout=self._timeout_ms(SEND_READY_TIMEOUT_SECONDS),
                )
            )
        except _DeadlineExpired:
            raise
        except GptProAskError:
            raise
        except Exception as exc:
            self._ensure_deadline()
            self._settle_rediscovered(
                "send", "abandon" if isinstance(exc, (TimeoutError, PlaywrightTimeoutError)) else "failure",
                "could not click the ChatGPT send button",
            )
            raise GptProAskError(
                "submit_failed", "could not click the ChatGPT send button"
            ) from exc
        finally:
            await attachments._dispose_handle(send_handle)
        if self.response_wait_started_at is None:
            self.response_wait_started_at = _monotonic()
            self.last_heartbeat_at = self.response_wait_started_at

    async def _probe_echo_once(self, pre_ids: list[str]) -> str | None:
        result = await self._await_page_operation(
            self.page.evaluate(
                USER_ECHO_PROBE_JS,
                {
                    "userSelector": USER_MESSAGE_SELECTOR,
                    "idAttribute": MESSAGE_ID_ATTRIBUTE,
                    "nonceMarker": self.marker,
                    "preIds": pre_ids,
                },
            )
        )
        return result if isinstance(result, str) and result else None

    async def _check_send_dialog(self, pre_ids: list[str] | None = None) -> None:
        from playwright.async_api import Error as PlaywrightError

        try:
            state = await self._await_page_operation(
                self.page.evaluate(SEND_DIALOG_PROBE_JS, {"origin": TRUSTED_ORIGIN})
            )
        except PlaywrightError as exc:
            if pre_ids is not None:
                raise
            raise GptProAskError("submit_failed", "could not inspect dialogs before Send") from exc
        if state == "none":
            if (self.advisory_attempted_at is not None and not self.has_correlated_request
                    and not self.network.saw_rate_limit
                    and _monotonic() - self.advisory_attempted_at >= ECHO_PROBE_TIMEOUT_SECONDS):
                raise GptProAskError(
                    "echo_timeout", "could not confirm the original turn after the Pro usage advisory. "
                    "Check the conversation; do not resend the prompt.",
                )
            return
        await self._check_authenticated()
        if await self._probe_challenge():
            raise GptProChallengeError("Cloudflare challenge detected during submission")
        await self._process_network_actions()
        if self.network.saw_rate_limit and state in ("advisory", "blocked"):
            raise GptProAskError(
                "rate_limited_timeout", "ChatGPT rate limited the request and a dialog blocks progress. "
                "Wait, then check the conversation; do not resend the prompt.",
            )
        if state == "advisory" and self.has_correlated_request:
            # An in-flight turn can render behind the advisory. Observe, never advance it again.
            if (self.response_wait_started_at is not None
                    and _monotonic() - self.response_wait_started_at < ECHO_PROBE_TIMEOUT_SECONDS):
                return
        elif pre_ids is not None and state == "advisory" and self.advisory_attempted_at is None:
            # Navigation can destroy the evaluation context after the click but before its result.
            self.advisory_attempted_at = _monotonic()
            state = await self._await_page_operation(self.page.evaluate(SEND_DIALOG_PROBE_JS, {
                "origin": TRUSTED_ORIGIN,
                "path": f"/c/{self.network.conversation_id}" if self.network.conversation_id else "/",
                "form": self.composer_form_handle,
                "composerSelector": self.composer_selector,
                "prompt": self.prompt,
                "userSelector": USER_MESSAGE_SELECTOR,
                "idAttribute": MESSAGE_ID_ATTRIBUTE,
                "preIds": pre_ids,
            }))
            if state == "acknowledged":
                self._status("acknowledged the Pro usage advisory; waiting for the original user turn")
                return
        if state == "login":
            raise GptProSessionExpiredError()
        if isinstance(state, dict) and state.get("limitReached") is True:
            reset = state.get("reset")
            guidance = (
                f"wait for the reset at {reset} shown in ChatGPT"
                if reset else "check ChatGPT for the reset time"
            )
            raise GptProAskError(
                "rate_limited_timeout", f"ChatGPT reports a usage limit has been reached; {guidance}. "
                "Check the conversation before considering another submission.",
            )
        if pre_ids is None:
            raise GptProAskError("submit_failed", "a ChatGPT dialog blocks Send; check it in ChatGPT")
        if state == "none" or (
            state == "advisory" and self.advisory_attempted_at is not None
            and _monotonic() - self.advisory_attempted_at < MODAL_SETTLE_SECONDS
        ):
            return
        raise GptProAskError(
            "echo_timeout", "a ChatGPT dialog interrupted Send; submission is uncertain. "
            "Check the conversation; do not resend the prompt.",
        )

    async def _wait_for_echo(
        self, pre_ids: list[str], timeout_seconds: float
    ) -> str | None:
        end = min(self.deadline, _monotonic() + timeout_seconds)
        next_auth_check = _monotonic()
        while _monotonic() < end:
            await self._process_network_actions()
            self._maybe_heartbeat()
            try:
                echo_id = await self._probe_echo_once(pre_ids)
                if echo_id is not None:
                    return echo_id
                if _monotonic() >= next_auth_check or AUTH_PATH_FRAGMENT in _page_url(self.page):
                    await self._check_authenticated()
                    next_auth_check = _monotonic() + ECHO_PROBE_TIMEOUT_SECONDS
                await self._check_send_dialog(pre_ids)
            except (_DeadlineExpired, GptProAskError):
                raise
            except Exception as exc:
                if _is_navigation_destroyed_error(exc):
                    await self._wait_for_load_state()
                    continue
                raise GptProAskError(
                    "echo_timeout", "could not inspect the submitted user turn"
                ) from exc
            await self._pause(min(POLL_INTERVAL_SECONDS, end - _monotonic()))
        self._ensure_deadline()
        return None

    async def _lock_user_echo(self, pre_ids: list[str]) -> str:
        echo_id = await self._wait_for_echo(pre_ids, ECHO_PROBE_TIMEOUT_SECONDS)
        if echo_id is not None:
            return echo_id

        self._capture_trusted_page_conversation()
        echo_id = await self._wait_for_echo(pre_ids, ECHO_RENDER_TIMEOUT_SECONDS)
        if echo_id is None:
            if self.network.saw_rate_limit:
                raise GptProAskError(
                    "rate_limited_timeout",
                    "the submitted user turn did not appear after ChatGPT rate "
                    "limited the request",
                )
            raise GptProAskError(
                "echo_timeout", "the submitted user turn did not appear in ChatGPT"
            )
        return echo_id

    async def _wait_for_load_state(self) -> None:
        try:
            await self._await_page_operation(
                self.page.wait_for_load_state(
                    "domcontentloaded",
                    timeout=self._timeout_ms(NAVIGATION_TIMEOUT_MS / 1_000),
                )
            )
        except _DeadlineExpired:
            raise
        except Exception:
            pass
        await self._check_authenticated()
        await self._process_network_actions()

    async def _relock_user_echo(self, timeout_seconds: float) -> str | None:
        end = min(self.deadline, _monotonic() + timeout_seconds)
        while _monotonic() < end:
            await self._process_network_actions()
            self._maybe_heartbeat()
            try:
                result = await self._await_page_operation(
                    self.page.evaluate(
                        RELOCK_USER_ECHO_PROBE_JS,
                        {
                            "userSelector": USER_MESSAGE_SELECTOR,
                            "idAttribute": MESSAGE_ID_ATTRIBUTE,
                            "nonceMarker": self.marker,
                        },
                    )
                )
            except Exception as exc:
                if not _is_navigation_destroyed_error(exc):
                    raise
                await self._wait_for_load_state()
                continue
            if isinstance(result, str) and result:
                return result
            await self._pause(min(RELOCK_POLL_INTERVAL_SECONDS, end - _monotonic()))
        self._ensure_deadline()
        return None

    async def _recover_navigation(self, locked_user_id: str) -> str:
        await self._wait_for_load_state()
        relocked_id = await self._relock_user_echo(RECOVERY_SETTLE_SECONDS)
        return relocked_id or locked_user_id

    async def _turn_state(self, locked_user_id: str) -> _TurnState:
        result = await self._await_page_operation(
            self.page.evaluate(
                TURN_STATE_PROBE_JS,
                {
                    "assistantSelector": ASSISTANT_MESSAGE_SELECTOR,
                    "userSelector": USER_MESSAGE_SELECTOR,
                    "stopSelector": STOP_BUTTON_SELECTOR,
                    "idAttribute": MESSAGE_ID_ATTRIBUTE,
                    "lockedUserId": locked_user_id,
                },
            )
        )
        if not isinstance(result, Mapping):
            raise GptProAskError("error", "ChatGPT returned an invalid DOM turn state")
        return _TurnState(
            anchor_present=result.get("anchorPresent") is not False,
            assistant_exists=result.get("assistantExists") is True,
            assistant_text_length=(
                result.get("assistantTextLength")
                if isinstance(result.get("assistantTextLength"), int)
                else 0
            ),
            assistant_mutation_key=(
                result.get("assistantMutationKey")
                if isinstance(result.get("assistantMutationKey"), str)
                else ""
            ),
            has_stop=result.get("hasStop") is True,
        )

    async def _page_fetch_json(
        self,
        target_url: str,
        *,
        headers: Mapping[str, str] | None = None,
    ) -> Mapping[str, Any] | None:
        navigation_retries = 0
        transient_retries = 0
        while True:
            current_url = _page_url(self.page)
            if not is_trusted_origin_url(current_url):
                await self._check_authenticated()
                raise GptProAskError(
                    "error",
                    "refusing a backend fetch from an untrusted page origin",
                )
            if not is_trusted_origin_url(target_url):
                raise GptProAskError(
                    "error", "refusing a backend fetch to an untrusted origin"
                )
            try:
                self.active_page_fetch_url = target_url
                result = await self._await_page_operation(
                    self.page.evaluate(
                        PAGE_FETCH_PROBE_JS,
                        {
                            "url": target_url,
                            "origin": TRUSTED_ORIGIN,
                            "headers": dict(headers or {}),
                            "timeoutMs": min(
                                API_FETCH_TIMEOUT_MS,
                                self._timeout_ms(API_FETCH_TIMEOUT_MS / 1_000),
                            ),
                        },
                    )
                )
            except _DeadlineExpired:
                raise
            except Exception as exc:
                if (
                    not _is_navigation_destroyed_error(exc)
                    or navigation_retries >= PAGE_FETCH_NAVIGATION_RETRIES
                ):
                    return None
                navigation_retries += 1
                await self._wait_for_load_state()
                continue
            finally:
                self.active_page_fetch_url = None

            await self._process_network_actions()
            if not isinstance(result, Mapping):
                return None
            status = result.get("status")
            fetch_error = result.get("fetchError")
            is_transient_failure = (
                status == 0
                and isinstance(fetch_error, str)
                and bool(fetch_error)
                and result.get("timedOut") is not True
                and not fetch_error.startswith("Untrusted page origin")
            )
            if (
                is_transient_failure
                and transient_retries
                < len(PAGE_FETCH_TRANSIENT_BACKOFF_SECONDS)
            ):
                delay_seconds = PAGE_FETCH_TRANSIENT_BACKOFF_SECONDS[
                    transient_retries
                ]
                transient_retries += 1
                self._status(
                    "transient ChatGPT backend fetch failure; retrying in "
                    f"{delay_seconds:.0f}s"
                )
                await self._pause_while_waiting(delay_seconds)
                continue
            if not isinstance(status, int) or not 200 <= status < 300:
                if isinstance(status, int) and status > 0:
                    action = classify_backend_response(
                        status,
                        _string_headers(result.get("headers")),
                        (
                            result.get("text")
                            if isinstance(result.get("text"), str)
                            else ""
                        ),
                    )
                    if action.action in (
                        "session_expired",
                        "challenge",
                        "blocked",
                        "rate_limit",
                        "entitlement",
                        "fatal",
                    ):
                        self._append_action(action)
                        await self._process_network_actions()
                return None
            body = result.get("json")
            if isinstance(body, Mapping):
                return body
            body_text = result.get("text")
            if not isinstance(body_text, str):
                return None
            try:
                parsed = json.loads(body_text)
            except (json.JSONDecodeError, RecursionError):
                return None
            return parsed if isinstance(parsed, Mapping) else None

    async def _page_fetch_conversation(self) -> Mapping[str, Any] | None:
        conversation_id = self.network.conversation_id
        if conversation_id is None:
            return None
        session = await self._page_fetch_json(f"{TRUSTED_ORIGIN}/api/auth/session")
        if session is None:
            return None
        access_token = session.get("accessToken")
        if not isinstance(access_token, str) or not access_token:
            raise GptProSessionExpiredError(
                "the ChatGPT session response did not contain an access token"
            )
        return await self._page_fetch_json(
            f"{TRUSTED_ORIGIN}/backend-api/conversation/{conversation_id}",
            headers={"Authorization": f"Bearer {access_token}"},
        )

    async def _fetch_finished_turn(self) -> str | None:
        self._capture_trusted_page_conversation()
        if self.network.conversation_id is None:
            return None
        for attempt in range(API_TURN_ATTEMPTS):
            conversation = await self._page_fetch_conversation()
            if conversation is not None:
                turn = extract_assistant_turn(conversation, self.marker)
                if turn is not None and turn.text:
                    self._record_evidence(
                        generation_observed=True, answer_seen=True,
                    )
                    if turn.finished:
                        self._record_evidence(raw_extracted=True)
                        require_verified_pro(turn)
                        self.finished_turn = turn
                        return turn.text
            if attempt + 1 < API_TURN_ATTEMPTS:
                await self._pause_while_waiting(API_TURN_RETRY_SECONDS)
        return None

    async def _require_raw_turn(self) -> str:
        text = await self._fetch_finished_turn()
        if text is not None:
            return text
        raise GptProAskError(
            "no_raw_turn",
            "completion was observed, but the server raw assistant turn was "
            "unavailable",
        )

    async def _monitor_completion(
        self, locked_user_id: str
    ) -> str | AskSubmission:
        saw_stop = False
        recovery_active = False
        recovery_started_at = 0.0
        last_mutation_key = ""
        stable_mutation_polls = 0
        next_stable_fetch_at = 0.0
        last_activity_at = self.response_wait_started_at or _monotonic()

        while True:
            self._ensure_deadline()
            if (
                self.should_detach is not None
                and self.on_detach is not None
                and (self._is_detach_requested or self.should_detach())
                and self.network.conversation_id is not None
                and self.has_locked_user_echo
            ):
                self._status("detached; polling for the answer")
                return AskSubmission(
                    marker=self.marker,
                    conversation_id=self.network.conversation_id,
                )
            await self._process_network_actions()
            self._maybe_heartbeat()

            if (
                self.network.strong_signal_serial > self.handled_strong_signal
                and self.network.conversation_id is not None
            ):
                self.handled_strong_signal = self.network.strong_signal_serial
                self._mark_completion_candidate()
                text = await self._fetch_finished_turn()
                if text is not None:
                    return text

            if (
                self.network.weak_signal_serial > self.handled_weak_signal
                and self.network.conversation_id is not None
            ):
                self.handled_weak_signal = self.network.weak_signal_serial
                self._mark_completion_candidate()
                text = await self._fetch_finished_turn()
                if text is not None:
                    return text

            try:
                turn_state = await self._turn_state(locked_user_id)
            except Exception as exc:
                if not _is_navigation_destroyed_error(exc):
                    raise
                locked_user_id = await self._recover_navigation(locked_user_id)
                saw_stop = False
                recovery_active = True
                recovery_started_at = _monotonic()
                last_mutation_key = ""
                stable_mutation_polls = 0
                continue

            if not turn_state.anchor_present:
                relocked_id = await self._relock_user_echo(
                    ANCHOR_LOST_TIMEOUT_SECONDS
                )
                if relocked_id is None:
                    self._mark_completion_candidate()
                    return await self._require_raw_turn()
                locked_user_id = relocked_id
                saw_stop = False
                last_mutation_key = ""
                stable_mutation_polls = 0
                continue

            mutation_changed = (
                turn_state.assistant_mutation_key != last_mutation_key
            )
            if turn_state.assistant_exists:
                if turn_state.assistant_text_length > 0:
                    self._record_evidence(generation_observed=True, answer_seen=True)
                else:
                    self._record_evidence(generation_observed=True)
            if turn_state.assistant_text_length > 0:
                if mutation_changed or not self.has_seen_assistant_text:
                    last_activity_at = _monotonic()
                self.has_seen_assistant_text = True
            if mutation_changed:
                last_mutation_key = turn_state.assistant_mutation_key
                stable_mutation_polls = 0
            elif turn_state.assistant_exists and turn_state.assistant_text_length > 0:
                stable_mutation_polls += 1
            else:
                stable_mutation_polls = 0
            if turn_state.has_stop:
                saw_stop = True

            stop_disappeared = (
                turn_state.assistant_exists
                and saw_stop
                and not turn_state.has_stop
                and not recovery_active
            )
            recovery_settled = (
                recovery_active
                and turn_state.assistant_exists
                and turn_state.assistant_text_length > 0
                and not turn_state.has_stop
                and stable_mutation_polls >= STABLE_POLLS_REQUIRED
                and _monotonic() - recovery_started_at >= RECOVERY_OBSERVE_SECONDS
            )
            if stop_disappeared or recovery_settled:
                self._mark_completion_candidate()
                return await self._require_raw_turn()

            mutation_stable = (
                turn_state.assistant_exists
                and turn_state.assistant_text_length > 0
                and not turn_state.has_stop
                and not recovery_active
                and stable_mutation_polls >= STABLE_POLLS_REQUIRED
                and _monotonic() >= next_stable_fetch_at
            )
            if mutation_stable:
                self._mark_completion_candidate()
                text = await self._fetch_finished_turn()
                if text is not None:
                    return text
                next_stable_fetch_at = _monotonic() + API_TURN_RETRY_SECONDS
                stable_mutation_polls = 0

            idle_grace_elapsed = (
                turn_state.assistant_exists
                and turn_state.assistant_text_length > 0
                and not turn_state.has_stop
                and not saw_stop
                and self.network.strong_signal_serial == 0
                and _monotonic() - last_activity_at >= IDLE_GRACE_SECONDS
            )
            if idle_grace_elapsed:
                self._mark_completion_candidate()
                return await self._require_raw_turn()

            await self._pause(POLL_INTERVAL_SECONDS)

    async def run(self) -> AskOutcome:
        try:
            try:
                self._install_listeners()
                self._ensure_deadline()
                await self._navigate()
                self.stage = "composer"
                await self._wait_for_composer()
                await self._select_pro()
                if self.attachment_paths:
                    self.stage = "attachments"
                    await self._attach_files()
                self.stage = "composer"
                await self._ensure_composer_form_current()
                pre_submit_ids = await self._stable_pre_submit_user_ids()
                await self._ensure_composer_form_current()
                await self._fill_and_verify()
                self.stage = "submission"
                await self._click_send()
                self.stage = "echo"
                locked_user_id = await self._lock_user_echo(pre_submit_ids)
                self._settle_rediscovered("send", "success")
                self.has_locked_user_echo = True
                self._record_evidence(submission="confirmed")
                self._capture_trusted_page_conversation()
                self.stage = "answer"
                completion = await self._monitor_completion(locked_user_id)
            finally:
                for target in tuple(self.unproven_locators):
                    self._settle_rediscovered(target, "abandon")
                await self._remove_listeners()
                if self.attachment_observation is not None:
                    await self.attachment_observation.close()
                    self.attachment_observation = None
                if self.composer_form_handle is not None:
                    await attachments._dispose_handle(self.composer_form_handle)
                    self.composer_form_handle = None

            if isinstance(completion, AskSubmission):
                if self.on_detach is None:
                    raise GptProAskError(
                        "error", "the detached ask executor is unavailable"
                    )
                return await self.on_detach(completion)
            files: tuple[generated_files.GeneratedFile, ...] = ()
            files_complete = True
            references = (
                self.finished_turn.file_references
                if self.finished_turn is not None
                else ()
            )
            if references:
                self.stage = "files"
                count = len(references)
                self._status(
                    f"downloading {count} generated file"
                    f"{'' if count == 1 else 's'}"
                )
                files, files_complete = (
                    await generated_files.collect_generated_files(
                        self.page.evaluate,
                        self.network.conversation_id,
                        references,
                    )
                )
            return AskOutcome(
                text=completion,
                marker=self.marker,
                conversation_id=self.network.conversation_id,
                files=files,
                files_complete=files_complete,
            )
        except _DeadlineExpired as exc:
            if self.network.saw_rate_limit and not self.has_locked_user_echo:
                raise GptProAskError(
                    "rate_limited_timeout",
                    "the ask deadline expired before a rate-limited user turn "
                    "appeared in ChatGPT",
                ) from exc
            if self.completion_candidate_seen:
                raise GptProAskError(
                    "no_raw_turn",
                    "the ask deadline expired after completion without a server "
                    "raw turn",
                ) from exc
            raise GptProAskError(
                "timeout", "the overall ChatGPT ask deadline expired"
            ) from exc
        except (GptProAskError, asyncio.CancelledError):
            raise
        except Exception as exc:
            raise GptProAskError(
                "error", "the ChatGPT ask failed unexpectedly"
            ) from exc


async def execute_ask_outcome(
    page: Any,
    question: str,
    *,
    callbacks: AskCallbacks | None = None,
    conversation_id: str | None = None,
    timeout_seconds: float | None = None,
    attachment_paths: Sequence[str] | None = None,
    should_detach: Callable[[], bool] | None = None,
    on_detach: Callable[[AskSubmission], Awaitable[AskOutcome]] | None = None,
) -> AskOutcome:
    """Submit one prompt and return its answer with tracking metadata.

    The caller owns ``page`` and must close it. This function makes a
    best-effort attempt to remove its network listeners before returning.
    """
    execution = _AskExecution(
        page,
        question,
        callbacks,
        conversation_id=conversation_id,
        timeout_seconds=timeout_seconds,
        attachment_paths=attachment_paths,
        should_detach=should_detach,
        on_detach=on_detach,
    )
    try:
        return await execution.run()
    except GptProAskError as exc:
        execution._capture_trusted_page_conversation()
        execution._record_evidence(failure_stage=execution.stage)
        exc.evidence = execution.evidence
        raise


async def execute_ask(
    page: Any,
    question: str,
    *,
    on_status: Callable[[str], None] | None = None,
) -> str:
    """Submit one prompt and return its server raw markdown."""
    outcome = await execute_ask_outcome(
        page, question, callbacks=AskCallbacks(on_status=on_status)
    )
    return outcome.text
