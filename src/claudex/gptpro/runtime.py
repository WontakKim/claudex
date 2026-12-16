"""Warm persistent-browser lifecycle for ChatGPT Pro asks."""

from __future__ import annotations

import asyncio
import json
import logging
import math
import os
import random
import time
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any

from claudex import locking, paths
from claudex.config.schema import DEFAULT_GPTPRO_MAX_CONCURRENT_ASKS
from claudex.gptpro import ask, browser, generated_files, session
from claudex.gptpro.ask import AskCallbacks, AskEvidence
from claudex.gptpro.conversation import (
    CHATGPT_URL,
    TRUSTED_ORIGIN,
    AssistantTurn,
    extract_assistant_turn,
)
from claudex.gptpro.retry import classify_backend_response
from claudex.gptpro.selectors import PAGE_FETCH_PROBE_JS

logger = logging.getLogger(__name__)

DEFAULT_MAX_CONCURRENT_ASKS = DEFAULT_GPTPRO_MAX_CONCURRENT_ASKS
MAX_EXECUTION_SECONDS = 5400.0
DEFAULT_RAW_TURN_RECOVERY_SECONDS = MAX_EXECUTION_SECONDS
MIN_SUBMISSION_JITTER_SECONDS = 1.0
MAX_SUBMISSION_JITTER_SECONDS = 2.0
DETACH_POLL_INTERVAL_SECONDS = 45.0
DETACH_POLL_MAX_INTERVAL_SECONDS = 300.0

AskOutcome = ask.AskOutcome
GptProAskError = ask.GptProAskError
GptProSessionExpiredError = ask.GptProSessionExpiredError

_monotonic: Callable[[], float] = time.monotonic
_sleep: Callable[[float], Awaitable[None]] = asyncio.sleep


async def _harden_page_user_agent(page: Any) -> None:
    """Strip the headless marker from the page's outgoing User-Agent header.

    Cloudflare can challenge `HeadlessChrome/...` user agents. Only the
    outgoing header is normalized; navigator.userAgent remains unchanged.
    """
    try:
        user_agent = await page.evaluate("navigator.userAgent")
    except Exception:
        return
    if not isinstance(user_agent, str) or "Headless" not in user_agent:
        return
    hardened = browser.remove_headless_user_agent_token(user_agent)
    try:
        await page.set_extra_http_headers({"User-Agent": hardened})
    except Exception:
        return


def raw_turn_recovery_seconds() -> float:
    raw_value = os.environ.get("GPTPRO_RAW_TURN_RECOVERY_SECONDS")
    if raw_value is None:
        return DEFAULT_RAW_TURN_RECOVERY_SECONDS
    try:
        configured_value = float(raw_value)
    except ValueError:
        return DEFAULT_RAW_TURN_RECOVERY_SECONDS
    if not math.isfinite(configured_value):
        return DEFAULT_RAW_TURN_RECOVERY_SECONDS
    return min(MAX_EXECUTION_SECONDS, max(0.0, configured_value))


def _consume_completion(future: asyncio.Future[Any]) -> None:
    if not future.cancelled():
        future.exception()


async def _wait_until(operation: Awaitable[Any], deadline: float) -> Any:
    """Bound execution without waiting for cancellation-resistant cleanup."""
    future = asyncio.ensure_future(operation)
    try:
        remaining = deadline - _monotonic()
        if remaining > 0:
            done, _ = await asyncio.wait({future}, timeout=remaining)
            if done and _monotonic() < deadline:
                return future.result()
        raise GptProAskError(
            "timeout", "the bounded ChatGPT execution deadline expired"
        )
    finally:
        if not future.done():
            future.cancel()
        future.add_done_callback(_consume_completion)


def _is_transient_detach_fetch_error(exc: BaseException) -> bool:
    """Return whether a fetch can succeed after page navigation settles."""
    message = str(exc).lower()
    return (
        "execution context was destroyed" in message
        or "cannot find context with specified id" in message
    )


def _is_context_closed_error(exc: BaseException) -> bool:
    pending = [exc]
    seen: set[int] = set()
    while pending:
        current = pending.pop()
        if id(current) in seen:
            continue
        seen.add(id(current))

        message = str(current).lower()
        if type(current).__name__ == "TargetClosedError" or any(
            marker in message
            for marker in (
                "target page, context or browser has been closed",
                "target page, context or browser was closed",
                "browser has been closed",
                "context has been closed",
                "page has been closed",
                "target closed",
            )
        ):
            return True

        if current.__cause__ is not None:
            pending.append(current.__cause__)
        if current.__context__ is not None:
            pending.append(current.__context__)
        if isinstance(current, BaseExceptionGroup):
            pending.extend(current.exceptions)
    return False


@dataclass
class _DetachedRegistration:
    conversation_id: str
    marker: str
    deadline: float
    future: asyncio.Future[AskOutcome]
    delivery_deadline: float | None = None


class DetachPoller:
    """Poll detached ChatGPT turns through one resident browser tab."""

    def __init__(self, get_context: Callable[[], Awaitable[Any]]) -> None:
        self._get_context = get_context
        self._registrations: dict[int, _DetachedRegistration] = {}
        # One task per finished turn, removed from polling, that resolves the
        # turn's future after saving its generated files. They share the
        # resident page, which stays open while any of them runs. A task
        # removes itself when it ends; aclose settles the ones it cancels.
        self._deliveries: dict[asyncio.Task[None], _DetachedRegistration] = {}
        self._task: asyncio.Task[None] | None = None
        self._page: Any | None = None
        self._poll_interval_seconds = DETACH_POLL_INTERVAL_SECONDS
        self._is_closing = False

    def register(
        self,
        conversation_id: str,
        marker: str,
        deadline: float,
        *,
        delivery_deadline: float | None = None,
    ) -> asyncio.Future[AskOutcome]:
        """Register one detached turn and start polling lazily."""
        if self._is_closing:
            raise GptProAskError("error", "the detached answer poller is closed")
        future = asyncio.get_running_loop().create_future()
        self._registrations[id(future)] = _DetachedRegistration(
            conversation_id=conversation_id,
            marker=marker,
            deadline=deadline,
            future=future,
            delivery_deadline=delivery_deadline,
        )
        future.add_done_callback(self._on_registration_done)
        if self._task is None or self._task.done():
            self._task = asyncio.create_task(self._run())
        return future

    def _on_registration_done(self, future: asyncio.Future[AskOutcome]) -> None:
        self._registrations.pop(id(future), None)
        if not future.cancelled():
            return
        for delivery, registration in tuple(self._deliveries.items()):
            if registration.future is future:
                delivery.cancel()
        if (
            not self._registrations
            and not self._deliveries
            and self._task is not None
        ):
            self._task.cancel()

    def current_backoff_seconds(self) -> float:
        """Return the admission delay imposed by active polling backoff."""
        if self._poll_interval_seconds <= DETACH_POLL_INTERVAL_SECONDS:
            return 0.0
        return self._poll_interval_seconds

    async def aclose(self) -> None:
        """Stop polling, close the resident tab, and fail pending entries."""
        self._is_closing = True
        task = self._task
        self._task = None
        if task is not None and not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        deliveries = dict(self._deliveries)
        self._deliveries.clear()
        for delivery in deliveries:
            delivery.cancel()
        if deliveries:
            await asyncio.gather(*deliveries, return_exceptions=True)
        for registration in deliveries.values():
            if not registration.future.done():
                registration.future.set_exception(GptProAskError(
                    "error",
                    "the detached answer poller closed while saving generated files",
                ))
        await self._close_page()
        self._fail_all(
            "error", "the detached answer poller closed before completion"
        )

    async def _run(self) -> None:
        try:
            while self._registrations:
                self._sweep_stale()
                if not self._registrations:
                    break
                remaining = min(
                    entry.deadline - _monotonic()
                    for entry in self._registrations.values()
                )
                try:
                    await asyncio.wait_for(self._ensure_page(), max(0.001, remaining))
                except TimeoutError:
                    self._sweep_stale()
                    continue
                saw_rate_limit = False
                saw_success = False
                for registration_id, registration in tuple(
                    self._registrations.items()
                ):
                    if registration.future.cancelled():
                        self._registrations.pop(registration_id, None)
                        continue
                    try:
                        status = await asyncio.wait_for(
                            self._poll_registration(registration_id, registration),
                            max(0.001, registration.deadline - _monotonic()),
                        )
                    except TimeoutError:
                        self._complete_if_stale(registration_id, registration)
                        continue
                    except Exception as exc:
                        if _is_transient_detach_fetch_error(exc):
                            break
                        raise
                    saw_rate_limit = saw_rate_limit or status == 429
                    saw_success = saw_success or 200 <= status < 300
                self._update_poll_interval(
                    saw_rate_limit=saw_rate_limit,
                    saw_success=saw_success,
                )
                self._sweep_stale()
                await self._pause_until_next_cycle()
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            threads = ", ".join(sorted({
                registration.conversation_id
                for registration in self._registrations.values()
            }))
            logger.exception(
                "gptpro detached answer poller failed unexpectedly; failing %d "
                "registration(s) (thread=%s)",
                len(self._registrations),
                threads or "none",
            )
            failure = GptProAskError(
                "error", "the detached answer poller failed unexpectedly"
            )
            failure.__cause__ = exc
            self._complete_all_with_exception(failure)
        finally:
            if not self._deliveries:
                await self._close_page()
            if not self._registrations:
                self._poll_interval_seconds = DETACH_POLL_INTERVAL_SECONDS
            if self._task is asyncio.current_task():
                self._task = None
            if (
                self._registrations
                and self._task is None
                and not self._is_closing
            ):
                self._task = asyncio.create_task(self._run())

    async def _ensure_page(self) -> Any:
        if self._page is not None:
            return self._page
        context = await self._get_context()
        page = await context.new_page()
        try:
            await _harden_page_user_agent(page)
            await page.goto(
                CHATGPT_URL,
                wait_until="domcontentloaded",
                timeout=browser.NAVIGATION_TIMEOUT_MS,
            )
        except BaseException:
            try:
                await page.close()
            finally:
                raise
        self._page = page
        return page

    async def _poll_registration(
        self,
        registration_id: int,
        registration: _DetachedRegistration,
    ) -> int:
        session_status, session_body = await self._fetch_json(
            f"{TRUSTED_ORIGIN}/api/auth/session"
        )
        if self._complete_if_stale(registration_id, registration):
            return session_status
        if session_status in (401, 403):
            self._complete_session_expired(registration_id, registration)
            return session_status
        if not 200 <= session_status < 300:
            return session_status
        access_token = (
            session_body.get("accessToken")
            if isinstance(session_body, Mapping)
            else None
        )
        if not isinstance(access_token, str) or not access_token:
            self._registrations.pop(registration_id, None)
            if not registration.future.done():
                registration.future.set_exception(
                    GptProSessionExpiredError(
                        "the ChatGPT session response did not contain an access token"
                    )
                )
            return session_status

        status, conversation = await self._fetch_json(
            f"{TRUSTED_ORIGIN}/backend-api/conversation/"
            f"{registration.conversation_id}",
            headers={"Authorization": f"Bearer {access_token}"},
        )
        if self._complete_if_stale(registration_id, registration):
            return status
        if not 200 <= status < 300:
            response = conversation or {}
            response_headers = response.get("headers")
            response_text = response.get("text")
            action = classify_backend_response(
                status,
                response_headers if isinstance(response_headers, Mapping) else {},
                response_text if isinstance(response_text, str) else "",
            )
            if action.action in ("challenge", "blocked"):
                self._registrations.pop(registration_id, None)
                if not registration.future.done():
                    registration.future.set_exception(
                        ask.GptProChallengeError(action.reason)
                    )
                return status
        if status in (401, 403):
            self._complete_session_expired(registration_id, registration)
            return status
        if not 200 <= status < 300 or conversation is None:
            return status
        turn = extract_assistant_turn(conversation, registration.marker)
        if turn is None or not turn.finished or not turn.text:
            return status
        self._registrations.pop(registration_id, None)
        try:
            ask.require_verified_pro(turn)
        except GptProAskError as exc:
            if not registration.future.done():
                registration.future.set_exception(exc)
            return status
        if not turn.file_references:
            self._resolve(registration, turn, (), True)
            return status
        # The conversation fetch above just used the resident page.
        assert self._page is not None
        delivery = asyncio.create_task(
            self._deliver(registration, turn, self._page)
        )
        self._deliveries[delivery] = registration
        return status

    async def _deliver(
        self,
        registration: _DetachedRegistration,
        turn: AssistantTurn,
        page: Any,
    ) -> None:
        """Save a finished turn's generated files, then resolve its future."""
        try:
            files, files_complete = await _wait_until(
                generated_files.collect_generated_files(
                    page.evaluate, registration.conversation_id, turn.file_references,
                ),
                registration.delivery_deadline
                if registration.delivery_deadline is not None
                else registration.deadline,
            )
        except asyncio.CancelledError:
            if not registration.future.done():
                registration.future.set_exception(GptProAskError(
                    "error",
                    "the detached answer poller closed while saving generated files",
                ))
            raise
        except GptProAskError as exc:
            if not registration.future.done():
                registration.future.set_exception(exc)
            return
        except Exception as exc:
            if not registration.future.done():
                failure = GptProAskError(
                    "error",
                    "saving generated files failed unexpectedly "
                    f"({type(exc).__name__})",
                )
                failure.__cause__ = exc
                registration.future.set_exception(failure)
            return
        else:
            self._resolve(registration, turn, files, files_complete)
        finally:
            self._deliveries.pop(asyncio.current_task(), None)
            if (
                not self._registrations
                and not self._deliveries
                and self._task is None
            ):
                await self._close_page()

    @staticmethod
    def _resolve(
        registration: _DetachedRegistration,
        turn: AssistantTurn,
        files: tuple[generated_files.GeneratedFile, ...],
        files_complete: bool,
    ) -> None:
        if registration.future.done():
            return
        registration.future.set_result(
            AskOutcome(
                text=turn.text,
                marker=registration.marker,
                conversation_id=registration.conversation_id,
                files=files,
                files_complete=files_complete,
            )
        )
        logger.info(
            "gptpro detached answer recovered (thread=%s chars=%d)",
            registration.conversation_id,
            len(turn.text),
        )

    async def _fetch_json(
        self,
        target_url: str,
        *,
        headers: Mapping[str, str] | None = None,
    ) -> tuple[int, Mapping[str, Any] | None]:
        """Return parsed JSON on success and response metadata on HTTP failure."""
        page = await self._ensure_page()
        result = await page.evaluate(
            PAGE_FETCH_PROBE_JS,
            {
                "url": target_url,
                "origin": TRUSTED_ORIGIN,
                "headers": dict(headers or {}),
                "timeoutMs": ask.API_FETCH_TIMEOUT_MS,
            },
        )
        if not isinstance(result, Mapping):
            return 0, None
        status = result.get("status")
        if not isinstance(status, int):
            return 0, None
        if not 200 <= status < 300:
            return status, result
        body = result.get("json")
        if isinstance(body, Mapping):
            return status, body
        body_text = result.get("text")
        if not isinstance(body_text, str):
            return status, None
        try:
            parsed = json.loads(body_text)
        except (json.JSONDecodeError, RecursionError):
            return status, None
        return status, parsed if isinstance(parsed, Mapping) else None

    def _complete_session_expired(
        self,
        registration_id: int,
        registration: _DetachedRegistration,
    ) -> None:
        self._registrations.pop(registration_id, None)
        if not registration.future.done():
            registration.future.set_exception(GptProSessionExpiredError())
            logger.warning(
                "gptpro detached ask hit an auth failure (thread=%s)",
                registration.conversation_id,
            )

    def _complete_if_stale(
        self,
        registration_id: int,
        registration: _DetachedRegistration,
    ) -> bool:
        if registration.deadline > _monotonic():
            return False
        self._registrations.pop(registration_id, None)
        if not registration.future.done():
            registration.future.set_exception(
                GptProAskError(
                    "timeout",
                    "the detached ask budget expired while polling for the answer",
                )
            )
            logger.warning(
                "gptpro detached ask timed out (thread=%s)",
                registration.conversation_id,
            )
        return True

    def _sweep_stale(self) -> None:
        for registration_id, registration in tuple(
            self._registrations.items()
        ):
            if registration.future.cancelled():
                self._registrations.pop(registration_id, None)
                continue
            self._complete_if_stale(registration_id, registration)

    async def _pause_until_next_cycle(self) -> None:
        if not self._registrations:
            return
        nearest_deadline = min(
            registration.deadline
            for registration in self._registrations.values()
        )
        delay = min(
            self._poll_interval_seconds,
            max(0.0, nearest_deadline - _monotonic()),
        )
        await _sleep(delay)

    def _update_poll_interval(
        self, *, saw_rate_limit: bool, saw_success: bool
    ) -> None:
        if saw_rate_limit:
            previous_interval_seconds = self._poll_interval_seconds
            self._poll_interval_seconds = min(
                DETACH_POLL_MAX_INTERVAL_SECONDS,
                self._poll_interval_seconds * 2,
            )
            if self._poll_interval_seconds > previous_interval_seconds:
                logger.warning(
                    "gptpro detach poller rate-limited (interval=%.0fs)",
                    self._poll_interval_seconds,
                )
        elif saw_success:
            had_backoff = (
                self._poll_interval_seconds > DETACH_POLL_INTERVAL_SECONDS
            )
            self._poll_interval_seconds = DETACH_POLL_INTERVAL_SECONDS
            if had_backoff:
                logger.info(
                    "gptpro detach poller interval restored (%.0fs)",
                    self._poll_interval_seconds,
                )

    def _fail_all(self, failure: str, message: str) -> None:
        for registration in tuple(self._registrations.values()):
            if not registration.future.done():
                registration.future.set_exception(GptProAskError(failure, message))
        self._registrations.clear()

    def _complete_all_with_exception(self, failure: BaseException) -> None:
        for registration in tuple(self._registrations.values()):
            if not registration.future.done():
                registration.future.set_exception(failure)
        self._registrations.clear()

    async def _close_page(self) -> None:
        page = self._page
        self._page = None
        if page is None:
            return
        try:
            await page.close()
        except Exception:
            return


class _AdmissionGate:
    """Live admission limit that preserves already-admitted asks.

    Raising the limit releases permits immediately so waiting submitters wake.
    Lowering it reclaims unused permits immediately and lets admitted asks
    finish; new asks wait for capacity under the current limit.
    """

    def __init__(self, limit: int) -> None:
        self._limit = limit
        self._semaphore = asyncio.Semaphore(limit)
        self._pending_shrink = 0

    @property
    def limit(self) -> int:
        return self._limit

    @property
    def _value(self) -> int:
        return self._semaphore._value

    def locked(self) -> bool:
        return self._semaphore.locked()

    async def acquire(self) -> None:
        while True:
            await self._semaphore.acquire()
            # Waiter reservations and cancellation refunds can outlive a downsize.
            if self._pending_shrink == 0:
                return
            self._pending_shrink -= 1

    def release(self) -> None:
        if self._pending_shrink > 0:
            self._pending_shrink -= 1
            return
        self._semaphore.release()

    def set_limit(self, new_limit: int) -> None:
        delta = new_limit - self._limit
        self._limit = new_limit
        if delta < 0:
            reclaimed = min(-delta, self._semaphore._value)
            self._semaphore._value -= reclaimed
            self._pending_shrink += -delta - reclaimed
            return
        paid = min(delta, self._pending_shrink)
        self._pending_shrink -= paid
        for _ in range(delta - paid):
            self._semaphore.release()


class AskRuntime:
    """Own one lazy persistent context and its bounded pool of ask tabs."""

    def __init__(
        self, *, max_concurrent_asks: int = DEFAULT_MAX_CONCURRENT_ASKS
    ) -> None:
        if max_concurrent_asks < 1:
            raise ValueError("max_concurrent_asks must be at least 1")
        self._context: Any | None = None
        self._profile_lock: locking.FileLockHandle | None = None
        self._initialization_lock = asyncio.Lock()
        self._ask_semaphore = _AdmissionGate(max_concurrent_asks)
        self._waiting_submitters = 0
        self._poller = DetachPoller(self._get_context)

    def set_max_concurrent_asks(self, limit: int) -> None:
        if limit < 1:
            raise ValueError("max_concurrent_asks must be at least 1")
        self._ask_semaphore.set_limit(limit)

    async def ask(
        self,
        question: str,
        *,
        callbacks: AskCallbacks | None = None,
        conversation_id: str | None = None,
        timeout_seconds: float | None = None,
        attachment_paths: Sequence[str] | None = None,
    ) -> AskOutcome:
        """Execute one ask in a fresh tab of the shared persistent context."""
        status = session.session_status()
        if not status.get("valid"):
            message = status.get("message")
            raise GptProSessionExpiredError(
                message
                if isinstance(message, str)
                else "the saved ChatGPT session is missing, expired, or invalid"
            )

        await self._get_context()
        self._waiting_submitters += 1
        try:
            await self._ask_semaphore.acquire()
        finally:
            self._waiting_submitters -= 1

        execution_deadline = _monotonic() + MAX_EXECUTION_SECONDS
        has_admission = True

        def release_admission() -> None:
            nonlocal has_admission
            if not has_admission:
                return
            has_admission = False
            self._ask_semaphore.release()

        captured_conversation_id = conversation_id
        captured_marker: str | None = None
        captured_evidence: AskEvidence | None = None
        callbacks = callbacks if callbacks is not None else AskCallbacks()
        original_on_conversation_id = callbacks.on_conversation_id
        original_on_marker = callbacks.on_marker
        original_on_evidence = callbacks.on_evidence

        def capture_conversation_id(value: str) -> None:
            nonlocal captured_conversation_id
            captured_conversation_id = value
            if original_on_conversation_id is not None:
                original_on_conversation_id(value)

        def capture_marker(value: str) -> None:
            nonlocal captured_marker
            captured_marker = value
            if original_on_marker is not None:
                original_on_marker(value)

        def capture_evidence(evidence: AskEvidence) -> None:
            nonlocal captured_evidence
            captured_evidence = evidence
            if original_on_evidence is not None:
                original_on_evidence(evidence)

        def notify_recovery_evidence(evidence: AskEvidence) -> None:
            if original_on_evidence is None:
                return
            try:
                original_on_evidence(evidence)
            except Exception as observer_exc:
                logger.warning(
                    "evidence observer failed during recovery %s (%s)",
                    evidence.recovery,
                    type(observer_exc).__name__,
                )
                return

        execution_callbacks = AskCallbacks(
            on_status=callbacks.on_status,
            on_conversation_id=capture_conversation_id,
            on_marker=capture_marker,
            on_detached=callbacks.on_detached,
            on_evidence=capture_evidence,
        )

        try:
            submission_delay = random.uniform(
                MIN_SUBMISSION_JITTER_SECONDS,
                MAX_SUBMISSION_JITTER_SECONDS,
            ) + self._poller.current_backoff_seconds()
            await _wait_until(_sleep(submission_delay), execution_deadline)
            # A concurrent page may have observed a browser crash while this
            # ask waited for admission, so re-read the shared context here.
            context = await _wait_until(self._get_context(), execution_deadline)
            try:
                return await _wait_until(
                    self._execute_in_page(
                        context,
                        question,
                        execution_callbacks,
                        conversation_id,
                        timeout_seconds,
                        attachment_paths,
                        execution_deadline,
                        release_admission,
                    ),
                    execution_deadline,
                )
            except ask.GptProAskError as exc:
                recovery_seconds = raw_turn_recovery_seconds()
                evidence = exc.evidence or captured_evidence
                may_have_submitted = (
                    evidence is not None and evidence.submission != "not_attempted"
                )
                if exc.failure in {"no_raw_turn", "echo_timeout"}:
                    may_have_submitted = True
                recoverable = (
                    exc.failure in {
                        "no_raw_turn", "echo_timeout", "timeout",
                        "navigation_failed", "submit_failed", "error",
                    }
                    and may_have_submitted
                    and captured_conversation_id is not None
                    and captured_marker is not None
                )
                if not recoverable or recovery_seconds <= 0:
                    if recoverable and recovery_seconds <= 0:
                        detail = "answer recovery is disabled by the configured window"
                        exc.evidence = replace(
                            evidence or AskEvidence(conversation_id=captured_conversation_id),
                            recovery="unavailable", recovery_failure="disabled",
                            recovery_detail=detail,
                        )
                        exc.args = (f"{exc}; recovery disabled: {detail}",)
                        notify_recovery_evidence(exc.evidence)
                    raise
                recovery_deadline = min(
                    execution_deadline, _monotonic() + recovery_seconds,
                )
                if recovery_deadline <= _monotonic():
                    raise
                delivery_deadline = min(
                    execution_deadline,
                    recovery_deadline + generated_files.MAX_COLLECTION_SECONDS,
                )
                try:
                    future = self._poller.register(
                        captured_conversation_id,
                        captured_marker,
                        recovery_deadline,
                        delivery_deadline=delivery_deadline,
                    )
                except Exception as recovery_exc:
                    detail = str(recovery_exc) or type(recovery_exc).__name__
                    exc.evidence = replace(
                        evidence or AskEvidence(conversation_id=captured_conversation_id),
                        recovery="unavailable", recovery_failure="error",
                        recovery_detail=detail,
                    )
                    exc.args = (f"{exc}; recovery unavailable: {detail}",)
                    notify_recovery_evidence(exc.evidence)
                    raise exc from recovery_exc
                # Retain job ownership until the nonce-correlated answer settles.
                try:
                    if evidence is not None:
                        notify_recovery_evidence(replace(evidence, recovery="polling"))
                    if callbacks.on_detached is not None:
                        try:
                            callbacks.on_detached()
                        except Exception as observer_exc:
                            logger.warning(
                                "detached observer failed during recovery (%s)",
                                type(observer_exc).__name__,
                            )
                    if callbacks.on_status is not None:
                        try:
                            callbacks.on_status("detached; polling for the answer")
                        except Exception as observer_exc:
                            logger.warning(
                                "status observer failed during recovery (%s)",
                                type(observer_exc).__name__,
                            )
                    release_admission()
                    outcome = await _wait_until(future, delivery_deadline)
                    if evidence is not None:
                        notify_recovery_evidence(replace(
                            evidence, recovery="recovered", submission="confirmed",
                            generation_observed=True, answer_seen=True,
                            raw_extracted=True,
                        ))
                    return outcome
                except asyncio.CancelledError:
                    future.cancel()
                    raise
                except Exception as recovery_exc:
                    future.cancel()
                    if (
                        isinstance(recovery_exc, GptProAskError)
                        and recovery_exc.failure in ask.MODEL_VERIFICATION_FAILURES
                    ):
                        recovery_exc.evidence = replace(
                            evidence or AskEvidence(conversation_id=captured_conversation_id),
                            failure_stage="answer", submission="confirmed",
                            generation_observed=True, answer_seen=True, raw_extracted=True,
                            recovery="exhausted", recovery_failure=recovery_exc.failure,
                            recovery_detail=str(recovery_exc),
                        )
                        notify_recovery_evidence(recovery_exc.evidence)
                        raise recovery_exc from exc
                    recovery_failure = (
                        recovery_exc.failure
                        if isinstance(recovery_exc, ask.GptProAskError)
                        else "timeout" if isinstance(recovery_exc, TimeoutError)
                        else "error"
                    )
                    detail = str(recovery_exc) or (
                        "the bounded answer recovery window expired"
                        if isinstance(recovery_exc, TimeoutError)
                        else type(recovery_exc).__name__
                    )
                    exc.evidence = replace(
                        evidence or AskEvidence(conversation_id=captured_conversation_id),
                        recovery=(
                            "unavailable" if recovery_failure in {
                                "session_expired", "challenge"
                            } else "exhausted"
                        ),
                        recovery_failure=recovery_failure,
                        recovery_detail=detail,
                    )
                    exc.args = (
                        f"{exc}; recovery {recovery_failure}: {detail}",
                    )
                    notify_recovery_evidence(exc.evidence)
                    raise exc from recovery_exc
        finally:
            release_admission()

    async def recover(
        self, conversation_id: str, marker: str,
    ) -> AskOutcome:
        """Read one existing nonce-correlated turn without submitting a prompt."""
        recovery_seconds = raw_turn_recovery_seconds()
        if recovery_seconds <= 0:
            detail = (
                "answer recovery is disabled; configure a positive "
                "GPTPRO_RAW_TURN_RECOVERY_SECONDS"
            )
            failure = GptProAskError("error", detail)
            failure.evidence = AskEvidence(
                conversation_id=conversation_id, recovery="unavailable",
                recovery_failure="disabled", recovery_detail=detail,
            )
            raise failure
        execution_deadline = _monotonic() + MAX_EXECUTION_SECONDS
        recovery_deadline = min(
            execution_deadline, _monotonic() + recovery_seconds,
        )
        delivery_deadline = min(
            execution_deadline,
            recovery_deadline + generated_files.MAX_COLLECTION_SECONDS,
        )
        future = self._poller.register(
            conversation_id, marker, recovery_deadline,
            delivery_deadline=delivery_deadline,
        )
        try:
            return await _wait_until(future, delivery_deadline)
        except TimeoutError as exc:
            raise GptProAskError(
                "timeout", "the bounded answer recovery window expired"
            ) from exc
        finally:
            if not future.done():
                future.cancel()

    async def aclose(self) -> None:
        """Close the persistent context, stop Playwright, and release its lock."""
        async with self._initialization_lock:
            context = self._context
            profile_lock = self._profile_lock
            poller = self._poller
            self._context = None
            self._profile_lock = None
            self._poller = DetachPoller(self._get_context)
            try:
                try:
                    await poller.aclose()
                finally:
                    if context is not None:
                        await browser.close_playwright_resource(context)
            finally:
                if profile_lock is not None:
                    profile_lock.release()

    async def _get_context(self) -> Any:
        async with self._initialization_lock:
            if self._context is not None:
                return self._context

            profile_lock = locking.try_file_lock(paths.gptpro_profile_lock())
            if profile_lock is None:
                raise GptProAskError("error", browser.PROFILE_IN_USE_MESSAGE)

            try:
                # If the probe finds "Headless", prefer a context override so the
                # User-Agent header and navigator.userAgent agree. If a page still
                # reports "Headless", try to normalize just its outgoing header.
                launch_options: dict[str, object] = {"headless": True}
                try:
                    default_user_agent = await browser.read_chromium_user_agent()
                except Exception:
                    default_user_agent = None
                if isinstance(default_user_agent, str) and (
                    "Headless" in default_user_agent
                ):
                    launch_options["user_agent"] = (
                        browser.remove_headless_user_agent_token(
                            default_user_agent
                        )
                    )
                context = await browser.launch_persistent_profile(
                    paths.gptpro_chrome_profile_dir(), **launch_options
                )
            except BaseException:
                profile_lock.release()
                raise

            try:
                await context.clear_cookies(
                    name=session.CLOUDFLARE_COOKIE_NAME_PATTERN
                )
            except BaseException as exc:
                # The Chromium process owns the profile directory until the
                # context is closed, so the lock must not be released first.
                try:
                    await browser.close_playwright_resource(context)
                except BaseException as cleanup_failure:
                    exc.add_note(
                        "context cleanup failed with "
                        f"{type(cleanup_failure).__name__}"
                    )
                finally:
                    profile_lock.release()
                raise

            self._context = context
            self._profile_lock = profile_lock
            return context

    async def _execute_in_page(
        self,
        context: Any,
        question: str,
        callbacks: AskCallbacks | None,
        conversation_id: str | None,
        timeout_seconds: float | None,
        attachment_paths: Sequence[str] | None,
        detached_deadline: float,
        release_admission: Callable[[], None],
    ) -> AskOutcome:
        on_status = callbacks.on_status if callbacks is not None else None
        on_conversation_id = (
            callbacks.on_conversation_id if callbacks is not None else None
        )
        on_marker = callbacks.on_marker if callbacks is not None else None
        on_evidence = callbacks.on_evidence if callbacks is not None else None
        on_detached = callbacks.on_detached if callbacks is not None else None
        page: Any | None = None
        primary_failure: BaseException | None = None
        try:
            page = await context.new_page()
            await _harden_page_user_agent(page)
            execution_options: dict[str, Any] = {
                "callbacks": AskCallbacks(
                    on_status=on_status,
                    on_conversation_id=on_conversation_id,
                    on_marker=on_marker,
                    on_evidence=on_evidence,
                ),
            }
            if conversation_id is not None:
                execution_options["conversation_id"] = conversation_id
            if timeout_seconds is not None:
                execution_options["timeout_seconds"] = timeout_seconds
            if attachment_paths is not None:
                execution_options["attachment_paths"] = attachment_paths

            async def on_detach(
                submission: ask.AskSubmission,
            ) -> AskOutcome:
                nonlocal page
                conversation_id = submission.conversation_id
                if conversation_id is None:
                    raise GptProAskError(
                        "error",
                        "the detached ask did not provide a conversation ID",
                    )
                if on_detached is not None:
                    try:
                        on_detached()
                    except Exception:
                        pass
                future = self._poller.register(
                    conversation_id,
                    submission.marker,
                    detached_deadline,
                )
                detached_page = page
                try:
                    if detached_page is not None:
                        await detached_page.close()
                        page = None
                except BaseException:
                    future.cancel()
                    raise
                finally:
                    release_admission()
                return await future

            execution_options["should_detach"] = (
                lambda: self._waiting_submitters > 0
            )
            execution_options["on_detach"] = on_detach
            return await ask.execute_ask_outcome(
                page,
                question,
                **execution_options,
            )
        except BaseException as exc:
            primary_failure = exc
            if _is_context_closed_error(exc):
                await self._discard_context(context, exc)
            raise
        finally:
            if page is not None:
                try:
                    await page.close()
                except BaseException as exc:
                    if _is_context_closed_error(exc):
                        await self._discard_context(
                            context, primary_failure or exc
                        )
                    if primary_failure is not None:
                        primary_failure.add_note(
                            f"ask page cleanup failed with {type(exc).__name__}"
                        )
                    else:
                        raise

    async def _discard_context(
        self, context: Any, primary_failure: BaseException
    ) -> None:
        async with self._initialization_lock:
            if self._context is not context:
                return
            profile_lock = self._profile_lock
            poller = self._poller
            self._context = None
            self._profile_lock = None
            self._poller = DetachPoller(self._get_context)
            try:
                try:
                    await poller.aclose()
                finally:
                    await browser.close_playwright_resource(context)
            except BaseException as cleanup_failure:
                primary_failure.add_note(
                    "closed context cleanup failed with "
                    f"{type(cleanup_failure).__name__}"
                )
            finally:
                if profile_lock is not None:
                    profile_lock.release()
