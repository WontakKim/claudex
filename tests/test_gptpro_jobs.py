"""Tests for the background gptpro ask job lifecycle."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable, Sequence
from pathlib import Path

import pytest

from claudex.gptpro import ask, jobs, selectors
from claudex.gptpro.jobs import service as jobs_service


async def _wait_for_state(
    service: jobs.AskJobService,
    ask_id: str,
    expected_state: jobs.AskJobState,
) -> jobs.AskJob:
    deadline = asyncio.get_running_loop().time() + 1.0
    while asyncio.get_running_loop().time() < deadline:
        job = service.status(ask_id)
        if job is not None and job.state == expected_state:
            return job
        await asyncio.sleep(0)
    raise AssertionError(f"job did not reach {expected_state}")


async def _wait_for_status_message(
    service: jobs.AskJobService,
    ask_id: str,
    expected_message: str,
) -> jobs.AskJob:
    deadline = asyncio.get_running_loop().time() + 1.0
    while asyncio.get_running_loop().time() < deadline:
        job = service.status(ask_id)
        if job is not None and job.status_message == expected_message:
            return job
        await asyncio.sleep(0)
    raise AssertionError(f"job did not report {expected_message!r}")


async def _wait_until_missing(
    service: jobs.AskJobService, ask_id: str
) -> None:
    deadline = asyncio.get_running_loop().time() + 1.0
    while asyncio.get_running_loop().time() < deadline:
        if service.status(ask_id) is None:
            return
        await asyncio.sleep(0.002)
    raise AssertionError("job was not removed")


@pytest.mark.parametrize("rejection", ["model_mismatch", "model_unverified"])
def test_turn_rejection_lookup_matches_only_retained_thread_and_nonce(rejection: str) -> None:
    conversation_id = "aaaaaaaa-bbbb-4ccc-8ddd-eeeeeeeeeeee"
    marker = "[gptpro-transport-nonce:rejected]"

    async def provider(question: str, **options: object) -> ask.AskOutcome:
        raise AssertionError("read-only recovery must not submit")

    async def recover(thread: str, nonce: str) -> ask.AskOutcome:
        raise ask.GptProAskError(rejection, "rejected answer")

    async def scenario() -> None:
        service = jobs.AskJobService(provider, recover=recover)
        try:
            recovery = service.start_recovery(conversation_id=conversation_id, marker=marker)
            await _wait_for_state(service, recovery.ask_id, "failed")
            assert service.get_turn_rejection(conversation_id.upper(), marker) == rejection
            assert service.get_turn_rejection(conversation_id, marker + "other") is None
            assert service.get_turn_rejection("11111111-2222-4333-8444-555555555555", marker) is None
            assert service.get_turn_rejection(None, marker) is None
        finally:
            await service.aclose()

    asyncio.run(scenario())


def test_lifecycle_logs_bounded_question_preview_but_not_answer_body_or_nonce(
    caplog: pytest.LogCaptureFixture,
) -> None:
    now = 100.0
    provider_started = asyncio.Event()
    release_provider = asyncio.Event()
    started_jobs: list[jobs.AskJob] = []
    question = "0123456789" * 5 + "\nprivate question tail"
    answer = "private answer body"
    nonce_marker = "private nonce marker"
    thread_ref = "thread-123456789"

    async def provider(
        provider_question: str,
        *,
        callbacks: ask.AskCallbacks | None = None,
        conversation_id: str | None = None,
        timeout_seconds: float | None = None,
    ) -> ask.AskOutcome:
        del callbacks
        assert provider_question == question
        assert conversation_id == thread_ref
        assert timeout_seconds == 120.0
        provider_started.set()
        await release_provider.wait()
        return ask.AskOutcome(answer, nonce_marker, conversation_id)

    async def scenario() -> None:
        nonlocal now
        service = jobs.AskJobService(
            provider,
            overall_timeout_seconds=120.0,
            clock=lambda: now,
        )
        started_job = service.start(
            question,
            conversation_id=thread_ref,
            session_id="session-123456789",
        )
        started_jobs.append(started_job)
        now = 102.5
        await provider_started.wait()
        now = 110.0
        release_provider.set()
        await _wait_for_state(service, started_job.ask_id, "succeeded")
        await service.aclose()

    caplog.set_level(logging.INFO, logger="claudex.gptpro.jobs")
    asyncio.run(scenario())

    ask_id = started_jobs[0].ask_id
    preview = "0123456789" * 4
    assert (
        f'gptpro ask {ask_id[:8]} submitted (session=session- thread={thread_ref} '
        f'question="{preview}…", chars={len(question)})'
        in caplog.messages
    )
    assert (
        f"gptpro ask {ask_id[:8]} admitted "
        f"(waited=2.5s budget=120s thread={thread_ref})"
        in caplog.messages
    )
    assert (
        f"gptpro ask {ask_id[:8]} succeeded "
        f"(duration=7.5s thread={thread_ref} answer_chars={len(answer)})"
        in caplog.messages
    )
    assert "private question tail" not in caplog.text
    assert answer not in caplog.text
    assert nonce_marker not in caplog.text


def test_queue_wait_log_is_emitted_once_when_status_repeats(
    caplog: pytest.LogCaptureFixture,
) -> None:
    conversation_id = "repeated-wait-conversation"

    async def provider(
        question: str,
        *,
        callbacks: ask.AskCallbacks | None = None,
        conversation_id: str | None = None,
        timeout_seconds: float | None = None,
    ) -> ask.AskOutcome:
        del question, callbacks, timeout_seconds
        return ask.AskOutcome("answer", "marker", conversation_id)

    async def scenario() -> jobs.AskJob:
        service = jobs.AskJobService(provider)
        released = asyncio.Event()
        released.set()
        service._conversation_owners[conversation_id] = (
            jobs_service._ConversationOwnership("owner", released)
        )
        started_job = service.start(
            "question", conversation_id=conversation_id
        )
        await _wait_for_status_message(
            service,
            started_job.ask_id,
            "waiting for the in-flight answer",
        )
        for _ in range(3):
            await asyncio.sleep(0)
        del service._conversation_owners[conversation_id]
        await _wait_for_state(service, started_job.ask_id, "succeeded")
        await service.aclose()
        return started_job

    caplog.set_level(logging.DEBUG, logger="claudex.gptpro.jobs")
    started_job = asyncio.run(scenario())

    wait_messages = [
        message
        for message in caplog.messages
        if "waiting for the in-flight answer" in message
    ]
    assert wait_messages == [
        f"gptpro ask {started_job.ask_id[:8]} waiting for the in-flight answer "
        f"(thread={conversation_id})"
    ]


def test_classified_failure_log_includes_failure_and_thread(
    caplog: pytest.LogCaptureFixture,
) -> None:
    async def provider(question: str, **_options: object) -> ask.AskOutcome:
        raise ask.GptProAskError("expired", "queue admission expired")

    async def scenario() -> jobs.AskJob:
        service = jobs.AskJobService(provider)
        started_job = service.start(
            "question", conversation_id="expired-thread"
        )
        await _wait_for_state(service, started_job.ask_id, "failed")
        await service.aclose()
        return started_job

    caplog.set_level(logging.WARNING, logger="claudex.gptpro.jobs")
    started_job = asyncio.run(scenario())

    assert caplog.messages == [
        f"gptpro ask {started_job.ask_id[:8]} failed "
        "(failure=expired thread=expired-thread): queue admission expired"
    ]


def test_classified_failure_log_includes_root_cause(
    caplog: pytest.LogCaptureFixture,
) -> None:
    async def provider(question: str, **_options: object) -> ask.AskOutcome:
        root = RuntimeError("Target page, context or browser has been closed")
        poller_failure = ask.GptProAskError(
            "error", "the detached answer poller failed unexpectedly"
        )
        poller_failure.__cause__ = root
        raise ask.GptProAskError(
            "timeout",
            "the overall ChatGPT ask deadline expired; recovery error: "
            "the detached answer poller failed unexpectedly",
        ) from poller_failure

    async def scenario() -> jobs.AskJob:
        service = jobs.AskJobService(provider)
        started_job = service.start("question")
        await _wait_for_state(service, started_job.ask_id, "failed")
        await service.aclose()
        return started_job

    caplog.set_level(logging.WARNING, logger="claudex.gptpro.jobs")
    started_job = asyncio.run(scenario())

    assert caplog.messages == [
        f"gptpro ask {started_job.ask_id[:8]} failed (failure=timeout thread=new): "
        "the overall ChatGPT ask deadline expired; recovery error: "
        "the detached answer poller failed unexpectedly "
        "(cause: RuntimeError: Target page, context or browser has been closed)"
    ]


def test_unexpected_failure_log_includes_exception_info(
    caplog: pytest.LogCaptureFixture,
) -> None:
    async def provider(question: str, **_options: object) -> ask.AskOutcome:
        raise RuntimeError("browser crashed")

    async def scenario() -> jobs.AskJob:
        service = jobs.AskJobService(provider)
        started_job = service.start("question")
        await _wait_for_state(service, started_job.ask_id, "failed")
        await service.aclose()
        return started_job

    caplog.set_level(logging.ERROR, logger="claudex.gptpro.jobs")
    started_job = asyncio.run(scenario())

    assert len(caplog.records) == 1
    record = caplog.records[0]
    assert record.getMessage() == (
        f"gptpro ask {started_job.ask_id[:8]} failed unexpectedly"
    )
    assert record.exc_info is not None
    assert record.exc_info[0] is RuntimeError


def test_provider_without_detached_callback_transitions_through_lifecycle() -> None:
    provider_started = asyncio.Event()
    release_provider = asyncio.Event()
    captured_thread_refs: list[str] = []

    async def provider(
        question: str,
        *,
        callbacks: ask.AskCallbacks | None = None,
        conversation_id: str | None = None,
        timeout_seconds: float | None = None,
    ) -> ask.AskOutcome:
        del conversation_id, timeout_seconds
        del callbacks
        assert question == "question"
        provider_started.set()
        await release_provider.wait()
        return ask.AskOutcome(
            text="answer",
            marker="full nonce marker",
            conversation_id="conversation-from-outcome",
        )

    async def scenario() -> None:
        service = jobs.AskJobService(provider)
        started_job = service.start(
            "question", on_thread_ref=captured_thread_refs.append
        )

        assert started_job.state == "queued"
        assert started_job.answer is None
        assert started_job.thread_ref is None
        assert not provider_started.is_set()

        await provider_started.wait()
        running_job = service.status(started_job.ask_id)
        assert running_job is not None
        assert running_job.state == "running"

        release_provider.set()
        completed_job = await _wait_for_state(
            service, started_job.ask_id, "succeeded"
        )

        assert completed_job.answer == "answer"
        assert completed_job.nonce_marker == "full nonce marker"
        assert completed_job.thread_ref == "conversation-from-outcome"
        assert captured_thread_refs == ["conversation-from-outcome"]
        assert completed_job.finished_at is not None
        assert service.result(started_job.ask_id) == completed_job
        assert started_job.state == "queued"
        await service.aclose()

    asyncio.run(scenario())


def test_detached_callback_transitions_job_then_completion_succeeds(
    caplog: pytest.LogCaptureFixture,
) -> None:
    detached = asyncio.Event()
    release_provider = asyncio.Event()

    async def provider(
        question: str,
        *,
        callbacks: ask.AskCallbacks | None = None,
        conversation_id: str | None = None,
        timeout_seconds: float | None = None,
    ) -> ask.AskOutcome:
        del question, conversation_id, timeout_seconds
        assert callbacks is not None
        assert callbacks.on_detached is not None
        assert callbacks.on_status is not None
        callbacks.on_detached()
        callbacks.on_status("detached; polling for the answer")
        detached.set()
        await release_provider.wait()
        return ask.AskOutcome("answer", "marker", None)

    async def scenario() -> None:
        service = jobs.AskJobService(provider)
        started_job = service.start("question")

        await detached.wait()
        detached_job = service.status(started_job.ask_id)
        assert detached_job is not None
        assert detached_job.state == "detached"
        assert detached_job.finished_at is None

        release_provider.set()
        completed_job = await _wait_for_state(
            service, started_job.ask_id, "succeeded"
        )
        assert completed_job.answer == "answer"
        assert completed_job.finished_at is not None
        assert completed_job.status_message is None
        await service.aclose()

    caplog.set_level(logging.INFO, logger="claudex.gptpro.jobs")
    asyncio.run(scenario())

    detached_messages = [
        message for message in caplog.messages if " detached " in message
    ]
    assert len(detached_messages) == 1
    assert detached_messages[0].endswith(
        "detached (thread=new) - polling for the answer"
    )


def test_late_detached_callback_does_not_change_completed_job() -> None:
    captured_callbacks: list[Callable[[], None]] = []

    async def provider(
        question: str,
        *,
        callbacks: ask.AskCallbacks | None = None,
        conversation_id: str | None = None,
        timeout_seconds: float | None = None,
    ) -> ask.AskOutcome:
        del question, conversation_id, timeout_seconds
        assert callbacks is not None
        assert callbacks.on_detached is not None
        captured_callbacks.append(callbacks.on_detached)
        return ask.AskOutcome("answer", "marker", None)

    async def scenario() -> None:
        service = jobs.AskJobService(provider)
        started_job = service.start("question")
        completed_job = await _wait_for_state(
            service, started_job.ask_id, "succeeded"
        )

        assert len(captured_callbacks) == 1
        captured_callbacks[0]()
        assert service.status(started_job.ask_id) == completed_job
        await service.aclose()

    asyncio.run(scenario())


def test_success_emits_turn_finished_once_even_if_callback_raises() -> None:
    captured_events: list[jobs.TurnFinished] = []

    async def provider(
        question: str,
        *,
        callbacks: ask.AskCallbacks | None = None,
        conversation_id: str | None = None,
        timeout_seconds: float | None = None,
    ) -> ask.AskOutcome:
        del question, callbacks
        del conversation_id, timeout_seconds
        return ask.AskOutcome("answer", "marker", None)

    def capture_turn_finished(event: jobs.TurnFinished) -> None:
        captured_events.append(event)
        raise RuntimeError("subscriber failed")

    async def scenario() -> None:
        service = jobs.AskJobService(
            provider, on_turn_finished=capture_turn_finished
        )
        started_job = service.start("question")
        completed_job = await _wait_for_state(
            service, started_job.ask_id, "succeeded"
        )

        assert completed_job.answer == "answer"
        assert captured_events == [
            jobs.TurnFinished(
                ask_id=started_job.ask_id,
                thread_ref=None,
                answer="answer",
            )
        ]
        await service.aclose()

    asyncio.run(scenario())


def test_marker_callback_updates_running_job_and_preserves_success_marker() -> None:
    marker_updated = asyncio.Event()
    release_provider = asyncio.Event()

    async def provider(
        question: str,
        *,
        callbacks: ask.AskCallbacks | None = None,
        conversation_id: str | None = None,
        timeout_seconds: float | None = None,
    ) -> ask.AskOutcome:
        del question, conversation_id, timeout_seconds
        assert callbacks is not None
        assert callbacks.on_marker is not None
        callbacks.on_marker("full nonce marker")
        marker_updated.set()
        await release_provider.wait()
        return ask.AskOutcome("answer", "full nonce marker", None)

    async def scenario() -> None:
        service = jobs.AskJobService(provider)
        started_job = service.start("question")

        await marker_updated.wait()
        running_job = service.status(started_job.ask_id)
        assert running_job is not None
        assert running_job.state == "running"
        assert running_job.nonce_marker == "full nonce marker"

        release_provider.set()
        completed_job = await _wait_for_state(
            service, started_job.ask_id, "succeeded"
        )
        assert completed_job.nonce_marker == "full nonce marker"
        await service.aclose()

    asyncio.run(scenario())


def test_marker_callback_preserves_marker_on_failure() -> None:
    async def provider(
        question: str,
        *,
        callbacks: ask.AskCallbacks | None = None,
        conversation_id: str | None = None,
        timeout_seconds: float | None = None,
    ) -> ask.AskOutcome:
        del question, conversation_id, timeout_seconds
        assert callbacks is not None
        assert callbacks.on_marker is not None
        callbacks.on_marker("failed nonce marker")
        raise ask.GptProAskError("error", "provider failed")

    async def scenario() -> None:
        service = jobs.AskJobService(provider)
        started_job = service.start("question")
        failed_job = await _wait_for_state(service, started_job.ask_id, "failed")

        assert failed_job.nonce_marker == "failed nonce marker"
        await service.aclose()

    asyncio.run(scenario())


def test_status_callback_updates_latest_status_message() -> None:
    status_updated = asyncio.Event()
    release_provider = asyncio.Event()

    async def provider(
        question: str,
        *,
        callbacks: ask.AskCallbacks | None = None,
        conversation_id: str | None = None,
        timeout_seconds: float | None = None,
    ) -> ask.AskOutcome:
        del conversation_id, timeout_seconds
        del question
        assert callbacks is not None
        assert callbacks.on_status is not None
        callbacks.on_status("opening ChatGPT")
        callbacks.on_status("waiting for answer")
        status_updated.set()
        await release_provider.wait()
        return ask.AskOutcome("answer", "marker", None)

    async def scenario() -> None:
        service = jobs.AskJobService(provider)
        started_job = service.start("question")

        await status_updated.wait()
        current_job = service.status(started_job.ask_id)
        assert current_job is not None
        assert current_job.status_message == "waiting for answer"

        release_provider.set()
        completed_job = await _wait_for_state(
            service, started_job.ask_id, "succeeded"
        )
        assert completed_job.status_message is None
        await service.aclose()

    asyncio.run(scenario())


def test_late_status_callback_does_not_change_completed_job() -> None:
    captured_callbacks: list[Callable[[str], None]] = []

    async def provider(
        question: str,
        *,
        callbacks: ask.AskCallbacks | None = None,
        conversation_id: str | None = None,
        timeout_seconds: float | None = None,
    ) -> ask.AskOutcome:
        del question, conversation_id, timeout_seconds
        assert callbacks is not None
        assert callbacks.on_status is not None
        captured_callbacks.append(callbacks.on_status)
        return ask.AskOutcome("answer", "marker", None)

    async def scenario() -> None:
        service = jobs.AskJobService(provider)
        started_job = service.start("question")
        completed_job = await _wait_for_state(
            service, started_job.ask_id, "succeeded"
        )
        captured_callbacks[0]("waiting for answer")
        assert service.status(started_job.ask_id) == completed_job
        await service.aclose()

    asyncio.run(scenario())


def test_conversation_id_latches_thread_ref_but_notifies_on_success() -> None:
    conversation_id_updated = asyncio.Event()
    release_provider = asyncio.Event()
    captured_thread_refs: list[str] = []

    async def provider(
        question: str,
        *,
        callbacks: ask.AskCallbacks | None = None,
        conversation_id: str | None = None,
        timeout_seconds: float | None = None,
    ) -> ask.AskOutcome:
        del conversation_id, timeout_seconds
        del question
        assert callbacks is not None
        assert callbacks.on_conversation_id is not None
        callbacks.on_conversation_id("first-conversation")
        callbacks.on_conversation_id("second-conversation")
        conversation_id_updated.set()
        await release_provider.wait()
        return ask.AskOutcome("answer", "marker", "outcome-conversation")

    async def scenario() -> None:
        service = jobs.AskJobService(provider)
        started_job = service.start(
            "question", on_thread_ref=captured_thread_refs.append
        )

        await conversation_id_updated.wait()
        running_job = service.status(started_job.ask_id)
        assert running_job is not None
        assert running_job.state == "running"
        assert running_job.thread_ref == "first-conversation"
        assert captured_thread_refs == []

        release_provider.set()
        completed_job = await _wait_for_state(
            service, started_job.ask_id, "succeeded"
        )
        assert completed_job.thread_ref == "first-conversation"
        assert captured_thread_refs == ["first-conversation"]
        await service.aclose()

    asyncio.run(scenario())


def test_failed_job_does_not_notify_latched_thread_ref() -> None:
    captured_thread_refs: list[str] = []

    async def provider(
        question: str,
        *,
        callbacks: ask.AskCallbacks | None = None,
        conversation_id: str | None = None,
        timeout_seconds: float | None = None,
    ) -> ask.AskOutcome:
        del question, conversation_id, timeout_seconds
        assert callbacks is not None
        assert callbacks.on_conversation_id is not None
        callbacks.on_conversation_id("failed-conversation")
        raise ask.GptProAskError("error", "provider failed")

    async def scenario() -> None:
        service = jobs.AskJobService(provider)
        started_job = service.start(
            "question", on_thread_ref=captured_thread_refs.append
        )
        failed_job = await _wait_for_state(service, started_job.ask_id, "failed")

        assert failed_job.thread_ref == "failed-conversation"
        assert captured_thread_refs == []
        await service.aclose()

    asyncio.run(scenario())


def test_existing_conversation_notifies_thread_ref_on_success() -> None:
    captured_options: list[tuple[str | None, float | None]] = []
    captured_thread_refs: list[str] = []

    async def provider(
        question: str,
        *,
        callbacks: ask.AskCallbacks | None = None,
        conversation_id: str | None = None,
        timeout_seconds: float | None = None,
    ) -> ask.AskOutcome:
        del question, callbacks
        captured_options.append((conversation_id, timeout_seconds))
        return ask.AskOutcome("answer", "marker", conversation_id)

    async def scenario() -> None:
        service = jobs.AskJobService(provider, overall_timeout_seconds=5.0)
        started_job = service.start(
            "question",
            conversation_id="existing-conversation",
            on_thread_ref=captured_thread_refs.append,
        )

        assert started_job.thread_ref == "existing-conversation"
        assert captured_thread_refs == []

        completed_job = await _wait_for_state(
            service, started_job.ask_id, "succeeded"
        )
        assert completed_job.thread_ref == "existing-conversation"
        assert captured_thread_refs == ["existing-conversation"]
        assert len(captured_options) == 1
        captured_conversation_id, captured_timeout = captured_options[0]
        assert captured_conversation_id == "existing-conversation"
        assert captured_timeout is not None
        assert 0 < captured_timeout <= 5.0
        await service.aclose()

    asyncio.run(scenario())


def test_fresh_ask_latch_queues_same_conversation_until_completion() -> None:
    conversation_id = "123e4567-e89b-12d3-a456-426614174000"
    conversation_latched = asyncio.Event()
    release_fresh_provider = asyncio.Event()
    follow_up_provider_started = asyncio.Event()
    started_questions: list[str] = []

    async def provider(
        question: str,
        *,
        callbacks: ask.AskCallbacks | None = None,
        conversation_id: str | None = None,
        timeout_seconds: float | None = None,
    ) -> ask.AskOutcome:
        del timeout_seconds
        started_questions.append(question)
        if question == "fresh":
            assert conversation_id is None
            assert callbacks is not None
            assert callbacks.on_conversation_id is not None
            callbacks.on_conversation_id(
                "123E4567-E89B-12D3-A456-426614174000"
            )
            conversation_latched.set()
            await release_fresh_provider.wait()
        else:
            assert conversation_id == (
                "123e4567-e89b-12d3-a456-426614174000"
            )
            follow_up_provider_started.set()
        return ask.AskOutcome("answer", "marker", conversation_id)

    async def scenario() -> None:
        service = jobs.AskJobService(provider)
        fresh_job = service.start("fresh")
        await conversation_latched.wait()

        follow_up_job = service.start(
            "follow-up", conversation_id=conversation_id
        )
        waiting_job = await _wait_for_status_message(
            service,
            follow_up_job.ask_id,
            "waiting for the in-flight answer",
        )
        assert waiting_job.state == "queued"
        assert not follow_up_provider_started.is_set()
        assert started_questions == ["fresh"]

        release_fresh_provider.set()
        await _wait_for_state(service, fresh_job.ask_id, "succeeded")
        await follow_up_provider_started.wait()
        await _wait_for_state(service, follow_up_job.ask_id, "succeeded")
        assert started_questions == ["fresh", "follow-up"]
        await service.aclose()

    asyncio.run(scenario())


def test_failed_fresh_ask_latch_releases_waiting_conversation() -> None:
    conversation_id = "123e4567-e89b-12d3-a456-426614174000"
    conversation_latched = asyncio.Event()
    release_fresh_provider = asyncio.Event()
    follow_up_provider_started = asyncio.Event()
    started_questions: list[str] = []

    async def provider(
        question: str,
        *,
        callbacks: ask.AskCallbacks | None = None,
        conversation_id: str | None = None,
        timeout_seconds: float | None = None,
    ) -> ask.AskOutcome:
        del timeout_seconds
        started_questions.append(question)
        if question == "fresh":
            assert conversation_id is None
            assert callbacks is not None
            assert callbacks.on_conversation_id is not None
            callbacks.on_conversation_id(
                "123e4567-e89b-12d3-a456-426614174000"
            )
            conversation_latched.set()
            await release_fresh_provider.wait()
            raise ask.GptProAskError("error", "provider failed")
        assert conversation_id == "123e4567-e89b-12d3-a456-426614174000"
        follow_up_provider_started.set()
        return ask.AskOutcome("answer", "marker", conversation_id)

    async def scenario() -> None:
        service = jobs.AskJobService(provider)
        fresh_job = service.start("fresh")
        await conversation_latched.wait()
        follow_up_job = service.start(
            "follow-up", conversation_id=conversation_id
        )
        await _wait_for_status_message(
            service,
            follow_up_job.ask_id,
            "waiting for the in-flight answer",
        )

        release_fresh_provider.set()
        await _wait_for_state(service, fresh_job.ask_id, "failed")
        await follow_up_provider_started.wait()
        await _wait_for_state(service, follow_up_job.ask_id, "succeeded")
        assert started_questions == ["fresh", "follow-up"]
        await service.aclose()

    asyncio.run(scenario())


def test_fresh_ask_without_conversation_id_has_no_ownership_side_effects() -> None:
    captured_conversation_ids: list[str | None] = []

    async def provider(
        question: str,
        *,
        callbacks: ask.AskCallbacks | None = None,
        conversation_id: str | None = None,
        timeout_seconds: float | None = None,
    ) -> ask.AskOutcome:
        del question, callbacks, timeout_seconds
        captured_conversation_ids.append(conversation_id)
        return ask.AskOutcome("answer", "marker", conversation_id)

    async def scenario() -> None:
        service = jobs.AskJobService(provider)
        fresh_job = service.start("fresh")
        completed_fresh_job = await _wait_for_state(
            service, fresh_job.ask_id, "succeeded"
        )
        assert completed_fresh_job.thread_ref is None

        explicit_job = service.start(
            "explicit", conversation_id="next-conversation"
        )
        await _wait_for_state(service, explicit_job.ask_id, "succeeded")
        assert captured_conversation_ids == [None, "next-conversation"]
        await service.aclose()

    asyncio.run(scenario())


def test_uuid_case_variants_share_conversation_ownership() -> None:
    conversation_id = "123e4567-e89b-12d3-a456-426614174000"
    first_provider_started = asyncio.Event()
    release_first_provider = asyncio.Event()
    second_provider_started = asyncio.Event()

    async def provider(
        question: str,
        *,
        callbacks: ask.AskCallbacks | None = None,
        conversation_id: str | None = None,
        timeout_seconds: float | None = None,
    ) -> ask.AskOutcome:
        del callbacks, timeout_seconds
        if question == "first":
            assert conversation_id == "123E4567-E89B-12D3-A456-426614174000"
            first_provider_started.set()
            await release_first_provider.wait()
        else:
            assert conversation_id == "123e4567-e89b-12d3-a456-426614174000"
            second_provider_started.set()
        return ask.AskOutcome("answer", "marker", conversation_id)

    async def scenario() -> None:
        service = jobs.AskJobService(provider)
        first_job = service.start("first", conversation_id=conversation_id.upper())
        await first_provider_started.wait()
        second_job = service.start("second", conversation_id=conversation_id)
        waiting_job = await _wait_for_status_message(
            service, second_job.ask_id, "waiting for the in-flight answer"
        )
        assert waiting_job.state == "queued"
        assert not second_provider_started.is_set()

        release_first_provider.set()
        await _wait_for_state(service, first_job.ask_id, "succeeded")
        await second_provider_started.wait()
        await _wait_for_state(service, second_job.ask_id, "succeeded")
        await service.aclose()

    asyncio.run(scenario())


def test_same_conversation_queued_ask_runs_in_submission_order() -> None:
    first_provider_started = asyncio.Event()
    release_first_provider = asyncio.Event()
    second_provider_started = asyncio.Event()
    release_second_provider = asyncio.Event()
    started_questions: list[str] = []

    async def provider(
        question: str,
        *,
        callbacks: ask.AskCallbacks | None = None,
        conversation_id: str | None = None,
        timeout_seconds: float | None = None,
    ) -> ask.AskOutcome:
        del callbacks, timeout_seconds
        assert conversation_id == "shared-conversation"
        started_questions.append(question)
        if question == "first":
            first_provider_started.set()
            await release_first_provider.wait()
        else:
            second_provider_started.set()
            await release_second_provider.wait()
        return ask.AskOutcome(f"answer: {question}", "marker", conversation_id)

    async def scenario() -> None:
        service = jobs.AskJobService(provider)
        first_job = service.start(
            "first", conversation_id="shared-conversation"
        )
        await first_provider_started.wait()

        second_job = service.start(
            "second", conversation_id="shared-conversation"
        )
        waiting_job = await _wait_for_status_message(
            service,
            second_job.ask_id,
            "waiting for the in-flight answer",
        )
        assert second_job.state == "queued"
        assert waiting_job.state == "queued"
        assert not second_provider_started.is_set()
        assert started_questions == ["first"]

        release_first_provider.set()
        await _wait_for_state(service, first_job.ask_id, "succeeded")
        await second_provider_started.wait()
        admitted_job = service.status(second_job.ask_id)
        assert admitted_job is not None
        assert admitted_job.state == "running"
        release_second_provider.set()
        await _wait_for_state(service, second_job.ask_id, "succeeded")
        assert started_questions == ["first", "second"]
        await service.aclose()

    asyncio.run(scenario())


def test_waiting_ask_runs_after_in_flight_ask_fails() -> None:
    first_provider_started = asyncio.Event()
    release_first_provider = asyncio.Event()
    second_provider_started = asyncio.Event()
    started_questions: list[str] = []

    async def provider(
        question: str,
        *,
        callbacks: ask.AskCallbacks | None = None,
        conversation_id: str | None = None,
        timeout_seconds: float | None = None,
    ) -> ask.AskOutcome:
        del callbacks, timeout_seconds
        assert conversation_id == "shared-conversation"
        started_questions.append(question)
        if question == "first":
            first_provider_started.set()
            await release_first_provider.wait()
            raise ask.GptProAskError("error", "provider failed")
        second_provider_started.set()
        return ask.AskOutcome("second answer", "marker", conversation_id)

    async def scenario() -> None:
        service = jobs.AskJobService(provider)
        first_job = service.start(
            "first", conversation_id="shared-conversation"
        )
        await first_provider_started.wait()
        second_job = service.start(
            "second", conversation_id="shared-conversation"
        )
        await _wait_for_status_message(
            service,
            second_job.ask_id,
            "waiting for the in-flight answer",
        )

        release_first_provider.set()
        await _wait_for_state(service, first_job.ask_id, "failed")
        await second_provider_started.wait()
        await _wait_for_state(service, second_job.ask_id, "succeeded")

        assert started_questions == ["first", "second"]
        await service.aclose()

    asyncio.run(scenario())


def test_different_conversation_asks_run_concurrently() -> None:
    both_providers_started = asyncio.Event()
    release_providers = asyncio.Event()
    started_conversations: set[str | None] = set()

    async def provider(
        question: str,
        *,
        callbacks: ask.AskCallbacks | None = None,
        conversation_id: str | None = None,
        timeout_seconds: float | None = None,
    ) -> ask.AskOutcome:
        del question, callbacks, timeout_seconds
        started_conversations.add(conversation_id)
        if len(started_conversations) == 2:
            both_providers_started.set()
        await release_providers.wait()
        return ask.AskOutcome("answer", "marker", conversation_id)

    async def scenario() -> None:
        service = jobs.AskJobService(provider)
        first_job = service.start("first", conversation_id="conversation-a")
        second_job = service.start("second", conversation_id="conversation-b")

        await both_providers_started.wait()
        assert started_conversations == {"conversation-a", "conversation-b"}

        release_providers.set()
        await _wait_for_state(service, first_job.ask_id, "succeeded")
        await _wait_for_state(service, second_job.ask_id, "succeeded")
        await service.aclose()

    asyncio.run(scenario())


def test_queue_ttl_expires_waiting_ask_and_preserves_thread_ref() -> None:
    conversation_id = "123e4567-e89b-12d3-a456-426614174000"
    first_provider_started = asyncio.Event()
    release_first_provider = asyncio.Event()
    provider_questions: list[str] = []

    async def provider(
        question: str,
        *,
        callbacks: ask.AskCallbacks | None = None,
        conversation_id: str | None = None,
        timeout_seconds: float | None = None,
    ) -> ask.AskOutcome:
        del callbacks, timeout_seconds
        assert conversation_id == "123e4567-e89b-12d3-a456-426614174000"
        provider_questions.append(question)
        if question == "first":
            first_provider_started.set()
            await release_first_provider.wait()
        return ask.AskOutcome("answer", "marker", conversation_id)

    async def scenario() -> None:
        service = jobs.AskJobService(
            provider,
            overall_timeout_seconds=30.0,
            queue_ttl_seconds=0.01,
        )
        first_job = service.start("first", conversation_id=conversation_id)
        await first_provider_started.wait()
        second_job = service.start("second", conversation_id=conversation_id)

        failed_job = await _wait_for_state(
            service, second_job.ask_id, "failed"
        )
        assert failed_job.failure == "expired"
        assert failed_job.error_message == (
            "the queue TTL expired while waiting for the in-flight ask "
            "on this conversation"
        )
        assert failed_job.thread_ref == conversation_id
        assert failed_job.status_message is None
        assert provider_questions == ["first"]

        release_first_provider.set()
        await _wait_for_state(service, first_job.ask_id, "succeeded")
        await service.aclose()

    asyncio.run(scenario())


def test_answer_watchdog_ignores_negative_duration_samples() -> None:
    watchdog = jobs.AnswerWatchdog(initial_budget_seconds=900.0)

    for _ in range(jobs.WATCHDOG_MIN_SAMPLES):
        watchdog.record(-1.0)

    assert watchdog.execution_budget_seconds() == 900.0


def test_successful_duration_samples_update_next_execution_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("GPTPRO_MIN_EXECUTION_BUDGET_SECONDS", raising=False)
    now = 0.0
    durations = [100.0, 200.0, 300.0, 400.0, 500.0, 0.0]
    captured_timeouts: list[float | None] = []

    async def provider(
        question: str,
        *,
        callbacks: ask.AskCallbacks | None = None,
        conversation_id: str | None = None,
        timeout_seconds: float | None = None,
    ) -> ask.AskOutcome:
        nonlocal now
        del question, callbacks, conversation_id
        captured_timeouts.append(timeout_seconds)
        now += durations[len(captured_timeouts) - 1]
        return ask.AskOutcome("answer", "marker", None)

    async def scenario() -> None:
        service = jobs.AskJobService(
            provider, overall_timeout_seconds=900.0, clock=lambda: now
        )
        for index in range(jobs.WATCHDOG_MIN_SAMPLES + 1):
            started_job = service.start(f"question {index}")
            await _wait_for_state(service, started_job.ask_id, "succeeded")
        await service.aclose()

    asyncio.run(scenario())

    assert captured_timeouts[: jobs.WATCHDOG_MIN_SAMPLES] == [
        900.0
    ] * jobs.WATCHDOG_MIN_SAMPLES
    assert captured_timeouts[-1] == pytest.approx(720.0)


@pytest.mark.parametrize(
    ("duration_seconds", "expected_budget_seconds"),
    [(10.0, 60.0), (700.0, 900.0)],
    ids=["minimum", "initial-maximum"],
)
def test_answer_watchdog_clamps_measured_budget(
    duration_seconds: float,
    expected_budget_seconds: float,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("GPTPRO_MIN_EXECUTION_BUDGET_SECONDS", raising=False)
    watchdog = jobs.AnswerWatchdog(initial_budget_seconds=900.0)

    for _ in range(jobs.WATCHDOG_MIN_SAMPLES):
        watchdog.record(duration_seconds)

    assert watchdog.execution_budget_seconds() == expected_budget_seconds


def test_answer_watchdog_environment_minimum_raises_measured_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GPTPRO_MIN_EXECUTION_BUDGET_SECONDS", "180")
    watchdog = jobs.AnswerWatchdog(initial_budget_seconds=900.0)

    for _ in range(jobs.WATCHDOG_MIN_SAMPLES):
        watchdog.record(10.0)

    assert watchdog.execution_budget_seconds() == 180.0


def test_answer_watchdog_invalid_environment_minimum_uses_default(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GPTPRO_MIN_EXECUTION_BUDGET_SECONDS", "invalid")
    watchdog = jobs.AnswerWatchdog(initial_budget_seconds=900.0)

    for _ in range(jobs.WATCHDOG_MIN_SAMPLES):
        watchdog.record(10.0)

    assert watchdog.execution_budget_seconds() == 60.0


def test_answer_watchdog_environment_minimum_is_capped_by_ceiling(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GPTPRO_MIN_EXECUTION_BUDGET_SECONDS", "600")
    watchdog = jobs.AnswerWatchdog(initial_budget_seconds=300.0)

    for _ in range(jobs.WATCHDOG_MIN_SAMPLES):
        watchdog.record(10.0)

    assert watchdog.execution_budget_seconds() == 300.0


def test_failed_job_does_not_update_answer_watchdog(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("GPTPRO_MIN_EXECUTION_BUDGET_SECONDS", raising=False)
    now = 0.0
    captured_timeouts: list[float | None] = []
    watchdog = jobs.AnswerWatchdog(initial_budget_seconds=900.0)
    for duration_seconds in [100.0, 200.0, 300.0, 400.0, 500.0]:
        watchdog.record(duration_seconds)

    async def provider(
        question: str,
        *,
        callbacks: ask.AskCallbacks | None = None,
        conversation_id: str | None = None,
        timeout_seconds: float | None = None,
    ) -> ask.AskOutcome:
        nonlocal now
        del callbacks, conversation_id
        captured_timeouts.append(timeout_seconds)
        if question == "failure":
            now += 2_000.0
            raise ask.GptProAskError("error", "provider failed")
        return ask.AskOutcome("answer", "marker", None)

    async def scenario() -> None:
        service = jobs.AskJobService(
            provider, watchdog=watchdog, clock=lambda: now
        )
        failed_job = service.start("failure")
        await _wait_for_state(service, failed_job.ask_id, "failed")
        successful_job = service.start("success")
        await _wait_for_state(service, successful_job.ask_id, "succeeded")
        await service.aclose()

    asyncio.run(scenario())

    assert captured_timeouts == pytest.approx([720.0, 720.0])


def test_injected_overall_timeout_caps_measured_watchdog_budget() -> None:
    now = 0.0
    captured_timeouts: list[float | None] = []

    async def provider(
        question: str,
        *,
        callbacks: ask.AskCallbacks | None = None,
        conversation_id: str | None = None,
        timeout_seconds: float | None = None,
    ) -> ask.AskOutcome:
        nonlocal now
        del question, callbacks, conversation_id
        captured_timeouts.append(timeout_seconds)
        now += 300.0
        return ask.AskOutcome("answer", "marker", None)

    async def scenario() -> None:
        service = jobs.AskJobService(
            provider, overall_timeout_seconds=300.0, clock=lambda: now
        )
        for index in range(jobs.WATCHDOG_MIN_SAMPLES + 1):
            started_job = service.start(f"question {index}")
            await _wait_for_state(service, started_job.ask_id, "succeeded")
        await service.aclose()

    asyncio.run(scenario())

    assert captured_timeouts == [300.0] * (jobs.WATCHDOG_MIN_SAMPLES + 1)


def test_service_uses_environment_overall_timeout_for_admission_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GPTPRO_OVERALL_TIMEOUT_SECONDS", "14400")
    captured_timeouts: list[float | None] = []

    async def provider(
        question: str,
        *,
        callbacks: ask.AskCallbacks | None = None,
        conversation_id: str | None = None,
        timeout_seconds: float | None = None,
    ) -> ask.AskOutcome:
        del question, callbacks, conversation_id
        captured_timeouts.append(timeout_seconds)
        return ask.AskOutcome("answer", "marker", None)

    async def scenario() -> None:
        service = jobs.AskJobService(provider, clock=lambda: 100.0)
        started_job = service.start("question")
        await _wait_for_state(service, started_job.ask_id, "succeeded")
        await service.aclose()

    asyncio.run(scenario())

    assert captured_timeouts == [14_400.0]


def test_waiting_ask_receives_full_execution_budget_at_admission() -> None:
    now = 100.0
    first_provider_started = asyncio.Event()
    release_first_provider = asyncio.Event()
    captured_timeouts: list[tuple[str, float | None]] = []

    async def provider(
        question: str,
        *,
        callbacks: ask.AskCallbacks | None = None,
        conversation_id: str | None = None,
        timeout_seconds: float | None = None,
    ) -> ask.AskOutcome:
        del callbacks
        assert conversation_id == "shared-conversation"
        captured_timeouts.append((question, timeout_seconds))
        if question == "first":
            first_provider_started.set()
            await release_first_provider.wait()
        return ask.AskOutcome("answer", "marker", conversation_id)

    async def scenario() -> None:
        nonlocal now
        service = jobs.AskJobService(
            provider,
            overall_timeout_seconds=12.5,
            queue_ttl_seconds=20.0,
            clock=lambda: now,
        )
        first_job = service.start(
            "first", conversation_id="shared-conversation"
        )
        await first_provider_started.wait()
        second_job = service.start(
            "second", conversation_id="shared-conversation"
        )
        await _wait_for_status_message(
            service,
            second_job.ask_id,
            "waiting for the in-flight answer",
        )

        now += 10.0
        release_first_provider.set()
        await _wait_for_state(service, first_job.ask_id, "succeeded")
        await _wait_for_state(service, second_job.ask_id, "succeeded")
        await service.aclose()

    asyncio.run(scenario())

    assert captured_timeouts == [("first", 12.5), ("second", 12.5)]


@pytest.mark.parametrize("should_fail", [False, True], ids=["success", "failure"])
def test_oversized_question_spills_to_temporary_attachment_and_cleans_up(
    monkeypatch: pytest.MonkeyPatch,
    should_fail: bool,
) -> None:
    monkeypatch.setattr(jobs_service, "QUESTION_SPILL_THRESHOLD_BYTES", 8)
    provider_started = asyncio.Event()
    release_provider = asyncio.Event()
    captured_questions: list[str] = []
    captured_attachment_paths: list[Sequence[str] | None] = []
    original_question = "price: €"

    async def provider(
        question: str,
        *,
        callbacks: ask.AskCallbacks | None = None,
        conversation_id: str | None = None,
        timeout_seconds: float | None = None,
        attachment_paths: Sequence[str] | None = None,
    ) -> ask.AskOutcome:
        del callbacks, conversation_id, timeout_seconds
        captured_questions.append(question)
        captured_attachment_paths.append(attachment_paths)
        provider_started.set()
        await release_provider.wait()
        if should_fail:
            raise RuntimeError("provider failed")
        return ask.AskOutcome("answer", "marker", None)

    async def scenario() -> None:
        service = jobs.AskJobService(provider)
        started_job = service.start(original_question)

        await provider_started.wait()
        attachment_paths = captured_attachment_paths[0]
        assert attachment_paths is not None
        assert len(attachment_paths) == 1
        spill_path = Path(attachment_paths[0])
        assert spill_path.name.startswith("gptpro-spill-")
        assert spill_path.suffix == ".txt"
        assert spill_path.exists()
        assert spill_path.read_text(encoding="utf-8") == original_question
        assert captured_questions == [
            "The full question text is attached as "
            f"{spill_path.name}; read the attachment and answer it."
        ]

        release_provider.set()
        expected_state: jobs.AskJobState = (
            "failed" if should_fail else "succeeded"
        )
        await _wait_for_state(service, started_job.ask_id, expected_state)
        assert not spill_path.exists()
        await service.aclose()

    asyncio.run(scenario())


def test_question_at_spill_threshold_is_sent_inline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(jobs_service, "QUESTION_SPILL_THRESHOLD_BYTES", 10)
    captured_questions: list[str] = []
    captured_attachment_paths: list[Sequence[str] | None] = []

    async def provider(
        question: str,
        *,
        callbacks: ask.AskCallbacks | None = None,
        conversation_id: str | None = None,
        timeout_seconds: float | None = None,
        attachment_paths: Sequence[str] | None = None,
    ) -> ask.AskOutcome:
        del callbacks, conversation_id, timeout_seconds
        captured_questions.append(question)
        captured_attachment_paths.append(attachment_paths)
        return ask.AskOutcome("answer", "marker", None)

    async def scenario() -> None:
        service = jobs.AskJobService(provider)
        question = "price: €"
        started_job = service.start(question)
        await _wait_for_state(service, started_job.ask_id, "succeeded")
        assert captured_questions == [question]
        assert captured_attachment_paths == [None]
        await service.aclose()

    asyncio.run(scenario())


def test_explicit_attachment_paths_are_passed_unchanged() -> None:
    captured_attachment_paths: list[Sequence[str] | None] = []

    async def provider(
        question: str,
        *,
        callbacks: ask.AskCallbacks | None = None,
        conversation_id: str | None = None,
        timeout_seconds: float | None = None,
        attachment_paths: Sequence[str] | None = None,
    ) -> ask.AskOutcome:
        del question, callbacks, conversation_id
        del timeout_seconds
        captured_attachment_paths.append(attachment_paths)
        return ask.AskOutcome("answer", "marker", None)

    async def scenario() -> None:
        service = jobs.AskJobService(provider)
        explicit_attachment_paths = ["notes.txt", "context.txt"]
        started_job = service.start(
            "question", attachment_paths=explicit_attachment_paths
        )
        await _wait_for_state(service, started_job.ask_id, "succeeded")
        assert captured_attachment_paths == [explicit_attachment_paths]
        assert captured_attachment_paths[0] is explicit_attachment_paths
        await service.aclose()

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "original_attachment_paths",
    [None, ["notes.txt", "context.txt"]],
    ids=["question-only", "user-attachments"],
)
def test_composer_rejection_resubmits_as_attachment(
    caplog: pytest.LogCaptureFixture,
    original_attachment_paths: list[str] | None,
) -> None:
    now = 100.0
    release_fallback = asyncio.Event()
    captured_questions: list[str] = []
    captured_callbacks: list[ask.AskCallbacks | None] = []
    captured_attachment_paths: list[Sequence[str] | None] = []
    captured_timeouts: list[float | None] = []
    original_question = "Review https://example.test/private-question; price: €"
    thread_ref = "123e4567-e89b-12d3-a456-426614174000"
    status_message = (
        "inline composer preparation failed; "
        "resubmitting it as an attachment"
    )

    async def provider(
        question: str,
        *,
        callbacks: ask.AskCallbacks | None = None,
        conversation_id: str | None = None,
        timeout_seconds: float | None = None,
        attachment_paths: Sequence[str] | None = None,
    ) -> ask.AskOutcome:
        nonlocal now
        captured_questions.append(question)
        captured_callbacks.append(callbacks)
        captured_attachment_paths.append(attachment_paths)
        captured_timeouts.append(timeout_seconds)
        assert conversation_id == thread_ref
        assert callbacks is not None
        assert callbacks.on_marker is not None
        assert callbacks.on_evidence is not None
        if len(captured_questions) == 1:
            callbacks.on_marker("marker-1")
            exc = ask.GptProAskError(
                "submit_failed", "the ChatGPT composer did not retain the prompt"
            )
            exc.evidence = ask.AskEvidence(
                failure_stage="composer", submission="not_attempted"
            )
            callbacks.on_evidence(exc.evidence)
            now += 7.5
            raise exc
        callbacks.on_marker("marker-2")
        callbacks.on_evidence(ask.AskEvidence(submission="confirmed"))
        await release_fallback.wait()
        return ask.AskOutcome("answer", "marker-2", conversation_id)

    async def scenario() -> None:
        nonlocal now
        service = jobs.AskJobService(
            provider, overall_timeout_seconds=120.0, clock=lambda: now
        )
        started = service.start(
            original_question,
            conversation_id=thread_ref,
            attachment_paths=original_attachment_paths,
        )
        caplog.clear()
        now = 102.5
        try:
            pending = await _wait_for_status_message(
                service, started.ask_id, status_message
            )
            assert pending.state == "running"
            assert pending.nonce_marker == "marker-2"
            assert pending.evidence.failure_stage is None
            assert pending.evidence.submission == "confirmed"
            assert service._conversation_owners[thread_ref].owner_ask_id == (
                started.ask_id
            )
            assert len(captured_questions) == 2
            assert captured_questions[0] == original_question
            assert captured_attachment_paths[0] is original_attachment_paths
            fallback_paths = captured_attachment_paths[1]
            assert fallback_paths is not None
            spill_path = Path(fallback_paths[0])
            assert fallback_paths == [
                str(spill_path), *(original_attachment_paths or ())
            ]
            assert spill_path.name.startswith("gptpro-spill-")
            assert spill_path.suffix == ".txt"
            assert spill_path.read_text(encoding="utf-8") == original_question
            assert captured_questions[1] == (
                "The full question text is attached as "
                f"{spill_path.name}; read the attachment and answer it."
            )
            assert captured_callbacks[1] is captured_callbacks[0]
            assert captured_timeouts == [120.0, 112.5]

            release_fallback.set()
            succeeded = await _wait_for_state(service, started.ask_id, "succeeded")
            assert succeeded.answer == "answer"
            assert succeeded.nonce_marker == "marker-2"
            (initial,) = succeeded.evidence.attempt_failures
            assert initial.attempt == "initial"
            assert initial.failure == "submit_failed"
            assert initial.nonce_marker == "marker-1"
            assert initial.evidence.failure_stage == "composer"
            assert initial.evidence.submission == "not_attempted"
            assert succeeded.evidence.failure_stage is None
            assert succeeded.evidence.submission == "confirmed"
            assert not spill_path.exists()
            warnings = [
                record for record in caplog.records
                if record.levelno == logging.WARNING
            ]
            assert len(warnings) == 1
            assert warnings[0].msg == (
                "gptpro ask %.8s inline composer preparation failed "
                "(%s); resubmitting it as an attachment"
            )
            assert warnings[0].args == (
                started.ask_id, "the ChatGPT composer did not retain the prompt"
            )
            assert original_question not in caplog.text
            assert "https://example.test/private-question" not in caplog.text
        finally:
            await service.aclose()

    caplog.set_level(logging.INFO, logger="claudex.gptpro.jobs")
    asyncio.run(scenario())


def test_form_binding_failure_does_not_spill_or_start_a_second_ask(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    provider_calls = 0
    attachment_paths_seen: list[Sequence[str] | None] = []
    spill_calls: list[Path] = []

    class ReplacedFormHandle:
        async def evaluate(self, expression: str, selector: str) -> bool:
            assert expression == ask.attachments.COMPOSER_FORM_CURRENT_JS
            assert selector == selectors.COMPOSER_SELECTOR
            return False

    def spill_question(
        question: str, attachment_paths: Sequence[str] | None,
    ) -> tuple[str, list[str], Path]:
        path = tmp_path / f"gptpro-spill-{len(spill_calls)}.txt"
        path.write_text(question, encoding="utf-8")
        spill_calls.append(path)
        return f"spill {path.name}", [str(path), *(attachment_paths or ())], path

    monkeypatch.setattr(jobs_service, "_spill_question", spill_question)

    async def provider(
        question: str,
        *,
        callbacks: ask.AskCallbacks | None = None,
        conversation_id: str | None = None,
        timeout_seconds: float | None = None,
        attachment_paths: Sequence[str] | None = None,
    ) -> ask.AskOutcome:
        nonlocal provider_calls
        provider_calls += 1
        attachment_paths_seen.append(attachment_paths)
        if provider_calls > 1:
            return ask.AskOutcome("unexpected fallback", "fallback-marker", conversation_id)
        execution = ask._AskExecution(
            object(), question, callbacks,
            conversation_id=conversation_id,
            timeout_seconds=timeout_seconds,
            attachment_paths=attachment_paths,
        )
        execution.stage = "composer"
        execution.composer_form_handle = ReplacedFormHandle()
        execution.composer_selector = selectors.COMPOSER_SELECTOR
        execution._record_evidence(
            failure_stage="composer",
            submission="not_attempted",
            upload_receipts=1,
            ready_attachments=1,
        )
        try:
            await execution._ensure_composer_form_current()
        except ask.GptProAskError as exc:
            exc.evidence = execution.evidence
            raise
        raise AssertionError("the replaced form unexpectedly remained current")

    async def scenario() -> None:
        service = jobs.AskJobService(provider)
        started = service.start("short inline question")
        try:
            job = None
            for _ in range(1_000):
                job = service.status(started.ask_id)
                if job is not None and job.state in ("failed", "succeeded"):
                    break
                await asyncio.sleep(0.001)
            assert job is not None
            assert job.state == "failed"
            assert job.failure == "error"
            assert job.evidence.failure_stage == "composer"
            assert job.evidence.submission == "not_attempted"
            assert provider_calls == 1
            assert attachment_paths_seen == [None]
            assert spill_calls == []
            assert not list(tmp_path.glob("gptpro-spill-*.txt"))
        finally:
            await service.aclose()

    asyncio.run(scenario())


def test_composer_rejection_fallback_is_attempted_only_once() -> None:
    captured_attachment_paths: list[Sequence[str] | None] = []
    original_question = "Review https://example.test/question"
    second_evidence = ask.AskEvidence(
        failure_stage="composer", submission="not_attempted",
        upload_receipts=1, ready_attachments=1,
    )

    async def provider(
        question: str,
        *,
        callbacks: ask.AskCallbacks | None = None,
        conversation_id: str | None = None,
        timeout_seconds: float | None = None,
        attachment_paths: Sequence[str] | None = None,
    ) -> ask.AskOutcome:
        del question, conversation_id, timeout_seconds
        captured_attachment_paths.append(attachment_paths)
        attempt = len(captured_attachment_paths)
        assert callbacks is not None
        assert callbacks.on_marker is not None
        assert callbacks.on_evidence is not None
        callbacks.on_marker(f"marker-{attempt}")
        exc = ask.GptProAskError(
            "submit_failed",
            "the ChatGPT composer did not retain the prompt"
            if attempt == 1 else "the ChatGPT composer rejected the stub too",
        )
        exc.evidence = (
            ask.AskEvidence(failure_stage="composer", submission="not_attempted")
            if attempt == 1 else second_evidence
        )
        callbacks.on_evidence(exc.evidence)
        if attachment_paths is not None:
            assert Path(attachment_paths[0]).read_text() == original_question
        raise exc

    async def scenario() -> None:
        service = jobs.AskJobService(provider)
        started = service.start(original_question)
        try:
            failed = await _wait_for_state(service, started.ask_id, "failed")
            assert len(captured_attachment_paths) == 2
            assert failed.failure == "submit_failed"
            assert failed.error_message == "the ChatGPT composer rejected the stub too"
            assert failed.nonce_marker == "marker-2"
            initial, fallback = failed.evidence.attempt_failures
            assert (initial.attempt, fallback.attempt) == ("initial", "fallback")
            assert initial.evidence.failure_stage == "composer"
            assert fallback.evidence == second_evidence
            assert failed.evidence.submission == second_evidence.submission
            fallback_paths = captured_attachment_paths[1]
            assert fallback_paths is not None
            assert len(fallback_paths) == 1
            assert not Path(fallback_paths[0]).exists()
        finally:
            await service.aclose()

    asyncio.run(scenario())


@pytest.mark.parametrize(
    ("failure", "evidence"),
    [
        ("submit_failed", ask.AskEvidence(failure_stage="submission")),
        ("submit_failed", ask.AskEvidence(
            failure_stage="composer", submission="uncertain"
        )),
        ("submit_failed", ask.AskEvidence(
            failure_stage="composer", submission="confirmed"
        )),
        ("submit_failed", None),
        ("navigation_failed", ask.AskEvidence(failure_stage="composer")),
    ],
    ids=["other-stage", "uncertain", "confirmed", "no-evidence", "other-failure"],
)
def test_composer_rejection_fallback_requires_unsubmitted_composer_evidence(
    failure: ask.FailureClassification,
    evidence: ask.AskEvidence | None,
) -> None:
    provider_calls = 0

    async def provider(
        question: str,
        *,
        callbacks: ask.AskCallbacks | None = None,
        conversation_id: str | None = None,
        timeout_seconds: float | None = None,
        attachment_paths: Sequence[str] | None = None,
    ) -> ask.AskOutcome:
        nonlocal provider_calls
        del question, callbacks, conversation_id, timeout_seconds, attachment_paths
        provider_calls += 1
        exc = ask.GptProAskError(failure, "the composer did not retain the prompt")
        exc.evidence = evidence
        raise exc

    async def scenario() -> None:
        service = jobs.AskJobService(provider)
        started = service.start("Review https://example.test/question")
        try:
            failed = await _wait_for_state(service, started.ask_id, "failed")
            assert provider_calls == 1
            assert failed.failure == failure
            assert failed.error_message == "the composer did not retain the prompt"
            if evidence is not None:
                (initial,) = failed.evidence.attempt_failures
                assert initial.attempt == "initial"
                assert initial.evidence == evidence
        finally:
            await service.aclose()

    asyncio.run(scenario())


def test_composer_rejection_does_not_resubmit_an_already_spilled_question(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(jobs_service, "QUESTION_SPILL_THRESHOLD_BYTES", 8)
    captured_attachment_paths: list[Sequence[str] | None] = []
    original_question = "price: €"

    async def provider(
        question: str,
        *,
        callbacks: ask.AskCallbacks | None = None,
        conversation_id: str | None = None,
        timeout_seconds: float | None = None,
        attachment_paths: Sequence[str] | None = None,
    ) -> ask.AskOutcome:
        del question, callbacks, conversation_id, timeout_seconds
        captured_attachment_paths.append(attachment_paths)
        exc = ask.GptProAskError(
            "submit_failed", "the ChatGPT composer did not retain the prompt"
        )
        exc.evidence = ask.AskEvidence(
            failure_stage="composer", submission="not_attempted"
        )
        raise exc

    async def scenario() -> None:
        service = jobs.AskJobService(provider)
        started = service.start(original_question)
        try:
            failed = await _wait_for_state(service, started.ask_id, "failed")
            assert len(captured_attachment_paths) == 1
            assert failed.failure == "submit_failed"
            paths = captured_attachment_paths[0]
            assert paths is not None
            assert len(paths) == 1
            assert not Path(paths[0]).exists()
        finally:
            await service.aclose()

    asyncio.run(scenario())


@pytest.mark.parametrize("elapsed_seconds", [120.0, 120.5])
def test_composer_rejection_does_not_resubmit_after_budget_exhaustion(
    elapsed_seconds: float,
) -> None:
    now = 100.0
    captured_timeouts: list[float | None] = []

    async def provider(
        question: str,
        *,
        callbacks: ask.AskCallbacks | None = None,
        conversation_id: str | None = None,
        timeout_seconds: float | None = None,
        attachment_paths: Sequence[str] | None = None,
    ) -> ask.AskOutcome:
        nonlocal now
        del question, callbacks, conversation_id, attachment_paths
        captured_timeouts.append(timeout_seconds)
        now += elapsed_seconds
        exc = ask.GptProAskError(
            "submit_failed", "the ChatGPT composer did not retain the prompt"
        )
        exc.evidence = ask.AskEvidence(
            failure_stage="composer", submission="not_attempted"
        )
        raise exc

    async def scenario() -> None:
        service = jobs.AskJobService(
            provider, overall_timeout_seconds=120.0, clock=lambda: now
        )
        started = service.start("Review https://example.test/question")
        try:
            failed = await _wait_for_state(service, started.ask_id, "failed")
            assert captured_timeouts == [120.0]
            assert failed.failure == "submit_failed"
            assert failed.evidence.failure_stage == "composer"
        finally:
            await service.aclose()

    asyncio.run(scenario())


def test_thread_registry_returns_bound_thread_and_none_for_unknown_session() -> None:
    registry = jobs.ThreadRegistry()

    assert registry.lookup("unknown-session") is None
    registry.bind("session", "thread")
    assert registry.lookup("session") == "thread"


@pytest.mark.parametrize(
    ("expiry_offset", "expected_thread"), [(-1, "thread"), (0, None), (1, None)]
)
def test_thread_registry_observes_exact_expiry(
    expiry_offset: int, expected_thread: str | None,
) -> None:
    now = [100.0]
    registry = jobs.ThreadRegistry(clock=lambda: now[0])
    registry.bind("session", "thread")

    now[0] += jobs.THREAD_BINDING_TTL_SECONDS + expiry_offset

    assert registry.lookup("session") == expected_thread
    assert ("session" in registry._bindings) == (expected_thread is not None)


def test_thread_registry_rebinding_refreshes_expiry() -> None:
    now = 100.0
    registry = jobs.ThreadRegistry(clock=lambda: now)
    registry.bind("session", "original-thread")

    now += jobs.THREAD_BINDING_TTL_SECONDS - 1
    assert registry.bind("session", "rebound-thread") is None
    now += 1
    assert registry.lookup("session") == "rebound-thread"
    assert set(registry._bindings) == {"session"}

    now += jobs.THREAD_BINDING_TTL_SECONDS - 2
    assert registry.lookup("session") == "rebound-thread"
    now += 1
    assert registry.lookup("session") is None
    assert registry._bindings == {}


@pytest.mark.parametrize("activity", ["bind", "lookup", "unknown-lookup"])
def test_thread_registry_reclaims_abandoned_bindings_on_activity(
    activity: str,
) -> None:
    now = 100.0
    registry = jobs.ThreadRegistry(clock=lambda: now)

    for batch_number in range(3):
        for session_number in range(4):
            assert registry.bind(
                f"abandoned-{batch_number}-{session_number}", "abandoned-thread"
            ) is None
        now += jobs.THREAD_BINDING_TTL_SECONDS - 1
        assert registry.bind("active-session", "active-thread") is None
        now += 1

        expected_sessions = {"active-session"}
        if activity == "bind":
            assert registry.bind("new-session", "new-thread") is None
            expected_sessions.add("new-session")
        elif activity == "lookup":
            assert registry.lookup("active-session") == "active-thread"
        else:
            assert registry.lookup("unknown-session") is None

        assert set(registry._bindings) == expected_sessions
        assert registry.lookup("active-session") == "active-thread"


@pytest.mark.parametrize(
    ("provider_error", "expected_failure", "expected_message"),
    [
        (
            ask.GptProAskError("timeout", "deadline expired"),
            "timeout",
            "deadline expired",
        ),
        (RuntimeError("browser crashed"), "error", "RuntimeError: browser crashed"),
    ],
)
def test_provider_failure_transitions_job_to_failed(
    provider_error: Exception,
    expected_failure: str,
    expected_message: str,
) -> None:
    async def provider(
        question: str,
        *,
        callbacks: ask.AskCallbacks | None = None,
        conversation_id: str | None = None,
        timeout_seconds: float | None = None,
    ) -> ask.AskOutcome:
        del conversation_id, timeout_seconds
        del question
        assert callbacks is not None
        assert callbacks.on_status is not None
        callbacks.on_status("waiting for answer")
        raise provider_error

    async def scenario() -> None:
        service = jobs.AskJobService(provider)
        started_job = service.start("question")
        failed_job = await _wait_for_state(service, started_job.ask_id, "failed")

        assert failed_job.failure == expected_failure
        assert failed_job.error_message == expected_message
        assert failed_job.status_message is None
        assert failed_job.finished_at is not None
        await service.aclose()

    asyncio.run(scenario())


@pytest.mark.parametrize("state", ["queued", "running", "detached"])
def test_has_active_jobs_returns_true_for_active_states(
    state: jobs.AskJobState,
) -> None:
    async def provider(
        question: str,
        *,
        callbacks: ask.AskCallbacks | None = None,
        conversation_id: str | None = None,
        timeout_seconds: float | None = None,
        attachment_paths: Sequence[str] | None = None,
    ) -> ask.AskOutcome:
        del callbacks, conversation_id, timeout_seconds, attachment_paths
        raise AssertionError(f"unexpected provider call: {question}")

    service = jobs.AskJobService(provider)
    service._jobs["ask-id"] = jobs.AskJob(
        ask_id="ask-id",
        state=state,
        answer=None,
        failure=None,
        error_message=None,
        status_message=None,
        nonce_marker=None,
        thread_ref=None,
        created_at=1.0,
        finished_at=None,
    )

    assert service.has_active_jobs() is True


@pytest.mark.parametrize("state", [None, "succeeded", "failed"])
def test_has_active_jobs_returns_false_without_active_states(
    state: jobs.AskJobState | None,
) -> None:
    async def provider(
        question: str,
        *,
        callbacks: ask.AskCallbacks | None = None,
        conversation_id: str | None = None,
        timeout_seconds: float | None = None,
        attachment_paths: Sequence[str] | None = None,
    ) -> ask.AskOutcome:
        del callbacks, conversation_id, timeout_seconds, attachment_paths
        raise AssertionError(f"unexpected provider call: {question}")

    service = jobs.AskJobService(provider)
    if state is not None:
        service._jobs["ask-id"] = jobs.AskJob(
            ask_id="ask-id",
            state=state,
            answer=None,
            failure=None,
            error_message=None,
            status_message=None,
            nonce_marker=None,
            thread_ref=None,
            created_at=1.0,
            finished_at=2.0,
        )

    assert service.has_active_jobs() is False


def test_unknown_ask_id_has_no_status_or_result() -> None:
    async def provider(
        question: str,
        *,
        callbacks: ask.AskCallbacks | None = None,
        conversation_id: str | None = None,
        timeout_seconds: float | None = None,
    ) -> ask.AskOutcome:
        del conversation_id, timeout_seconds
        del question, callbacks
        return ask.AskOutcome("answer", "marker", None)

    async def scenario() -> None:
        service = jobs.AskJobService(provider)
        assert service.status("unknown") is None
        assert service.result("unknown") is None
        await service.aclose()

    asyncio.run(scenario())


def test_sweeper_removes_expired_finished_jobs_but_keeps_running_jobs(
    caplog: pytest.LogCaptureFixture,
) -> None:
    running_provider_started = asyncio.Event()

    async def provider(
        question: str,
        *,
        callbacks: ask.AskCallbacks | None = None,
        conversation_id: str | None = None,
        timeout_seconds: float | None = None,
    ) -> ask.AskOutcome:
        del conversation_id, timeout_seconds
        del callbacks
        if question == "running":
            running_provider_started.set()
            await asyncio.Event().wait()
        return ask.AskOutcome("answer", "marker", None)

    async def scenario() -> None:
        service = jobs.AskJobService(
            provider,
            retention_seconds=0.01,
            sweep_interval_seconds=0.005,
        )
        finished_job = service.start("finished")
        running_job = service.start("running")

        await running_provider_started.wait()
        await _wait_for_state(service, finished_job.ask_id, "succeeded")
        await _wait_until_missing(service, finished_job.ask_id)

        retained_job = service.status(running_job.ask_id)
        assert retained_job is not None
        assert retained_job.state == "running"
        await service.aclose()

    caplog.set_level(logging.DEBUG, logger="claudex.gptpro.jobs")
    asyncio.run(scenario())

    swept_messages = [
        message for message in caplog.messages if " record swept " in message
    ]
    assert len(swept_messages) == 1
    assert "state=succeeded" in swept_messages[0]


def test_aclose_marks_job_cancelled_before_it_starts() -> None:
    async def provider(question: str, **_options: object) -> ask.AskOutcome:
        raise AssertionError(f"unexpected provider call: {question}")

    async def scenario() -> None:
        service = jobs.AskJobService(provider)
        started_job = service.start("question")
        await service.aclose()

        cancelled_job = service.status(started_job.ask_id)
        assert cancelled_job is not None
        assert cancelled_job.state == "failed"
        assert cancelled_job.failure == "cancelled"
        assert cancelled_job.error_message == "the ask was cancelled"
        assert cancelled_job.finished_at is not None
        assert not service.has_active_jobs()

    asyncio.run(scenario())


def test_aclose_cancels_queued_and_running_jobs_as_terminal() -> None:
    conversation_id = "shared-conversation"
    provider_started = asyncio.Event()

    async def provider(
        question: str,
        *,
        callbacks: ask.AskCallbacks | None = None,
        conversation_id: str | None = None,
        timeout_seconds: float | None = None,
    ) -> ask.AskOutcome:
        del callbacks, conversation_id, timeout_seconds
        assert question == "first"
        provider_started.set()
        await asyncio.Event().wait()
        raise AssertionError("unreachable")

    async def scenario() -> None:
        service = jobs.AskJobService(provider)
        first_job = service.start("first", conversation_id=conversation_id)
        await provider_started.wait()
        second_job = service.start("second", conversation_id=conversation_id)
        await _wait_for_status_message(
            service, second_job.ask_id, "waiting for the in-flight answer"
        )

        await service.aclose()
        for ask_id in (first_job.ask_id, second_job.ask_id):
            cancelled_job = service.status(ask_id)
            assert cancelled_job is not None
            assert cancelled_job.state == "failed"
            assert cancelled_job.failure == "cancelled"
            assert cancelled_job.thread_ref == conversation_id
            assert cancelled_job.status_message is None
            assert cancelled_job.finished_at is not None
        assert not service.has_active_jobs()
        assert not service._conversation_owners

    asyncio.run(scenario())


def test_aclose_cancels_running_job_and_sweeper_and_is_idempotent() -> None:
    provider_started = asyncio.Event()
    provider_cancelled = asyncio.Event()
    sweeper_started = asyncio.Event()
    sweeper_cancelled = asyncio.Event()

    async def provider(
        question: str,
        *,
        callbacks: ask.AskCallbacks | None = None,
        conversation_id: str | None = None,
        timeout_seconds: float | None = None,
    ) -> ask.AskOutcome:
        del conversation_id, timeout_seconds
        del question, callbacks
        provider_started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            provider_cancelled.set()
            raise
        raise AssertionError("unreachable")

    async def sleep(seconds: float) -> None:
        assert seconds == 300.0
        sweeper_started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            sweeper_cancelled.set()
            raise

    async def scenario() -> None:
        service = jobs.AskJobService(provider, sleep=sleep)
        started_job = service.start("question")
        await provider_started.wait()
        await sweeper_started.wait()

        await service.aclose()
        assert provider_cancelled.is_set()
        assert sweeper_cancelled.is_set()
        cancelled_job = service.status(started_job.ask_id)
        assert cancelled_job is not None
        assert cancelled_job.state == "failed"
        assert cancelled_job.failure == "cancelled"
        assert cancelled_job.finished_at is not None
        assert cancelled_job.status_message is None
        assert not service.has_active_jobs()
        await service.aclose()

    asyncio.run(scenario())


def test_failed_job_preserves_independent_evidence_and_original_stage() -> None:
    conversation_id = "123e4567-e89b-12d3-a456-426614174000"
    marker = "[gptpro-transport-nonce:job-failure]"

    async def provider(
        question: str, *, callbacks: ask.AskCallbacks | None = None,
        conversation_id: str | None = None, timeout_seconds: float | None = None,
    ) -> ask.AskOutcome:
        del question, conversation_id, timeout_seconds
        assert callbacks is not None
        assert callbacks.on_marker is not None
        assert callbacks.on_conversation_id is not None
        callbacks.on_marker(marker)
        callbacks.on_conversation_id(conversation_id_value)
        raise ask.GptProAskError("echo_timeout", "echo was not visible")

    conversation_id_value = conversation_id

    async def scenario() -> None:
        service = jobs.AskJobService(provider)
        started = service.start("question")
        failed = await _wait_for_state(service, started.ask_id, "failed")
        assert failed.thread_ref == conversation_id
        assert failed.nonce_marker == marker
        assert failed.failure == "echo_timeout"
        assert failed.evidence.submission != "not_attempted"
        assert failed.evidence.failure_stage == "echo"
        assert failed.evidence.raw_extracted is False
        await service.aclose()

    asyncio.run(scenario())


def test_later_partial_evidence_does_not_erase_observed_facts() -> None:
    thread = "123e4567-e89b-12d3-a456-426614174000"
    marker = "[gptpro-transport-nonce:retained]"

    async def provider(
        question: str, *, callbacks: ask.AskCallbacks | None = None,
        **_kwargs: object,
    ) -> ask.AskOutcome:
        del question
        assert callbacks is not None
        assert callbacks.on_conversation_id is not None
        assert callbacks.on_evidence is not None
        callbacks.on_conversation_id(thread)
        callbacks.on_evidence(ask.AskEvidence(
            submission="confirmed", conversation_id=thread,
            upload_receipts=1, ready_attachments=1,
            generation_observed=True, answer_seen=True, raw_extracted=True,
        ))
        callbacks.on_evidence(ask.AskEvidence())
        raise ask.GptProAskError("error", "later observation failed")

    async def scenario() -> None:
        service = jobs.AskJobService(provider)
        started = service.start("question")
        failed = await _wait_for_state(service, started.ask_id, "failed")
        assert failed.evidence.conversation_id == thread
        assert failed.evidence.submission == "confirmed"
        assert failed.evidence.upload_receipts == 1
        assert failed.evidence.ready_attachments == 1
        assert failed.evidence.generation_observed is True
        assert failed.evidence.answer_seen is True
        assert failed.evidence.raw_extracted is True
        await service.aclose()

    asyncio.run(scenario())


def test_read_only_recovery_keeps_failed_ask_and_conversation_ownership() -> None:
    thread = "123e4567-e89b-12d3-a456-426614174000"
    marker = "[gptpro-transport-nonce:failed-job]"
    release_recovery = asyncio.Event()
    recovery_started = asyncio.Event()
    submitted_questions: list[str] = []
    recovery_calls: list[tuple[str, str]] = []

    async def provider(
        question: str, *, callbacks: ask.AskCallbacks | None = None,
        conversation_id: str | None = None, timeout_seconds: float | None = None,
    ) -> ask.AskOutcome:
        del timeout_seconds
        submitted_questions.append(question)
        if question == "original":
            assert callbacks is not None
            assert callbacks.on_marker is not None
            callbacks.on_marker(marker)
            raise ask.GptProAskError("echo_timeout", "echo lost")
        return ask.AskOutcome("follow-up answer", "follow-up-marker", conversation_id)

    async def recover(conversation_id: str, nonce: str) -> ask.AskOutcome:
        recovery_calls.append((conversation_id, nonce))
        recovery_started.set()
        await release_recovery.wait()
        return ask.AskOutcome("original answer", nonce, conversation_id)

    async def scenario() -> None:
        service = jobs.AskJobService(provider, recover=recover)
        original = service.start("original", conversation_id=thread)
        failed = await _wait_for_state(service, original.ask_id, "failed")
        recovered = service.start_recovery(ask_id=original.ask_id)
        await recovery_started.wait()
        assert (await _wait_for_state(service, recovered.ask_id, "detached")).source_ask_id == original.ask_id
        followup = service.start("follow-up", conversation_id=thread)
        waiting = await _wait_for_status_message(
            service, followup.ask_id, "waiting for the in-flight answer",
        )
        assert waiting.state == "queued"
        assert not release_recovery.is_set()
        assert submitted_questions == ["original"]
        with pytest.raises(ValueError, match="already pending"):
            service.start_recovery(ask_id=original.ask_id)
        release_recovery.set()
        settled = await _wait_for_state(service, recovered.ask_id, "succeeded")
        await _wait_for_state(service, followup.ask_id, "succeeded")
        assert settled.answer == "original answer"
        assert settled.evidence.failure_stage == "echo"
        assert settled.evidence.recovery == "recovered"
        assert settled.evidence.submission == "confirmed"
        assert service.status(original.ask_id) == failed
        assert recovery_calls == [(thread, marker)]
        assert submitted_questions == ["original", "follow-up"]
        await service.aclose()

    asyncio.run(scenario())


def test_explicit_recovery_after_restart_requires_no_original_prompt() -> None:
    thread = "123e4567-e89b-12d3-a456-426614174000"
    marker = "[gptpro-transport-nonce:saved]"
    submitted: list[str] = []

    async def provider(question: str, **_kwargs: object) -> ask.AskOutcome:
        submitted.append(question)
        raise AssertionError("recovery must not invoke provider ask")

    async def recover(conversation_id: str, nonce: str) -> ask.AskOutcome:
        assert (conversation_id, nonce) == (thread, marker)
        return ask.AskOutcome("saved raw answer", nonce, conversation_id)

    async def scenario() -> None:
        service = jobs.AskJobService(provider, recover=recover)
        started = service.start_recovery(conversation_id=thread, marker=marker)
        succeeded = await _wait_for_state(service, started.ask_id, "succeeded")
        assert succeeded.answer == "saved raw answer"
        assert succeeded.source_ask_id is None
        assert submitted == []
        await service.aclose()

    asyncio.run(scenario())


def test_read_only_recovery_rejects_mismatched_or_empty_answer() -> None:
    thread = "123e4567-e89b-12d3-a456-426614174000"
    marker = "[gptpro-transport-nonce:expected]"

    async def provider(question: str, **_kwargs: object) -> ask.AskOutcome:
        raise AssertionError(f"should not submit {question}")

    async def scenario(text: str, returned_marker: str) -> None:
        async def recover(conversation_id: str, nonce: str) -> ask.AskOutcome:
            return ask.AskOutcome(text, returned_marker, conversation_id)

        service = jobs.AskJobService(provider, recover=recover)
        started = service.start_recovery(conversation_id=thread, marker=marker)
        failed = await _wait_for_state(service, started.ask_id, "failed")
        assert failed.answer is None
        assert failed.evidence.raw_extracted is False
        await service.aclose()

    asyncio.run(scenario("", marker))
    asyncio.run(scenario("other turn answer", "[gptpro-transport-nonce:other]"))


def test_recovery_queue_expiry_keeps_original_turn_identifiers() -> None:
    thread = "123e4567-e89b-12d3-a456-426614174000"
    marker = "[gptpro-transport-nonce:queue-expired]"
    release_owner = asyncio.Event()
    recovery_calls = 0

    async def provider(
        question: str, *, callbacks: ask.AskCallbacks | None = None,
        conversation_id: str | None = None, **_kwargs: object,
    ) -> ask.AskOutcome:
        if question == "original":
            assert callbacks is not None and callbacks.on_marker is not None
            callbacks.on_marker(marker)
            raise ask.GptProAskError("echo_timeout", "original echo lost")
        await release_owner.wait()
        return ask.AskOutcome("owner done", "owner-marker", conversation_id)

    async def recover(conversation_id: str, nonce: str) -> ask.AskOutcome:
        nonlocal recovery_calls
        recovery_calls += 1
        raise AssertionError((conversation_id, nonce))

    async def scenario() -> None:
        service = jobs.AskJobService(
            provider, recover=recover, queue_ttl_seconds=0,
        )
        original = service.start("original", conversation_id=thread)
        original_failure = await _wait_for_state(service, original.ask_id, "failed")
        owner = service.start("owner", conversation_id=thread)
        await _wait_for_state(service, owner.ask_id, "running")
        recovery = service.start_recovery(ask_id=original.ask_id)
        expired = await _wait_for_state(service, recovery.ask_id, "failed")
        assert expired.failure == "expired"
        assert expired.evidence.failure_stage == "queue"
        assert expired.evidence.recovery == "unavailable"
        assert (expired.thread_ref, expired.nonce_marker) == (thread, marker)
        assert service.status(original.ask_id) == original_failure
        assert recovery_calls == 0
        release_owner.set()
        await _wait_for_state(service, owner.ask_id, "succeeded")
        await service.aclose()

    asyncio.run(scenario())


def test_explicit_recovery_failure_preserves_actionable_diagnostics() -> None:
    thread = "123e4567-e89b-12d3-a456-426614174000"
    marker = "[gptpro-transport-nonce:diagnostic]"

    async def provider(question: str, **_kwargs: object) -> ask.AskOutcome:
        raise AssertionError(f"must not submit {question}")

    async def scenario(error: Exception, expected_recovery: str) -> None:
        async def recover(conversation_id: str, nonce: str) -> ask.AskOutcome:
            raise error

        service = jobs.AskJobService(provider, recover=recover)
        started = service.start_recovery(conversation_id=thread, marker=marker)
        failed = await _wait_for_state(service, started.ask_id, "failed")
        assert failed.error_message
        assert failed.evidence.failure_stage == "recovery"
        assert failed.evidence.recovery == expected_recovery
        assert failed.evidence.recovery_failure
        assert failed.evidence.recovery_detail
        assert failed.thread_ref == thread
        assert failed.nonce_marker == marker
        await service.aclose()

    asyncio.run(scenario(TimeoutError(), "exhausted"))
    disabled = ask.GptProAskError("error", "answer recovery is disabled")
    disabled.evidence = ask.AskEvidence(
        recovery="unavailable", recovery_failure="disabled",
        recovery_detail="answer recovery is disabled",
    )
    asyncio.run(scenario(disabled, "unavailable"))
    asyncio.run(scenario(ask.GptProSessionExpiredError(), "unavailable"))


def test_recovery_rejects_pending_ask_and_contradictory_identifiers() -> None:
    thread = "123e4567-e89b-12d3-a456-426614174000"
    marker = "[gptpro-transport-nonce:saved]"

    async def provider(question: str, **_kwargs: object) -> ask.AskOutcome:
        await asyncio.Event().wait()
        raise AssertionError(question)

    async def recover(conversation_id: str, nonce: str) -> ask.AskOutcome:
        raise AssertionError((conversation_id, nonce))

    async def scenario() -> None:
        service = jobs.AskJobService(provider, recover=recover)
        pending = service.start("pending", conversation_id=thread)
        await _wait_for_state(service, pending.ask_id, "running")
        with pytest.raises(ValueError, match="only a failed ask"):
            service.start_recovery(ask_id=pending.ask_id)
        with pytest.raises(ValueError, match="not both"):
            service.start_recovery(ask_id=pending.ask_id, marker=marker)
        with pytest.raises(ValueError, match="nonce_marker"):
            service.start_recovery(conversation_id=thread)
        with pytest.raises(ValueError, match="unknown or expired"):
            service.start_recovery(ask_id="lost-record")
        await service.aclose()

    asyncio.run(scenario())


def _outcome_with_files(
    text: str, marker: str, conversation_id: str | None
) -> object:
    from types import SimpleNamespace

    return SimpleNamespace(
        text=text,
        marker=marker,
        conversation_id=conversation_id,
        files=("saved-descriptor", "failed-descriptor"),
        files_complete=False,
    )


def test_successful_job_retains_generated_files_and_completeness() -> None:
    thread = "123e4567-e89b-12d3-a456-426614174000"

    async def provider(question: str, **_kwargs: object) -> ask.AskOutcome:
        del question
        return _outcome_with_files("answer", "[gptpro-transport-nonce:f]", thread)

    async def scenario() -> None:
        service = jobs.AskJobService(provider)
        started = service.start("question")
        assert getattr(started, "files", None) == ()
        assert getattr(started, "files_complete", None) is True
        succeeded = await _wait_for_state(service, started.ask_id, "succeeded")
        assert succeeded.answer == "answer"
        assert getattr(succeeded, "files", None) == (
            "saved-descriptor", "failed-descriptor",
        )
        assert getattr(succeeded, "files_complete", None) is False
        await service.aclose()

    asyncio.run(scenario())


def test_explicit_recovery_retains_generated_files_and_completeness() -> None:
    thread = "123e4567-e89b-12d3-a456-426614174000"
    marker = "[gptpro-transport-nonce:saved-files]"

    async def provider(question: str, **_kwargs: object) -> ask.AskOutcome:
        raise AssertionError("recovery must not invoke provider ask")

    async def recover(conversation_id: str, nonce: str) -> ask.AskOutcome:
        return _outcome_with_files("recovered", nonce, conversation_id)

    async def scenario() -> None:
        service = jobs.AskJobService(provider, recover=recover)
        started = service.start_recovery(conversation_id=thread, marker=marker)
        succeeded = await _wait_for_state(service, started.ask_id, "succeeded")
        assert succeeded.answer == "recovered"
        assert getattr(succeeded, "files", None) == (
            "saved-descriptor", "failed-descriptor",
        )
        assert getattr(succeeded, "files_complete", None) is False
        await service.aclose()

    asyncio.run(scenario())


def test_partial_evidence_preserves_latest_attachment_diagnostics() -> None:
    first = ask.attachments.AttachmentDiagnostics(phase="dispatch")
    final = ask.attachments.AttachmentDiagnostics(phase="settlement", outcome="timeout")

    async def provider(_question: str, *, callbacks: ask.AskCallbacks, **_kwargs: object) -> ask.AskOutcome:
        callbacks.on_evidence(ask.AskEvidence(attachment_diagnostics=first))
        callbacks.on_evidence(ask.AskEvidence(attachment_diagnostics=final))
        callbacks.on_evidence(ask.AskEvidence())
        failure = ask.GptProAskError("error", "attachment timeout")
        failure.evidence = ask.AskEvidence(failure_stage="attachments")
        raise failure

    async def scenario() -> None:
        service = jobs.AskJobService(provider)
        started = service.start("synthetic")
        failed = await _wait_for_state(service, started.ask_id, "failed")
        assert failed.evidence.attachment_diagnostics == final
        assert service.status(started.ask_id).evidence.attachment_diagnostics == final
        assert service.result(started.ask_id).evidence.attachment_diagnostics == final
        assert failed.evidence.submission == "not_attempted"
        await service.aclose()

    asyncio.run(scenario())


@pytest.mark.parametrize("conversation_id", [None, "123e4567-e89b-12d3-a456-426614174000"])
@pytest.mark.parametrize("fallback", ["before_nonce", "attachment", "uncertain", "confirmed", "unexpected"])
def test_fallback_failure_retains_both_attempts_without_changing_certainty(
    conversation_id: str | None, fallback: str,
) -> None:
    from dataclasses import asdict
    import json

    calls = 0
    diagnostic = ask.ComposerDiagnostics("readback_failed")
    initial_attachment_diagnostic = ask.attachments.AttachmentDiagnostics(phase="dispatch")
    attachment_diagnostic = ask.attachments.AttachmentDiagnostics(phase="settlement", outcome="timeout")
    captured_conversations: list[str | None] = []
    expected_submission = fallback if fallback in ("uncertain", "confirmed") else "not_attempted"
    actual_conversation = conversation_id or "aaaaaaaa-bbbb-4ccc-8ddd-eeeeeeeeeeee"

    async def provider(_question: str, *, callbacks: ask.AskCallbacks, conversation_id: str | None = None, **_kwargs: object) -> ask.AskOutcome:
        nonlocal calls
        calls += 1
        captured_conversations.append(conversation_id)
        if calls == 1:
            callbacks.on_marker("initial-marker")
            failure = ask.GptProAskError("submit_failed", "initial private error text")
            failure.evidence = ask.AskEvidence(
                failure_stage="composer", composer_diagnostics=diagnostic,
                upload_receipts=2, ready_attachments=2,
                attachment_diagnostics=initial_attachment_diagnostic,
            )
            # Exception evidence must survive even without an evidence callback.
            raise failure
        if fallback not in ("before_nonce", "unexpected"):
            callbacks.on_marker("fallback-marker")
            callbacks.on_conversation_id(actual_conversation)
        if fallback == "unexpected":
            raise RuntimeError("unexpected private error text")
        failure = ask.GptProAskError("error", "fallback private error text")
        failure.evidence = ask.AskEvidence(
            failure_stage="attachments" if fallback == "attachment" else "submission",
            submission=expected_submission,
            upload_receipts=1 if fallback == "attachment" else None,
            ready_attachments=0 if fallback == "attachment" else None,
            attachment_diagnostics=attachment_diagnostic if fallback == "attachment" else None,
        )
        callbacks.on_evidence(failure.evidence)
        callbacks.on_evidence(ask.AskEvidence())
        raise failure

    async def scenario() -> None:
        service = jobs.AskJobService(provider)
        started = service.start("synthetic question", conversation_id=conversation_id)
        try:
            failed = await _wait_for_state(service, started.ask_id, "failed")
            assert calls == 2
            assert captured_conversations == [conversation_id, conversation_id]
            assert failed.failure == "error"
            assert failed.error_message == (
                "RuntimeError: unexpected private error text" if fallback == "unexpected"
                else "fallback private error text"
            )
            expected_marker = None if fallback in ("before_nonce", "unexpected") else "fallback-marker"
            expected_conversation = conversation_id if expected_marker is None else actual_conversation
            assert failed.nonce_marker == expected_marker
            assert failed.thread_ref == expected_conversation
            assert failed.evidence.submission == expected_submission
            initial, final = failed.evidence.attempt_failures
            assert (initial.attempt, final.attempt) == ("initial", "fallback")
            assert initial.failure == "submit_failed"
            assert initial.nonce_marker == "initial-marker"
            assert initial.evidence.failure_stage == "composer"
            assert initial.evidence.composer_diagnostics == diagnostic
            assert initial.evidence.attachment_diagnostics == initial_attachment_diagnostic
            assert initial.evidence.upload_receipts == initial.evidence.ready_attachments == 2
            assert initial.evidence.submission == "not_attempted"
            assert initial.evidence.conversation_id == conversation_id
            assert final.failure == "error"
            assert final.nonce_marker == expected_marker
            assert final.evidence.conversation_id == expected_conversation
            assert final.evidence.submission == expected_submission
            assert final.evidence.composer_diagnostics is None
            assert final.evidence.upload_receipts == (1 if fallback == "attachment" else None)
            assert final.evidence.ready_attachments == (0 if fallback == "attachment" else None)
            assert final.evidence.failure_stage == (
                "attachments" if fallback == "attachment" else
                "provider" if fallback == "unexpected" else "submission"
            )
            assert final.evidence.attachment_diagnostics == (
                attachment_diagnostic if fallback == "attachment" else None
            )
            assert initial.evidence.attempt_failures == final.evidence.attempt_failures == ()
            serialized = json.dumps(asdict(failed.evidence))
            assert "private error text" not in serialized
            assert service.status(started.ask_id).evidence == failed.evidence
            assert service.result(started.ask_id).evidence == failed.evidence
        finally:
            await service.aclose()

    asyncio.run(scenario())
