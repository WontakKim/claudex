"""Tests for the custom OpenAI-compatible Responses client."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from dataclasses import replace
from typing import Any

import httpx
import pytest

from claudex.config import OpenAICompatibleProvider
from claudex.providers.openai_compatible_client import (
    OpenAICompatibleClient,
    OpenAICompatibleUpstreamError,
)

_PROVIDER_NAME = "wrtn"
_BASE_URL = "https://model.example/api/v1"
_API_KEY = "sk-custom-secret"


def _provider() -> OpenAICompatibleProvider:
    return OpenAICompatibleProvider(
        wire_api="responses",
        base_url=_BASE_URL,
        api_key=_API_KEY,
    )


def _sse(events: list[dict[str, Any]]) -> bytes:
    chunks = b"".join(f"data: {json.dumps(event)}\n\n".encode() for event in events)
    return b": keep-alive\n\n" + chunks + b"data: [DONE]\n\n"


class _TrackedSSEByteStream(httpx.AsyncByteStream):
    """Yield SSE chunks, optionally block afterward, and record closure."""

    def __init__(self, chunks: list[bytes], *, should_hang: bool = False) -> None:
        self._chunks = chunks
        self._should_hang = should_hang
        self.wait_started = asyncio.Event()
        self.is_closed = False

    async def __aiter__(self) -> AsyncIterator[bytes]:
        for chunk in self._chunks:
            yield chunk
        if self._should_hang:
            self.wait_started.set()
            await asyncio.Event().wait()

    async def aclose(self) -> None:
        self.is_closed = True


async def _collect(
    client: OpenAICompatibleClient, payload: dict[str, Any]
) -> list[dict[str, Any]]:
    return [event async for event in client.stream_responses(payload, "session-1")]


@pytest.mark.parametrize("api_key", [_API_KEY, ""])
def test_stream_responses_posts_to_prefixed_url_and_parses_function_call_events(
    api_key: str,
) -> None:
    captured: list[httpx.Request] = []
    upstream_events = [
        {"type": "response.created", "response": {"id": "response-1"}},
        {
            "type": "response.output_item.added",
            "output_index": 0,
            "item": {
                "id": "function-1",
                "type": "function_call",
                "call_id": "call-1",
                "name": "lookup_weather",
                "arguments": "",
            },
        },
        {
            "type": "response.function_call_arguments.delta",
            "item_id": "function-1",
            "delta": '{"city":"Seoul"}',
        },
        {
            "type": "response.function_call_arguments.done",
            "item_id": "function-1",
            "arguments": '{"city":"Seoul"}',
        },
    ]

    async def handler(request: httpx.Request) -> httpx.Response:
        captured.append(request)
        return httpx.Response(
            200,
            content=_sse(upstream_events),
            headers={"content-type": "text/event-stream"},
        )

    async def scenario() -> list[dict[str, Any]]:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
            client = OpenAICompatibleClient(
                _PROVIDER_NAME, replace(_provider(), api_key=api_key), http_client
            )
            assert _API_KEY not in repr(client)
            return await _collect(client, {"model": "gpt-5.5", "stream": True})

    assert asyncio.run(scenario()) == upstream_events
    (request,) = captured
    assert str(request.url) == f"{_BASE_URL}/responses"
    assert request.headers.get("authorization") == (
        f"Bearer {api_key}" if api_key else None
    )
    assert request.headers["content-type"] == "application/json"
    assert request.headers["accept"] == "text/event-stream"
    assert "x-grok-conv-id" not in request.headers


def test_stream_responses_explicit_close_closes_upstream_response_synchronously() -> None:
    upstream_event = {"type": "response.output_text.delta", "delta": "hello"}
    stream = _TrackedSSEByteStream([_sse([upstream_event])])

    async def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            stream=stream,
            headers={"content-type": "text/event-stream"},
        )

    async def scenario() -> None:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
            client = OpenAICompatibleClient(_PROVIDER_NAME, _provider(), http_client)
            events = client.stream_responses({"stream": True}, "session-1")
            assert await anext(events) == upstream_event
            assert stream.is_closed is False
            await events.aclose()
            assert stream.is_closed is True

    asyncio.run(scenario())


def test_stream_responses_cancellation_closes_upstream_response() -> None:
    upstream_event = {"type": "response.output_text.delta", "delta": "hello"}
    stream = _TrackedSSEByteStream([_sse([upstream_event])], should_hang=True)

    async def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            stream=stream,
            headers={"content-type": "text/event-stream"},
        )

    async def consume(client: OpenAICompatibleClient) -> None:
        async for event in client.stream_responses({"stream": True}, "session-1"):
            assert event == upstream_event

    async def scenario() -> None:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
            client = OpenAICompatibleClient(_PROVIDER_NAME, _provider(), http_client)
            task = asyncio.create_task(consume(client))
            await asyncio.wait_for(stream.wait_started.wait(), timeout=1)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            assert stream.is_closed is True

    asyncio.run(scenario())


def test_stream_responses_raises_upstream_error_without_retry() -> None:
    calls = {"n": 0}

    async def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(429, text="rate limited")

    async def scenario() -> None:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
            client = OpenAICompatibleClient(_PROVIDER_NAME, _provider(), http_client)
            async for _event in client.stream_responses({}, "session-1"):
                pass

    with pytest.raises(OpenAICompatibleUpstreamError) as exc_info:
        asyncio.run(scenario())

    assert exc_info.value.status_code == 429
    assert exc_info.value.body == "rate limited"
    assert "wrtn upstream returned 429" in str(exc_info.value)
    assert _API_KEY not in str(exc_info.value)
    assert _API_KEY not in repr(exc_info.value)
    assert calls["n"] == 1


def test_stream_responses_redacts_api_key_echoed_by_upstream() -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(401, text=f"invalid credential: {_API_KEY}")

    async def scenario() -> None:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
            client = OpenAICompatibleClient(_PROVIDER_NAME, _provider(), http_client)
            async for _event in client.stream_responses({}, "session-1"):
                pass

    with pytest.raises(OpenAICompatibleUpstreamError) as exc_info:
        asyncio.run(scenario())

    assert exc_info.value.body == "invalid credential: [REDACTED]"
    assert _API_KEY not in str(exc_info.value)
    assert _API_KEY not in repr(exc_info.value)


@pytest.mark.parametrize("api_key", [_API_KEY, ""])
def test_list_models_returns_openai_catalog_ids(api_key: str) -> None:
    captured: list[httpx.Request] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        captured.append(request)
        return httpx.Response(
            200,
            json={
                "object": "list",
                "data": [
                    {"id": "gpt-5.5", "object": "model"},
                    {"id": "gemini-3.1-pro", "object": "model"},
                    {"id": 123},
                    {"no_id": True},
                ],
            },
        )

    async def scenario() -> list[str]:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
            return await OpenAICompatibleClient(
                _PROVIDER_NAME, replace(_provider(), api_key=api_key), http_client
            ).list_models()

    assert asyncio.run(scenario()) == ["gpt-5.5", "gemini-3.1-pro"]
    (request,) = captured
    assert str(request.url) == f"{_BASE_URL}/models"
    assert request.headers.get("authorization") == (
        f"Bearer {api_key}" if api_key else None
    )
    assert request.headers["content-type"] == "application/json"
    assert request.headers["accept"] == "application/json"


@pytest.mark.parametrize(
    "kind", ["non_200", "invalid_json", "non_object", "missing_data", "non_list_data"]
)
def test_list_models_raises_on_structural_catalog_failure(kind: str) -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        if kind == "non_200":
            return httpx.Response(503, text="catalog unavailable")
        if kind == "invalid_json":
            return httpx.Response(200, content=b"not valid json{")
        if kind == "non_object":
            return httpx.Response(200, json=[])
        if kind == "missing_data":
            return httpx.Response(200, json={"object": "list"})
        return httpx.Response(200, json={"data": {"id": "not-a-list"}})

    async def scenario() -> None:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
            await OpenAICompatibleClient(
                _PROVIDER_NAME, _provider(), http_client
            ).list_models()

    with pytest.raises(OpenAICompatibleUpstreamError) as exc_info:
        asyncio.run(scenario())

    expected_status = 503 if kind == "non_200" else 502
    assert exc_info.value.status_code == expected_status
    assert _API_KEY not in str(exc_info.value)
    if kind == "invalid_json":
        assert isinstance(exc_info.value.__cause__, ValueError)


class TestContextWindow:
    @staticmethod
    def _catalog_response(data: list[Any]) -> httpx.Response:
        return httpx.Response(200, json={"object": "list", "data": data})

    @pytest.mark.parametrize(
        ("entry", "expected"),
        [
            (
                {
                    "id": "gpt-5.5",
                    "context_window": 400000,
                    "limits": {"contextWindow": 200000},
                },
                400000,
            ),
            ({"id": "gpt-5.5", "limits": {"contextWindow": 200000}}, 200000),
            ({"id": "gpt-5.5", "limits": {"contextWindow": 200000.0}}, 200000),
        ],
    )
    def test_reads_top_level_and_nested_catalog_shapes(
        self, entry: dict[str, Any], expected: int
    ) -> None:
        async def handler(request: httpx.Request) -> httpx.Response:
            return self._catalog_response([entry])

        async def scenario() -> int | None:
            async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
                return await OpenAICompatibleClient(
                    _PROVIDER_NAME, _provider(), http_client
                ).context_window("gpt-5.5")

        assert asyncio.run(scenario()) == expected

    @pytest.mark.parametrize(
        "entry",
        [
            {"id": "gpt-5.5"},
            {"id": "gpt-5.5", "context_window": "400000"},
            {"id": "gpt-5.5", "context_window": True},
            {"id": "gpt-5.5", "context_window": 0},
            {"id": "gpt-5.5", "context_window": -1},
            {"id": "gpt-5.5", "context_window": 400000.5},
            {"id": "gpt-5.5", "limits": None},
            {"id": "gpt-5.5", "limits": {"contextWindow": "200000"}},
            {
                "id": "gpt-5.5",
                "context_window": None,
                "limits": {"contextWindow": 200000},
            },
        ],
    )
    def test_missing_or_invalid_context_window_resolves_to_none(
        self, entry: dict[str, Any]
    ) -> None:
        async def handler(request: httpx.Request) -> httpx.Response:
            return self._catalog_response([entry])

        async def scenario() -> int | None:
            async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
                return await OpenAICompatibleClient(
                    _PROVIDER_NAME, _provider(), http_client
                ).context_window("gpt-5.5")

        assert asyncio.run(scenario()) is None

    def test_reuses_fresh_catalog_snapshot(self) -> None:
        calls = {"n": 0}

        async def handler(request: httpx.Request) -> httpx.Response:
            calls["n"] += 1
            return self._catalog_response(
                [{"id": "gpt-5.5", "limits": {"contextWindow": 200000}}]
            )

        async def scenario() -> tuple[int | None, int | None]:
            async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
                client = OpenAICompatibleClient(_PROVIDER_NAME, _provider(), http_client)
                return (
                    await client.context_window("gpt-5.5"),
                    await client.context_window("gpt-5.5"),
                )

        assert asyncio.run(scenario()) == (200000, 200000)
        assert calls["n"] == 1

    def test_cold_cache_structural_failure_returns_none(self) -> None:
        async def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, json={"object": "list"})

        async def scenario() -> int | None:
            async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
                return await OpenAICompatibleClient(
                    _PROVIDER_NAME, _provider(), http_client
                ).context_window("gpt-5.5")

        assert asyncio.run(scenario()) is None

    def test_serves_stale_window_after_refresh_failure(self) -> None:
        calls = {"n": 0}

        async def handler(request: httpx.Request) -> httpx.Response:
            calls["n"] += 1
            if calls["n"] == 1:
                return self._catalog_response(
                    [{"id": "gpt-5.5", "limits": {"contextWindow": 200000}}]
                )
            return httpx.Response(503, text="catalog unavailable")

        async def scenario() -> tuple[int | None, int | None]:
            async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
                client = OpenAICompatibleClient(_PROVIDER_NAME, _provider(), http_client)
                first = await client.context_window("gpt-5.5")
                client._context_windows._snapshot_time -= (
                    client._context_windows._ttl_seconds + 1
                )
                second = await client.context_window("gpt-5.5")
                return first, second

        assert asyncio.run(scenario()) == (200000, 200000)
        assert calls["n"] == 2


@pytest.mark.parametrize(("effort_map", "reasoning", "expected"), [
    ({"medium": "low"}, {"effort": "medium", "summary": "auto"},
     {"effort": "low", "summary": "auto"}),
    ({"medium": "high"}, {"effort": "medium"}, {"effort": "high"}),
    ({"medium": "low", "low": "high"}, {"effort": "medium"}, {"effort": "low"}),
    ({"medium": "low"}, {"effort": "max"}, {"effort": "max"}),
    ({"high": "none"}, {"effort": "high"}, {"effort": "none"}),
    ({}, {"effort": "medium"}, {"effort": "medium"}),
    ({"medium": "low"}, {"summary": "auto"}, {"summary": "auto"}),
    ({"medium": "low"}, None, None),
])
def test_stream_responses_applies_only_explicit_effort_mapping(
    effort_map: dict[str, str], reasoning: Any, expected: Any,
) -> None:
    captured: list[dict[str, Any]] = []
    payload = {"model": "custom-model", "reasoning": reasoning, "input": [], "stream": True}
    original = json.loads(json.dumps(payload))

    async def handler(request: httpx.Request) -> httpx.Response:
        captured.append(json.loads(request.content))
        return httpx.Response(200, content=_sse([]))

    async def scenario() -> None:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
            mapped = replace(_provider(), reasoning_effort_map=effort_map)
            await _collect(OpenAICompatibleClient("mapped", mapped, http_client), payload)
            await _collect(OpenAICompatibleClient("unchanged", _provider(), http_client), payload)

    asyncio.run(scenario())
    assert captured == [{**original, "reasoning": expected}, original]
    assert payload == original


def test_stream_responses_does_not_add_missing_reasoning() -> None:
    captured: list[dict[str, Any]] = []
    payload = {"model": "custom-model", "input": [], "stream": True}

    async def handler(request: httpx.Request) -> httpx.Response:
        captured.append(json.loads(request.content))
        return httpx.Response(200, content=_sse([]))

    async def scenario() -> None:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
            provider = replace(_provider(), reasoning_effort_map={"medium": "low"})
            await _collect(OpenAICompatibleClient("mapped", provider, http_client), payload)

    asyncio.run(scenario())
    assert captured == [payload]


@pytest.mark.parametrize(("override", "expected_effort"), [(None, "low"), ("high", "max")])
def test_translated_effort_is_mapped_after_global_override(
    override: str | None, expected_effort: str,
) -> None:
    from claudex.config.schema import parse_custom_providers
    from claudex.translate import translate_claude_request_to_codex

    provider = parse_custom_providers({"openai_compatible": {"local": {
        "wire_api": "responses",
        "base_url": _BASE_URL,
        "reasoning_effort_map": {"medium": "low", "high": "max"},
    }}})["local"]
    payload = translate_claude_request_to_codex(
        {"model": "claude-test", "max_tokens": 128,
         "messages": [{"role": "user", "content": "Hello"}]},
        "custom-model",
        reasoning_effort_override=override,
        custom_provider="local",
    )
    captured: list[dict[str, Any]] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        captured.append(json.loads(request.content))
        return httpx.Response(200, content=_sse([]))

    async def scenario() -> None:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
            await _collect(OpenAICompatibleClient("local", provider, http_client), payload)

    asyncio.run(scenario())
    assert captured[0]["reasoning"]["effort"] == expected_effort
    assert payload["reasoning"]["effort"] == (override or "medium")


@pytest.mark.parametrize(
    (
        "provider_name",
        "model",
        "provider_map",
        "model_map",
        "reasoning",
        "expected_reasoning",
    ),
    [
        pytest.param(
            "custom",
            "vendor/model-a",
            {"medium": "high"},
            {"custom:vendor/model-a": {"medium": "low"}},
            {"effort": "medium", "summary": "auto"},
            {"effort": "low", "summary": "auto"},
            id="exact-target-overrides-provider-map",
        ),
        pytest.param(
            "custom",
            "vendor/model-a",
            {"xhigh": "high"},
            {"custom:vendor/model-a": {"medium": "low"}},
            {"effort": "xhigh", "summary": "auto"},
            {"effort": "high", "summary": "auto"},
            id="missing-effort-in-target-map-falls-back-to-provider-map",
        ),
        pytest.param(
            "custom",
            "vendor/model-a",
            {"medium": "low"},
            {"custom:vendor/model-a": {}},
            {"effort": "medium"},
            {"effort": "low"},
            id="empty-target-map-adds-no-overrides",
        ),
        pytest.param(
            "custom",
            "vendor/model-a",
            {"low": "high"},
            {"custom:vendor/model-a": {"medium": "low"}},
            {"effort": "medium"},
            {"effort": "low"},
            id="target-result-never-chains-into-provider-map",
        ),
        pytest.param(
            "custom",
            "vendor/model-a",
            {},
            {"custom:vendor/model-a": {"medium": "low", "low": "high"}},
            {"effort": "medium"},
            {"effort": "low"},
            id="target-result-never-chains-within-target-map",
        ),
        pytest.param(
            "custom",
            "vendor/model-a",
            {"xhigh": "high"},
            {"custom:vendor/model-a": {"medium": "low"}},
            {"effort": "max"},
            {"effort": "max"},
            id="unmapped-effort-is-preserved",
        ),
        pytest.param(
            "custom",
            "vendor/model-a-mini",
            {"medium": "high"},
            {"custom:vendor/model-a": {"medium": "low"}},
            {"effort": "medium"},
            {"effort": "high"},
            id="prefix-model-does-not-match-exact-target",
        ),
        pytest.param(
            "other",
            "vendor/model-a",
            {"medium": "high"},
            {"custom:vendor/model-a": {"medium": "low"}},
            {"effort": "medium"},
            {"effort": "high"},
            id="other-provider-does-not-match-exact-target",
        ),
        pytest.param(
            "custom",
            "vendor/model-a",
            {"medium": "high"},
            {"custom:vendor/model-a": {"medium": "low"}},
            None,
            None,
            id="none-reasoning-is-preserved",
        ),
    ],
)
def test_target_reasoning_effort_precedence_and_non_mutation(
    provider_name: str,
    model: str,
    provider_map: dict[str, str],
    model_map: dict[str, dict[str, str]],
    reasoning: Any,
    expected_reasoning: Any,
) -> None:
    captured: list[dict[str, Any]] = []
    payload: dict[str, Any] = {
        "model": model,
        "reasoning": reasoning,
        "input": [],
        "stream": True,
    }
    original_payload = json.loads(json.dumps(payload))
    mutable_model_map = {k: dict(v) for k, v in model_map.items()}

    async def handler(request: httpx.Request) -> httpx.Response:
        captured.append(json.loads(request.content))
        return httpx.Response(200, content=_sse([]))

    async def scenario() -> None:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
            provider = replace(_provider(), reasoning_effort_map=provider_map)
            client = OpenAICompatibleClient(
                provider_name,
                provider,
                http_client,
                model_reasoning_effort_map=mutable_model_map,
            )
            mutable_model_map.clear()
            await _collect(client, payload)

    asyncio.run(scenario())
    assert captured == [{**original_payload, "reasoning": expected_reasoning}]
    assert payload == original_payload


@pytest.mark.parametrize(
    (
        "provider_name",
        "model",
        "summary_map",
        "effort_map",
        "payload_reasoning",
        "has_reasoning_key",
        "expected_reasoning",
    ),
    [
        pytest.param(
            "custom",
            "vendor/model-a",
            {"custom:vendor/model-a": False},
            {},
            {"effort": "high", "summary": "auto"},
            True,
            {"effort": "high"},
            id="false-removes-only-summary",
        ),
        pytest.param(
            "custom",
            "vendor/model-a",
            {"custom:vendor/model-a": False},
            {"custom:vendor/model-a": {"medium": "low"}},
            {"effort": "medium", "summary": "auto"},
            True,
            {"effort": "low"},
            id="false-combines-independently-with-effort-map",
        ),
        pytest.param(
            "custom",
            "vendor/model-a",
            {"custom:vendor/model-a": False},
            {},
            {"summary": "auto"},
            True,
            {},
            id="false-removes-summary-when-effort-absent",
        ),
        pytest.param(
            "custom",
            "vendor/model-a",
            {"custom:vendor/model-a": False},
            {},
            {"effort": "high"},
            True,
            {"effort": "high"},
            id="false-is-noop-when-summary-absent",
        ),
        pytest.param(
            "custom",
            "vendor/model-a",
            {"custom:vendor/model-a": False},
            {},
            None,
            True,
            None,
            id="false-preserves-none-reasoning",
        ),
        pytest.param(
            "custom",
            "vendor/model-a",
            {"custom:vendor/model-a": False},
            {},
            None,
            False,
            None,
            id="false-does-not-create-missing-reasoning",
        ),
        pytest.param(
            "custom",
            "vendor/model-a",
            {"custom:vendor/model-a": True},
            {},
            {"effort": "high", "summary": "auto"},
            True,
            {"effort": "high", "summary": "auto"},
            id="true-preserves-summary",
        ),
        pytest.param(
            "custom",
            "vendor/model-a",
            {"custom:vendor/model-a": True},
            {},
            {"effort": "high"},
            True,
            {"effort": "high"},
            id="true-does-not-inject-missing-summary",
        ),
        pytest.param(
            "custom",
            "vendor/model-a",
            {},
            {},
            {"effort": "high", "summary": "auto"},
            True,
            {"effort": "high", "summary": "auto"},
            id="absent-entry-preserves-summary",
        ),
        pytest.param(
            "custom",
            "vendor/model-a-mini",
            {"custom:vendor/model-a": False},
            {},
            {"effort": "high", "summary": "auto"},
            True,
            {"effort": "high", "summary": "auto"},
            id="prefix-model-preserves-summary",
        ),
        pytest.param(
            "other",
            "vendor/model-a",
            {"custom:vendor/model-a": False},
            {},
            {"effort": "high", "summary": "auto"},
            True,
            {"effort": "high", "summary": "auto"},
            id="other-provider-preserves-summary",
        ),
    ],
)
def test_target_reasoning_summary_policy_preserves_other_fields_and_does_not_mutate(
    provider_name: str,
    model: str,
    summary_map: dict[str, bool],
    effort_map: dict[str, dict[str, str]],
    payload_reasoning: Any,
    has_reasoning_key: bool,
    expected_reasoning: Any,
) -> None:
    captured: list[dict[str, Any]] = []
    payload: dict[str, Any] = {
        "model": model,
        "include": ["reasoning.encrypted_content"],
        "input": [
            {
                "type": "reasoning",
                "summary": [{"type": "summary_text", "text": "prior thought"}],
                "encrypted_content": "sig-1",
            },
            {"role": "user", "content": "Hello"},
        ],
        "stream": True,
    }
    if has_reasoning_key:
        payload["reasoning"] = payload_reasoning
    original_payload = json.loads(json.dumps(payload))
    mutable_summary_map = dict(summary_map)

    async def handler(request: httpx.Request) -> httpx.Response:
        captured.append(json.loads(request.content))
        return httpx.Response(200, content=_sse([]))

    async def scenario() -> None:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
            client = OpenAICompatibleClient(
                provider_name,
                _provider(),
                http_client,
                model_reasoning_effort_map=effort_map,
                model_reasoning_summary_map=mutable_summary_map,
            )
            mutable_summary_map.clear()
            await _collect(client, payload)

    asyncio.run(scenario())
    expected_payload = json.loads(json.dumps(original_payload))
    if has_reasoning_key:
        expected_payload["reasoning"] = expected_reasoning
    assert captured == [expected_payload]
    assert payload == original_payload


@pytest.mark.parametrize(
    (
        "provider_name",
        "model",
        "provider_map",
        "model_map",
        "reasoning",
        "expected_reasoning",
    ),
    [
        pytest.param(
            "custom",
            "vendor/model-a",
            {"medium": "high"},
            {"^custom:vendor/model-[ab]$": {"medium": "low"}},
            {"effort": "medium", "summary": "auto"},
            {"effort": "low", "summary": "auto"},
            id="regex-matches-target-model-a",
        ),
        pytest.param(
            "custom",
            "vendor/model-b",
            {"medium": "high"},
            {"^custom:vendor/model-[ab]$": {"medium": "low"}},
            {"effort": "medium", "summary": "auto"},
            {"effort": "low", "summary": "auto"},
            id="regex-matches-target-model-b",
        ),
        pytest.param(
            "custom",
            "vendor/model-c",
            {"medium": "high"},
            {"^custom:vendor/model-[ab]$": {"medium": "low"}},
            {"effort": "medium", "summary": "auto"},
            {"effort": "high", "summary": "auto"},
            id="regex-no-match-falls-back-to-provider-map",
        ),
        pytest.param(
            "custom",
            "vendor/model-a-mini",
            {"medium": "high"},
            {"^custom:vendor/model-a": {"medium": "low"}},
            {"effort": "medium"},
            {"effort": "high"},
            id="regex-uses-full-match-not-substring",
        ),
        pytest.param(
            "custom",
            "vendor/modelXa",
            {"medium": "high"},
            {"custom:vendor/model.a": {"medium": "low"}},
            {"effort": "medium"},
            {"effort": "high"},
            id="exact-key-treats-dot-literally-no-match",
        ),
        pytest.param(
            "custom",
            "vendor/model.a",
            {"medium": "high"},
            {"custom:vendor/model.a": {"medium": "low"}},
            {"effort": "medium"},
            {"effort": "low"},
            id="exact-key-treats-dot-literally-match",
        ),
        pytest.param(
            "custom",
            "vendor/model-a",
            {"medium": "high"},
            {
                "^custom:vendor/.*": {"medium": "low"},
                "custom:vendor/model-a": {"medium": "none"},
            },
            {"effort": "medium"},
            {"effort": "low"},
            id="broad-regex-before-exact-shadows-exact",
        ),
        pytest.param(
            "custom",
            "vendor/model-a",
            {"medium": "high"},
            {
                "custom:vendor/model-a": {"medium": "none"},
                "^custom:vendor/.*": {"medium": "low"},
            },
            {"effort": "medium"},
            {"effort": "none"},
            id="exact-before-broad-regex-wins",
        ),
        pytest.param(
            "custom",
            "vendor/model-a",
            {"medium": "high"},
            {
                "^custom:vendor/model-.*": {"medium": "low"},
                "^custom:vendor/model-a$": {"medium": "none"},
            },
            {"effort": "medium"},
            {"effort": "low"},
            id="overlapping-regexes-first-wins",
        ),
        pytest.param(
            "custom",
            "vendor/model-a",
            {"xhigh": "high"},
            {
                "^custom:vendor/model-a$": {"medium": "low"},
                "^custom:vendor/.*": {"xhigh": "none"},
            },
            {"effort": "xhigh"},
            {"effort": "high"},
            id="first-match-missing-effort-falls-back-to-provider-not-later-rule",
        ),
        pytest.param(
            "custom",
            "vendor/model-a",
            {"xhigh": "high"},
            {
                "^custom:vendor/.*": {"medium": "low"},
                "custom:vendor/model-a": {"xhigh": "none"},
            },
            {"effort": "xhigh"},
            {"effort": "high"},
            id="first-regex-missing-effort-shadows-later-exact-rule",
        ),
        pytest.param(
            "custom",
            "vendor/model-a",
            {"medium": "high"},
            {
                "^custom:vendor/model-a$": {},
                "custom:vendor/model-a": {"medium": "low"},
            },
            {"effort": "medium"},
            {"effort": "high"},
            id="first-match-empty-map-falls-back-to-provider-not-later-rule",
        ),
        pytest.param(
            "custom",
            "vendor/model-a",
            {},
            {
                "^custom:vendor/model-a$": {},
                "^custom:vendor/.*": {"medium": "low"},
            },
            {"effort": "medium"},
            {"effort": "medium"},
            id="first-match-empty-map-without-provider-map-preserves-original",
        ),
        pytest.param(
            "other",
            "vendor/model-b",
            {"medium": "high"},
            {
                "^custom:vendor/model-a|other:vendor/model-b": {"medium": "low"},
            },
            {"effort": "medium"},
            {"effort": "high"},
            id="regex-alternation-cannot-leak-across-providers",
        ),
        pytest.param(
            "custom",
            "vendor/model-a",
            {"low": "high"},
            {
                "^custom:vendor/model-a$": {"medium": "low"},
                "^custom:vendor/.*": {"low": "none"},
            },
            {"effort": "medium"},
            {"effort": "low"},
            id="selected-rule-never-chains-into-later-rule-or-provider-map",
        ),
    ],
)
def test_ordered_pattern_reasoning_effort_selection(
    provider_name: str,
    model: str,
    provider_map: dict[str, str],
    model_map: dict[str, dict[str, str]],
    reasoning: Any,
    expected_reasoning: Any,
) -> None:
    captured: list[dict[str, Any]] = []
    payload: dict[str, Any] = {
        "model": model,
        "reasoning": reasoning,
        "include": ["reasoning.encrypted_content"],
        "input": [{"role": "user", "content": "Hello"}],
        "stream": True,
    }
    original_payload = json.loads(json.dumps(payload))
    mutable_model_map = {k: dict(v) for k, v in model_map.items()}

    async def handler(request: httpx.Request) -> httpx.Response:
        captured.append(json.loads(request.content))
        return httpx.Response(200, content=_sse([]))

    async def scenario() -> None:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
            provider = replace(_provider(), reasoning_effort_map=provider_map)
            client = OpenAICompatibleClient(
                provider_name,
                provider,
                http_client,
                model_reasoning_effort_map=mutable_model_map,
            )
            for inner in mutable_model_map.values():
                inner["medium"] = "max"
            mutable_model_map.clear()
            await _collect(client, payload)

    asyncio.run(scenario())
    assert captured == [{**original_payload, "reasoning": expected_reasoning}]
    assert payload == original_payload


@pytest.mark.parametrize(
    (
        "provider_name",
        "model",
        "summary_map",
        "effort_map",
        "payload_reasoning",
        "has_reasoning_key",
        "expected_reasoning",
    ),
    [
        pytest.param(
            "custom",
            "vendor/model-a",
            {"^custom:vendor/model-[ab]$": False},
            {},
            {"effort": "high", "summary": "auto"},
            True,
            {"effort": "high"},
            id="regex-false-removes-only-summary",
        ),
        pytest.param(
            "custom",
            "vendor/model-c",
            {"^custom:vendor/model-[ab]$": False},
            {},
            {"effort": "high", "summary": "auto"},
            True,
            {"effort": "high", "summary": "auto"},
            id="regex-no-match-preserves-summary",
        ),
        pytest.param(
            "custom",
            "vendor/model-a-mini",
            {"^custom:vendor/model-a": False},
            {},
            {"effort": "high", "summary": "auto"},
            True,
            {"effort": "high", "summary": "auto"},
            id="regex-uses-full-match-not-substring",
        ),
        pytest.param(
            "custom",
            "vendor/modelXa",
            {"custom:vendor/model.a": False},
            {},
            {"effort": "high", "summary": "auto"},
            True,
            {"effort": "high", "summary": "auto"},
            id="exact-key-treats-dot-literally-no-match",
        ),
        pytest.param(
            "custom",
            "vendor/model-a",
            {
                "^custom:vendor/.*": False,
                "custom:vendor/model-a": True,
            },
            {},
            {"effort": "high", "summary": "auto"},
            True,
            {"effort": "high"},
            id="false-before-true-broad-shadows-exact",
        ),
        pytest.param(
            "custom",
            "vendor/model-a",
            {
                "custom:vendor/model-a": True,
                "^custom:vendor/.*": False,
            },
            {},
            {"effort": "high", "summary": "auto"},
            True,
            {"effort": "high", "summary": "auto"},
            id="true-before-false-exact-wins",
        ),
        pytest.param(
            "custom",
            "vendor/model-a",
            {
                "^custom:vendor/model-.*": False,
                "^custom:vendor/model-a$": True,
            },
            {},
            {"effort": "high", "summary": "auto"},
            True,
            {"effort": "high"},
            id="overlapping-regexes-false-before-true-removes-summary",
        ),
        pytest.param(
            "custom",
            "vendor/model-a",
            {"^custom:vendor/.*": False},
            {"^custom:vendor/model-a$": {"medium": "low"}},
            {"effort": "medium", "summary": "auto"},
            True,
            {"effort": "low"},
            id="independent-summary-and-effort-rules",
        ),
        pytest.param(
            "other",
            "vendor/model-b",
            {"^custom:vendor/model-a|other:vendor/model-b": False},
            {},
            {"effort": "high", "summary": "auto"},
            True,
            {"effort": "high", "summary": "auto"},
            id="regex-alternation-cannot-leak-across-providers",
        ),
        pytest.param(
            "custom",
            "vendor/model-a",
            {"^custom:vendor/.*": False},
            {},
            {"effort": "high"},
            True,
            {"effort": "high"},
            id="false-match-without-summary-does-not-inject-fields",
        ),
        pytest.param(
            "custom",
            "vendor/model-a",
            {"^custom:vendor/.*": False},
            {},
            None,
            False,
            None,
            id="false-match-without-reasoning-does-not-inject-fields",
        ),
    ],
)
def test_ordered_pattern_reasoning_summary_selection(
    provider_name: str,
    model: str,
    summary_map: dict[str, bool],
    effort_map: dict[str, dict[str, str]],
    payload_reasoning: Any,
    has_reasoning_key: bool,
    expected_reasoning: Any,
) -> None:
    captured: list[dict[str, Any]] = []
    payload: dict[str, Any] = {
        "model": model,
        "include": ["reasoning.encrypted_content"],
        "input": [
            {
                "type": "reasoning",
                "summary": [{"type": "summary_text", "text": "prior thought"}],
                "encrypted_content": "sig-1",
            },
            {"role": "user", "content": "Hello"},
        ],
        "stream": True,
    }
    if has_reasoning_key:
        payload["reasoning"] = payload_reasoning
    original_payload = json.loads(json.dumps(payload))
    mutable_summary_map = dict(summary_map)

    async def handler(request: httpx.Request) -> httpx.Response:
        captured.append(json.loads(request.content))
        return httpx.Response(200, content=_sse([]))

    async def scenario() -> None:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
            client = OpenAICompatibleClient(
                provider_name,
                _provider(),
                http_client,
                model_reasoning_effort_map=effort_map,
                model_reasoning_summary_map=mutable_summary_map,
            )
            mutable_summary_map.clear()
            await _collect(client, payload)

    asyncio.run(scenario())
    expected_payload = json.loads(json.dumps(original_payload))
    if has_reasoning_key:
        expected_payload["reasoning"] = expected_reasoning
    assert captured == [expected_payload]
    assert payload == original_payload
