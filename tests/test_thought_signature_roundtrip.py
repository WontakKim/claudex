"""Integration tests for thought-signature replay across translation boundaries."""

import asyncio
import copy
import json
from typing import Any

import httpx
import pytest

from claudex.config import OpenAICompatibleProvider
from claudex.providers.openai_compatible_client import OpenAICompatibleClient
from claudex.compaction import build_reroute_payload
from claudex.translate.claude_to_codex import translate_claude_request_to_codex
from claudex.translate.codex_to_claude import (
    CodexToClaudeStreamTranslator,
    assemble_claude_message,
)
from claudex.translate.thought_signature import CARRIER_PREFIX

_ORIGIN_PROVIDER = "gemini-primary"
_SIGNED_CALL_ID = "call_signed"
_UNSIGNED_CALL_ID = "call_unsigned"


def _response_events(signature: str, response_model: str) -> list[dict[str, Any]]:
    return [
        {
            "type": "response.created",
            "response": {"id": "response-round-trip", "model": response_model},
        },
        {
            "type": "response.output_item.added",
            "output_index": 0,
            "item": {
                "type": "function_call",
                "call_id": _SIGNED_CALL_ID,
                "name": "signed_lookup",
                "extra_content": {"google": {"thought_signature": signature}},
            },
        },
        {
            "type": "response.function_call_arguments.delta",
            "output_index": 0,
            "delta": '{"query":"signed"}',
        },
        {
            "type": "response.output_item.done",
            "output_index": 0,
            "item": {
                "type": "function_call",
                "call_id": _SIGNED_CALL_ID,
                "name": "signed_lookup",
            },
        },
        {
            "type": "response.output_item.added",
            "output_index": 1,
            "item": {
                "type": "function_call",
                "call_id": _UNSIGNED_CALL_ID,
                "name": "unsigned_lookup",
            },
        },
        {
            "type": "response.function_call_arguments.delta",
            "output_index": 1,
            "delta": '{"query":"unsigned"}',
        },
        {
            "type": "response.output_item.done",
            "output_index": 1,
            "item": {
                "type": "function_call",
                "call_id": _UNSIGNED_CALL_ID,
                "name": "unsigned_lookup",
            },
        },
        {
            "type": "response.completed",
            "response": {
                "id": "response-round-trip",
                "model": response_model,
                "usage": {},
                "output": [],
            },
        },
    ]


def _assemble_assistant_message(
    signature: str,
    *,
    custom_provider: str = _ORIGIN_PROVIDER,
    response_model: str = "gemini-2.5-pro",
    function_schemas: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    translator = CodexToClaudeStreamTranslator(
        {"model": "claude-sonnet-4-5"},
        custom_provider=custom_provider,
        function_schemas=function_schemas,
    )
    translated_events: list[tuple[str, dict[str, Any]]] = []
    for response_event in _response_events(signature, response_model):
        translated_events.extend(translator.translate_event(response_event))

    assembled_message = assemble_claude_message(translated_events)
    assert assembled_message is not None
    return assembled_message


def _next_turn_request(assistant_message: dict[str, Any]) -> dict[str, Any]:
    return {
        "model": "claude-sonnet-4-5",
        "messages": [
            {
                "role": "assistant",
                "content": assistant_message["content"],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": _SIGNED_CALL_ID,
                        "content": "signed result",
                    }
                ],
            },
        ],
    }


def _translate_next_turn(
    assistant_message: dict[str, Any],
    *,
    codex_model: str = "gemini-2.5-pro",
    custom_provider: str | None = _ORIGIN_PROVIDER,
) -> dict[str, Any]:
    return translate_claude_request_to_codex(
        _next_turn_request(assistant_message),
        codex_model=codex_model,
        custom_provider=custom_provider,
    )


def _function_calls(payload: dict[str, Any]) -> list[dict[str, Any]]:
    return [item for item in payload["input"] if item["type"] == "function_call"]


def _contains_key(value: Any, key: str) -> bool:
    if isinstance(value, dict):
        return key in value or any(_contains_key(child, key) for child in value.values())
    if isinstance(value, list):
        return any(_contains_key(child, key) for child in value)
    return False


def _content_blocks(payload: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        block
        for message in payload["messages"]
        if isinstance(message, dict) and isinstance(message.get("content"), list)
        for block in message["content"]
        if isinstance(block, dict)
    ]


@pytest.mark.parametrize(
    "signature",
    [
        pytest.param("  verbatim-signature+/=한글\n  ", id="opaque"),
        pytest.param("s" * 16_385, id="16-kib-plus-one-byte"),
        pytest.param("é" * 32_768, id="multibyte-64-kib"),
        pytest.param("s" * 1_048_576, id="one-mib"),
    ],
)
@pytest.mark.parametrize("should_validate_functions", [False, True])
def test_full_round_trip_reattaches_signature_verbatim(
    signature: str, should_validate_functions: bool,
) -> None:
    function_schemas = (
        {"signed_lookup": {"type": "object"}, "unsigned_lookup": {"type": "object"}}
        if should_validate_functions else None
    )
    assistant_message = _assemble_assistant_message(
        signature, function_schemas=function_schemas,
    )

    payload = _translate_next_turn(assistant_message)
    function_calls = _function_calls(payload)

    assert [call["call_id"] for call in function_calls] == [
        _SIGNED_CALL_ID,
        _UNSIGNED_CALL_ID,
    ]
    assert sum("extra_content" in call for call in function_calls) == 1
    assert function_calls[0]["extra_content"] == {
        "google": {"thought_signature": signature}
    }
    assert "extra_content" not in function_calls[1]


@pytest.mark.parametrize("carrier_first", [True, False])
@pytest.mark.parametrize("precompiled", [True, False])
def test_split_response_carrier_survives_production_http_serialization(
    carrier_first: bool, precompiled: bool,
) -> None:
    from claudex.translate.tool_protocol import compile_tool_state

    signature = "  verbatim-signature+/=한글\n  "
    assistant = _assemble_assistant_message(signature)
    carriers = [block for block in assistant["content"] if block["type"] == "thinking"]
    calls = [block for block in assistant["content"] if block["type"] == "tool_use"]
    assert len(carriers) == 1
    assert len(calls) == 2
    contents = [carriers, calls] if carrier_first else [calls, carriers]
    request = _next_turn_request(assistant)
    request["messages"][:1] = [{"role": "assistant", "content": content} for content in contents]
    original = copy.deepcopy(request)
    state = compile_tool_state(request) if precompiled else None
    payload = translate_claude_request_to_codex(
        request, "gemini-2.5-pro", custom_provider=_ORIGIN_PROVIDER, tool_state=state,
    )
    captured: list[dict[str, Any]] = []

    async def handler(upstream_request: httpx.Request) -> httpx.Response:
        captured.append(json.loads(upstream_request.content))
        return httpx.Response(
            200, content=b'data: {"type":"response.completed","response":{"output":[]}}\n\ndata: [DONE]\n\n',
            headers={"content-type": "text/event-stream"},
        )

    async def scenario() -> None:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
            client = OpenAICompatibleClient(
                _ORIGIN_PROVIDER,
                OpenAICompatibleProvider(wire_api="responses", base_url="https://upstream.invalid/v1", api_key=""),
                http_client,
            )
            events = [event async for event in client.stream_responses(payload, "signature-replay")]
            assert events[0]["type"] == "response.completed"

    asyncio.run(scenario())
    assert len(captured) == 1
    signed, unsigned = _function_calls(captured[0])
    assert signed["call_id"] == _SIGNED_CALL_ID
    assert signed["name"] == "signed_lookup"
    assert json.loads(signed["arguments"]) == {"query": "signed"}
    assert signed["extra_content"] == {"google": {"thought_signature": signature}}
    assert unsigned["call_id"] == _UNSIGNED_CALL_ID
    assert "extra_content" not in unsigned
    assert request == original


def test_round_trip_survives_same_provider_model_switch() -> None:
    signature = "same-provider-model-switch-signature"
    assistant_message = _assemble_assistant_message(
        signature,
        response_model="gemini-2.5-pro",
    )

    payload = _translate_next_turn(
        assistant_message,
        codex_model="gemini-2.5-flash",
        custom_provider=_ORIGIN_PROVIDER,
    )

    assert payload["model"] == "gemini-2.5-flash"
    assert _function_calls(payload)[0]["extra_content"] == {
        "google": {"thought_signature": signature}
    }


def test_round_trip_blocked_across_custom_providers() -> None:
    assistant_message = _assemble_assistant_message(
        "cross-provider-signature",
        custom_provider="gemini-primary",
    )

    payload = _translate_next_turn(
        assistant_message,
        custom_provider="gemini-secondary",
    )

    assert len(_function_calls(payload)) == 2
    assert not _contains_key(payload["input"], "extra_content")


def test_round_trip_blocked_on_builtin_route() -> None:
    assistant_message = _assemble_assistant_message("builtin-blocked-signature")

    payload = _translate_next_turn(assistant_message, custom_provider=None)

    assert not _contains_key(payload["input"], "extra_content")
    assert [item["type"] for item in payload["input"]] == [
        "function_call",
        "function_call",
        "function_call_output",
    ]


def test_compaction_payload_strips_carrier_and_keeps_tool_use() -> None:
    assistant_message = _assemble_assistant_message("compaction-carrier-signature")
    request = _next_turn_request(assistant_message)
    request_snapshot = copy.deepcopy(request)
    original_tool_uses = [
        block
        for block in assistant_message["content"]
        if block["type"] == "tool_use"
    ]
    assert any(
        block.get("type") == "thinking"
        and block.get("signature", "").startswith(CARRIER_PREFIX)
        for block in assistant_message["content"]
    )

    payload = build_reroute_payload(request, "claude-haiku-4-5")
    payload_blocks = _content_blocks(payload)

    assert request == request_snapshot
    assert payload["model"] == "claude-haiku-4-5"
    assert all(block.get("type") != "thinking" for block in payload_blocks)
    assert all(
        not block.get("signature", "").startswith(CARRIER_PREFIX)
        for block in payload_blocks
    )
    assert [block for block in payload_blocks if block.get("type") == "tool_use"] == (
        original_tool_uses
    )


def test_round_trip_preserves_unusual_opaque_signatures() -> None:
    signatures = [
        " \x00not-base64!?+/=\\\"'\n\t한글🚀é ",
        "opaque!?+/= 한글🚀\n\t" * 512,
    ]

    for signature in signatures:
        assistant_message = _assemble_assistant_message(signature)
        payload = _translate_next_turn(assistant_message)
        replayed_signature = _function_calls(payload)[0]["extra_content"]["google"][
            "thought_signature"
        ]

        assert replayed_signature.encode("utf-8") == signature.encode("utf-8")
