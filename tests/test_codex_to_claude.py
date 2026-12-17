"""Tests for the Codex Responses -> Anthropic Messages response translation."""

import asyncio
import json
import re

import pytest

import claudex.translate.context_overflow as context_overflow
from claudex.translate.codex_to_claude import (
    CodexToClaudeStreamTranslator,
    assemble_claude_message,
)
from claudex.translate.thought_signature import (
    CallSignatureCarrier,
    decode_call_signature_carrier,
)

# Mirrors the Claude Code client's contract regex: without a match it falls
# back to trimming 20% per retry instead of the exact actual/limit overflow.
_CLIENT_OVERFLOW_RE = re.compile(
    r"prompt is too long[^0-9]*([0-9]+)\s*tokens?\s*>\s*([0-9]+)", re.IGNORECASE
)


def _run_stream(
    claude_request: dict,
    codex_events: list[dict],
    *,
    context_window: int | None = None,
    custom_provider: str | None = None,
) -> list[tuple[str, dict]]:
    translator = CodexToClaudeStreamTranslator(
        claude_request,
        context_window=context_window,
        custom_provider=custom_provider,
    )
    events: list[tuple[str, dict]] = []
    for codex_event in codex_events:
        events.extend(translator.translate_event(codex_event))
    return events


def _decoded_call_signature_carriers(
    events: list[tuple[str, dict]],
) -> list[CallSignatureCarrier]:
    carriers: list[CallSignatureCarrier] = []
    for event_name, payload in events:
        if event_name != "content_block_delta":
            continue
        delta = payload.get("delta") or {}
        if delta.get("type") != "signature_delta":
            continue
        carrier = decode_call_signature_carrier(delta.get("signature"))
        if carrier is not None:
            carriers.append(carrier)
    return carriers


def _count_estimate_calls(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """Monkeypatch estimate_overflow_prompt_tokens with a call-counting wrapper.

    Output-only assertions cannot distinguish lazy estimation (only called
    for an overflow error with a configured context_window) from an eager
    implementation that always estimates; only a call count can.
    """
    calls: list[int] = []
    original = context_overflow.estimate_overflow_prompt_tokens

    def counting_wrapper(claude_request: dict) -> int:
        calls.append(1)
        return original(claude_request)

    monkeypatch.setattr(context_overflow, "estimate_overflow_prompt_tokens", counting_wrapper)
    return calls


def test_full_stream_with_thinking_text_and_tool_call() -> None:
    events = _run_stream(
        {"model": "claude-opus-4-6", "tools": [{"name": "read_file"}]},
        [
            {"type": "response.created", "response": {"id": "resp_1", "model": "gpt-5.5"}},
            {"type": "response.output_item.added", "output_index": 0, "item": {"type": "reasoning"}},
            {"type": "response.reasoning_summary_part.added", "output_index": 0},
            {"type": "response.reasoning_summary_text.delta", "delta": "thinking "},
            {"type": "response.reasoning_summary_text.delta", "delta": "hard"},
            {"type": "response.reasoning_summary_part.done", "output_index": 0},
            {
                "type": "response.output_item.done",
                "output_index": 0,
                "item": {"type": "reasoning", "encrypted_content": "gAAAAABsig"},
            },
            {"type": "response.content_part.added", "part": {"type": "output_text"}},
            {"type": "response.output_text.delta", "delta": "Hello "},
            {"type": "response.output_text.delta", "delta": "world"},
            {"type": "response.content_part.done", "part": {"type": "output_text"}},
            {
                "type": "response.output_item.added",
                "output_index": 2,
                "item": {"type": "function_call", "call_id": "call_1", "name": "read_file"},
            },
            {
                "type": "response.function_call_arguments.delta",
                "output_index": 2,
                "delta": '{"path":',
            },
            {
                "type": "response.function_call_arguments.delta",
                "output_index": 2,
                "delta": '"/tmp/x"}',
            },
            {
                "type": "response.output_item.done",
                "output_index": 2,
                "item": {"type": "function_call", "call_id": "call_1", "name": "read_file"},
            },
            {
                "type": "response.completed",
                "response": {
                    "id": "resp_1",
                    "usage": {
                        "input_tokens": 100,
                        "output_tokens": 40,
                        "input_tokens_details": {"cached_tokens": 60},
                    },
                    "output": [],
                },
            },
        ],
    )

    names = [name for name, _ in events]
    assert names == [
        "message_start",
        "content_block_start",  # thinking (index 0)
        "content_block_delta",  # thinking_delta
        "content_block_delta",  # thinking_delta
        "content_block_delta",  # signature_delta
        "content_block_stop",
        "content_block_start",  # text (index 1)
        "content_block_delta",
        "content_block_delta",
        "content_block_stop",
        "content_block_start",  # tool_use (index 2)
        "content_block_delta",  # empty input_json_delta
        "content_block_delta",
        "content_block_delta",
        "content_block_stop",
        "message_delta",
        "message_stop",
    ]

    payloads = [payload for _, payload in events]

    # The Anthropic response answers as the model the client requested; the
    # Codex target model is a routing detail that stays off the wire.
    assert payloads[0]["message"]["model"] == "claude-opus-4-6"

    thinking_start = payloads[1]
    assert thinking_start["index"] == 0
    assert thinking_start["content_block"]["type"] == "thinking"
    signature_delta = payloads[4]
    assert signature_delta["delta"] == {"type": "signature_delta", "signature": "gAAAAABsig"}

    text_start = payloads[6]
    assert text_start["index"] == 1
    assert text_start["content_block"]["type"] == "text"
    assert payloads[7]["delta"] == {"type": "text_delta", "text": "Hello "}

    tool_start = payloads[10]
    assert tool_start["index"] == 2
    assert tool_start["content_block"]["type"] == "tool_use"
    assert tool_start["content_block"]["id"] == "call_1"
    assert tool_start["content_block"]["name"] == "read_file"
    tool_args = "".join(
        payload["delta"]["partial_json"]
        for payload in payloads[11:14]
        if payload["delta"]["type"] == "input_json_delta"
    )
    assert json.loads(tool_args) == {"path": "/tmp/x"}

    message_delta = payloads[15]
    assert message_delta["delta"]["stop_reason"] == "tool_use"
    assert message_delta["usage"] == {
        "input_tokens": 40,
        "output_tokens": 40,
        "cache_read_input_tokens": 60,
    }


def test_message_start_falls_back_to_codex_model_without_a_requested_model() -> None:
    events = _run_stream(
        {},
        [{"type": "response.created", "response": {"id": "resp_x", "model": "gpt-5.5"}}],
    )
    assert events[0][1]["message"]["model"] == "gpt-5.5"


def test_nameless_function_call_is_hydrated_on_done() -> None:
    events = _run_stream(
        {},
        [
            {"type": "response.created", "response": {"id": "resp_2", "model": "gpt-5.5"}},
            {
                "type": "response.output_item.added",
                "output_index": 0,
                "item": {"type": "function_call", "call_id": "call_9"},
            },
            {
                "type": "response.function_call_arguments.delta",
                "output_index": 0,
                "delta": '{"a":1}',
            },
            {
                "type": "response.output_item.done",
                "output_index": 0,
                "item": {"type": "function_call", "call_id": "call_9", "name": "late_tool"},
            },
            {
                "type": "response.completed",
                "response": {"id": "resp_2", "usage": {}, "output": []},
            },
        ],
    )

    names = [name for name, _ in events]
    assert names == [
        "message_start",
        "content_block_start",
        "content_block_delta",
        "content_block_stop",
        "message_delta",
        "message_stop",
    ]
    start_payload = events[1][1]
    assert start_payload["content_block"]["name"] == "late_tool"
    assert events[2][1]["delta"]["partial_json"] == '{"a":1}'
    assert events[4][1]["delta"]["stop_reason"] == "tool_use"


def test_carrier_emitted_for_signature_on_added() -> None:
    events = _run_stream(
        {},
        [
            {
                "type": "response.output_item.added",
                "output_index": 0,
                "item": {
                    "type": "function_call",
                    "call_id": "call_added",
                    "name": "lookup",
                    "extra_content": {
                        "google": {"thought_signature": "  signature+/=한글  "}
                    },
                },
            },
            {
                "type": "response.output_item.done",
                "output_index": 0,
                "item": {
                    "type": "function_call",
                    "call_id": "call_added",
                    "name": "lookup",
                },
            },
        ],
        custom_provider="gemprov",
    )

    assert _decoded_call_signature_carriers(events) == [
        CallSignatureCarrier(
            provider="gemprov",
            call_id="call_added",
            signature="  signature+/=한글  ",
        )
    ]
    assert [
        payload["content_block"]["type"]
        for event_name, payload in events
        if event_name == "content_block_start"
    ] == ["tool_use", "thinking"]
    carrier_start_index = next(
        index
        for index, (event_name, payload) in enumerate(events)
        if event_name == "content_block_start"
        and payload["content_block"]["type"] == "thinking"
    )
    assert [event_name for event_name, _ in events[carrier_start_index : carrier_start_index + 3]] == [
        "content_block_start",
        "content_block_delta",
        "content_block_stop",
    ]
    assert events[carrier_start_index][1]["content_block"] == {
        "type": "thinking",
        "thinking": "",
    }


def test_carrier_emitted_for_signature_on_done_retains_latest() -> None:
    events = _run_stream(
        {},
        [
            {
                "type": "response.output_item.added",
                "output_index": 0,
                "item": {
                    "type": "function_call",
                    "call_id": "call_latest",
                    "extra_content": {"google": {"thought_signature": "first"}},
                },
            },
            {
                "type": "response.output_item.done",
                "output_index": 0,
                "item": {
                    "type": "function_call",
                    "call_id": "call_latest",
                    "name": "lookup",
                    "extra_content": {"google": {"thought_signature": "latest"}},
                },
            },
        ],
        custom_provider="gemprov",
    )

    assert _decoded_call_signature_carriers(events) == [
        CallSignatureCarrier(provider="gemprov", call_id="call_latest", signature="latest")
    ]


def test_carrier_emitted_from_completed_fallback() -> None:
    translator = CodexToClaudeStreamTranslator({}, custom_provider="gemprov")
    added_events = translator.translate_event(
        {
            "type": "response.output_item.added",
            "output_index": 0,
            "item": {
                "type": "function_call",
                "call_id": "call_terminal",
                "name": "lookup",
            },
        }
    )
    done_events = translator.translate_event(
        {
            "type": "response.output_item.done",
            "output_index": 0,
            "item": {
                "type": "function_call",
                "call_id": "call_terminal",
                "name": "lookup",
            },
        }
    )
    assert _decoded_call_signature_carriers(added_events + done_events) == []

    completed_events = translator.translate_event(
        {
            "type": "response.completed",
            "response": {
                "usage": {},
                "output": [
                    {
                        "type": "function_call",
                        "call_id": "call_terminal",
                        "name": "lookup",
                        "extra_content": {
                            "google": {"thought_signature": "terminal-signature"}
                        },
                    }
                ],
            },
        }
    )
    assert _decoded_call_signature_carriers(completed_events) == [
        CallSignatureCarrier(
            provider="gemprov",
            call_id="call_terminal",
            signature="terminal-signature",
        )
    ]


def test_carrier_emitted_once_per_call() -> None:
    done_event = {
        "type": "response.output_item.done",
        "output_index": 0,
        "item": {
            "type": "function_call",
            "call_id": "call_once",
            "name": "lookup",
            "extra_content": {"google": {"thought_signature": "signature"}},
        },
    }
    events = _run_stream(
        {},
        [
            {
                "type": "response.output_item.added",
                "output_index": 0,
                "item": {
                    "type": "function_call",
                    "call_id": "call_once",
                    "name": "lookup",
                    "extra_content": {"google": {"thought_signature": "signature"}},
                },
            },
            done_event,
            done_event,
            {
                "type": "response.completed",
                "response": {"usage": {}, "output": [done_event["item"]]},
            },
        ],
        custom_provider="gemprov",
    )

    assert _decoded_call_signature_carriers(events) == [
        CallSignatureCarrier(provider="gemprov", call_id="call_once", signature="signature")
    ]


def test_parallel_calls_only_matching_call_gets_carrier() -> None:
    events = _run_stream(
        {},
        [
            {
                "type": "response.output_item.added",
                "output_index": 0,
                "item": {
                    "type": "function_call",
                    "call_id": "call_signed",
                    "name": "first_tool",
                    "extra_content": {"google": {"thought_signature": "first-signature"}},
                },
            },
            {
                "type": "response.output_item.done",
                "output_index": 0,
                "item": {
                    "type": "function_call",
                    "call_id": "call_signed",
                    "name": "first_tool",
                },
            },
            {
                "type": "response.output_item.added",
                "output_index": 1,
                "item": {
                    "type": "function_call",
                    "call_id": "call_unsigned",
                    "name": "second_tool",
                },
            },
            {
                "type": "response.output_item.done",
                "output_index": 1,
                "item": {
                    "type": "function_call",
                    "call_id": "call_unsigned",
                    "name": "second_tool",
                },
            },
            {
                "type": "response.completed",
                "response": {
                    "usage": {},
                    "output": [
                        {
                            "type": "function_call",
                            "call_id": "call_signed",
                            "name": "first_tool",
                            "extra_content": {
                                "google": {"thought_signature": "first-signature"}
                            },
                        },
                        {
                            "type": "function_call",
                            "call_id": "call_unsigned",
                            "name": "second_tool",
                        },
                    ],
                },
            },
        ],
        custom_provider="gemprov",
    )

    assert _decoded_call_signature_carriers(events) == [
        CallSignatureCarrier(
            provider="gemprov",
            call_id="call_signed",
            signature="first-signature",
        )
    ]


def test_no_carrier_without_custom_provider() -> None:
    events = _run_stream(
        {},
        [
            {
                "type": "response.output_item.added",
                "output_index": 0,
                "item": {
                    "type": "function_call",
                    "call_id": "call_default",
                    "name": "lookup",
                    "extra_content": {"google": {"thought_signature": "discarded"}},
                },
            },
            {
                "type": "response.output_item.done",
                "output_index": 0,
                "item": {
                    "type": "function_call",
                    "call_id": "call_default",
                    "name": "lookup",
                    "extra_content": {"google": {"thought_signature": "discarded"}},
                },
            },
        ],
    )

    assert _decoded_call_signature_carriers(events) == []
    assert [
        payload["content_block"]["type"]
        for event_name, payload in events
        if event_name == "content_block_start"
    ] == ["tool_use"]


@pytest.mark.parametrize(
    "extra_content",
    [
        {},
        {"google": {}},
        {"google": {"thought_signature": ""}},
        {"google": {"thought_signature": 1}},
        {"google": {"thought_signature": []}},
    ],
)
def test_no_carrier_when_signature_absent_or_invalid(extra_content: object) -> None:
    events = _run_stream(
        {},
        [
            {
                "type": "response.output_item.added",
                "output_index": 0,
                "item": {
                    "type": "function_call",
                    "call_id": "call_invalid",
                    "name": "lookup",
                    "extra_content": extra_content,
                },
            },
            {
                "type": "response.output_item.done",
                "output_index": 0,
                "item": {
                    "type": "function_call",
                    "call_id": "call_invalid",
                    "name": "lookup",
                    "extra_content": extra_content,
                },
            },
        ],
        custom_provider="gemprov",
    )

    assert _decoded_call_signature_carriers(events) == []


@pytest.mark.parametrize(
    "extra_content",
    [
        None,
        "not-a-dictionary",
        [],
        {"google": None},
        {"google": "not-a-dictionary"},
        {"google": []},
    ],
)
def test_malformed_extra_content_shapes_do_not_raise_or_emit_carrier(
    extra_content: object,
) -> None:
    events = _run_stream(
        {},
        [
            {
                "type": "response.output_item.added",
                "output_index": 0,
                "item": {
                    "type": "function_call",
                    "call_id": "call_malformed",
                    "name": "lookup",
                    "extra_content": extra_content,
                },
            },
            {
                "type": "response.output_item.done",
                "output_index": 0,
                "item": {
                    "type": "function_call",
                    "call_id": "call_malformed",
                    "name": "lookup",
                    "extra_content": extra_content,
                },
            },
        ],
        custom_provider="gemprov",
    )

    assert _decoded_call_signature_carriers(events) == []


def test_carrier_uses_claude_surface_tool_id() -> None:
    events = _run_stream(
        {},
        [
            {
                "type": "response.output_item.added",
                "output_index": 0,
                "item": {
                    "type": "function_call",
                    "call_id": "call.bad/id",
                    "name": "lookup",
                    "extra_content": {"google": {"thought_signature": "signature"}},
                },
            },
            {
                "type": "response.output_item.done",
                "output_index": 0,
                "item": {
                    "type": "function_call",
                    "call_id": "call.bad/id",
                    "name": "lookup",
                },
            },
        ],
        custom_provider="gemprov",
    )

    tool_start = next(
        payload
        for event_name, payload in events
        if event_name == "content_block_start"
        and payload["content_block"]["type"] == "tool_use"
    )
    [carrier] = _decoded_call_signature_carriers(events)
    assert tool_start["content_block"]["id"] == "call_bad_id"
    assert carrier.call_id == tool_start["content_block"]["id"]


def test_carrier_matches_generated_claude_surface_tool_id_for_empty_call_id() -> None:
    events = _run_stream(
        {},
        [
            {
                "type": "response.output_item.added",
                "output_index": 0,
                "item": {
                    "type": "function_call",
                    "call_id": "",
                    "name": "lookup",
                },
            },
            {
                "type": "response.output_item.done",
                "output_index": 0,
                "item": {"type": "function_call", "call_id": "", "name": "lookup"},
            },
            {
                "type": "response.completed",
                "response": {
                    "usage": {},
                    "output": [
                        {
                            "type": "function_call",
                            "call_id": "",
                            "name": "lookup",
                            "extra_content": {
                                "google": {"thought_signature": "signature"}
                            },
                        }
                    ],
                },
            },
        ],
        custom_provider="gemprov",
    )

    tool_start = next(
        payload
        for event_name, payload in events
        if event_name == "content_block_start"
        and payload["content_block"]["type"] == "tool_use"
    )
    [carrier] = _decoded_call_signature_carriers(events)
    claude_tool_id = tool_start["content_block"]["id"]
    assert claude_tool_id.startswith("toolu_gateway_")
    assert carrier.call_id == claude_tool_id


def test_carrier_events_precede_message_stop() -> None:
    events = _run_stream(
        {},
        [
            {
                "type": "response.output_item.added",
                "output_index": 0,
                "item": {
                    "type": "function_call",
                    "call_id": "call_order",
                    "name": "lookup",
                    "extra_content": {"google": {"thought_signature": "signature"}},
                },
            },
            {
                "type": "response.completed",
                "response": {
                    "usage": {},
                    "output": [
                        {
                            "type": "function_call",
                            "call_id": "call_order",
                            "name": "lookup",
                            "extra_content": {
                                "google": {"thought_signature": "signature"}
                            },
                        }
                    ],
                },
            },
        ],
        custom_provider="gemprov",
    )

    event_names = [event_name for event_name, _ in events]
    thinking_start_index = next(
        index
        for index, (event_name, payload) in enumerate(events)
        if event_name == "content_block_start"
        and payload["content_block"]["type"] == "thinking"
    )
    tool_stop_index = next(
        index
        for index, (event_name, payload) in enumerate(events)
        if event_name == "content_block_stop" and payload["index"] == 0
    )
    assert tool_stop_index < thinking_start_index
    assert thinking_start_index < event_names.index("message_delta")
    assert event_names.index("message_delta") < event_names.index("message_stop")


def test_assembled_message_contains_carrier_thinking_block() -> None:
    events = _run_stream(
        {"model": "claude-sonnet-4-5"},
        [
            {
                "type": "response.created",
                "response": {"id": "response-carrier", "model": "upstream-model"},
            },
            {
                "type": "response.output_item.added",
                "output_index": 0,
                "item": {
                    "type": "function_call",
                    "call_id": "call_assembled",
                    "name": "lookup",
                    "extra_content": {
                        "google": {"thought_signature": "assembled-signature"}
                    },
                },
            },
            {
                "type": "response.output_item.done",
                "output_index": 0,
                "item": {
                    "type": "function_call",
                    "call_id": "call_assembled",
                    "name": "lookup",
                },
            },
            {
                "type": "response.completed",
                "response": {"id": "response-carrier", "usage": {}, "output": []},
            },
        ],
        custom_provider="gemprov",
    )

    message = assemble_claude_message(events)
    assert message is not None
    assert [block["type"] for block in message["content"]] == ["tool_use", "thinking"]
    carrier_block = message["content"][1]
    assert carrier_block["thinking"] == ""
    assert decode_call_signature_carrier(carrier_block["signature"]) == CallSignatureCarrier(
        provider="gemprov",
        call_id="call_assembled",
        signature="assembled-signature",
    )


def test_tool_use_timing_unchanged_with_custom_provider() -> None:
    codex_events = [
        {
            "type": "response.output_item.added",
            "output_index": 0,
            "item": {
                "type": "function_call",
                "call_id": "call_timing",
                "name": "lookup",
                "extra_content": {"google": {"thought_signature": "signature"}},
            },
        },
        {
            "type": "response.function_call_arguments.delta",
            "output_index": 0,
            "delta": '{"city":"Seoul"}',
        },
        {
            "type": "response.output_item.done",
            "output_index": 0,
            "item": {
                "type": "function_call",
                "call_id": "call_timing",
                "name": "lookup",
            },
        },
    ]
    builtin_events = _run_stream({}, codex_events)
    custom_provider_events = _run_stream(
        {}, codex_events, custom_provider="gemprov"
    )

    assert custom_provider_events[: len(builtin_events)] == builtin_events
    assert [event_name for event_name, _ in builtin_events] == [
        "content_block_start",
        "content_block_delta",
        "content_block_delta",
        "content_block_stop",
    ]
    assert [event_name for event_name, _ in custom_provider_events[len(builtin_events) :]] == [
        "content_block_start",
        "content_block_delta",
        "content_block_stop",
    ]


def _generated_tool_id_counter_value(tool_id: str) -> int:
    match = re.fullmatch(r"toolu_gateway_(\d+)", tool_id)
    assert match is not None, tool_id
    return int(match.group(1))


def test_generated_tool_ids_follow_start_order_for_parked_calls() -> None:
    events = _run_stream(
        {},
        [
            # Parked: nameless and without a call_id. Parking must not consume
            # a generated fallback id.
            {
                "type": "response.output_item.added",
                "output_index": 0,
                "item": {"type": "function_call", "call_id": "", "name": ""},
            },
            # Starts immediately: the first generated fallback id goes here.
            {
                "type": "response.output_item.added",
                "output_index": 1,
                "item": {"type": "function_call", "call_id": "", "name": "tool_b"},
            },
            {
                "type": "response.output_item.done",
                "output_index": 1,
                "item": {"type": "function_call", "call_id": "", "name": "tool_b"},
            },
            # The parked call completes afterwards and takes the next id.
            {
                "type": "response.output_item.done",
                "output_index": 0,
                "item": {"type": "function_call", "call_id": "", "name": "tool_a"},
            },
        ],
    )

    tool_use_ids = [
        payload["content_block"]["id"]
        for event_name, payload in events
        if event_name == "content_block_start"
        and payload["content_block"]["type"] == "tool_use"
    ]
    names = [
        payload["content_block"]["name"]
        for event_name, payload in events
        if event_name == "content_block_start"
        and payload["content_block"]["type"] == "tool_use"
    ]
    assert names == ["tool_b", "tool_a"]
    first_started, parked = map(_generated_tool_id_counter_value, tool_use_ids)
    assert first_started < parked


def test_pending_call_real_call_id_from_done_defines_tool_and_carrier_id() -> None:
    events = _run_stream(
        {},
        [
            {
                "type": "response.output_item.added",
                "output_index": 0,
                "item": {"type": "function_call", "call_id": "", "name": ""},
            },
            {
                "type": "response.output_item.done",
                "output_index": 0,
                "item": {
                    "type": "function_call",
                    "call_id": "call_real",
                    "name": "lookup",
                    "extra_content": {"google": {"thought_signature": "sig-real"}},
                },
            },
        ],
        custom_provider="gemprov",
    )

    tool_use_ids = [
        payload["content_block"]["id"]
        for event_name, payload in events
        if event_name == "content_block_start"
        and payload["content_block"]["type"] == "tool_use"
    ]
    assert tool_use_ids == ["call_real"]
    assert _decoded_call_signature_carriers(events) == [
        CallSignatureCarrier(
            provider="gemprov", call_id="call_real", signature="sig-real"
        )
    ]


def test_unidentifiable_done_item_does_not_overwrite_signature() -> None:
    events = _run_stream(
        {},
        [
            {
                "type": "response.output_item.added",
                "output_index": 0,
                "item": {
                    "type": "function_call",
                    "call_id": "call_open",
                    "name": "lookup",
                    "extra_content": {"google": {"thought_signature": "sig-added"}},
                },
            },
            # No call_id, no item id, no output_index: closure may proceed but
            # the signature must not be attributed to the open call.
            {
                "type": "response.output_item.done",
                "item": {
                    "type": "function_call",
                    "extra_content": {"google": {"thought_signature": "sig-foreign"}},
                },
            },
        ],
        custom_provider="gemprov",
    )

    assert _decoded_call_signature_carriers(events) == [
        CallSignatureCarrier(
            provider="gemprov", call_id="call_open", signature="sig-added"
        )
    ]


def test_closed_call_terminal_match_requires_positive_identity() -> None:
    events = _run_stream(
        {},
        [
            # No call_id, no item id, and no output_index anywhere: the closed
            # call retains no usable identity for terminal attribution.
            {
                "type": "response.output_item.added",
                "item": {"type": "function_call", "call_id": "", "name": "lookup"},
            },
            {
                "type": "response.output_item.done",
                "item": {"type": "function_call", "call_id": "", "name": "lookup"},
            },
            {
                "type": "response.completed",
                "response": {
                    "output": [
                        {
                            "type": "function_call",
                            "extra_content": {
                                "google": {"thought_signature": "sig-terminal"}
                            },
                        }
                    ]
                },
            },
        ],
        custom_provider="gemprov",
    )

    assert _decoded_call_signature_carriers(events) == []


def test_message_item_fallback_when_no_text_deltas() -> None:
    events = _run_stream(
        {},
        [
            {"type": "response.created", "response": {"id": "resp_3", "model": "gpt-5.5"}},
            {
                "type": "response.output_item.done",
                "output_index": 0,
                "item": {
                    "type": "message",
                    "content": [{"type": "output_text", "text": "full text"}],
                },
            },
            {
                "type": "response.completed",
                "response": {"id": "resp_3", "usage": {}, "output": []},
            },
        ],
    )
    names = [name for name, _ in events]
    assert names == [
        "message_start",
        "content_block_start",
        "content_block_delta",
        "content_block_stop",
        "message_delta",
        "message_stop",
    ]
    assert events[2][1]["delta"] == {"type": "text_delta", "text": "full text"}
    assert events[4][1]["delta"]["stop_reason"] == "end_turn"


def _run_responses_stream(
    codex_events: list[dict], function_schemas: dict | None,
) -> list[list[tuple[str, dict]]]:
    translator = CodexToClaudeStreamTranslator(
        {"model": "claude-opus-4-6"}, function_schemas=function_schemas,
    )

    async def translate() -> list[list[tuple[str, dict]]]:
        outputs = [await translator.translate_event_async(event) for event in codex_events]
        translator.finish()
        return outputs

    return asyncio.run(translate())


def _assert_block_lifecycle(events: list[tuple[str, dict]]) -> None:
    open_index = None
    next_index = 0
    for event_name, payload in events:
        if event_name == "content_block_start":
            assert open_index is None
            assert payload["index"] == next_index
            open_index = next_index
        elif event_name == "content_block_delta":
            assert open_index is not None
            assert payload["index"] == open_index
        elif event_name == "content_block_stop":
            assert open_index is not None
            assert payload["index"] == open_index
            open_index = None
            next_index += 1
        elif event_name in ("message_delta", "message_stop"):
            assert open_index is None
    assert [name for name, _ in events[-2:]] == ["message_delta", "message_stop"]


@pytest.mark.parametrize("function_schemas", [None, {}], ids=["ordinary", "validated"])
@pytest.mark.parametrize("has_terminal_snapshot", [False, True], ids=["empty-output", "snapshot"])
def test_refusal_deltas_are_streamed_unchanged_without_duplicate_snapshots(
    function_schemas: dict | None, has_terminal_snapshot: bool,
) -> None:
    chunks = ["  I cannot help ", "\nwith that request.  "]
    refusal = "".join(chunks)
    part = {"type": "refusal", "refusal": refusal}
    item = {"type": "message", "id": "msg_refusal", "role": "assistant", "content": [part]}
    identity = {"item_id": "msg_refusal", "output_index": 0, "content_index": 0}
    codex_events = [
        {"type": "response.created", "response": {"id": "resp_refusal", "model": "gpt-5.5"}},
        {"type": "response.in_progress", "response": {"id": "resp_refusal"}},
        {"type": "response.output_item.added", "output_index": 0,
         "item": {**item, "content": []}},
        {"type": "response.content_part.added", **identity,
         "part": {"type": "refusal", "refusal": ""}},
        *[{"type": "response.refusal.delta", **identity, "delta": chunk} for chunk in chunks],
        {"type": "response.refusal.done", **identity, "refusal": refusal},
        {"type": "response.content_part.done", **identity, "part": part},
        {"type": "response.output_item.done", "output_index": 0, "item": item},
        {"type": "response.completed", "response": {
            "id": "resp_refusal", "output": [item] if has_terminal_snapshot else [],
            "usage": {"input_tokens": 10, "output_tokens": 9,
                      "input_tokens_details": {"cached_tokens": 2}},
        }},
    ]
    outputs = _run_responses_stream(codex_events, function_schemas)
    for output, chunk in zip(outputs[4:6], chunks):
        assert output == [("content_block_delta", {
            "type": "content_block_delta", "index": 0,
            "delta": {"type": "text_delta", "text": chunk},
        })]
    assert outputs[6] == []
    assert outputs[7] == [("content_block_stop", {"type": "content_block_stop", "index": 0})]
    assert outputs[8] == []
    events = [event for output in outputs for event in output]
    _assert_block_lifecycle(events)
    message = assemble_claude_message(events)
    assert message is not None
    assert message["content"] == [{"type": "text", "text": refusal}]
    assert message["stop_reason"] == "end_turn"
    assert message["usage"] == {"input_tokens": 8, "output_tokens": 9, "cache_read_input_tokens": 2}


@pytest.mark.parametrize("function_schemas", [None, {}], ids=["ordinary", "validated"])
@pytest.mark.parametrize("content,expected_text", [
    ([{"type": "refusal", "refusal": "  I cannot help.\n"}], "  I cannot help.\n"),
    ([{"type": "output_text", "text": "Before. "},
      {"type": "refusal", "refusal": "I cannot help. "},
      {"type": "output_text", "text": "After."}], "Before. I cannot help. After."),
], ids=["refusal-only", "mixed-content"])
def test_message_item_fallback_preserves_refusal_content_order(
    function_schemas: dict | None, content: list[dict], expected_text: str,
) -> None:
    item = {"type": "message", "id": "msg_fallback", "content": content}
    outputs = _run_responses_stream([
        {"type": "response.created", "response": {"id": "resp_fallback"}},
        {"type": "response.output_item.done", "output_index": 0, "item": item},
        {"type": "response.output_item.done", "output_index": 0, "item": item},
        {"type": "response.completed", "response": {"output": [item]}},
    ], function_schemas)
    events = [event for output in outputs for event in output]
    _assert_block_lifecycle(events)
    message = assemble_claude_message(events)
    assert message is not None
    assert message["content"] == [{"type": "text", "text": expected_text}]
    assert outputs[2] == []


@pytest.mark.parametrize("function_schemas", [None, {}], ids=["ordinary", "validated"])
def test_refusal_done_fallback_is_scoped_to_each_content_part(
    function_schemas: dict | None,
) -> None:
    content = [
        {"type": "output_text", "text": "Before."},
        {"type": "refusal", "refusal": " I cannot help. "},
        {"type": "refusal", "refusal": "Another refusal."},
        {"type": "refusal", "refusal": " I cannot help. "},
        {"type": "output_text", "text": "After."},
    ]
    item = {"type": "message", "id": "msg_mixed", "content": content}
    codex_events = [{"type": "response.created", "response": {"id": "resp_mixed"}}]
    for content_index, part in enumerate(content):
        identity = {"item_id": "msg_mixed", "output_index": 0, "content_index": content_index}
        is_refusal = part["type"] == "refusal"
        field = "refusal" if is_refusal else "text"
        codex_events.append({"type": "response.content_part.added", **identity,
                             "part": {"type": part["type"], field: ""}})
        if content_index not in (1, 3):
            codex_events.append({"type": "response.refusal.delta" if is_refusal else "response.output_text.delta",
                                 **identity, "delta": part[field]})
        if is_refusal:
            codex_events.append({"type": "response.refusal.done", **identity, "refusal": part[field]})
        codex_events.append({"type": "response.content_part.done", **identity, "part": part})
    codex_events.extend([
        {"type": "response.output_item.done", "output_index": 0, "item": item},
        {"type": "response.completed", "response": {"output": [item]}},
    ])
    outputs = _run_responses_stream(codex_events, function_schemas)
    events = [event for output in outputs for event in output]
    _assert_block_lifecycle(events)
    message = assemble_claude_message(events)
    assert message is not None
    assert message["content"] == [
        {"type": "text", "text": part.get("refusal", part.get("text"))} for part in content
    ]
    assert outputs[-2] == []


@pytest.mark.parametrize("function_schemas", [None, {}], ids=["ordinary", "validated"])
@pytest.mark.parametrize("has_part_added", [False, True], ids=["done-only", "part-added"])
def test_refusal_content_part_done_recovers_text_without_refusal_events(
    function_schemas: dict | None, has_part_added: bool,
) -> None:
    refusal = "  I cannot help.\n"
    identity = {"item_id": "msg_part", "output_index": 0, "content_index": 0}
    done = {"type": "response.content_part.done", **identity,
            "part": {"type": "refusal", "refusal": refusal}}
    codex_events = [{"type": "response.created", "response": {"id": "resp_part"}}]
    if has_part_added:
        codex_events.append({"type": "response.content_part.added", **identity,
                             "part": {"type": "refusal", "refusal": ""}})
    codex_events.extend([done, done, {"type": "response.completed", "response": {"output": []}}])
    outputs = _run_responses_stream(codex_events, function_schemas)
    events = [event for output in outputs for event in output]
    _assert_block_lifecycle(events)
    message = assemble_claude_message(events)
    assert message is not None
    assert message["content"] == [{"type": "text", "text": refusal}]
    assert outputs[-2] == []


@pytest.mark.parametrize("function_schemas", [None, {}], ids=["ordinary", "validated"])
@pytest.mark.parametrize("terminal_type", ["response.completed", "response.incomplete"])
@pytest.mark.parametrize("content,expected_text", [
    ([{"type": "refusal", "refusal": "I cannot help."}], "I cannot help."),
    ([{"type": "output_text", "text": "Before. "},
      {"type": "refusal", "refusal": "I cannot help. "},
      {"type": "output_text", "text": "After."}], "Before. I cannot help. After."),
], ids=["refusal-only", "mixed-content"])
def test_terminal_message_fallback_preserves_refusal_text(
    function_schemas: dict | None, terminal_type: str, content: list[dict], expected_text: str,
) -> None:
    response = {"output": [{"type": "message", "id": "msg_terminal", "content": content}],
                "usage": {"input_tokens": 10, "output_tokens": 9}}
    if terminal_type == "response.incomplete":
        response["incomplete_details"] = {"reason": "max_output_tokens"}
    outputs = _run_responses_stream([
        {"type": "response.created", "response": {"id": "resp_terminal"}},
        {"type": terminal_type, "response": response},
    ], function_schemas)
    events = [event for output in outputs for event in output]
    _assert_block_lifecycle(events)
    message = assemble_claude_message(events)
    assert message is not None
    assert message["content"] == [{"type": "text", "text": expected_text}]
    assert message["stop_reason"] == ("max_tokens" if terminal_type == "response.incomplete" else "end_turn")
    assert message["usage"] == {"input_tokens": 10, "output_tokens": 9}


@pytest.mark.parametrize("function_schemas", [None, {}], ids=["ordinary", "validated"])
@pytest.mark.parametrize("recovery", ["item", "terminal"])
@pytest.mark.parametrize("streamed_type", ["output_text", "refusal"])
def test_message_fallback_recovers_unstreamed_parts_after_a_text_delta(
    function_schemas: dict | None, recovery: str, streamed_type: str,
) -> None:
    first = ({"type": "output_text", "text": "Before. "} if streamed_type == "output_text"
             else {"type": "refusal", "refusal": "First refusal. "})
    content = [first, {"type": "refusal", "refusal": "I cannot help. "},
               {"type": "output_text", "text": "After."}]
    item = {"type": "message", "id": "msg_recovery", "content": content}
    identity = {"item_id": "msg_recovery", "output_index": 0, "content_index": 0}
    first_text = first.get("refusal", first.get("text"))
    codex_events = [
        {"type": "response.created", "response": {"id": "resp_recovery"}},
        {"type": "response.content_part.added", **identity, "part": {"type": streamed_type}},
        {"type": "response.refusal.delta" if streamed_type == "refusal" else "response.output_text.delta",
         **identity, "delta": first_text},
        {"type": "response.content_part.done", **identity, "part": first},
    ]
    if recovery == "item":
        codex_events.extend([
            {"type": "response.output_item.done", "output_index": 0, "item": item},
            {"type": "response.output_item.done", "output_index": 0, "item": item},
        ])
    codex_events.append({"type": "response.completed", "response": {"output": [item]}})
    outputs = _run_responses_stream(codex_events, function_schemas)
    events = [event for output in outputs for event in output]
    _assert_block_lifecycle(events)
    message = assemble_claude_message(events)
    assert message is not None
    assert message["content"] == [{"type": "text", "text": first_text},
                                  {"type": "text", "text": "I cannot help. After."}]
    if recovery == "item":
        assert outputs[-2] == []


@pytest.mark.parametrize("function_schemas", [None, {}], ids=["ordinary", "validated"])
@pytest.mark.parametrize("recovery", ["item", "terminal"])
def test_identical_refusals_in_distinct_message_items_are_not_deduplicated(
    function_schemas: dict | None, recovery: str,
) -> None:
    items = [{"type": "message", "id": f"msg_{index}",
              "content": [{"type": "refusal", "refusal": "I cannot help."}]} for index in range(2)]
    codex_events = [
        {"type": "response.created", "response": {"id": "resp_distinct"}},
        {"type": "response.refusal.delta", "output_index": 0, "content_index": 0,
         "item_id": "msg_0", "delta": "I cannot help."},
        {"type": "response.content_part.done", "output_index": 0, "content_index": 0,
         "item_id": "msg_0", "part": items[0]["content"][0]},
    ]
    if recovery == "item":
        for output_index, item in enumerate(items):
            codex_events.extend([
                {"type": "response.output_item.done", "output_index": output_index, "item": item},
                {"type": "response.output_item.done", "output_index": output_index, "item": item},
            ])
    codex_events.append({"type": "response.completed", "response": {"output": items}})
    outputs = _run_responses_stream(codex_events, function_schemas)
    events = [event for output in outputs for event in output]
    _assert_block_lifecycle(events)
    message = assemble_claude_message(events)
    assert message is not None
    assert message["content"] == [{"type": "text", "text": "I cannot help."}] * 2


@pytest.mark.parametrize("function_schemas", [None, {"lookup": {"type": "object"}}],
                         ids=["ordinary", "validated"])
def test_refusal_deltas_preserve_thinking_tools_and_usage(
    function_schemas: dict | None,
) -> None:
    outputs = _run_responses_stream([
        {"type": "response.created", "response": {"id": "resp_controls"}},
        {"type": "response.output_item.added", "output_index": 0,
         "item": {"type": "reasoning"}},
        {"type": "response.reasoning_summary_text.delta", "delta": "Thinking."},
        {"type": "response.output_item.done", "output_index": 0,
         "item": {"type": "reasoning", "encrypted_content": "reasoning_signature"}},
        {"type": "response.refusal.delta", "output_index": 1, "content_index": 0,
         "delta": "I cannot help."},
        {"type": "response.refusal.done", "output_index": 1, "content_index": 0,
         "refusal": "I cannot help."},
        {"type": "response.output_item.added", "output_index": 2,
         "item": {"type": "function_call", "id": "item_tool", "call_id": "call_tool", "name": "lookup"}},
        {"type": "response.function_call_arguments.delta", "output_index": 2,
         "delta": '{"query":"safe"}'},
        {"type": "response.output_item.done", "output_index": 2,
         "item": {"type": "function_call", "id": "item_tool", "call_id": "call_tool", "name": "lookup",
                  "arguments": '{"query":"safe"}'}},
        {"type": "response.output_text.delta", "output_index": 3, "content_index": 0,
         "delta": "Ordinary text."},
        {"type": "response.completed", "response": {"output": [],
         "usage": {"input_tokens": 12, "output_tokens": 9, "input_tokens_details": {"cached_tokens": 2}}}},
    ], function_schemas)
    events = [event for output in outputs for event in output]
    _assert_block_lifecycle(events)
    message = assemble_claude_message(events)
    assert message is not None
    assert message["content"] == [
        {"type": "thinking", "thinking": "Thinking.", "signature": "reasoning_signature"},
        {"type": "text", "text": "I cannot help."},
        {"type": "tool_use", "id": "call_tool", "name": "lookup", "input": {"query": "safe"}},
        {"type": "text", "text": "Ordinary text."},
    ]
    assert message["stop_reason"] == "tool_use"
    assert message["usage"] == {"input_tokens": 10, "output_tokens": 9, "cache_read_input_tokens": 2}


@pytest.mark.parametrize("function_schemas", [None, {}], ids=["ordinary", "validated"])
@pytest.mark.parametrize("is_streaming", [False, True], ids=["aggregate", "stream"])
@pytest.mark.parametrize("delivery", ["deltas", "item", "terminal"])
def test_refusal_text_reaches_both_responses_relay_modes(
    function_schemas: dict | None, is_streaming: bool, delivery: str,
) -> None:
    from claudex.relay.openai_backend import _aggregate_claude_response, _translate_claude_sse

    refusal = "  I cannot help.\n"
    item = {"type": "message", "id": "msg_relay",
            "content": [{"type": "refusal", "refusal": refusal}]}
    codex_events = [{"type": "response.created", "response": {"id": "resp_relay"}}]
    if delivery == "deltas":
        codex_events.append({"type": "response.refusal.delta", "output_index": 0,
                             "content_index": 0, "delta": refusal})
    elif delivery == "item":
        codex_events.append({"type": "response.output_item.done", "output_index": 0, "item": item})
    codex_events.append({"type": "response.completed", "response": {
        "output": [item] if delivery == "terminal" else [],
        "usage": {"input_tokens": 10, "output_tokens": 9},
    }})
    closed = []

    async def upstream():
        try:
            for event in codex_events:
                yield event
        finally:
            closed.append(True)

    async def relay() -> dict:
        request = {"model": "claude-opus-4-6"}
        if is_streaming:
            wire = "".join([chunk async for chunk in _translate_claude_sse(
                request, upstream(), function_schemas=function_schemas,
            )])
            events = []
            for frame in wire.split("\n\n"):
                if not frame:
                    continue
                event_line, data_line = frame.split("\n", 1)
                events.append((event_line.removeprefix("event: "),
                               json.loads(data_line.removeprefix("data: "))))
            _assert_block_lifecycle(events)
            message = assemble_claude_message(events)
            assert message is not None
            return message
        response = await _aggregate_claude_response(
            request, upstream(), function_schemas=function_schemas,
        )
        assert response.status_code == 200
        return json.loads(response.body)

    message = asyncio.run(relay())
    assert message["content"] == [{"type": "text", "text": refusal}]
    assert message["stop_reason"] == "end_turn"
    assert message["usage"] == {"input_tokens": 10, "output_tokens": 9}
    assert closed == [True]


@pytest.mark.parametrize("function_schemas", [None, {}], ids=["ordinary", "validated"])
@pytest.mark.parametrize("is_streaming", [False, True], ids=["aggregate", "stream"])
def test_completed_text_part_precedes_streamed_refusal_in_both_relay_modes(
    function_schemas: dict | None, is_streaming: bool,
) -> None:
    from claudex.relay.openai_backend import _aggregate_claude_response, _translate_claude_sse

    text_part = {"type": "output_text", "text": "Before. "}
    refusal_part = {"type": "refusal", "refusal": "I cannot help."}
    item = {"type": "message", "id": "msg_order", "role": "assistant",
            "content": [text_part, refusal_part]}
    identity = {"item_id": "msg_order", "output_index": 0}
    codex_events = [
        {"type": "response.created", "response": {"id": "resp_order"}},
        {"type": "response.output_item.added", "output_index": 0, "item": {**item, "content": []}},
        {"type": "response.content_part.added", **identity, "content_index": 0,
         "part": {"type": "output_text", "text": ""}},
        {"type": "response.content_part.done", **identity, "content_index": 0, "part": text_part},
        {"type": "response.content_part.added", **identity, "content_index": 1,
         "part": {"type": "refusal", "refusal": ""}},
        {"type": "response.refusal.delta", **identity, "content_index": 1, "delta": "I cannot help."},
        {"type": "response.refusal.done", **identity, "content_index": 1, "refusal": "I cannot help."},
        {"type": "response.content_part.done", **identity, "content_index": 1, "part": refusal_part},
        {"type": "response.output_item.done", "output_index": 0, "item": item},
        {"type": "response.completed", "response": {"output": [item],
         "usage": {"input_tokens": 10, "output_tokens": 9}}},
    ]
    emitted_events: list[tuple[str, dict]] = []
    closed = []

    async def upstream():
        try:
            for event in codex_events:
                if is_streaming and event["type"] == "response.refusal.delta":
                    assert [payload["delta"]["text"] for name, payload in emitted_events
                            if name == "content_block_delta"
                            and payload["delta"]["type"] == "text_delta"] == ["Before. "]
                yield event
        finally:
            closed.append(True)

    async def relay() -> dict:
        request = {"model": "claude-opus-4-6"}
        if is_streaming:
            async for chunk in _translate_claude_sse(
                request, upstream(), function_schemas=function_schemas,
            ):
                payload = json.loads(chunk.split("data: ", 1)[1])
                emitted_events.append((payload["type"], payload))
            _assert_block_lifecycle(emitted_events)
            message = assemble_claude_message(emitted_events)
            assert message is not None
            return message
        response = await _aggregate_claude_response(
            request, upstream(), function_schemas=function_schemas,
        )
        assert response.status_code == 200
        return json.loads(response.body)

    message = asyncio.run(relay())
    assert message["content"] == [{"type": "text", "text": "Before. "},
                                  {"type": "text", "text": "I cannot help."}]
    assert message["stop_reason"] == "end_turn"
    assert message["usage"] == {"input_tokens": 10, "output_tokens": 9}
    assert closed == [True]


def test_error_event_translates_to_claude_error() -> None:
    events = _run_stream(
        {}, [{"type": "error", "error": {"type": "rate_limit_error", "message": "slow down"}}]
    )
    assert events == [
        (
            "error",
            {"type": "error", "error": {"type": "rate_limit_error", "message": "slow down"}},
        )
    ]


def test_context_overflow_error_is_rewritten_for_claude_compaction() -> None:
    # Claude Code only triggers compaction when the message contains the
    # literal phrase "prompt is too long".
    events = _run_stream(
        {},
        [
            {
                "type": "error",
                "error": {
                    "type": "invalid_request_error",
                    "code": "context_length_exceeded",
                    "message": "Your input exceeds the context window of this model.",
                },
            }
        ],
    )
    [(event_name, payload)] = events
    assert event_name == "error"
    assert payload["error"]["type"] == "invalid_request_error"
    assert payload["error"]["message"] == (
        "prompt is too long: Your input exceeds the context window of this model."
    )


def test_context_overflow_is_detected_by_message_phrase_without_code() -> None:
    events = _run_stream(
        {},
        [
            {
                "type": "response.failed",
                "response": {"error": {"message": "Request contains too many tokens."}},
            }
        ],
    )
    [(_, payload)] = events
    assert payload["error"]["type"] == "invalid_request_error"
    assert payload["error"]["message"] == "prompt is too long: Request contains too many tokens."


def test_failed_response_without_context_overflow_stays_api_error() -> None:
    events = _run_stream(
        {},
        [{"type": "response.failed", "response": {"error": {"message": "upstream exploded"}}}],
    )
    [(_, payload)] = events
    assert payload["error"] == {"type": "api_error", "message": "upstream exploded"}


def test_prompt_too_long_message_is_not_double_prefixed() -> None:
    events = _run_stream(
        {},
        [
            {
                "type": "error",
                "error": {
                    "code": "context_length_exceeded",
                    "message": "prompt is too long: 300000 tokens > 272000 maximum",
                },
            }
        ],
    )
    [(_, payload)] = events
    assert payload["error"]["message"] == "prompt is too long: 300000 tokens > 272000 maximum"


def test_context_overflow_error_event_synthesizes_numeric_pair_with_context_window() -> None:
    claude_request = {"model": "claude-opus-4-6", "messages": [{"role": "user", "content": "hi"}]}
    events = _run_stream(
        claude_request,
        [
            {
                "type": "error",
                "error": {
                    "type": "invalid_request_error",
                    "code": "context_length_exceeded",
                    "message": "Your input exceeds the context window of this model.",
                },
            }
        ],
        context_window=272000,
    )
    [(_, payload)] = events
    message = payload["error"]["message"]
    match = _CLIENT_OVERFLOW_RE.search(message)
    assert match is not None
    assert int(match.group(1)) > int(match.group(2))
    assert "Your input exceeds the context window of this model." in message


def test_context_overflow_failed_event_synthesizes_numeric_pair_with_context_window() -> None:
    claude_request = {"model": "claude-opus-4-6", "messages": [{"role": "user", "content": "hi"}]}
    events = _run_stream(
        claude_request,
        [
            {
                "type": "response.failed",
                "response": {
                    "error": {
                        "code": "context_length_exceeded",
                        "message": "Backend refused: maximum context length exceeded.",
                    }
                },
            }
        ],
        context_window=272000,
    )
    [(_, payload)] = events
    message = payload["error"]["message"]
    match = _CLIENT_OVERFLOW_RE.search(message)
    assert match is not None
    assert int(match.group(1)) > int(match.group(2))
    assert "Backend refused: maximum context length exceeded." in message


def test_estimate_overflow_prompt_tokens_is_not_called_for_successful_events(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = _count_estimate_calls(monkeypatch)
    _run_stream(
        {"model": "claude-opus-4-6"},
        [
            {"type": "response.created", "response": {"id": "resp_1", "model": "gpt-5.5"}},
            {"type": "response.output_text.delta", "delta": "hi"},
            {
                "type": "response.completed",
                "response": {"id": "resp_1", "usage": {}, "output": []},
            },
        ],
        context_window=272000,
    )
    assert calls == []


def test_estimate_overflow_prompt_tokens_is_not_called_for_non_overflow_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = _count_estimate_calls(monkeypatch)
    _run_stream(
        {},
        [{"type": "error", "error": {"type": "rate_limit_error", "message": "slow down"}}],
        context_window=272000,
    )
    assert calls == []


def test_estimate_overflow_prompt_tokens_is_called_once_for_overflow_error_event(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = _count_estimate_calls(monkeypatch)
    _run_stream(
        {},
        [
            {
                "type": "error",
                "error": {
                    "type": "invalid_request_error",
                    "code": "context_length_exceeded",
                    "message": "Your input exceeds the context window of this model.",
                },
            }
        ],
        context_window=272000,
    )
    assert len(calls) == 1


def test_estimate_overflow_prompt_tokens_is_called_once_for_overflow_failed_event(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = _count_estimate_calls(monkeypatch)
    _run_stream(
        {},
        [
            {
                "type": "response.failed",
                "response": {
                    "error": {
                        "code": "context_length_exceeded",
                        "message": "Backend refused: maximum context length exceeded.",
                    }
                },
            }
        ],
        context_window=272000,
    )
    assert len(calls) == 1


def test_context_overflow_clamp_applies_floor_for_small_request() -> None:
    claude_request = {"model": "m"}
    events = _run_stream(
        claude_request,
        [
            {
                "type": "error",
                "error": {"code": "context_length_exceeded", "message": "too many tokens"},
            }
        ],
        context_window=272000,
    )
    [(_, payload)] = events
    match = _CLIENT_OVERFLOW_RE.search(payload["error"]["message"])
    assert match is not None
    assert int(match.group(1)) == (272000 * 110 + 99) // 100


def test_context_overflow_reports_char_based_estimate_above_floor() -> None:
    claude_request = {"model": "m", "messages": [{"role": "user", "content": "x" * 2_000_000}]}
    floor = (272000 * 110 + 99) // 100
    expected = context_overflow.estimate_overflow_prompt_tokens(claude_request)
    assert expected > floor  # sanity check that this fixture exercises the char-based branch

    events = _run_stream(
        claude_request,
        [
            {
                "type": "error",
                "error": {"code": "context_length_exceeded", "message": "too many tokens"},
            }
        ],
        context_window=272000,
    )
    [(_, payload)] = events
    match = _CLIENT_OVERFLOW_RE.search(payload["error"]["message"])
    assert match is not None
    assert int(match.group(1)) == expected


def test_context_overflow_without_context_window_prefixes_the_upstream_message() -> None:
    message = context_overflow.rewrite_context_overflow_message(
        "context_length_exceeded", "Your input exceeds the context window of this model."
    )
    assert message == "prompt is too long: Your input exceeds the context window of this model."


def test_non_overflow_error_with_context_window_is_unaffected() -> None:
    events = _run_stream(
        {"model": "m"},
        [{"type": "error", "error": {"type": "rate_limit_error", "message": "slow down"}}],
        context_window=272000,
    )
    assert events == [
        ("error", {"type": "error", "error": {"type": "rate_limit_error", "message": "slow down"}})
    ]


def test_rewrite_context_overflow_message_is_idempotent_with_enrichment() -> None:
    claude_request = {"model": "m"}
    estimated_tokens = context_overflow.estimate_overflow_prompt_tokens(claude_request)
    first = context_overflow.rewrite_context_overflow_message(
        "context_length_exceeded",
        "too many tokens",
        estimated_tokens=estimated_tokens,
        context_window=272000,
    )
    second = context_overflow.rewrite_context_overflow_message(
        "context_length_exceeded",
        first,
        estimated_tokens=estimated_tokens,
        context_window=272000,
    )
    assert second == first


def test_rewrite_context_overflow_message_is_idempotent_after_neutralization() -> None:
    first = context_overflow.rewrite_context_overflow_message("context_length_exceeded", "100 tokens > 200")
    second = context_overflow.rewrite_context_overflow_message("context_length_exceeded", first)
    assert second == first
    assert _CLIENT_OVERFLOW_RE.search(first) is None


def test_invalid_numeric_pair_with_enrichment_synthesizes_valid_pair() -> None:
    claude_request = {"model": "m"}
    estimated_tokens = context_overflow.estimate_overflow_prompt_tokens(claude_request)
    message = context_overflow.rewrite_context_overflow_message(
        "context_length_exceeded",
        "prompt is too long: 100 tokens > 200",
        estimated_tokens=estimated_tokens,
        context_window=272000,
    )
    match = _CLIENT_OVERFLOW_RE.search(message)
    assert match is not None
    assert int(match.group(1)) > int(match.group(2))


def test_enriched_message_contains_exactly_one_parseable_pair() -> None:
    # The appended original text is neutralized, so the synthesized pair is
    # the only one any regex-match strategy (first, last, all) can extract.
    claude_request = {"model": "m"}
    message = context_overflow.rewrite_context_overflow_message(
        "context_length_exceeded",
        "prompt is too long: 100 tokens > 200",
        estimated_tokens=context_overflow.estimate_overflow_prompt_tokens(claude_request),
        context_window=272000,
    )
    matches = list(_CLIENT_OVERFLOW_RE.finditer(message))
    assert len(matches) == 1
    assert int(matches[0].group(1)) > int(matches[0].group(2)) == 272000
    # The original numbers stay visible for observability, just unparseable.
    assert "100 tokens / 200" in message


def test_invalid_numeric_pair_without_enrichment_is_neutralized() -> None:
    message = context_overflow.rewrite_context_overflow_message(
        "context_length_exceeded", "prompt is too long: 100 tokens > 200"
    )
    assert _CLIENT_OVERFLOW_RE.search(message) is None
    assert "prompt is too long" in message.lower()


def test_phraseless_invalid_pair_does_not_mint_a_poison_pair() -> None:
    message = context_overflow.rewrite_context_overflow_message("context_length_exceeded", "100 tokens > 200")
    assert "prompt is too long" in message.lower()
    assert _CLIENT_OVERFLOW_RE.search(message) is None


def test_phraseless_valid_pair_is_preserved_after_adding_overflow_prefix() -> None:
    message = context_overflow.rewrite_context_overflow_message("context_length_exceeded", "300 tokens > 200")
    match = _CLIENT_OVERFLOW_RE.search(message)
    assert match is not None
    assert int(match.group(1)) > int(match.group(2))


def test_invalid_pair_followed_by_second_numeric_phrase_has_no_match() -> None:
    message = context_overflow.rewrite_context_overflow_message(
        "context_length_exceeded", "100 tokens > 200 then retried with 300 tokens > 400"
    )
    assert _CLIENT_OVERFLOW_RE.search(message) is None


def test_estimate_overflow_prompt_tokens_matches_ceil_chars_over_3_2() -> None:
    claude_request = {"model": "m", "messages": [{"role": "user", "content": "x" * 100}]}
    chars = len(json.dumps(claude_request, ensure_ascii=False))
    assert context_overflow.estimate_overflow_prompt_tokens(claude_request) == (chars * 5 + 15) // 16


def test_overlong_numeric_capture_with_enrichment_synthesizes_valid_pair() -> None:
    # A capture beyond sys.get_int_max_str_digits() must not raise; the pair
    # is treated as invalid and the authoritative numbers are synthesized.
    huge = "9" * 5000
    message = context_overflow.rewrite_context_overflow_message(
        "context_length_exceeded",
        f"prompt is too long: {huge} tokens > 200",
        estimated_tokens=10,
        context_window=272_000,
    )
    match = _CLIENT_OVERFLOW_RE.search(message)
    assert match is not None
    assert int(match.group(1)) > int(match.group(2)) == 272_000


def test_overlong_numeric_capture_without_enrichment_is_neutralized() -> None:
    huge = "9" * 5000
    message = context_overflow.rewrite_context_overflow_message(
        "context_length_exceeded", f"prompt is too long: {huge} tokens > 200"
    )
    assert _CLIENT_OVERFLOW_RE.search(message) is None
    assert "prompt is too long" in message.lower()


@pytest.mark.parametrize("pair", ["٩٩٩ tokens > ١٠", "299200 tokens > ٢٧٢٠٠٠"])
def test_unicode_numerals_are_not_treated_as_client_parseable(pair: str) -> None:
    # JavaScript's \d matches ASCII digits only; a pair written with Unicode
    # decimal digits must not be preserved as if the client could parse it.
    message = context_overflow.rewrite_context_overflow_message(
        "context_length_exceeded",
        f"prompt is too long: {pair}",
        estimated_tokens=10,
        context_window=272_000,
    )
    match = _CLIENT_OVERFLOW_RE.search(message)
    assert match is not None
    assert int(match.group(2)) == 272_000


def test_tool_names_are_restored_from_shortened_form() -> None:
    long_name = "mcp__really-long-server-name-that-goes-on-forever__" + "t" * 40
    claude_request = {"tools": [{"name": long_name}]}

    from claudex.translate.claude_to_codex import build_tool_name_shortening_map

    short_name = build_tool_name_shortening_map(claude_request)[long_name]
    assert short_name != long_name

    events = _run_stream(
        claude_request,
        [
            {"type": "response.created", "response": {"id": "resp_4", "model": "gpt-5.5"}},
            {
                "type": "response.output_item.added",
                "output_index": 0,
                "item": {"type": "function_call", "call_id": "call_2", "name": short_name},
            },
            {
                "type": "response.output_item.done",
                "output_index": 0,
                "item": {"type": "function_call", "call_id": "call_2", "name": short_name},
            },
        ],
    )
    tool_start = next(payload for name, payload in events if name == "content_block_start")
    assert tool_start["content_block"]["name"] == long_name


def test_non_stream_aggregation_from_stream_events() -> None:
    # The Codex backend returns an empty response.output when store=false, so
    # non-streaming responses are assembled from the translated stream events.
    events = _run_stream(
        {"model": "claude-sonnet-4-5", "tools": [{"name": "read_file"}]},
        [
            {"type": "response.created", "response": {"id": "resp_5", "model": "gpt-5.5"}},
            {"type": "response.output_item.added", "output_index": 0, "item": {"type": "reasoning"}},
            {"type": "response.reasoning_summary_part.added", "output_index": 0},
            {"type": "response.reasoning_summary_text.delta", "delta": "let me think"},
            {
                "type": "response.output_item.done",
                "output_index": 0,
                "item": {"type": "reasoning", "encrypted_content": "gAAAAABsig2"},
            },
            {"type": "response.output_text.delta", "delta": "the answer"},
            {
                "type": "response.output_item.added",
                "output_index": 2,
                "item": {"type": "function_call", "call_id": "call_3", "name": "read_file"},
            },
            {
                "type": "response.function_call_arguments.delta",
                "output_index": 2,
                "delta": '{"path": "/tmp/y"}',
            },
            {
                "type": "response.output_item.done",
                "output_index": 2,
                "item": {"type": "function_call", "call_id": "call_3", "name": "read_file"},
            },
            {
                "type": "response.completed",
                "response": {
                    "id": "resp_5",
                    "usage": {
                        "input_tokens": 10,
                        "output_tokens": 5,
                        "input_tokens_details": {"cached_tokens": 4},
                    },
                    "output": [],
                },
            },
        ],
    )

    message = assemble_claude_message(events)
    assert message is not None
    assert message["id"] == "resp_5"
    assert message["model"] == "claude-sonnet-4-5"
    assert message["stop_reason"] == "tool_use"
    assert message["usage"] == {
        "input_tokens": 6,
        "output_tokens": 5,
        "cache_read_input_tokens": 4,
    }
    assert message["content"] == [
        {"type": "thinking", "thinking": "let me think", "signature": "gAAAAABsig2"},
        {"type": "text", "text": "the answer"},
        {"type": "tool_use", "id": "call_3", "name": "read_file", "input": {"path": "/tmp/y"}},
    ]


def test_assemble_returns_none_without_message_start() -> None:
    assert assemble_claude_message([]) is None


def test_web_search_call_emits_server_tool_use_and_result() -> None:
    events = _run_stream(
        {"tools": [{"type": "web_search_20250305", "name": "web_search"}]},
        [
            {"type": "response.created", "response": {"id": "resp_7", "model": "gpt-5.6-sol"}},
            {
                "type": "response.output_item.done",
                "output_index": 0,
                "item": {
                    "type": "web_search_call",
                    "id": "ws_1",
                    "status": "completed",
                    "action": {"type": "search", "query": "python 3.13 release date"},
                    "results": [
                        {"title": "Python 3.13", "url": "https://docs.python.org/3.13/"},
                        {"title": "", "url": "https://python.org/news"},
                        {"title": "no url entry"},
                    ],
                },
            },
            {"type": "response.output_text.delta", "delta": "Python 3.13 released in 2024."},
            {
                "type": "response.completed",
                "response": {"id": "resp_7", "usage": {}, "output": []},
            },
        ],
    )

    names = [name for name, _ in events]
    assert names == [
        "message_start",
        "content_block_start",  # server_tool_use (index 0)
        "content_block_delta",  # input_json_delta {"query": ...}
        "content_block_stop",
        "content_block_start",  # web_search_tool_result (index 1)
        "content_block_stop",
        "content_block_start",  # text (index 2)
        "content_block_delta",
        "content_block_stop",
        "message_delta",
        "message_stop",
    ]

    tool_use_start = events[1][1]
    assert tool_use_start["index"] == 0
    tool_use_id = tool_use_start["content_block"]["id"]
    assert re.fullmatch(r"srvtoolu_[a-zA-Z0-9_]+", tool_use_id)
    assert tool_use_start["content_block"] == {
        "type": "server_tool_use",
        "id": tool_use_id,
        "name": "web_search",
        "input": {},
    }
    assert json.loads(events[2][1]["delta"]["partial_json"]) == {
        "query": "python 3.13 release date"
    }

    result_start = events[4][1]
    assert result_start["index"] == 1
    assert result_start["content_block"] == {
        "type": "web_search_tool_result",
        "tool_use_id": tool_use_id,
        "content": [
            {
                "type": "web_search_result",
                "title": "Python 3.13",
                "url": "https://docs.python.org/3.13/",
                "page_age": None,
            },
            {
                "type": "web_search_result",
                "title": "https://python.org/news",
                "url": "https://python.org/news",
                "page_age": None,
            },
        ],
    }

    # Duplicate done events for the same id must not emit blocks twice.
    assert names.count("message_delta") == 1
    assert events[9][1]["delta"]["stop_reason"] == "end_turn"

    message = assemble_claude_message(events)
    assert message is not None
    assert [block["type"] for block in message["content"]] == [
        "server_tool_use",
        "web_search_tool_result",
        "text",
    ]
    assert message["content"][0]["input"] == {"query": "python 3.13 release date"}


def test_duplicate_web_search_done_is_deduplicated() -> None:
    done_event = {
        "type": "response.output_item.done",
        "output_index": 0,
        "item": {
            "type": "web_search_call",
            "id": "ws_2",
            "action": {"type": "search", "query": "q"},
        },
    }
    events = _run_stream(
        {},
        [
            {"type": "response.created", "response": {"id": "resp_8", "model": "gpt-5.6-sol"}},
            done_event,
            done_event,
        ],
    )
    block_starts = [payload for name, payload in events if name == "content_block_start"]
    assert len(block_starts) == 2  # one server_tool_use + one result, not four


def test_incomplete_response_maps_max_tokens_stop_reason() -> None:
    events = _run_stream(
        {},
        [
            {"type": "response.created", "response": {"id": "resp_6", "model": "gpt-5.5"}},
            {"type": "response.output_text.delta", "delta": "partial"},
            {
                "type": "response.incomplete",
                "response": {
                    "id": "resp_6",
                    "incomplete_details": {"reason": "max_output_tokens"},
                    "usage": {},
                    "output": [],
                },
            },
        ],
    )
    message_delta = next(payload for name, payload in events if name == "message_delta")
    assert message_delta["delta"]["stop_reason"] == "max_tokens"


@pytest.mark.parametrize(
    ("item_fields", "event_fields"),
    [
        ({"id": "ws_1"}, {}),
        ({"id": "ws-with.dots/검색"}, {}),
        ({"id": "srvtoolu_native"}, {}),
        ({"output_item_id": "search-1"}, {}),
        ({"call_id": "call-1"}, {}),
        ({}, {"item_id": "ws-1"}),
        ({}, {"id": "event-1"}),
        ({"id": "  "}, {"output_index": 0}),
    ],
)
def test_web_search_ids_are_valid_paired_and_deduplicated(
    item_fields: dict, event_fields: dict
) -> None:
    done = {
        "type": "response.output_item.done",
        **event_fields,
        "item": {
            "type": "web_search_call",
            "action": {"type": "search", "query": "q"},
            **item_fields,
        },
    }
    events = _run_stream({}, [done, done])
    blocks = [payload["content_block"] for name, payload in events
              if name == "content_block_start"]
    assert len(blocks) == 2
    assert re.fullmatch(r"srvtoolu_[a-zA-Z0-9_]+", blocks[0]["id"])
    assert blocks[0]["id"].startswith("srvtoolu_gateway_")
    assert blocks[1]["tool_use_id"] == blocks[0]["id"]


def test_distinct_web_search_ids_do_not_collide_after_sanitization() -> None:
    events = _run_stream({}, [
        {
            "type": "response.output_item.done",
            "item": {
                "type": "web_search_call", "id": upstream_id,
                "action": {"type": "search", "query": "q"},
            },
        }
        for upstream_id in ("ws-a", "ws.a", "ws_a")
    ])
    blocks = [payload["content_block"] for name, payload in events
              if name == "content_block_start"]
    call_ids = [block["id"] for block in blocks if block["type"] == "server_tool_use"]
    result_ids = [block["tool_use_id"] for block in blocks
                  if block["type"] == "web_search_tool_result"]
    assert len(set(call_ids)) == 3
    assert result_ids == call_ids
    assert all(re.fullmatch(r"srvtoolu_[a-zA-Z0-9_]+", value) for value in call_ids)


@pytest.mark.parametrize("item_fields", [{}, {"id": "ws_1"}])
def test_web_search_ids_are_unique_across_responses(item_fields: dict) -> None:
    done = {
        "type": "response.output_item.done",
        "item": {
            "type": "web_search_call",
            "action": {"type": "search", "query": "q"},
            **item_fields,
        },
    }
    call_ids = []
    for _ in range(2):
        events = _run_stream({}, [done])
        blocks = [payload["content_block"] for name, payload in events
                  if name == "content_block_start"]
        assert re.fullmatch(r"srvtoolu_[a-zA-Z0-9_]+", blocks[0]["id"])
        assert blocks[1]["tool_use_id"] == blocks[0]["id"]
        call_ids.append(blocks[0]["id"])
    assert call_ids[0] != call_ids[1]


def test_response_uses_exact_prepared_active_map_for_inline_names() -> None:
    original = 'mcp__' + 'inline_service_' * 8 + '__lookup'
    from claudex.translate.tool_protocol import stable_tool_name
    alias = stable_tool_name(original)
    translator = CodexToClaudeStreamTranslator(
        {'messages': []}, tool_name_map={original: alias}
    )
    events = translator.translate_event({
        'type': 'response.output_item.added', 'output_index': 0,
        'item': {'type': 'function_call', 'call_id': 'call_inline', 'name': alias},
    })
    start = next(payload for name, payload in events if name == 'content_block_start')
    assert start['content_block']['name'] == original


@pytest.mark.parametrize('name', ['removed_tool', 'unknown_alias'])
def test_response_does_not_emit_undeclared_or_removed_tool_calls(name: str) -> None:
    from claudex.translate.claude_to_codex import TranslationError
    translator = CodexToClaudeStreamTranslator({'messages': []}, tool_name_map={'active': 'active'})
    with pytest.raises(TranslationError, match='undeclared or removed'):
        translator.translate_event({
            'type': 'response.output_item.added', 'output_index': 0,
            'item': {'type': 'function_call', 'call_id': 'call_bad', 'name': name},
        })
