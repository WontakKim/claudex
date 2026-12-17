"""Tests for pure gptpro conversation URL and turn extraction."""

from __future__ import annotations

from typing import Any

import pytest

from claudex.gptpro import conversation

NONCE = "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"
NONCE_MARKER = conversation.build_nonce_marker(NONCE)
CONVERSATION_ID = "0fdbc1f1-8f05-4cba-865b-b677490fba9c"
ASTRA_MODEL_SLUG = "gpt-6.3-astra-wm"
ASTRA_PRO_METADATA = {"model_slug": ASTRA_MODEL_SLUG, "thinking_effort": "ultra"}
GPT_6_PRO_METADATA = {"model_slug": "gpt-6-pro"}


def test_is_conversation_id_accepts_mixed_case_canonical_uuid() -> None:
    assert conversation.is_conversation_id(CONVERSATION_ID.upper())


@pytest.mark.parametrize(
    "value",
    [f"WEB:{CONVERSATION_ID}", "", None, 123],
)
def test_is_conversation_id_rejects_noncanonical_values(value: object) -> None:
    assert not conversation.is_conversation_id(value)


def test_build_conversation_url_normalizes_conversation_id() -> None:
    assert conversation.build_conversation_url(CONVERSATION_ID.upper()) == (
        f"https://chatgpt.com/c/{CONVERSATION_ID}"
    )


def test_build_conversation_url_rejects_invalid_id() -> None:
    with pytest.raises(ValueError, match="conversation_id"):
        conversation.build_conversation_url(f"WEB:{CONVERSATION_ID}")


def _node(
    node_id: str,
    parent: str | None,
    role: str,
    parts: list[object],
    *,
    content_type: str = "text",
    status: str | None = None,
    end_turn: bool | None = None,
    channel: str | None = None,
    recipient: str | None = None,
) -> dict[str, Any]:
    message: dict[str, Any] = {
        "author": {"role": role},
        "content": {"content_type": content_type, "parts": parts},
    }
    if status is not None:
        message["status"] = status
    if end_turn is not None:
        message["end_turn"] = end_turn
    if channel is not None:
        message["channel"] = channel
    if recipient is not None:
        message["recipient"] = recipient
    return {"id": node_id, "parent": parent, "message": message}


def _conversation(*nodes: dict[str, Any], current_node: str) -> dict[str, Any]:
    return {
        "mapping": {node["id"]: node for node in nodes},
        "current_node": current_node,
    }


@pytest.mark.parametrize("slug", ["gpt-6-thinking", "not-a-pro-model"])
def test_rejects_non_pro_model(slug: str) -> None:
    final = _node("final", "user", "assistant", ["answer"], end_turn=True)
    final["message"]["metadata"] = {
        "model_slug": slug, "resolved_model_slug": slug, "default_model_slug": slug,
    }
    fixture = _conversation(
        _node("user", None, "user", [NONCE_MARKER]), final, current_node="final",
    )

    turn = conversation.extract_assistant_turn(fixture, NONCE_MARKER)

    assert turn is not None and turn.finished
    assert turn.model_verification == "model_mismatch"


@pytest.mark.parametrize(
    ("metadata", "verification"),
    [
        ({"model_slug": "gpt-6-pro"}, "verified_pro"),
        ({"resolved_model_slug": "gpt-6-pro"}, "verified_pro"),
        ({"model_slug": "gpt-6-pro", "default_model_slug": "gpt-6-thinking"}, "verified_pro"),
        (ASTRA_PRO_METADATA, "verified_pro"),
        ({"model_slug": ASTRA_MODEL_SLUG, "thinking_effort": "min"}, "model_mismatch"),
        ({"model_slug": ASTRA_MODEL_SLUG, "thinking_effort": "standard"}, "model_mismatch"),
        ({"model_slug": ASTRA_MODEL_SLUG, "thinking_effort": "extended"}, "model_mismatch"),
        ({"model_slug": ASTRA_MODEL_SLUG, "thinking_effort": "xhigh"}, "model_mismatch"),
        ({"model_slug": ASTRA_MODEL_SLUG, "thinking_effort": "max"}, "model_mismatch"),
        ({"model_slug": ASTRA_MODEL_SLUG, "thinking_effort": "high"}, "model_unverified"),
        ({"model_slug": ASTRA_MODEL_SLUG}, "model_unverified"),
        ({"model_slug": ASTRA_MODEL_SLUG, "thinking_effort": ["ultra"]}, "model_unverified"),
        ({"model_slug": ASTRA_MODEL_SLUG, "thinking_effort": " ultra "}, "model_unverified"),
        ({"model_slug": ASTRA_MODEL_SLUG, "reasoning_effort": "ultra"}, "model_unverified"),
        ({"resolved_model_slug": ASTRA_MODEL_SLUG, "thinking_effort": "ultra"}, "verified_pro"),
        ({"default_model_slug": ASTRA_MODEL_SLUG, "thinking_effort": "ultra"}, "model_unverified"),
        ({**ASTRA_PRO_METADATA, "resolved_model_slug": ASTRA_MODEL_SLUG}, "verified_pro"),
        ({**ASTRA_PRO_METADATA, "resolved_model_slug": "gpt-6-pro"}, "model_unverified"),
        ({"model_slug": "gpt-6-thinking", "thinking_effort": "ultra"}, "model_mismatch"),
        ({"resolved_model_slug": "gpt-6-thinking"}, "model_mismatch"),
        (None, "model_unverified"),
        ("gpt-6-pro", "model_unverified"),
        ({"default_model_slug": "gpt-6-pro"}, "model_unverified"),
        ({"model_slug": ["gpt-6-pro"]}, "model_unverified"),
        ({"model_slug": " gpt-6-pro "}, "model_unverified"),
        ({"model_slug": "gpt-6-pro", "resolved_model_slug": None}, "model_unverified"),
        ({"model_slug": "gpt-6-pro", "resolved_model_slug": "gpt-6-thinking"}, "model_unverified"),
    ],
)
def test_verifies_selected_answer_ignoring_excluded_messages(
    metadata: object, verification: str,
) -> None:
    prior = _node("prior", "user", "assistant", ["earlier text"])
    user = _node("user", None, "user", [NONCE_MARKER])
    commentary = _node("commentary", "prior", "assistant", ["progress"], channel="commentary")
    final = _node("final", "commentary", "assistant", ["claimed gpt-6-pro"],
                  channel="final", end_turn=True)
    tool = _node("tool", "final", "tool", ["tool output"])
    later_user = _node("later-user", "tool", "user", ["another prompt"])
    later_answer = _node("later-answer", "later-user", "assistant", ["later answer"],
                         channel="final", end_turn=True)
    for node in (user, prior, commentary, tool, later_answer):
        node["message"]["metadata"] = {"model_slug": "gpt-6-thinking"}
    if metadata is not None:
        final["message"]["metadata"] = metadata
    fixture = _conversation(user, prior, commentary, final, tool, later_user, later_answer,
                            current_node="later-answer")

    turn = conversation.extract_assistant_turn(fixture, NONCE_MARKER)

    assert turn is not None and turn.finished
    assert turn.text == "claimed gpt-6-pro"
    assert turn.model_verification == verification


@pytest.mark.parametrize("channel", [None, "final"])
@pytest.mark.parametrize(
    ("first_metadata", "final_metadata", "verification"),
    [
        ({"model_slug": "gpt-6-thinking"}, GPT_6_PRO_METADATA, "model_mismatch"),
        ({}, GPT_6_PRO_METADATA, "model_unverified"),
        (GPT_6_PRO_METADATA, GPT_6_PRO_METADATA, "verified_pro"),
        ({"model_slug": ASTRA_MODEL_SLUG}, ASTRA_PRO_METADATA, "model_unverified"),
        (ASTRA_PRO_METADATA, {"model_slug": ASTRA_MODEL_SLUG}, "model_unverified"),
        (
            {"model_slug": ASTRA_MODEL_SLUG, "thinking_effort": "max"},
            ASTRA_PRO_METADATA,
            "model_mismatch",
        ),
        (ASTRA_PRO_METADATA, ASTRA_PRO_METADATA, "verified_pro"),
    ],
)
def test_verifies_every_contributing_answer_message(
    channel: str | None, first_metadata: dict[str, str], final_metadata: dict[str, str],
    verification: str,
) -> None:
    user = _node("user", None, "user", [NONCE_MARKER])
    first = _node("first", "user", "assistant", ["[notes](sandbox:/mnt/data/notes.md)"],
                  channel=channel)
    first["message"]["metadata"] = first_metadata
    final = _node("final", "first", "assistant", ["final answer"],
                  channel=channel, end_turn=True)
    final["message"]["metadata"] = final_metadata
    fixture = _conversation(user, first, final, current_node="final")

    turn = conversation.extract_assistant_turn(fixture, NONCE_MARKER)

    assert turn is not None and turn.finished
    assert turn.text == "[notes](sandbox:/mnt/data/notes.md)\n\nfinal answer"
    assert len(turn.file_references) == 1
    assert turn.model_verification == verification


@pytest.mark.parametrize(
    ("terminal_parts", "expected"),
    [([], "model_unverified"), (["answer"], "verified_pro")],
)
def test_verifies_answer_model_only_when_terminal_message_contains_answer_text(
    terminal_parts: list[object], expected: str,
) -> None:
    user = _node("user", None, "user", [NONCE_MARKER])
    draft = _node("draft", "user", "assistant", ["draft"], channel="final")
    draft["message"]["metadata"] = GPT_6_PRO_METADATA
    terminal = _node("terminal", "draft", "assistant", terminal_parts, channel="final", end_turn=True)
    terminal["message"]["metadata"] = GPT_6_PRO_METADATA
    fixture = _conversation(user, draft, terminal, current_node="terminal")

    turn = conversation.extract_assistant_turn(fixture, NONCE_MARKER)

    assert turn is not None and turn.finished
    assert turn.model_verification == expected


def test_extracts_nonce_anchored_text_parts_and_finished_state() -> None:
    fixture = _conversation(
        {"id": "root", "parent": None, "message": None},
        _node("user", "root", "user", ["review", NONCE_MARKER]),
        _node(
            "answer-1",
            "user",
            "assistant",
            ["Part one.", {"ignored": True}, "Still part one."],
            status="finished_successfully",
        ),
        _node(
            "thought",
            "answer-1",
            "assistant",
            ["private reasoning"],
            content_type="thoughts",
            status="finished_successfully",
        ),
        _node(
            "answer-2",
            "thought",
            "assistant",
            ["Part two."],
            end_turn=True,
        ),
        current_node="answer-2",
    )

    turn = conversation.extract_assistant_turn(fixture, NONCE_MARKER)

    assert turn == conversation.AssistantTurn(
        text="Part one.\nStill part one.\n\nPart two.", finished=True
    )


@pytest.mark.parametrize(
    ("status", "end_turn", "expected"),
    [
        ("finished_successfully", False, False),
        ("finished_successfully", None, False),
        ("finished_successfully", True, True),
        ("in_progress", True, True),
        ("in_progress", False, False),
        (None, None, False),
    ],
)
def test_finished_requires_end_turn_regardless_of_status(
    status: str | None, end_turn: bool | None, expected: bool
) -> None:
    fixture = _conversation(
        _node("user", None, "user", [NONCE_MARKER]),
        _node(
            "answer",
            "user",
            "assistant",
            ["answer"],
            status=status,
            end_turn=end_turn,
        ),
        current_node="answer",
    )

    turn = conversation.extract_assistant_turn(fixture, NONCE_MARKER)

    assert turn is not None
    assert turn.finished is expected


def test_nonce_marked_unanswered_user_returns_empty_unfinished_turn() -> None:
    fixture = _conversation(
        _node("user", None, "user", [NONCE_MARKER]), current_node="user"
    )

    assert conversation.extract_assistant_turn(
        fixture, NONCE_MARKER
    ) == conversation.AssistantTurn(text="", finished=False)


def test_nonce_anchored_turn_stops_at_the_next_user_message() -> None:
    fixture = _conversation(
        _node("original-user", None, "user", [NONCE_MARKER]),
        _node(
            "original-answer",
            "original-user",
            "assistant",
            ["Original answer."],
            end_turn=True,
        ),
        _node("next-user", "original-answer", "user", ["Unrelated question"]),
        _node(
            "next-answer", "next-user", "assistant", ["Unrelated answer."], end_turn=True
        ),
        current_node="next-answer",
    )

    assert conversation.extract_assistant_turn(
        fixture, NONCE_MARKER
    ) == conversation.AssistantTurn(text="Original answer.", finished=True)


def test_nonce_anchored_unanswered_turn_ignores_later_answer() -> None:
    fixture = _conversation(
        _node("original-user", None, "user", [NONCE_MARKER]),
        _node("next-user", "original-user", "user", ["Unrelated question"]),
        _node(
            "next-answer", "next-user", "assistant", ["Unrelated answer."], end_turn=True
        ),
        current_node="next-answer",
    )

    assert conversation.extract_assistant_turn(
        fixture, NONCE_MARKER
    ) == conversation.AssistantTurn(text="", finished=False)


def test_missing_nonce_returns_none_instead_of_stale_answer() -> None:
    fixture = _conversation(
        _node("user", None, "user", ["ordinary prompt"]),
        _node("answer", "user", "assistant", ["stale"], end_turn=True),
        current_node="answer",
    )

    assert conversation.extract_assistant_turn(fixture, NONCE_MARKER) is None


@pytest.mark.parametrize(
    "fixture",
    [
        {},
        {"mapping": {}, "current_node": None},
        {"mapping": [], "current_node": "answer"},
        {"mapping": {"answer": "broken"}, "current_node": "answer"},
    ],
)
def test_malformed_conversation_returns_none(fixture: dict[str, Any]) -> None:
    assert conversation.extract_assistant_turn(fixture, NONCE_MARKER) is None


def test_parent_cycle_is_bounded_and_can_still_resolve_the_turn() -> None:
    fixture = _conversation(
        _node("user", "answer", "user", ["question", NONCE_MARKER]),
        _node("answer", "user", "assistant", ["answer"], end_turn=True),
        current_node="answer",
    )

    assert conversation.extract_assistant_turn(
        fixture, NONCE_MARKER
    ) == conversation.AssistantTurn(text="answer", finished=True)
    assert conversation.extract_assistant_turn(fixture, "missing") is None


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        (
            f"https://chatgpt.com/backend-api/conversation/{CONVERSATION_ID}",
            CONVERSATION_ID,
        ),
        (
            "https://chatgpt.com/backend-api/conversation/gen_title/"
            f"{CONVERSATION_ID.upper()}?source=title",
            CONVERSATION_ID,
        ),
        (
            f"https://chatgpt.com/backend-api/f/conversation/{CONVERSATION_ID}/",
            CONVERSATION_ID,
        ),
        (
            f"https://chatgpt.com/backend-api/conversations/{CONVERSATION_ID}",
            CONVERSATION_ID,
        ),
        (
            f"https://chatgpt.com/backend-api/conversations/{CONVERSATION_ID}/",
            CONVERSATION_ID,
        ),
        ("https://chatgpt.com/backend-api/conversations/batch", None),
        ("https://chatgpt.com/backend-api/conversations", None),
        (f"https://chatgpt.com/backend-api/conversation/WEB:{CONVERSATION_ID}", None),
        (f"https://chatgpt.com/backend-api/lat/r?conversation_id={CONVERSATION_ID}", None),
        (f"https://chatgpt.com/conversation/{CONVERSATION_ID}", None),
        ("not a url", None),
    ],
)
def test_extract_conversation_id_from_backend_url(
    url: str, expected: str | None
) -> None:
    assert conversation.extract_conversation_id_from_url(url) == expected


@pytest.mark.parametrize(
    ("body", "expected"),
    [
        (f'{{"conversation_id":"{CONVERSATION_ID}"}}', CONVERSATION_ID),
        (
            f'{{"conversation_id":"{CONVERSATION_ID.upper()}","model":"pro"}}',
            CONVERSATION_ID,
        ),
        (f'{{"conversation_id":"WEB:{CONVERSATION_ID}"}}', None),
        ('{"model":"pro"}', None),
        (f'garbage "conversation_id": "{CONVERSATION_ID}" trailing', None),
        ("", None),
        ("[]", None),
    ],
)
def test_extract_conversation_id_only_from_valid_json_body(
    body: str, expected: str | None
) -> None:
    assert conversation.extract_conversation_id_from_body(body) == expected


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        ("https://chatgpt.com/backend-api/conversation", True),
        ("https://chatgpt.com/backend-api/f/conversation?model=pro", True),
        ("https://chatgpt.com:443/backend-api/conversation", True),
        (
            f"https://chatgpt.com/backend-api/conversation/{CONVERSATION_ID}",
            False,
        ),
        ("https://chatgpt.com/backend-api/conversations", False),
        ("https://evil.example/backend-api/conversation", False),
        ("https://chatgpt.com.evil.example/backend-api/conversation", False),
        ("http://chatgpt.com/backend-api/conversation", False),
        ("not a url", False),
    ],
)
def test_conversation_stream_url_requires_exact_path_and_trusted_origin(
    url: str, expected: bool
) -> None:
    assert conversation.is_conversation_stream_url(url) is expected


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        ("https://chatgpt.com/backend-api/lat/r", True),
        ("https://chatgpt.com/prefix/backend-api/lat/report?x=1", True),
        ("https://chatgpt.com/backend-api/lat", False),
        ("https://evil.example/backend-api/lat/r", False),
        ("http://chatgpt.com/backend-api/lat/r", False),
        ("not a url", False),
    ],
)
def test_completion_report_url_requires_path_fragment_and_trusted_origin(
    url: str, expected: bool
) -> None:
    assert conversation.is_completion_report_url(url) is expected


def test_build_nonce_marker_uses_transport_label() -> None:
    assert NONCE_MARKER == f"[gptpro-transport-nonce:{NONCE}]"


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        ("https://chatgpt.com/", True),
        ("https://chatgpt.com:443/backend-api/conversation", True),
        ("https://evil.example/backend-api/conversation", False),
        ("https://chatgpt.com.evil.example/", False),
        ("http://chatgpt.com/", False),
        ("not a url", False),
    ],
)
def test_trusted_origin_url(url: str, expected: bool) -> None:
    assert conversation.is_trusted_origin_url(url) is expected


def test_finished_state_ignores_later_non_text_assistant_nodes() -> None:
    fixture = _conversation(
        _node("user", None, "user", [NONCE_MARKER]),
        _node(
            "answer",
            "user",
            "assistant",
            ["partial answer"],
            status="in_progress",
        ),
        _node(
            "thought",
            "answer",
            "assistant",
            ["finished internal state"],
            content_type="thoughts",
            status="finished_successfully",
        ),
        current_node="thought",
    )

    assert conversation.extract_assistant_turn(
        fixture, NONCE_MARKER
    ) == conversation.AssistantTurn(text="partial answer", finished=False)


def _reasoning_turn_nodes() -> list[dict[str, Any]]:
    """Synthetic reasoning-model turn: commentary, tool calls, then a final answer."""
    done = "finished_successfully"
    return [
        _node("user", None, "user", [NONCE_MARKER]),
        _node(
            "search-call", "user", "assistant", [""],
            recipient="web.run", status=done, end_turn=False,
        ),
        _node(
            "preamble", "search-call", "assistant", ["Checking sources."],
            channel="commentary", recipient="all", status=done, end_turn=False,
        ),
        _node("search-result", "preamble", "tool", [""], status=done),
        _node(
            "second-call", "search-result", "assistant", [""],
            recipient="web.run", status=done, end_turn=False,
        ),
        _node(
            "thought", "second-call", "assistant", ["thinking"],
            content_type="thoughts", status=done, end_turn=False,
        ),
        _node(
            "code", "thought", "assistant", ["print(1)"],
            content_type="code", recipient="container.exec",
            status=done, end_turn=False,
        ),
        _node(
            "exec-output", "code", "tool", ["1"],
            content_type="execution_output", status=done,
        ),
        _node(
            "progress", "exec-output", "assistant", ["Verifying the result."],
            channel="commentary", recipient="all", status=done, end_turn=False,
        ),
        _node(
            "recap", "progress", "assistant", ["recap"],
            content_type="reasoning_recap", status=done, end_turn=True,
        ),
        _node(
            "final", "recap", "assistant", ["The final answer."],
            channel="final", recipient="all", status=done, end_turn=True,
        ),
    ]


def test_reasoning_turn_returns_only_the_final_channel_answer() -> None:
    nodes = _reasoning_turn_nodes()
    fixture = _conversation(*nodes, current_node="final")

    assert conversation.extract_assistant_turn(
        fixture, NONCE_MARKER
    ) == conversation.AssistantTurn(text="The final answer.", finished=True)


@pytest.mark.parametrize(
    "current_node",
    [
        node["id"]
        for node in _reasoning_turn_nodes()
        if node["id"] != "final"
    ],
)
def test_every_snapshot_before_the_final_answer_is_unfinished(
    current_node: str,
) -> None:
    fixture = _conversation(*_reasoning_turn_nodes(), current_node=current_node)

    assert conversation.extract_assistant_turn(
        fixture, NONCE_MARKER
    ) == conversation.AssistantTurn(text="", finished=False)


def test_in_progress_final_answer_is_partial_and_unfinished() -> None:
    nodes = _reasoning_turn_nodes()
    nodes[-1] = _node(
        "final", "recap", "assistant", ["The final"],
        channel="final", recipient="all", status="in_progress",
    )
    fixture = _conversation(*nodes, current_node="final")

    assert conversation.extract_assistant_turn(
        fixture, NONCE_MARKER
    ) == conversation.AssistantTurn(text="The final", finished=False)


def test_final_channel_answer_excludes_unchannelled_preamble() -> None:
    fixture = _conversation(
        _node("user", None, "user", [NONCE_MARKER]),
        _node(
            "preamble", "user", "assistant", ["Implicit preamble."],
            recipient="all", end_turn=False,
        ),
        _node(
            "final", "preamble", "assistant", ["Explicit final."],
            channel="final", end_turn=True,
        ),
        current_node="final",
    )

    assert conversation.extract_assistant_turn(
        fixture, NONCE_MARKER
    ) == conversation.AssistantTurn(text="Explicit final.", finished=True)


def test_unknown_channel_text_is_not_part_of_the_answer() -> None:
    fixture = _conversation(
        _node("user", None, "user", [NONCE_MARKER]),
        _node(
            "analysis", "user", "assistant", ["hidden analysis"],
            channel="analysis", end_turn=True,
        ),
        current_node="analysis",
    )

    assert conversation.extract_assistant_turn(
        fixture, NONCE_MARKER
    ) == conversation.AssistantTurn(text="", finished=False)


def test_unchannelled_answer_excludes_text_addressed_to_tools() -> None:
    fixture = _conversation(
        _node("user", None, "user", [NONCE_MARKER]),
        _node(
            "tool-call", "user", "assistant", ['{"query": "x"}'],
            recipient="web.run", end_turn=False,
        ),
        _node("tool-result", "tool-call", "tool", ["result"]),
        _node(
            "answer", "tool-result", "assistant", ["Unchannelled answer."],
            recipient="all", end_turn=True,
        ),
        current_node="answer",
    )

    assert conversation.extract_assistant_turn(
        fixture, NONCE_MARKER
    ) == conversation.AssistantTurn(text="Unchannelled answer.", finished=True)


_FINAL_MESSAGE_ID = "11111111-2222-4333-8444-555555555555"
_SECOND_MESSAGE_ID = "66666666-7777-4888-8999-aaaaaaaaaaaa"


def _with_message_id(node: dict[str, Any], message_id: str) -> dict[str, Any]:
    node["message"]["id"] = message_id
    return node


def _file_references(turn: object) -> list[tuple[object, object]]:
    references = getattr(turn, "file_references", None)
    assert references is not None, "AssistantTurn does not expose file references"
    return [
        (reference.message_id, reference.sandbox_path)
        for reference in references
    ]


def test_turn_collects_sandbox_links_from_final_answer_messages() -> None:
    answer = (
        "Download [the archive](sandbox:/mnt/data/report-2026-01-01.zip) and "
        "[notes](sandbox:/mnt/data/project/notes%20draft.md), plus "
        "[copy](sandbox:/mnt/data/README(2).md). "
        "Again: [archive](sandbox:/mnt/data/report-2026-01-01.zip). "
        "External [site](https://example.com/file.zip) is only a link."
    )
    fixture = _conversation(
        _node("user", None, "user", [NONCE_MARKER]),
        _with_message_id(
            _node(
                "commentary",
                "user",
                "assistant",
                ["Draft [tmp](sandbox:/mnt/data/commentary.md)"],
                channel="commentary",
            ),
            "cccccccc-cccc-4ccc-8ccc-cccccccccccc",
        ),
        _with_message_id(
            _node(
                "tool-call",
                "commentary",
                "assistant",
                ["[tool](sandbox:/mnt/data/tool.md)"],
                recipient="python",
            ),
            "dddddddd-dddd-4ddd-8ddd-dddddddddddd",
        ),
        _with_message_id(
            _node(
                "final",
                "tool-call",
                "assistant",
                [answer],
                channel="final",
                end_turn=True,
            ),
            _FINAL_MESSAGE_ID,
        ),
        current_node="final",
    )

    turn = conversation.extract_assistant_turn(fixture, NONCE_MARKER)

    assert turn is not None
    assert turn.text == answer
    assert turn.finished is True
    assert _file_references(turn) == [
        (_FINAL_MESSAGE_ID, "/mnt/data/report-2026-01-01.zip"),
        (_FINAL_MESSAGE_ID, "/mnt/data/project/notes draft.md"),
        (_FINAL_MESSAGE_ID, "/mnt/data/README(2).md"),
    ]


def test_turn_keeps_message_association_across_answer_messages() -> None:
    fixture = _conversation(
        _node("user", None, "user", [NONCE_MARKER]),
        _with_message_id(
            _node("first", "user", "assistant", ["[a](sandbox:/mnt/data/a.md)"]),
            _FINAL_MESSAGE_ID,
        ),
        _with_message_id(
            _node(
                "second",
                "first",
                "assistant",
                ["[b](<sandbox:/mnt/data/b file.md>) [a](sandbox:/mnt/data/a.md)"],
                end_turn=True,
            ),
            _SECOND_MESSAGE_ID,
        ),
        current_node="second",
    )

    turn = conversation.extract_assistant_turn(fixture, NONCE_MARKER)

    assert _file_references(turn) == [
        (_FINAL_MESSAGE_ID, "/mnt/data/a.md"),
        (_SECOND_MESSAGE_ID, "/mnt/data/b file.md"),
    ]


def test_turn_without_sandbox_links_has_no_file_references() -> None:
    fixture = _conversation(
        _node("user", None, "user", [NONCE_MARKER]),
        _node(
            "answer",
            "user",
            "assistant",
            ["Plain [link](https://chatgpt.com/x) and sandbox:/mnt/data/bare.md"],
            end_turn=True,
        ),
        current_node="answer",
    )

    turn = conversation.extract_assistant_turn(fixture, NONCE_MARKER)

    assert _file_references(turn) == []
    assert turn == conversation.AssistantTurn(
        text="Plain [link](https://chatgpt.com/x) and sandbox:/mnt/data/bare.md",
        finished=True,
    )


@pytest.mark.parametrize(
    "answer",
    [
        "Write `[x](sandbox:/mnt/data/inline.md)` for a link. "
        "Result: [real](sandbox:/mnt/data/real.md)",
        "Use ``[x](sandbox:/mnt/data/double.md)`` then "
        "[real](sandbox:/mnt/data/real.md)",
        "Example:\n\n```markdown\n[x](sandbox:/mnt/data/fenced.md)\n```\n\n"
        "Result: [real](sandbox:/mnt/data/real.md)",
        "~~~\n[x](sandbox:/mnt/data/tilde.md)\n~~~\n"
        "[real](sandbox:/mnt/data/real.md)",
        "[real](sandbox:/mnt/data/real.md)\n\n```\n"
        "[x](sandbox:/mnt/data/unclosed-fence.md)\n",
        "Broken [x](sandbox:/mnt/data/missing.md and more text. "
        "Then [real](sandbox:/mnt/data/real.md)",
        "Broken [x](sandbox:/mnt/data/missing.md\n"
        "[real](sandbox:/mnt/data/real.md)",
    ],
)
def test_turn_ignores_code_samples_and_unclosed_links(answer: str) -> None:
    fixture = _conversation(
        _node("user", None, "user", [NONCE_MARKER]),
        _with_message_id(
            _node("answer", "user", "assistant", [answer], end_turn=True),
            _FINAL_MESSAGE_ID,
        ),
        current_node="answer",
    )

    turn = conversation.extract_assistant_turn(fixture, NONCE_MARKER)

    assert turn is not None
    assert turn.text == answer
    assert _file_references(turn) == [(_FINAL_MESSAGE_ID, "/mnt/data/real.md")]


@pytest.mark.parametrize(
    "answer",
    [
        '[download](sandbox:/mnt/data/real.md "Report")',
        "[download](sandbox:/mnt/data/real.md 'Report')",
        "[download](sandbox:/mnt/data/real.md (Report))",
        '[download](<sandbox:/mnt/data/real.md> "Report")',
        "[download](sandbox:/mnt/data/real.md )",
        "[download](<sandbox:/mnt/data/real.md> )",
        '[download](sandbox:/mnt/data/real.md\n  "Report")',
    ],
)
def test_turn_accepts_link_titles_and_trailing_whitespace(answer: str) -> None:
    fixture = _conversation(
        _node("user", None, "user", [NONCE_MARKER]),
        _with_message_id(
            _node("answer", "user", "assistant", [answer], end_turn=True),
            _FINAL_MESSAGE_ID,
        ),
        current_node="answer",
    )

    turn = conversation.extract_assistant_turn(fixture, NONCE_MARKER)

    assert _file_references(turn) == [(_FINAL_MESSAGE_ID, "/mnt/data/real.md")]
