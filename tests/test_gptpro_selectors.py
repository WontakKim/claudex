"""Tests for the gptpro DOM selectors against supported ChatGPT markup.

Role probes execute in Node with inert DOM collaborators, while CSS selectors
are exercised against a minimal element tree shaped like the observed ChatGPT DOM:
a ``form[data-chatgpt-composer]`` hosting a
ProseMirror contenteditable composer with aria-labeled buttons, and
``data-chatgpt-search-unit-key`` message units grouped in turn containers.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import subprocess
from collections.abc import Iterator
from pathlib import Path

import pytest
from playwright.async_api import async_playwright
from playwright.sync_api import sync_playwright

from claudex.gptpro import selectors

_USER_ID = "11111111-1111-4111-8111-111111111111"
_ASSISTANT_IDS = (
    "22222222-2222-4222-8222-222222222222 33333333-3333-4333-8333-333333333333"
)
_SECOND_USER_ID = "44444444-4444-4444-8444-444444444444"
_SECOND_ASSISTANT_IDS = "55555555-5555-4555-8555-555555555555"


class _Element:
    """Minimal DOM node: tag, attributes, and children."""

    def __init__(
        self,
        tag: str,
        attributes: dict[str, str] | None = None,
        *children: _Element,
    ) -> None:
        self.tag = tag
        self.attributes = dict(attributes or {})
        self.parent: _Element | None = None
        self.children = list(children)
        for child in self.children:
            child.parent = self


_CHUNK_RE = re.compile(
    r":not\(\[[^\]~|^$*=\s]+\]\)|#[^\[\]\s:()]+|\.[^\[\]\s:()]+|\[[^\]]*\]"
)
_ATTR_RE = re.compile(
    r'^\[\s*(?P<name>[^\]~|^$*=\s]+)'
    r'(?:\s*(?P<operator>\$?=)\s*"(?P<value>[^"]*)")?'
    r'\s*\]$'
)


def _split_top_level(selector: str, separator: str) -> list[str]:
    """Split on a separator that sits outside attribute brackets."""
    parts: list[str] = []
    current = ""
    depth = 0
    for character in selector:
        if character == "[":
            depth += 1
        elif character == "]":
            depth -= 1
        if depth == 0 and character == separator and current:
            parts.append(current)
            current = ""
        else:
            current += character
    return [part.strip() for part in [*parts, current] if part.strip()]


def _matches_compound(node: _Element, compound: str) -> bool:
    tag = re.match(r"[a-zA-Z][a-zA-Z0-9-]*", compound)
    tag_name = tag.group(0) if tag else ""
    if tag_name and node.tag != tag_name:
        return False
    remainder = compound[len(tag_name) :]
    chunks = _CHUNK_RE.findall(remainder)
    if "".join(chunks) != remainder:
        return False
    for chunk in chunks:
        if chunk.startswith(":not("):
            if _matches_compound(node, chunk[5:-1]):
                return False
        elif chunk.startswith("#"):
            if node.attributes.get("id") != chunk[1:]:
                return False
        elif chunk.startswith("."):
            if chunk[1:] not in node.attributes.get("class", "").split():
                return False
        else:
            attribute = _ATTR_RE.match(chunk)
            if attribute is None:
                return False
            actual = node.attributes.get(attribute.group("name"))
            if actual is None:
                return False
            operator = attribute.group("operator")
            value = attribute.group("value")
            if operator == "=" and actual != value:
                return False
            if operator == "$=" and not actual.endswith(value):
                return False
    return True


def _matches_ancestor_chain(node: _Element, compounds: list[str]) -> bool:
    if not _matches_compound(node, compounds[-1]):
        return False
    remaining = compounds[:-1]
    if not remaining:
        return True
    ancestor = node.parent
    while ancestor is not None:
        if _matches_ancestor_chain(ancestor, remaining):
            return True
        ancestor = ancestor.parent
    return False


def _matches(node: _Element, selector: str) -> bool:
    compounds = _split_top_level(selector, " ")
    return bool(compounds) and _matches_ancestor_chain(node, compounds)


def _iter_tree(root: _Element) -> Iterator[_Element]:
    for child in root.children:
        yield child
        yield from _iter_tree(child)


def _select(root: _Element, selector: str) -> list[_Element]:
    return [
        node
        for node in _iter_tree(root)
        if any(_matches(node, part) for part in _split_top_level(selector, ","))
    ]


def _composer_form(*buttons: _Element) -> _Element:
    return _Element(
        "form",
        {"data-chatgpt-composer": ""},
        _Element("button", {"type": "button", "aria-label": "Attach files"}),
        _Element(
            "div",
            {
                "class": "ProseMirror",
                "contenteditable": "true",
                "role": "textbox",
                "aria-label": "Ask ChatGPT",
            },
        ),
        *buttons,
    )


def _send_button() -> _Element:
    return _Element(
        "button",
        {
            "type": "submit",
            "class": "cursor-interaction size-token-button-composer",
            "aria-label": "Send",
        },
    )


def _stop_button() -> _Element:
    return _Element(
        "button",
        {
            "type": "button",
            "class": "cursor-interaction size-token-button-composer",
            "aria-label": "Stop",
        },
    )


def _start_voice_button() -> _Element:
    return _Element(
        "button",
        {
            "type": "button",
            "class": "cursor-interaction size-token-button-composer",
            "data-state": "closed",
            "aria-label": "Start Voice",
        },
    )


def _turn(user_id: str, assistant_ids: str, *, turn_index: int) -> _Element:
    return _Element(
        "div",
        {"data-turn-key": user_id},
        _Element(
            "div",
            {
                "data-chatgpt-search-unit-key": f"fallback-turn-{turn_index}:0:user",
                "data-chatgpt-search-message-ids": user_id,
            },
        ),
        _Element(
            "div",
            {
                "data-chatgpt-search-unit-key": (
                    f"fallback-turn-{turn_index}:2:assistant"
                ),
                "data-chatgpt-search-message-ids": assistant_ids,
            },
        ),
    )


def _conversation_dom(*composer_buttons: _Element) -> _Element:
    return _Element(
        "div",
        None,
        _composer_form(*composer_buttons),
        _Element(
            "main",
            None,
            _turn(_USER_ID, _ASSISTANT_IDS, turn_index=0),
            _turn(_SECOND_USER_ID, _SECOND_ASSISTANT_IDS, turn_index=1),
        ),
    )


def test_composer_selector_targets_the_contenteditable_composer() -> None:
    dom = _conversation_dom(_send_button())

    matches = _select(dom, selectors.COMPOSER_SELECTOR)

    assert len(matches) == 1
    assert matches[0].tag == "div"
    assert matches[0].attributes["contenteditable"] == "true"
    assert matches[0].attributes["role"] == "textbox"


def test_thread_composer_selectors_exclude_an_unrelated_form_with_the_same_controls() -> None:
    controls = """
        <button type="button" aria-label="Attach files"></button>
        <div id="{form}-composer" class="ProseMirror" contenteditable="true"
             role="textbox" aria-label="Ask ChatGPT"></div>
        <button id="{form}-send" type="submit" aria-label="Send"
                class="cursor-interaction size-token-button-composer"></button>
        <button id="{form}-stop" type="button" aria-label="Stop"
                class="cursor-interaction size-token-button-composer"></button>
        <button type="button" aria-label="Start Voice" data-state="closed"
                class="cursor-interaction size-token-button-composer"></button>
    """
    with sync_playwright() as playwright:
        executable = Path(playwright.chromium.executable_path)
        if not executable.is_file() and os.environ.get("GPTPRO_REQUIRE_BROWSER") != "1":
            pytest.skip("No local Chromium executable available")
        with playwright.chromium.launch(executable_path=str(executable), headless=True) as browser:
            page = browser.new_page(offline=True)
            page.set_content(f"""
                <main>
                    <form>{controls.format(form="other")}</form>
                    <form data-thread-find-composer data-composer-placement>
                        {controls.format(form="thread")}
                    </form>
                </main>
            """)
            for selector, expected_id in (
                (selectors.COMPOSER_SELECTOR, "thread-composer"),
                (selectors.SEND_BUTTON_SELECTOR, "thread-send"),
                (selectors.STOP_BUTTON_SELECTOR, "thread-stop"),
            ):
                matches = page.evaluate(
                    "selector => Array.from(document.querySelectorAll(selector), node => node.id)",
                    selector,
                )
                assert matches == [expected_id]


def test_send_button_selector_targets_the_composer_form_submit_button() -> None:
    submit = _send_button()
    dom = _Element(
        "div",
        None,
        _composer_form(submit),
        # A look-alike outside the composer form (for example in a dialog)
        # must not be targeted.
        _Element(
            "div",
            {"role": "dialog"},
            _Element("button", {"type": "submit", "aria-label": "Send"}),
        ),
    )

    assert _select(dom, selectors.SEND_BUTTON_SELECTOR) == [submit]


@pytest.mark.parametrize(
    ("disabled", "covered", "expected_ready"),
    [(False, False, True), (True, False, False), (False, True, False)],
)
def test_send_readiness_scrolls_only_enabled_active_button_before_hit_test(
    disabled: bool, covered: bool, expected_ready: bool,
) -> None:
    async def run() -> tuple[bool, int, float, float]:
        async with async_playwright() as playwright:
            executable = Path(playwright.chromium.executable_path)
            if not executable.is_file():
                candidates = sorted((Path.home() / "Library/Caches/ms-playwright").glob(
                    "chromium-*/chrome-mac*/Google Chrome for Testing.app/"
                    "Contents/MacOS/Google Chrome for Testing"
                ))
                if not candidates:
                    pytest.skip("No local Chromium executable available")
                executable = candidates[-1]
            browser = await playwright.chromium.launch(
                executable_path=str(executable), headless=True,
            )
            try:
                page = await browser.new_page(viewport={"width": 400, "height": 300})
                await page.set_content(
                    '<style>body {margin:0}.spacer {height:900px}'
                    'button {width:40px;height:40px}</style>'
                    '<div class="spacer"></div>'
                    '<form data-chatgpt-composer><button type="submit" '
                    f'aria-label="Send" {"disabled" if disabled else ""}>'
                    '<span>Send</span></button></form>'
                    + ('<div style="position:fixed;inset:0;z-index:1000;'
                       'background:#ccc"></div>' if covered else '')
                )
                await page.evaluate("""() => {
                  window.sendClickCount = 0;
                  document.querySelector('button[aria-label="Send"]').addEventListener(
                    'click', () => { window.sendClickCount += 1; }
                  );
                }""")
                before = await page.evaluate(
                    "document.querySelector('button[aria-label=Send]').getBoundingClientRect().top"
                )
                ready = await page.evaluate(
                    selectors.SEND_BUTTON_READY_PROBE_JS,
                    {"selector": selectors.SEND_BUTTON_SELECTOR},
                )
                after = await page.evaluate(
                    "document.querySelector('button[aria-label=Send]').getBoundingClientRect().top"
                )
                clicks = await page.evaluate("window.sendClickCount")
                return ready, clicks, before, after
            finally:
                await browser.close()

    ready, clicks, before, after = asyncio.run(run())

    assert before >= 300
    assert ready is expected_ready
    assert clicks == 0
    if expected_ready:
        assert 0 <= after < 300
    if disabled:
        assert after == before


@pytest.mark.parametrize("label", ["중지", "Stop"])
def test_stop_button_selector_targets_the_generating_stop_button(label: str) -> None:
    stop = _stop_button()
    stop.attributes["aria-label"] = label
    generating = _conversation_dom(stop)

    assert _select(generating, selectors.STOP_BUTTON_SELECTOR) == [stop]


@pytest.mark.parametrize("label", ["음성 대화 시작", "Start Voice"])
def test_stop_button_selector_excludes_the_voice_slot(label: str) -> None:
    voice = _start_voice_button()
    voice.attributes["aria-label"] = label

    assert _select(_conversation_dom(voice), selectors.STOP_BUTTON_SELECTOR) == []


def test_stop_button_selector_excludes_the_submit_slot() -> None:
    assert _select(_conversation_dom(_send_button()), selectors.STOP_BUTTON_SELECTOR) == []


def test_stop_button_selector_excludes_the_dictate_button() -> None:
    dictate = _Element(
        "button",
        {
            "type": "button",
            "class": "no-drag cursor-interaction",
            "aria-label": "음성 입력",
        },
    )

    assert _select(_conversation_dom(dictate), selectors.STOP_BUTTON_SELECTOR) == []


def test_stop_button_selector_excludes_slots_outside_the_composer_form() -> None:
    dom = _Element("div", None, _composer_form(), _stop_button())

    assert _select(dom, selectors.STOP_BUTTON_SELECTOR) == []


@pytest.mark.parametrize("attributes", [{}, {"data-state": ""}, {"data-state": "closed"}])
def test_mini_matcher_negates_attribute_presence(attributes: dict[str, str]) -> None:
    button = _Element("button", attributes)
    dom = _Element("div", None, button)

    assert _select(dom, "button:not([data-state])") == (
        [] if "data-state" in attributes else [button]
    )


def test_message_unit_selectors_target_units_by_key_suffix() -> None:
    dom = _conversation_dom(_send_button())

    user_units = _select(dom, selectors.USER_MESSAGE_SELECTOR)
    assistant_units = _select(dom, selectors.ASSISTANT_MESSAGE_SELECTOR)

    assert [node.attributes["data-chatgpt-search-unit-key"] for node in user_units] == [
        "fallback-turn-0:0:user",
        "fallback-turn-1:0:user",
    ]
    assert [
        node.attributes["data-chatgpt-search-unit-key"] for node in assistant_units
    ] == [
        "fallback-turn-0:2:assistant",
        "fallback-turn-1:2:assistant",
    ]
    # The combined turn-state selector must keep document order across turn
    # containers: user unit, then its assistant unit, per turn.
    combined = _select(
        dom,
        f"{selectors.USER_MESSAGE_SELECTOR}, {selectors.ASSISTANT_MESSAGE_SELECTOR}",
    )
    assert [node.attributes["data-chatgpt-search-unit-key"] for node in combined] == [
        "fallback-turn-0:0:user",
        "fallback-turn-0:2:assistant",
        "fallback-turn-1:0:user",
        "fallback-turn-1:2:assistant",
    ]


def test_user_units_expose_the_user_message_id() -> None:
    dom = _conversation_dom(_send_button())

    user_units = _select(dom, selectors.USER_MESSAGE_SELECTOR)

    assert [
        node.attributes.get(selectors.MESSAGE_ID_ATTRIBUTE) for node in user_units
    ] == [_USER_ID, _SECOND_USER_ID]


def _role_unit(
    role: str, message_id: str, text: str = "", *, children: list[dict] | None = None,
) -> dict:
    return {
        "attributes": {
            "data-chatgpt-search-unit-key": f"fixture:{message_id}:{role}",
            selectors.MESSAGE_ID_ATTRIBUTE: message_id,
        },
        "text": text,
        "children": children or [],
    }


def _role_probes(tree: dict, *, locked_user_id: str = _USER_ID) -> dict:
    completed = subprocess.run(
        ["node", str(Path(__file__).with_name("gptpro-probe-runtime-harness.js"))],
        input=json.dumps({
            "mode": "roles",
            "sources": {
                "ids": selectors.TOP_LEVEL_USER_IDS_PROBE_JS,
                "echo": selectors.USER_ECHO_PROBE_JS,
                "relock": selectors.RELOCK_USER_ECHO_PROBE_JS,
                "turn": selectors.TURN_STATE_PROBE_JS,
            },
            "tree": tree,
            "args": {
                "userSelector": selectors.USER_MESSAGE_SELECTOR,
                "assistantSelector": selectors.ASSISTANT_MESSAGE_SELECTOR,
                "stopSelector": '[data-stop]',
                "idAttribute": selectors.MESSAGE_ID_ATTRIBUTE,
                "preIds": [_USER_ID],
                "nonceMarker": "[gptpro-transport-nonce:fixture]",
                "lockedUserId": locked_user_id,
            },
        }),
        text=True, capture_output=True, timeout=5, check=True,
    )
    return json.loads(completed.stdout)


@pytest.mark.parametrize("has_top_level_echo", [False, True])
@pytest.mark.parametrize("wrapper_depth", [0, 2])
def test_role_probes_exclude_nested_quoted_nonce(
    has_top_level_echo: bool, wrapper_depth: int,
) -> None:
    marker = "[gptpro-transport-nonce:fixture]"
    quoted = {
        "children": [
            _role_unit("user", "quoted-user", marker),
            _role_unit("assistant", "quoted-assistant", "quoted answer"),
        ],
    }
    for _ in range(wrapper_depth):
        quoted = {"children": [quoted]}
    tree = {"children": [
        _role_unit("user", _USER_ID, "earlier prompt"),
        _role_unit("assistant", "answer", "Answer quoting: ", children=[quoted]),
    ]}
    if has_top_level_echo:
        tree["children"].append(_role_unit("user", _SECOND_USER_ID, marker))

    result = _role_probes(tree)

    expected_echo = _SECOND_USER_ID if has_top_level_echo else None
    assert result["ids"] == [_USER_ID, *([_SECOND_USER_ID] if has_top_level_echo else [])]
    assert result["echo"] == expected_echo
    assert result["relock"] == expected_echo
    assert result["turn"]["anchorPresent"] is True
    assert result["turn"]["assistantExists"] is True
    assert result["turn"]["assistantTextLength"] == len(
        "Answer quoting: " + marker + "quoted answer"
    )
    assert result["turn"]["hasStop"] is False

    nested_anchor = _role_probes(tree, locked_user_id="quoted-user")
    assert nested_anchor["turn"]["anchorPresent"] is False
    assert nested_anchor["turn"]["assistantExists"] is False


@pytest.mark.parametrize(
    ("message_ids", "expected_echo", "expected_relock"),
    [([_SECOND_USER_ID], _SECOND_USER_ID, _SECOND_USER_ID),
     ([_USER_ID], None, _USER_ID),
     ([_SECOND_USER_ID, "another-user"], None, None)],
)
def test_role_probes_require_unique_echo_and_exclude_preexisting_ids(
    message_ids: list[str], expected_echo: str | None, expected_relock: str | None,
) -> None:
    tree = {"children": [
        _role_unit("user", message_id, "[gptpro-transport-nonce:fixture]")
        for message_id in message_ids
    ]}

    result = _role_probes(tree)

    assert result["ids"] == message_ids
    assert result["echo"] == expected_echo
    assert result["relock"] == expected_relock


def test_unsupported_dom_markup_is_not_selected() -> None:
    unsupported = _Element(
        "div",
        None,
        _Element("textarea", {"id": "prompt-textarea"}),
        _Element(
            "div",
            {"data-message-author-role": "user", "data-message-id": _USER_ID},
        ),
        _Element(
            "div",
            {
                "data-message-author-role": "assistant",
                "data-message-id": "22222222-2222-4222-8222-222222222222",
            },
        ),
        _Element("button", {"data-testid": "send-button"}),
        _Element("button", {"data-testid": "stop-button"}),
    )

    assert _select(unsupported, selectors.COMPOSER_SELECTOR) == []
    assert _select(unsupported, selectors.SEND_BUTTON_SELECTOR) == []
    assert _select(unsupported, selectors.STOP_BUTTON_SELECTOR) == []
    assert _select(unsupported, selectors.USER_MESSAGE_SELECTOR) == []
    assert _select(unsupported, selectors.ASSISTANT_MESSAGE_SELECTOR) == []


@pytest.mark.parametrize(
    "labels", [("Ask ChatGPT", "Send"), ("ChatGPT에게 물어보세요", "보내기"), (None, None)],
)
def test_composer_and_send_selectors_ignore_localized_labels(
    labels: tuple[str | None, str | None],
) -> None:
    submit = _send_button()
    form = _composer_form(submit)
    composer = form.children[1]
    for element, label in zip((composer, submit), labels):
        if label is None:
            element.attributes.pop("aria-label")
        else:
            element.attributes["aria-label"] = label
    dom = _Element("div", None, form)
    assert _select(dom, selectors.COMPOSER_SELECTOR) == [composer]
    assert _select(dom, selectors.SEND_BUTTON_SELECTOR) == [submit]
