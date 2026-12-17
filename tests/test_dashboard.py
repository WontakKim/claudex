"""Dashboard asset, interaction, route parsing, and product language tests."""

import json
from html import unescape
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

import pytest


PACKAGE_PATH = Path(__file__).parents[1] / "src" / "claudex"
DASHBOARD_HTML = (PACKAGE_PATH / "dashboard" / "dashboard.html").read_text(encoding="utf-8")
DASHBOARD_CSS = (PACKAGE_PATH / "dashboard" / "dashboard.css").read_text(encoding="utf-8")
DASHBOARD_JAVASCRIPT_PATH = PACKAGE_PATH / "dashboard" / "dashboard.js"
DASHBOARD_HTML_PATH = PACKAGE_PATH / "dashboard" / "dashboard.html"
DASHBOARD_JAVASCRIPT = DASHBOARD_JAVASCRIPT_PATH.read_text(encoding="utf-8")
DASHBOARD_RUNTIME_HARNESS = Path(__file__).parent / "dashboard-runtime-harness.js"
DEVELOPER_COMMENT_PATTERN = re.compile(
    r"<!--.*?-->|/\*.*?\*/|//[^\n]*",
    re.DOTALL,
)
HANGUL_PATTERN = re.compile(r"[ㄱ-ㅎㅏ-ㅣ가-힣]")


def route_of_body() -> str:
    _, function_start, remainder = DASHBOARD_JAVASCRIPT.partition(
        "function routeOf(value){"
    )
    assert function_start, "routeOf function is missing"
    body, function_end, _ = remainder.partition("\n}")
    assert function_end, "routeOf function is not closed"
    return body


@pytest.mark.parametrize("raw,provider,model", [
    ("codex:model", "codex", "model"),
    ("codex: model", "codex", "model"),
    ("codex :model", "codex", "model"),
    (" \tcodex \t: \tmodel:variant:tail \n", "codex", "model:variant:tail"),
    ("openai-by-name:Manual:Model:alpha", "openai-by-name", "Manual:Model:alpha"),
    (" openai-by-name : Manual:Model:alpha ", "openai-by-name", "Manual:Model:alpha"),
    ("UnlistedCase:UnknownCase:next", "UnlistedCase", "UnknownCase:next"),
    (" UnlistedCase : UnknownCase:next ", "UnlistedCase", "UnknownCase:next"),
])
def test_route_of_preserves_provider_and_complete_model_suffix(
    dashboard_runtime_result: dict[str, Any], raw: str, provider: str, model: str,
) -> None:
    row = next(row for row in dashboard_runtime_result["routeParsing"] if row["raw"] == raw)
    assert row["raw"] == raw
    assert row["parsed"] == {"provider": provider, "model": model}


@pytest.mark.parametrize("raw", [
    "codex:model:variant:tail", "codex: model:variant:tail", "codex :model:variant:tail",
    " \tcodex \t: \tmodel:variant:tail \n",
])
@pytest.mark.parametrize("is_locked", [False, True])
def test_applied_routes_preserve_raw_mapping_ids_and_locks(
    dashboard_runtime_result: dict[str, Any], raw: str, is_locked: bool,
) -> None:
    row = next(row for row in dashboard_runtime_result["appliedRouteStates"]
               if (row["raw"], row["isLocked"]) == (raw, is_locked))
    assert row["parsed"] == {"provider": "codex", "model": "model:variant:tail"}
    assert row["customParsed"] == {"provider": "openai-by-name", "model": "Custom:Model"}
    snapshot = row["snapshot"]
    assert snapshot["rawLive"] == {"opus": raw, "haiku": " openai-by-name : Custom:Model ", "sonnet": "codex:canonical-extra"}
    assert snapshot["rawDraft"]["opus"] == "codex:draft-only"
    assert raw in snapshot["targetIds"] and raw in snapshot["renderedTargetIds"]
    assert " openai-by-name : Custom:Model " in snapshot["targetIds"]
    assert "codex:draft-only" in snapshot["targetIds"]
    assert "codex:staged-only" in snapshot["targetIds"]
    assert snapshot["isLocked"] is snapshot["isLockVisible"] is snapshot["selectDisabled"] is is_locked


@pytest.mark.parametrize("raw,model", [
    ("codex:\u0085model:tail", "model:tail"), ("codex\u0085:model:tail", "model:tail"),
    ("codex:\ufeffmodel:tail", "\ufeffmodel:tail"), ("codex:model:tail\ufeff", "model:tail\ufeff"),
])
def test_route_boundaries_match_python_strip_and_preserve_opaque_model_data(
    dashboard_runtime_result: dict[str, Any], raw: str, model: str,
) -> None:
    row = next(row for row in dashboard_runtime_result["routeBoundaryParity"] if row["raw"] == raw)
    assert row["expectedModel"] == model
    assert row["parsed"] == {"provider": "codex", "model": model}
    assert row["live"] == {"opus": raw}
    assert row["targetIds"] == [raw]


def test_route_of_has_no_codex_or_provider_membership_fallback() -> None:
    body = route_of_body()

    assert "codex" not in body.lower()
    assert "ROUTE_PROVIDERS" not in body


def test_account_usage_waiting_is_not_a_fetch_failure(
    dashboard_runtime_result: dict[str, Any],
) -> None:
    states = dashboard_runtime_result["accountUsageStates"]
    for name in ("waiting", "queued"):
        assert "Waiting for first usage observation" in states[name]
        assert "observation. Usage will be available" in re.sub(r"<[^>]+>", "", states[name])
        assert "Could not load usage" not in states[name]
        assert "just now" not in states[name]
    for name, message in (("auth", "Authentication failed"), ("http", "usage API returned 500"), ("network", "Gateway unreachable")):
        assert "Could not load usage" in states[name]
        assert message in states[name]
        assert "Waiting for first" not in states[name]
    assert "7m ago" in states["restored"]
    assert "just now" not in states["restored"]


def test_account_cooldown_scope_is_visible_without_blocking_other_families(
    dashboard_runtime_result: dict[str, Any],
) -> None:
    states = dashboard_runtime_result["accountCooldownScopes"]
    family = states["family"]
    assert "Fable" in family["badge"]
    assert "Fable" in family["detail"]
    assert "Other model families are not blocked by this cooldown." in family["detail"]
    assert "Ready for routing" not in family["badge"]
    for scope in ("account", "unspecified"):
        assert "Cooldown until" in states[scope]["badge"]
        assert "All model families" in states[scope]["detail"]
        assert "Other model families are not blocked" not in states[scope]["detail"]
    assert "Ready for routing" in states["ready"]["badge"]
    assert "coolnote" not in states["ready"]["detail"]


def test_account_cooldown_notice_offers_a_local_only_reset(
    dashboard_runtime_result: dict[str, Any],
) -> None:
    states = dashboard_runtime_result["accountCooldownScopes"]
    for scope in ("account", "family", "unspecified"):
        detail = states[scope]["detail"]
        assert re.search(r'<button[^>]*data-act="reset-cooldown"[^>]*>Reset</button>', detail)
        assert "local execution cooldowns" in detail
        assert "provider quotas" in detail
    assert 'data-act="reset-cooldown"' not in states["ready"]["detail"]


@pytest.mark.parametrize("outcome", ["success", "ready-success"])
def test_cooldown_reset_pending_and_status_only_refresh_preserve_account_view(
    dashboard_runtime_result: dict[str, Any], outcome: str,
) -> None:
    state = dashboard_runtime_result["cooldownReset"][outcome]
    assert state["requestsWhilePending"] == 1
    assert re.search(r'<button[^>]*data-act="reset-cooldown"[^>]*disabled[^>]*>Resetting…</button>', state["pendingHtml"])
    assert "Resetting…" not in state["otherHtml"]
    assert state["requests"] == [
        {"url": "/admin/providers/claude/accounts/copy-account/cooldown", "options": {"method": "DELETE"}},
        {"url": "/admin/providers/claude/pool/status", "options": None},
    ]
    assert state["preserved"]
    assert state["routing"]["copy-account"]["routing_state"] == ("ready" if outcome == "ready-success" else "cooldown")
    if outcome == "ready-success":
        assert "coolnote" not in state["settledHtml"]
    assert state["routing"]["other"]["cooldown_scope"] == "family"
    assert "Resetting…" not in state["settledHtml"]
    assert "local" in state["toast"]["html"].lower()
    assert "quotas" in state["toast"]["html"]
    assert state["toast"]["role"] == "status"


@pytest.mark.parametrize("outcome", ["http-error", "network-error", "status-error"])
def test_cooldown_reset_errors_are_visible_and_retryable(
    dashboard_runtime_result: dict[str, Any], outcome: str,
) -> None:
    state = dashboard_runtime_result["cooldownReset"][outcome]
    assert state["requestsWhilePending"] == 1
    assert state["preserved"]
    assert "Resetting…" not in state["settledHtml"]
    assert state["toast"]["role"] == "alert"
    assert state["routing"]["copy-account"]["routing_state"] == "cooldown"
    assert len(state["requests"]) == (2 if outcome == "status-error" else 1)
    assert state["retry"] == state["requests"][0] == {
        "url": "/admin/providers/claude/accounts/copy-account/cooldown", "options": {"method": "DELETE"},
    }
    if outcome == "http-error":
        assert "<storage unavailable>" not in state["toast"]["html"]
        assert "<storage unavailable>" in unescape(state["toast"]["html"])


def test_serving_pin_actions_set_clear_and_lock_on_conflict(
    dashboard_runtime_result: dict[str, Any],
) -> None:
    pinned, cleared, conflict = dashboard_runtime_result["servingActions"]
    endpoint = "/admin/providers/claude/pool/serving"
    for state in (pinned, conflict):
        request, = state["requests"]
        assert request["url"] == endpoint
        assert request["options"]["method"] == "PUT"
        assert request["options"]["headers"]["Content-Type"] == "application/json"
        assert json.loads(request["options"]["body"]) == {"account_id": "copy-account"}
    assert cleared["requests"] == [{"url": endpoint, "options": {"method": "DELETE"}}]
    assert "Serving pin set" in pinned["row"]
    assert "Serving pin set" not in cleared["row"]
    assert "Serving pin set" not in conflict["row"]
    for state in (pinned, cleared):
        assert not state["locked"] and not state["disabled"]
    assert conflict["locked"] and conflict["disabled"]


@pytest.mark.parametrize("action", ["cancel", "decline", "replace"])
def test_login_modal_actions_address_the_active_attempt(
    dashboard_runtime_result: dict[str, Any], action: str,
) -> None:
    state = dashboard_runtime_result["loginActions"][action]
    start, poll, command = state["requests"]
    endpoint = "/admin/providers/claude/login"
    assert start["url"] == poll["url"] == endpoint
    assert start["options"]["method"] == "POST"
    assert start["options"]["headers"]["Content-Type"] == "application/json"
    assert json.loads(start["options"]["body"]) == {}
    assert poll["options"].get("method", "GET") == "GET"
    for request in (poll, command):
        assert request["options"]["headers"]["X-Login-Attempt"] == "active-attempt"
    if action == "replace":
        assert command["url"] == endpoint + "/replace"
        assert command["options"]["method"] == "POST"
        assert command["options"]["headers"]["Content-Type"] == "application/json"
        assert json.loads(command["options"]["body"]) == {"existing_account_id": "copy-account"}
    else:
        assert command["url"] == endpoint
        assert command["options"]["method"] == "DELETE"
        assert "Cancelling" in state["body"]


def test_dashboard_html_references_only_external_assets_at_document_end() -> None:
    assert 'rel="stylesheet" href="/dashboard.css"' in DASHBOARD_HTML
    assert re.search(r"<style\b", DASHBOARD_HTML, re.IGNORECASE) is None

    scripts = list(
        re.finditer(
            r"<script\b([^>]*)>(.*?)</script\s*>",
            DASHBOARD_HTML,
            re.IGNORECASE | re.DOTALL,
        )
    )
    assert len(scripts) == 1
    attributes, inline_body = scripts[0].groups()
    assert re.search(
        r'\bsrc\s*=\s*(["\'])/dashboard\.js\1', attributes, re.IGNORECASE
    )
    assert re.search(r"\bdefer(?:\s|=|$)", attributes, re.IGNORECASE) is None
    assert inline_body.strip() == ""
    assert re.fullmatch(
        r"\s*</body>\s*</html>\s*",
        DASHBOARD_HTML[scripts[0].end() :],
        re.IGNORECASE | re.DOTALL,
    )


def test_dashboard_assets_exclude_document_wrappers() -> None:
    for asset in (DASHBOARD_CSS, DASHBOARD_JAVASCRIPT):
        normalized_asset = asset.lower()
        for forbidden in (
            "<style",
            "</style",
            "<script",
            "</script",
            "</body>",
            "</html>",
        ):
            assert forbidden not in normalized_asset


def test_developer_comments_are_english() -> None:
    for asset in (DASHBOARD_HTML, DASHBOARD_CSS, DASHBOARD_JAVASCRIPT):
        comments = DEVELOPER_COMMENT_PATTERN.findall(asset)
        assert HANGUL_PATTERN.search("\n".join(comments)) is None


def test_dashboard_interface_copy_is_english() -> None:
    assert '<html lang="en">' in DASHBOARD_HTML
    assert "<h2>Claude accounts</h2>" in DASHBOARD_HTML
    assert '>Add account</button>' in DASHBOARD_HTML
    assert '<button id="comp-apply">Apply</button>' in DASHBOARD_HTML
    assert "This gateway requires CLAUDEX_LOCAL_TOKEN authentication." in DASHBOARD_JAVASCRIPT
    for asset in (DASHBOARD_HTML, DASHBOARD_JAVASCRIPT, DASHBOARD_CSS):
        assert HANGUL_PATTERN.search(asset) is None


def test_account_toolbar_wraps_on_narrow_screens() -> None:
    start = DASHBOARD_CSS.index('@media (max-width:760px){')
    end = DASHBOARD_CSS.index('@media (prefers-reduced-motion:reduce){', start)
    assert '#scard-accounts .tbl-cap{flex-wrap:wrap}' in DASHBOARD_CSS[start:end]


@pytest.fixture(scope="module")
def dashboard_runtime_result() -> dict[str, Any]:
    node = shutil.which("node")
    if node is None:
        pytest.fail("Node.js is required for executable dashboard behavior tests")

    completed = subprocess.run(
        [
            node,
            "--unhandled-rejections=strict",
            str(DASHBOARD_RUNTIME_HARNESS),
            str(DASHBOARD_JAVASCRIPT_PATH),
            str(DASHBOARD_HTML_PATH),
        ],
        check=False,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert completed.returncode == 0, (
        "dashboard runtime harness failed\n"
        f"stdout:\n{completed.stdout}\n"
        f"stderr:\n{completed.stderr}"
    )
    result = json.loads(completed.stdout)
    assert result.get("credentialLeak") is False, (
        "dashboard runtime exposed the synthetic credential marker"
    )
    return result


def expected_dashboard_jfetch_requests(
    names: dict[str, str],
) -> list[dict[str, Any]]:
    # The third custom-models request re-registers the connected provider
    # after the tab-leave check: its late catalog reply must refresh nothing
    # once the chooser has closed.
    return [
        {
            "url": f'/admin/providers/custom/{names["connectedName"]}/models',
            "options": None,
        },
        {
            "url": f'/admin/providers/custom/{names["unusedName"]}/models',
            "options": None,
        },
        {
            "url": f'/admin/providers/custom/{names["connectedName"]}/models',
            "options": None,
        },
        {"url": "/admin/usage", "options": None},
    ]


def assert_dashboard_jfetch_requests(
    requests: list[dict[str, Any]], names: dict[str, str]
) -> None:
    expected = expected_dashboard_jfetch_requests(names)

    assert all(set(request) == {"url", "options"} for request in requests)
    assert all(request["options"] is None for request in requests)

    usage_or_billing_requests = [
        request
        for request in requests
        if "usage" in request["url"].lower()
        or "billing" in request["url"].lower()
    ]
    assert usage_or_billing_requests == [
        {"url": "/admin/usage", "options": None}
    ]
    aggregate_usage_request = json.dumps(usage_or_billing_requests[0], sort_keys=True)
    assert all(name not in aggregate_usage_request for name in names.values())

    assert requests == expected


def test_custom_provider_runtime_uses_wire_labels_and_catalog_capabilities(
    dashboard_runtime_result: dict[str, Any],
) -> None:
    result = dashboard_runtime_result
    names = result["names"]

    assert_dashboard_jfetch_requests(result["jfetchRequests"], names)

    assert "Anthropic Messages" in result["cards"]["configured"]
    assert "Responses API" not in result["cards"]["configured"]
    assert "Responses API" in result["cards"]["connected"]
    assert "Anthropic Messages" not in result["cards"]["connected"]


def test_custom_provider_runtime_renders_distinct_statuses(
    dashboard_runtime_result: dict[str, Any],
) -> None:
    statuses = dashboard_runtime_result["statuses"]

    assert statuses["configured"]["className"] == "stat okv"
    assert statuses["configured"]["text"] == (
        "● CONFIGURED Anthropic Messages configured · "
        "remote connection not verified"
    )
    assert statuses["connected"]["className"] == "stat okv"
    assert statuses["connected"]["text"] == (
        "● CONNECTED Responses API remote catalog verified"
    )
    assert statuses["unused"]["className"] == "stat"
    assert statuses["unused"]["text"].startswith("● UNUSED ")
    assert statuses["error"]["className"] == "stat err"
    assert statuses["error"]["text"] == (
        "● ERROR Anthropic Messages binding unavailable"
    )


def test_catalogless_provider_runtime_accepts_manual_model(
    dashboard_runtime_result: dict[str, Any],
) -> None:
    assert dashboard_runtime_result["manual"] == {
        "providerOptionPresent": True,
        "modelQueryAvailable": True,
        "targetAccepted": True,
        "stateLineShown": True,
    }


def test_picker_runtime_guards_locked_controls_and_forced_events(
    dashboard_runtime_result: dict[str, Any],
) -> None:
    picker = dashboard_runtime_result["picker"]

    assert picker["lockedControls"] == {
        "addButtonDisabled": True,
        "providerSelectDisabled": True,
        "modelQueryDisabled": True,
        "pickerCloseDisabled": True,
    }
    assert picker["nativeLockGuards"] == {"pickerHidden": True, "targetsEmpty": True}
    assert picker["forcedLockGuards"] == {
        "dblclickHidden": True,
        "contextmenuHidden": True,
        "shortcutHidden": True,
        "targetsEmpty": True,
    }
    assert picker["unlockedControls"] == {
        "addButtonEnabled": True,
        "providerSelectEnabled": True,
        "modelQueryEnabled": True,
        "pickerCloseEnabled": True,
    }


def test_picker_runtime_opens_focused_and_switches_provider_cleanly(
    dashboard_runtime_result: dict[str, Any],
) -> None:
    picker = dashboard_runtime_result["picker"]
    names = dashboard_runtime_result["names"]

    assert picker["opened"] == {
        "pickerHidden": False,
        "entry": "button",
        "queryEmpty": True,
        "queryFocused": True,
        "stateHidden": True,
    }
    assert picker["providerSwitch"] == {
        "selectedProvider": names["connectedName"],
        "queryCleared": True,
        "queryFocused": True,
        "suggestionsBefore": [],
    }
    assert picker["catalogAfterResolution"] == {
        "selectedProvider": names["connectedName"],
        "suggestions": ["late-model", "late:model:variant"],
        "stateHidden": True,
    }
    assert picker["cataloglessState"]["stateHidden"] is False
    assert "No catalog" in picker["cataloglessState"]["stateText"]


def test_picker_runtime_enter_and_options_stage_exact_clean_targets(
    dashboard_runtime_result: dict[str, Any],
) -> None:
    staging = dashboard_runtime_result["picker"]["stagingState"]
    names = dashboard_runtime_result["names"]
    colon_target = f'{names["configuredName"]}:manual:model:alpha'
    enter_target = f'{names["configuredName"]}:manual-enter-beta'

    assert staging["selectedProvider"] == names["connectedName"]
    assert staging["blankIgnored"] is True
    assert staging["afterManualEnter"] == [colon_target]
    assert staging["closedAfterCommit"] is True
    assert staging["afterEnter"] == [colon_target, enter_target]
    assert staging["afterDuplicate"] == [colon_target, enter_target]
    assert staging["duplicateStaysOpen"] is True
    assert staging["mapping"] == {"sonnet": "codex:existing-model"}
    assert staging["counts"] == {"wired": 0, "rewired": 0, "unwired": 0}
    assert staging["isDirty"] is False
    assert dashboard_runtime_result["picker"]["optionClick"] == {
        "addedTargets": [f'{names["connectedName"]}:late:model:variant'],
        "closed": True,
        "mapping": {"sonnet": "codex:existing-model"},
        "counts": {"wired": 0, "rewired": 0, "unwired": 0},
        "isDirty": False,
    }


@pytest.mark.parametrize("target_height", [0, 72], ids=["unmeasurable", "tall-node"])
def test_picker_runtime_stages_contextual_targets_at_transformed_y(
    dashboard_runtime_result: dict[str, Any], target_height: int,
) -> None:
    cases = dashboard_runtime_result["picker"]["contextual"]
    contextual = next(case for case in cases if case["targetHeight"] == target_height)
    names = dashboard_runtime_result["names"]

    # clientY 320 with pan.y 20 and zoom 2 lands at graph y 150; the live
    # target keeps the default stacking position 28.
    assert contextual["contextmenuEntry"] == "contextmenu"
    assert contextual["first"] == [
        {"id": "codex:existing-model", "y": 28},
        {"id": f'{names["connectedName"]}:manual-at-y', "y": 150},
    ]
    # The second click maps to y 155. Only the new node should move down
    # to clear the occupied lane, even when the target has no layout box.
    assert contextual["dblclickEntry"] == "dblclick"
    *preserved, added = contextual["second"]
    assert preserved == contextual["first"]
    assert added["id"] == f'{names["connectedName"]}:manual-second-y'
    assert added["y"] > 155
    assert added["y"] - preserved[-1]["y"] >= target_height


def test_picker_runtime_excludes_nodes_and_right_button_pan(
    dashboard_runtime_result: dict[str, Any],
) -> None:
    assert dashboard_runtime_result["picker"]["guards"] == {
        "nodeDblclickHidden": True,
        "nodeContextmenuNative": True,
        "blankContextmenuPrevented": True,
        "rightButtonNoPan": True,
        "leftButtonPan": True,
    }


def test_picker_runtime_blocks_ime_and_tab_commits(
    dashboard_runtime_result: dict[str, Any],
) -> None:
    assert dashboard_runtime_result["picker"]["ime"] == {
        "composingBlocked": True,
        "isComposingBlocked": True,
        "imeKeyBlocked": True,
        "tabNeverAdds": True,
        "committedAfterComposition": [f'{dashboard_runtime_result["names"]["configuredName"]}:manual-ime'],
    }


def test_picker_runtime_arrows_commit_the_active_suggestion(
    dashboard_runtime_result: dict[str, Any],
) -> None:
    names = dashboard_runtime_result["names"]

    assert dashboard_runtime_result["picker"]["arrows"] == {
        "activeDescendant": "add-opt-1",
        "commitTarget": f'{names["connectedName"]}:late:model:variant',
    }


def test_picker_runtime_closes_on_tab_leave_and_late_callbacks(
    dashboard_runtime_result: dict[str, Any],
) -> None:
    assert dashboard_runtime_result["picker"]["tabLeave"] == {
        "closedOnTabLeave": True,
        "lateCallbackNoReopen": True,
    }


def test_picker_runtime_discard_restores_live_map_and_drops_staging(
    dashboard_runtime_result: dict[str, Any],
) -> None:
    picker = dashboard_runtime_result["picker"]
    names = dashboard_runtime_result["names"]

    assert picker["dirtyBeforeDiscard"] == {
        "mapping": {
            "sonnet": f'{names["configuredName"]}:manual:model:alpha'
        },
        "counts": {"wired": 0, "rewired": 1, "unwired": 0},
        "isDirty": True,
    }
    assert picker["discardedState"] == {
        "mapping": {"sonnet": "codex:existing-model"},
        "addedTargets": [],
        "targets": [{"id": "codex:existing-model", "y": 28}],
        "counts": {"wired": 0, "rewired": 0, "unwired": 0},
        "isDirty": False,
    }


def test_quick_add_shortcut_requires_shift_a_on_the_focused_board(
    dashboard_runtime_result: dict[str, Any],
) -> None:
    shortcuts = dashboard_runtime_result["picker"]["shortcuts"]
    for case in ("lowercase", "uppercase"):
        assert shortcuts[case] == {"opened": True, "prevented": True}
    for case in ("plain", "ctrl", "meta", "alt", "composing", "ime", "otherKey", "descendant"):
        assert shortcuts[case] == {"opened": False, "prevented": False}


def test_quick_add_geometry_keeps_distinct_eight_pixel_values() -> None:
    # The chooser anchors to the current add-button rect: right edges align,
    # its bottom sits 8px ABOVE the button (external gap), and the footer's
    # own bottom padding is a separate 8px.
    assert "#node-add{position:absolute;right:10px;bottom:10px;" in DASHBOARD_CSS
    assert ".addpick{position:fixed;" in DASHBOARD_CSS
    # The chooser's display:flex can override the browser's default [hidden] rule.
    assert ".addpick[hidden]{display:none}" in DASHBOARD_CSS
    assert ".addpick-foot{margin:0;padding:7px 10px 8px;" in DASHBOARD_CSS
    assert "var PICKER_GAP=8" in DASHBOARD_JAVASCRIPT
    assert "var PICKER_INSET=8" in DASHBOARD_JAVASCRIPT
    place_section = javascript_section("function placePicker(){", "function openPicker(")
    assert "btn.top-PICKER_GAP" in place_section
    assert "btn.right" in place_section


def test_quick_add_gap_anchors_on_the_actual_layout_box(
    dashboard_runtime_result: dict[str, Any],
) -> None:
    # The harness supplies a 248.5px layout box and a rounded offsetHeight
    # of 249. Anchoring on the latter would widen the 8px gap to 8.5px.
    geometry = dashboard_runtime_result["picker"]["fractionalGeometry"]
    assert geometry["gapExactlyEight"] is True
    assert geometry["rightEdgeDelta"] == 0


def test_quick_add_state_line_hidden_including_its_space_when_ready() -> None:
    # The picker markup ships the status line hidden by default; renderPicker
    # only reveals it for states that carry information (e.g. a provider with
    # no catalog endpoint), never for ordinary ready catalogs or no matches.
    assert '<div id="picker-state" role="status" aria-live="polite" hidden>' in DASHBOARD_HTML
    render_section = javascript_section("function renderPicker(){", "function syncPickerActive(")
    assert "pickerState.hidden=true" in render_section
    assert "CATALOGLESS[addProvider]" in render_section
    # Suggestions are DOM text, never untrusted provider/model HTML.
    assert "textContent=o.id" in render_section
    assert "replaceChildren" in render_section


def test_quick_add_staging_never_wires_or_dirties_the_map() -> None:
    stage_section = javascript_section("function stageTarget(", "function freeLaneY(")
    assert "addedTargets.push" in stage_section
    assert "DIR.mapping" not in stage_section
    # Contextual placement preserves existing positions and the target-side
    # default x; the y hint seeds DIR.targets, which rebuildColumn keeps.
    lane_section = javascript_section("function freeLaneY(", "function renderProviderOptions(")
    assert "DIR.targets" in lane_section
    assert ".x=" not in lane_section


def test_quick_add_leaves_router_tab_closed_and_impossible_to_reopen_late() -> None:
    set_tab_section = javascript_section("function setTab(", "const TAB_NAMES=")
    assert 'if(t!=="map"' in set_tab_section
    refresh_section = javascript_section(
        "function refreshOpenPicker(", "function graphY("
    )
    assert "modelPicker.hidden" in refresh_section


def test_boot_reports_codex_catalog_failure_without_inventing_suggestions(
    dashboard_runtime_result: dict[str, Any],
) -> None:
    boot = dashboard_runtime_result["codexCatalogBoot"]
    assert boot["className"] == "toast err"
    assert "GET /admin/providers/codex/models" in boot["html"]
    assert "&lt;broken Codex version>" in boot["html"]
    assert "<broken Codex version>" not in boot["html"]
    assert boot["suggestions"] == []


def test_quick_add_keeps_credentials_and_catalogs_on_existing_channels() -> None:
    # The picker uses live catalogs and does not issue its own admin requests.
    assert "CATALOG={codex:[],kimi:[],grok:[]}" in DASHBOARD_JAVASCRIPT
    assert "gpt-5" not in DASHBOARD_JAVASCRIPT
    picker_section = javascript_section(
        'document.getElementById("node-add").addEventListener', "var toastTimer=null"
    )
    assert "/admin/" not in picker_section


def test_mcp_tab_leads_with_connection_and_combines_gptpro_tools() -> None:
    mcp_start = DASHBOARD_HTML.index('id="tab-mcp"')
    mcp_end = DASHBOARD_HTML.index("</section>", mcp_start)
    mcp_markup = DASHBOARD_HTML[mcp_start:mcp_end]

    assert re.findall(r'<div class="card" id="([^"]+)"', mcp_markup) == [
        "mcp-connect-card",
        "gptpro-session-card",
    ]
    gptpro_start = mcp_markup.index('<div class="card" id="gptpro-session-card">')
    gptpro_markup = mcp_markup[gptpro_start:]
    assert "<h2>GPT Pro</h2>" in gptpro_markup
    assert 'id="gptpro-doctor-card"' not in gptpro_markup
    assert 'id="gptpro-doctor-btn"' in gptpro_markup
    assert 'id="gptpro-doctor-output"' in gptpro_markup


def test_gptpro_concurrency_card_wires_native_autosave_and_env_lock() -> None:
    start = DASHBOARD_HTML.index("id=\"gptpro-session-card\"")
    section = DASHBOARD_HTML[start:DASHBOARD_HTML.index("</section>", start)]
    assert (
        section.index("id=\"gptpro-login-detail\"")
        < section.index("id=\"gptpro-concurrency-card\"")
        < section.index("Diagnostics")
    )
    select = re.search(
        r"<select id=\"gptpro-concurrency\"([^>]*)>(.*?)</select>",
        section,
        re.DOTALL,
    )
    assert select is not None
    assert re.search(r"\bdisabled\b", select.group(1))
    assert re.findall(
        r"<option value=\"(\d+)\">\d+</option>", select.group(2)
    ) == [str(value) for value in range(1, 11)]
    placeholder = re.search(r"<option value=\"\"([^>]*)>", select.group(2))
    assert placeholder is not None
    assert re.search(r"\bdisabled\b", placeholder.group(1))
    assert "gptpro-concurrency-apply" not in DASHBOARD_HTML
    assert "gptpro-concurrency-apply" not in DASHBOARD_JAVASCRIPT
    assert "Limits how many GPT Pro ask tabs can run at once." in section
    assert "id=\"gptpro-concurrency-description\"" in section
    assert "id=\"gptpro-concurrency-status\" role=\"status\" aria-live=\"polite\"" in section
    assert "id=\"gptpro-concurrency-rules\"" in section
    assert "aria-describedby=\"gptpro-concurrency-description gptpro-concurrency-status gptpro-concurrency-rules\"" in select.group(1)
    assert section.index("<label for=\"gptpro-concurrency\">") < section.index("<select id=\"gptpro-concurrency\"")
    assert ".gptpro-concurrency-row{display:flex;" in DASHBOARD_CSS
    assert ".gptpro-concurrency-copy{flex:1;min-width:0}" in DASHBOARD_CSS
    assert "#gptpro-concurrency{flex:none;width:64px;" in DASHBOARD_CSS
    assert "class=\"complock\"" in section
    assert "<code id=\"gptpro-concurrency-lock-env\"></code> takes precedence." in section
    assert "GPTPRO_MAX_CONCURRENT_ASKS" in DASHBOARD_JAVASCRIPT
    save_fn = javascript_section(
        "function saveGptProConcurrency(nextLimit){",
        "document.getElementById(\"gptpro-concurrency\").addEventListener",
    )
    assert "applyLockableSetting" not in save_fn
    for source in (
        "jfetch(\"/admin/settings/gptpro\",{", "method:\"PUT\"",
        "headers:JSON_HEADERS", "JSON.stringify({max_concurrent_asks:nextLimit})",
    ):
        assert source in save_fn
    assert (
        "if(t===\"mcp\"){fetchGptProSession();fetchMcpInfo();fetchGptProLogin();"
        "fetchGptProConcurrency()}" in DASHBOARD_JAVASCRIPT
    )
    boot = javascript_section("function boot(){", "\nboot();")
    assert "/admin/settings/gptpro" not in boot
    assert "#gptpro-concurrency-card.locked .complock" in DASHBOARD_CSS
    assert "#gptpro-concurrency-card.locked" in DASHBOARD_CSS


def assert_concurrency_ready(state: dict[str, Any], limit: int) -> None:
    assert state["value"] == str(limit)
    assert state["live"] == state["draft"] == limit
    assert state["hasLoaded"] is True
    assert state["isSaving"] is False
    assert state["selectDisabled"] is False
    assert state["locked"] is False
    assert state["env"] == "GPTPRO_MAX_CONCURRENT_ASKS"


def assert_concurrency_ignored(guard: dict[str, Any]) -> None:
    assert guard["requestsAdded"] == 0
    assert all(state == guard["before"] for state in guard["states"])


def test_gptpro_concurrency_runtime_starts_disabled_and_loads_on_mcp(
    dashboard_runtime_result: dict[str, Any],
) -> None:
    states = dashboard_runtime_result["gptProConcurrencyStates"]
    assert states["noApply"] is True
    for state in (states["initial"], states["loading"]):
        assert state["value"] == ""
        assert state["live"] is None
        assert state["draft"] is None
        assert state["hasLoaded"] is False
        assert state["isSaving"] is False
        assert state["selectDisabled"] is True
        assert state["locked"] is False
        assert state["env"] == "GPTPRO_MAX_CONCURRENT_ASKS"
    unavailable = states["startupUnavailable"]
    assert unavailable["hasLoaded"] is False
    assert unavailable["selectDisabled"] is True
    assert unavailable["value"] == ""
    assert unavailable["status"] == "Could not load settings. Editing unavailable. Reopen MCP to retry."
    assert_concurrency_ignored(states["startupUnavailableGuard"])
    assert_concurrency_ready(states["loaded"], 3)
    assert_concurrency_ignored(states["unloadedGuard"])


def test_gptpro_concurrency_runtime_saves_immediately_and_adopts_server_envelope(
    dashboard_runtime_result: dict[str, Any],
) -> None:
    states = dashboard_runtime_result["gptProConcurrencyStates"]
    assert states["immediateRequests"] == [{
        "url": "/admin/settings/gptpro",
        "options": {
            "method": "PUT",
            "headers": {"Content-Type": "application/json"},
            "body": "{\"max_concurrent_asks\":5}",
        },
    }]
    pending = states["pending"]
    assert pending["value"] == "5"
    assert pending["draft"] == 5
    assert pending["live"] == 3
    assert pending["isSaving"] is True
    assert pending["selectDisabled"] is True
    assert pending["status"] == "Saving…"
    assert_concurrency_ready(states["saved"], 4)
    assert states["saved"]["status"] == "Applied · 4 tabs"
    assert states["saved"]["messageKind"] == "success"
    locked = states["savedLocked"]
    assert locked["value"] == "2"
    assert locked["draft"] == locked["live"] == 2
    assert locked["isSaving"] is False
    assert locked["locked"] is True
    assert locked["selectDisabled"] is True
    assert_concurrency_ignored(states["busyGuard"])
    assert states["suppressedGetRequests"] == 0


def test_gptpro_concurrency_runtime_validates_and_blocks_locked_or_invalid_events(
    dashboard_runtime_result: dict[str, Any],
) -> None:
    states = dashboard_runtime_result["gptProConcurrencyStates"]
    assert states["validation"] == [True, True, *([False] * 8)]
    assert_concurrency_ignored(states["invalidGuard"])
    assert_concurrency_ignored(states["lockedGuard"])
    locked = states["envLocked"]
    assert locked["value"] == "3"
    assert locked["draft"] == locked["live"] == 3
    assert locked["locked"] is True
    assert locked["selectDisabled"] is True
    assert locked["isSaving"] is False


def test_gptpro_concurrency_runtime_rolls_back_failed_put_and_allows_retry(
    dashboard_runtime_result: dict[str, Any],
) -> None:
    scenarios = dashboard_runtime_result["gptProConcurrencyStates"]["saveErrors"]
    assert len(scenarios) == 10
    for scenario in scenarios:
        failed = scenario["failed"]
        assert_concurrency_ready(failed, 3)
        assert failed["status"] == "Could not confirm the save. Showing the last confirmed value. Reopen MCP to check the current setting."
        assert failed["messageKind"] == "error"
        assert_concurrency_ready(scenario["retried"], 5)
        assert scenario["retried"]["messageKind"] == "success"


def test_gptpro_concurrency_runtime_get_failure_disables_until_valid_recovery(
    dashboard_runtime_result: dict[str, Any],
) -> None:
    scenarios = dashboard_runtime_result["gptProConcurrencyStates"]["getErrors"]
    assert len(scenarios) == 10
    for scenario in scenarios:
        unavailable = scenario["unavailable"]
        assert unavailable["hasLoaded"] is False
        assert unavailable["selectDisabled"] is True
        assert unavailable["isSaving"] is False
        assert unavailable["value"] == ""
        assert unavailable["draft"] is None
        assert unavailable["status"] == "Could not load settings. Editing unavailable. Reopen MCP to retry."
        assert unavailable["messageKind"] == "error"
        assert "ERROR" in scenario["toast"]
        assert "GET /admin/settings/gptpro" in scenario["toast"]
        assert_concurrency_ignored(scenario["guard"])
        assert_concurrency_ready(scenario["recovered"], 2)
        assert scenario["recovered"]["status"] == ""


def test_gptpro_concurrency_runtime_ignores_stale_get_success_and_errors(
    dashboard_runtime_result: dict[str, Any],
) -> None:
    scenarios = dashboard_runtime_result["gptProConcurrencyStates"]["staleGets"]
    assert len(scenarios) == 6
    assert {(scenario["outcome"], scenario["settleDuringSave"]) for scenario in scenarios} == {
        (outcome, during) for outcome in ("success", "error", "network")
        for during in (True, False)
    }
    for scenario in scenarios:
        assert scenario["generationAfterSave"] > scenario["generationBeforeSave"]
        assert scenario["before"] == scenario["after"]
        assert scenario["toastBefore"] == scenario["toastAfter"]
        assert_concurrency_ready(scenario["saved"], 4)


def test_gptpro_concurrency_runtime_conflict_waits_for_refresh_and_fails_closed(
    dashboard_runtime_result: dict[str, Any],
) -> None:
    scenarios = dashboard_runtime_result["gptProConcurrencyStates"]["conflicts"]
    assert len(scenarios) == 5
    for scenario in scenarios:
        pending = scenario["pendingRefresh"]
        assert pending["locked"] is True
        assert pending["selectDisabled"] is True
        assert pending["isSaving"] is True
        assert pending["live"] == 3  # Never adopt the 409 error body's value 9.
        assert scenario["settledBeforeRefresh"] is False
        assert_concurrency_ignored(scenario["guard"])
        assert [request["options"] and request["options"]["method"] for request in scenario["requestsBeforeRefresh"]] == ["PUT", None]
        assert all(request["url"] == "/admin/settings/gptpro" for request in scenario["requestsBeforeRefresh"])
        refreshed = scenario["refreshed"]
        assert refreshed["isSaving"] is False
        assert scenario["saveSettled"] is True
        if scenario["outcome"] == "unlocked":
            assert_concurrency_ready(refreshed, 2)
        elif scenario["outcome"] == "locked":
            assert refreshed["locked"] is True
            assert refreshed["selectDisabled"] is True
            assert refreshed["live"] == refreshed["draft"] == 2
            assert refreshed["value"] == "2"
        else:
            assert refreshed["locked"] is True
            assert refreshed["selectDisabled"] is True
            assert refreshed["live"] == refreshed["draft"] == 3
            assert refreshed["value"] == "3"
            assert refreshed["status"] == "Could not load current settings. Editing remains locked. Reopen MCP to retry."
            assert refreshed["messageKind"] == "error"
        assert_concurrency_ready(scenario["recovered"], 7)


def test_gptpro_concurrency_runtime_uses_authenticated_json_channel(
    dashboard_runtime_result: dict[str, Any],
) -> None:
    assert dashboard_runtime_result["gptProConcurrencyStates"]["authRequests"] == [{
        "url": "/admin/settings/gptpro",
        "options": {
            "method": "PUT",
            "headers": {
                "Content-Type": "application/json",
                "Authorization": "Bearer concurrency-test-token",
            },
            "body": "{\"max_concurrent_asks\":6}",
        },
    }]


def test_gptpro_session_card_renders_states(
    dashboard_runtime_result: dict[str, Any],
) -> None:
    states = dashboard_runtime_result["gptProSessionStates"]
    card_index = DASHBOARD_HTML.index('id="gptpro-session-card"')
    status_start = DASHBOARD_HTML.index('id="tab-status"')
    status_end = DASHBOARD_HTML.index("</section>", status_start)
    mcp_start = DASHBOARD_HTML.index('id="tab-mcp"')
    mcp_end = DASHBOARD_HTML.index("</section>", mcp_start)

    assert mcp_start < card_index < mcp_end
    assert not status_start < card_index < status_end
    assert states["valid"] == {
        "className": "stat okv",
        "text": "● VALID Authentication cookie expires in 8d 0h",
        "title": "",
    }
    assert states["expiring"] == {
        "className": "stat warn",
        "text": "● EXPIRING SOON Authentication cookie expires in 7d 0h",
        "title": "",
    }
    assert states["expired"]["className"] == "stat err"
    assert "claudex-gateway gptpro login" in states["expired"]["text"]
    assert states["missing"]["className"] == "stat"
    assert states["missing"]["text"].startswith("● NOT CONFIGURED ")


def test_gptpro_session_polling_follows_mcp_tab_lifecycle(
    dashboard_runtime_result: dict[str, Any],
) -> None:
    polling = dashboard_runtime_result["gptProSessionPolling"]
    initial = {"requests": 0, "active": [], "registrations": 0, "cancellations": 0}
    assert polling["initial"] == initial
    assert polling["initialTick"] == initial

    entry = polling["entry"]
    assert entry["requests"] == 1
    assert [timer["period"] for timer in entry["active"]] == [60000]
    assert entry["registrations"] == 1
    assert entry["cancellations"] == 0
    assert polling["beforeDue"] == entry
    assert polling["due"]["requests"] == entry["requests"] + 1

    repeated = polling["repeated"]
    assert repeated["active"] == entry["active"]
    assert repeated["registrations"] == entry["registrations"]
    assert repeated["cancellations"] == entry["cancellations"]
    previous = polling["repeatedTick"]
    assert previous["requests"] == repeated["requests"] + 1
    assert previous["active"] == entry["active"]

    assert [case["tab"] for case in polling["exits"]] == ["settings", "status", "map", "log"]
    for case in polling["exits"]:
        exit_state = case["exit"]
        assert exit_state["requests"] == previous["requests"], case["tab"]
        assert exit_state["active"] == [], case["tab"]
        assert exit_state["registrations"] == previous["registrations"], case["tab"]
        assert exit_state["cancellations"] == previous["cancellations"] + 1, case["tab"]
        assert case["offTabTick"] == exit_state, case["tab"]

        reentry = case["reentry"]
        assert reentry["requests"] == exit_state["requests"] + 1, case["tab"]
        assert [timer["period"] for timer in reentry["active"]] == [60000], case["tab"]
        assert reentry["active"][0]["id"] != previous["active"][0]["id"], case["tab"]
        assert reentry["registrations"] == exit_state["registrations"] + 1, case["tab"]
        assert reentry["cancellations"] == exit_state["cancellations"], case["tab"]
        previous = case["resumedTick"]
        assert previous["requests"] == reentry["requests"] + 1, case["tab"]
        assert previous["active"] == reentry["active"], case["tab"]

    final_exit = polling["finalExit"]
    assert final_exit["active"] == []
    assert final_exit["requests"] == previous["requests"]
    assert final_exit["cancellations"] == previous["cancellations"] + 1
    registrations = [event for event in polling["events"] if event["type"] == "register" and event["tab"] == "mcp"]
    cancelled_ids = {event["id"] for event in polling["events"] if event["type"] == "cancel"}
    assert all(event["id"] in cancelled_ids for event in registrations)
    assert all(request == {"url": "/admin/gptpro/session", "tab": "mcp"} for request in polling["requests"])


def test_mcp_tab_assets_wire_admin_operations_and_polling() -> None:
    assert '<a href="#mcp" data-t="mcp">MCP</a>' in DASHBOARD_HTML
    assert (
        'const TAB_NAMES=["settings","status","mcp","map","log"]'
        in DASHBOARD_JAVASCRIPT
    )
    assert 'body[data-tab="mcp"] #tab-mcp' in DASHBOARD_CSS
    assert 'jfetch("/admin/gptpro/mcp")' in DASHBOARD_JAVASCRIPT
    assert 'id="mcp-connect-btn"' in DASHBOARD_HTML
    assert 'id="mcp-connect-copy"' in DASHBOARD_HTML
    assert 'id="mcp-connect-result"' in DASHBOARD_HTML
    assert "function connectClaudeCode(){" in DASHBOARD_JAVASCRIPT
    assert 'jfetch("/admin/gptpro/connect"' in DASHBOARD_JAVASCRIPT
    assert 'jfetch("/admin/gptpro/login"' in DASHBOARD_JAVASCRIPT
    assert "setInterval(pollGptProLogin,2000)" in DASHBOARD_JAVASCRIPT
    assert "claude mcp add --transport http" in DASHBOARD_JAVASCRIPT


def test_mcp_runtime_renders_connection_login_and_doctor(
    dashboard_runtime_result: dict[str, Any],
) -> None:
    result = dashboard_runtime_result

    assert result["mcpInfoStates"] == {
        "open": {
            "command": (
                "claude mcp add --transport http -s user claudex-gptpro "
                "http://127.0.0.1:8787/mcp"
            ),
            "endpoint": "http://127.0.0.1:8787/mcp",
            "authHintHidden": True,
        },
        "authenticated": {
            "command": (
                "claude mcp add --transport http -s user claudex-gptpro "
                "http://127.0.0.1:9000/mcp --header "
                '"Authorization: Bearer <CLAUDEX_LOCAL_TOKEN>"'
            ),
            "endpoint": "http://127.0.0.1:9000/mcp",
            "authHintHidden": False,
        },
    }
    assert result["mcpConnectStates"] == {
        "passed": {
            "className": "codeblock okv",
            "text": (
                "MCP registered for the gateway user on the gateway machine. "
                "Restart Claude Code sessions there to load it."
            ),
            "hidden": False,
        },
        "failed": {
            "className": "codeblock err",
            "text": "registration failed\n",
            "hidden": False,
        },
    }
    assert result["gptProLoginStates"] == {
        "idle": {
            "buttonText": "Sign in to ChatGPT",
            "buttonDisabled": False,
            "detail": "",
            "polling": False,
        },
        "running": {
            "buttonText": "Cancel login",
            "buttonDisabled": False,
            "detail": (
                "sign in to ChatGPT in the opened browser "
                "gptpro asks are unavailable while signing in."
            ),
            "polling": True,
        },
        "installing": {
            "buttonText": "Cancel login",
            "buttonDisabled": False,
            "detail": (
                "no compatible browser found; installing Playwright Chromium "
                "gptpro asks are unavailable while signing in."
            ),
            "polling": True,
        },
        "terminal": {
            "buttonText": "Sign in to ChatGPT",
            "buttonDisabled": False,
            "detail": "saved and verified the gptpro session\n",
            "polling": False,
        },
        "sessionRefreshes": 1,
    }
    assert result["gptProDoctorStates"] == {
        "passed": {
            "className": "codeblock okv",
            "text": "doctor passed\n",
            "hidden": False,
        },
        "failed": {
            "className": "codeblock err",
            "text": "doctor failed\n",
            "hidden": False,
        },
    }


def test_bulk_usage_requests_aggregate_but_only_updates_visible_cards(
    dashboard_runtime_result: dict[str, Any],
) -> None:
    requests = dashboard_runtime_result["jfetchRequests"]
    assert [request["url"] for request in requests if request["url"].startswith("/admin/usage")] == [
        "/admin/usage"
    ]
    usage = dashboard_runtime_result["bulkUsage"]
    assert usage["hiddenCards"] == ["grok"]
    assert "kimi" in usage["providerOptions"]
    assert "grok" not in usage["providerOptions"]
    for provider in ("claude", "codex", "kimi"):
        assert "generic usage unavailable" in usage["bodies"][provider]
    assert usage["bodies"]["grok"] == "previous Grok usage"


def test_custom_provider_runtime_excludes_usage_and_credentials(
    dashboard_runtime_result: dict[str, Any],
) -> None:
    result = dashboard_runtime_result

    assert result["rawFetchRequests"] == []
    assert result["storageWrites"] == {"local": [], "session": []}
    assert result["consoleCalls"] == []
    assert result["credentialLeak"] is False


def test_request_assertion_rejects_early_custom_provider_usage(
    dashboard_runtime_result: dict[str, Any],
) -> None:
    result = dashboard_runtime_result
    names = result["names"]
    assert_dashboard_jfetch_requests(result["jfetchRequests"], names)
    injected_request = {
        "url": f'/admin/usage?provider={names["configuredName"]}',
        "options": None,
    }

    with pytest.raises(AssertionError):
        assert_dashboard_jfetch_requests(
            [injected_request, *result["jfetchRequests"]], names
        )


def javascript_section(start: str, end: str) -> str:
    _, marker, remainder = DASHBOARD_JAVASCRIPT.partition(start)
    assert marker, f"dashboard JavaScript is missing {start!r}"
    section, marker, _ = remainder.partition(end)
    assert marker, f"dashboard JavaScript is missing {end!r} after {start!r}"
    return section


def test_custom_provider_dashboard_has_no_family_or_name_branches() -> None:
    custom_section = javascript_section(
        "var CUSTOM_PROVIDER_WIRE_LABELS=", "/* Purely cosmetic gating"
    )

    assert "openai_compatible" not in custom_section
    assert "anthropic_compatible" not in custom_section
    assert re.search(r"provider\.name\s*={2,3}", custom_section) is None


def test_custom_provider_dashboard_does_not_handle_or_persist_api_keys() -> None:
    custom_section = javascript_section(
        "var CUSTOM_PROVIDER_WIRE_LABELS=", "/* Purely cosmetic gating"
    )

    assert "api_key" not in custom_section
    assert "apiKey" not in custom_section
    assert "localStorage" not in DASHBOARD_JAVASCRIPT
    assert "sessionStorage" not in DASHBOARD_JAVASCRIPT
    assert re.search(r"\bconsole\.", DASHBOARD_JAVASCRIPT) is None


def test_local_login_hero_describes_effective_balanced_participation(
    dashboard_runtime_result: dict[str, Any],
) -> None:
    states = dashboard_runtime_result["localHeroStates"]
    assert "Configured for Balanced routing" in states["balanced-true"]
    assert "Gateway serving policy not yet loaded" in states["unknown"]
    assert "valid token required" in states["balanced-true"]
    assert "duplicate registered identities excluded" in states["balanced-true"]
    assert "Local organization" in states["balanced-true"]
    assert "Unrelated to gateway serving" not in states["balanced-true"]
    for mode in ["disabled", "fallback", "balanced"]:
        for included in ["true", "false"]:
            if mode == "balanced" and included == "true":
                continue
            assert "Not included as a local-login member of the gateway pool" in states[f"{mode}-{included}"]
    assert "Configured for Balanced routing" in states["unappliedDraft"]
    assert "No local Claude Code login found" in states["noLoginIncluded"]
    assert "Configured for Balanced routing" in states["noLoginIncluded"]
    assert "local sign-in required" in states["noLoginIncluded"]
    assert "Not included as a local-login member of the gateway pool" in states["noLoginExcluded"]


def test_routing_envelope_requires_read_only_local_login_flag(
    dashboard_runtime_result: dict[str, Any],
) -> None:
    assert dashboard_runtime_result["routingEnvelopeValidation"] == {
        "included": True,
        "excluded": True,
        "missing": False,
        "invalid": False,
    }


def test_routing_first_preserves_local_hero_until_login_fetch_settles(
    dashboard_runtime_result: dict[str, Any],
) -> None:
    states = dashboard_runtime_result["localHeroLoadOrder"]
    assert "No local Claude Code login found" not in states["routingFirst"]
    assert states["routingFirst"] == states["initial"]
    assert states["pendingLocal"] == states["initial"]
    assert "loaded@example.com" in states["loaded"]
    assert "Configured for Balanced routing" in states["loaded"]
    assert "No local Claude Code login found" not in states["loaded"]
    assert "Not included as a local-login member of the gateway pool" in states["repaintAfterSuccess"]
    assert "Configured for Balanced routing" in states["repaintAfterLocalError"]


def test_dashboard_health_boot_sends_token_and_renders_identities_after_admin_retry(
    dashboard_runtime_result: dict[str, Any],
) -> None:
    scenarios = dashboard_runtime_result["healthAuthenticationBoot"]
    assert len(scenarios) == 3
    for scenario in scenarios:
        assert scenario["helloHasToken"] is False
        assert scenario["promptCount"] == (1 if scenario["firstTokenWasValid"] else 2)
        admin_requests = scenario["adminRequests"]
        assert len(admin_requests) == (8 if scenario["firstTokenWasValid"] else 16)
        assert all(
            request["hasValidToken"] is scenario["firstTokenWasValid"]
            for request in admin_requests[:8]
        )
        assert all(request["hasValidToken"] for request in admin_requests[8:])
        assert all(request["url"] != "/admin/providers/codex/capabilities" for request in admin_requests)
        assert scenario["healthRequests"] == [{"url": "/health", "hasValidToken": True}]
        assert "codex-identity@example.com" in scenario["identities"]["codex"]
        assert "kimi-account-identity" in scenario["identities"]["kimi"]
        assert "grok-identity@example.com" in scenario["identities"]["grok"]


def test_operator_guidance_discloses_scope_and_prerequisites(
    dashboard_runtime_result: dict[str, Any],
) -> None:
    assert "on the gateway machine, across all projects" in DASHBOARD_HTML
    assert "registration stores the configured local token" in DASHBOARD_HTML
    assert "with a graphical desktop available" in DASHBOARD_HTML
    assert "No graphical browser available?" not in DASHBOARD_HTML
    assert "local cookie check, not a live check" in DASHBOARD_HTML
    assert "provider-prefixed target (provider:model)" in DASHBOARD_HTML
    fast = next(row["state"] for row in dashboard_runtime_result["codexSettingsStates"]["loaded"] if row["tier"] == "fast")
    assert "Models without advertised Fast support use Standard." in fast["hint"]
    assert "~1.5x" not in DASHBOARD_HTML
    assert "~2–2.5x" not in DASHBOARD_HTML
    assert "Clearing a serving pin does not remove an account from the Balanced pool" in DASHBOARD_HTML
    assert 'var GPTPRO_LOGIN_COMMAND="claudex-gateway gptpro login";' in DASHBOARD_JAVASCRIPT
    assert "run claudex-gateway gptpro login" not in DASHBOARD_JAVASCRIPT
    apply_copy = javascript_section("function apply(){", 'document.getElementById("applybtn")')
    assert "Router mapping" in apply_copy
    assert "Claude → Codex" not in apply_copy


def test_toasts_expose_error_and_success_announcements(
    dashboard_runtime_result: dict[str, Any],
) -> None:
    feedback = dashboard_runtime_result["operatorFeedback"]
    assert feedback["alertToast"] == {
        "role": "alert", "live": "assertive", "atomic": "true", "html": "<b>First failure</b>"
    }
    assert feedback["statusToast"] == {
        "role": "status", "live": "polite", "atomic": "true", "html": "Saved"
    }
    assert feedback["rejectedCode"]["toast"]["role"] == "alert"
    assert "&lt;invalid code>" in feedback["rejectedCode"]["toast"]["html"]
    assert "<invalid code>" not in feedback["rejectedCode"]["toast"]["html"]


def test_login_code_errors_remain_in_dialog_without_changing_attempt_requests(
    dashboard_runtime_result: dict[str, Any],
) -> None:
    feedback = dashboard_runtime_result["operatorFeedback"]
    rejected = feedback["rejectedCode"]
    assert rejected["hidden"] is False
    assert "<invalid code>" in rejected["text"]
    assert "Check the code and sign-in status before retrying" in rejected["text"]
    assert feedback["retainedCodeError"] == rejected["text"]
    assert feedback["disconnectedCode"]["hidden"] is False
    assert "Gateway unreachable" in feedback["disconnectedCode"]["text"]
    assert feedback["acceptedCode"] == {"text": "", "hidden": True}
    assert feedback["staleCodeIgnored"] is True
    assert feedback["codeRequests"] == [{
        "url": "/admin/providers/claude/login/code",
        "options": {
            "method": "POST",
            "headers": {"Content-Type": "application/json", "X-Login-Attempt": "feedback-attempt"},
            "body": '{"code":"synthetic-sign-in-code"}',
        },
    }] * 3
    assert 'id="login-code-error" role="alert" aria-live="assertive" aria-atomic="true" hidden' in DASHBOARD_JAVASCRIPT
    assert 'aria-describedby="login-code-error"' in DASHBOARD_JAVASCRIPT


def test_save_response_loss_copy_distinguishes_displayed_and_persisted_values(
    dashboard_runtime_result: dict[str, Any],
) -> None:
    outcome = dashboard_runtime_result["operatorFeedback"]["responseLoss"]
    assert outcome["persistedLimit"] == 5
    assert outcome["displayedLimit"] == "3"
    assert outcome["message"] == (
        "Could not confirm the save. Showing the last confirmed value. "
        "Reopen MCP to check the current setting."
    )
    assert outcome["requests"] == [{
        "url": "/admin/settings/gptpro",
        "options": {
            "method": "PUT", "headers": {"Content-Type": "application/json"},
            "body": '{"max_concurrent_asks":5}',
        },
    }]


def test_account_pin_and_usage_labels_do_not_claim_exclusive_serving_or_duration(
    dashboard_runtime_result: dict[str, Any],
) -> None:
    feedback = dashboard_runtime_result["operatorFeedback"]
    assert "Serving pin set" in feedback["servingCopy"]["pinned"]
    assert "Clear serving pin" in feedback["servingCopy"]["pinned"]
    assert "Set serving pin" in feedback["servingCopy"]["unpinned"]
    assert "Serving pin set" not in feedback["servingCopy"]["unpinned"]
    assert ">Remove</button>" in feedback["servingCopy"]["unpinned"]
    assert "Session window" in feedback["unknownDurationUsage"]
    assert "5-hour" not in feedback["unknownDurationUsage"]


@pytest.mark.parametrize(
    "plan_type,expected_html",
    [
        ("<future-plan>", "<b>&lt;future-plan></b> plan"),
        ("PRO", "<b>PRO</b> plan"),
        ("constructor", "<b>constructor</b> plan"),
        ("toString", "<b>toString</b> plan"),
        ("__proto__", "<b>__proto__</b> plan"),
        ("", ""),
        (None, ""),
    ],
)
def test_usage_plan_preserves_unknown_codex_values(
    dashboard_runtime_result: dict[str, Any], plan_type: str | None, expected_html: str,
) -> None:
    rendered = next(
        row for row in dashboard_runtime_result["usageRendering"]["plans"]
        if row["provider"] == "codex" and row["planType"] == plan_type
    )
    assert rendered["html"] == expected_html
    assert rendered["rawPlanType"] == plan_type


@pytest.mark.parametrize("provider", ["claude", "kimi", "grok"])
@pytest.mark.parametrize("plan_type", ["pro", "prolite", "promax", "plus", "<future-plan>"])
def test_usage_plan_keeps_other_providers_raw(
    dashboard_runtime_result: dict[str, Any], provider: str, plan_type: str,
) -> None:
    rendered = next(
        row for row in dashboard_runtime_result["usageRendering"]["plans"]
        if row["provider"] == provider and row["planType"] == plan_type
    )
    assert rendered["html"] == f"<b>{plan_type.replace('<', '&lt;')}</b> plan"
    assert rendered["rawPlanType"] == plan_type


def test_codex_usage_windows_preserve_weekly_only(
    dashboard_runtime_result: dict[str, Any],
) -> None:
    body = dashboard_runtime_result["usageRendering"]["windows"]["weeklyOnly"]
    assert "Weekly window" in body
    assert "37%" in body
    assert body.count('class="uwin"') == 1
    assert "Session window" not in body
    assert "0%" not in body
    assert "unlimited" not in body.lower()
    assert "Reset credits" not in body


def test_codex_usage_windows_do_not_invent_unreported_limits(
    dashboard_runtime_result: dict[str, Any],
) -> None:
    body = dashboard_runtime_result["usageRendering"]["windows"]["noWindows"]
    assert "No usage windows reported" in body
    assert 'class="uwin"' not in body
    assert "Session window" not in body
    assert "Weekly window" not in body
    assert "0%" not in body
    assert "unlimited" not in body.lower()
    assert "Reset credits" not in body


@pytest.mark.parametrize(
    "plan_type,expected_label",
    [
        ("pro", "Pro 200"),
        ("prolite", "Pro 100"),
        ("promax", "Pro 500"),
        ("plus", "Plus"),
    ],
)
def test_codex_usage_plan_labels(
    dashboard_runtime_result: dict[str, Any], plan_type: str, expected_label: str,
) -> None:
    rendered = next(
        row for row in dashboard_runtime_result["usageRendering"]["plans"]
        if row["provider"] == "codex" and row["planType"] == plan_type
    )
    assert rendered["html"] == f"<b>{expected_label}</b> plan"
    assert rendered["rawPlanType"] == plan_type


def test_codex_usage_copy_discloses_shared_provider_usage_and_credits() -> None:
    match = re.search(
        r'<h2>Codex Status</h2>.*?<div class="sub">(.*?)</div>',
        DASHBOARD_HTML,
        re.DOTALL,
    )
    assert match is not None
    copy = match.group(1)
    assert "ChatGPT Work and Codex share provider-reported usage and credits" in copy
    assert "including activity outside this gateway" in copy


@pytest.mark.parametrize("raw", [
    "codex:manual:model", "kimi:manual:model", "grok:manual:model", "claude:claude-sonnet-5",
    " openai-by-name : Custom:Model ", "UnlistedCase:UnknownCase:next",
    " \tcodex \t: \tmodel:variant:tail \n",
])
@pytest.mark.parametrize("configured", [None, "fast", "ultrafast"])
@pytest.mark.parametrize("action", ["click", "Enter"])
def test_common_connection_test_uses_target_only_and_blocks_pending_duplicates(
    dashboard_runtime_result: dict[str, Any], raw: str, configured: str | None, action: str,
) -> None:
    row = next(row for row in dashboard_runtime_result["commonConnectionStates"]["targets"]
               if (row["raw"], row["configured"], row["action"]) == (raw, configured, action))
    assert row["draft"] != configured
    assert row["requests"] == [{"url": "/admin/test", "options": {
        "method": "POST", "headers": {"Content-Type": "application/json"},
        "body": json.dumps({"target": raw.strip()}, separators=(",", ":")),
    }}]
    assert row["during"]["disabled"] is True
    assert row["during"]["text"] == "…"
    assert row["after"]["disabled"] is False
    assert row["after"]["text"] == "Test"
    assert row["after"]["role"] == "status"
    assert "12ms" in row["after"]["toast"]
    assert "responded" in row["after"]["toast"]
    assert "response.model: <served-model>" in unescape(row["after"]["toast"])
    assert "<served-model>" not in row["after"]["toast"]


@pytest.mark.parametrize("outcome,detail", [
    ("http", "<gateway failed>"), ("provider", "<provider busy>"),
    ("network", "Gateway unreachable. Check that the gateway is running and reachable, then retry."),
])
def test_common_connection_test_reports_errors_and_reenables_retry(
    dashboard_runtime_result: dict[str, Any], outcome: str, detail: str,
) -> None:
    row = next(row for row in dashboard_runtime_result["commonConnectionStates"]["outcomes"] if row["outcome"] == outcome)
    assert row["after"]["disabled"] is False
    assert row["after"]["text"] == "Test"
    assert row["after"]["role"] == "alert"
    assert detail in unescape(row["after"]["toast"])
    assert "<gateway failed>" not in row["after"]["toast"]
    assert "<provider busy>" not in row["after"]["toast"]
    assert "ERROR" in row["after"]["toast"]
    assert len(row["requests"]) == 1
    assert json.loads(row["requests"][0]["options"]["body"]) == {"target": "codex:manual:model"}


def test_common_connection_test_ignores_blank_click_and_enter(
    dashboard_runtime_result: dict[str, Any],
) -> None:
    assert dashboard_runtime_result["commonConnectionStates"]["blank"] == []


def test_common_connection_test_recovers_local_auth_on_the_shared_channel(
    dashboard_runtime_result: dict[str, Any],
) -> None:
    row = dashboard_runtime_result["commonConnectionStates"]["auth"]
    assert row["prompts"] == 1
    assert row["tokenRetained"] is True
    assert row["requests"] == [{"url": "/admin/test", "options": {
        "method": "POST", "headers": {"Content-Type": "application/json", "Authorization": "Bearer " + token},
        "body": '{"target":"grok:manual:model"}',
    }} for token in ("wrong-local-token", "connection-token")]
    assert row["after"]["disabled"] is False
    assert row["after"]["role"] == "status"
    assert "response.model: auth-model" in row["after"]["toast"]


def test_router_boot_and_saves_do_not_fetch_capabilities_or_run_inference(
    dashboard_runtime_result: dict[str, Any],
) -> None:
    states = dashboard_runtime_result["routerLifecycleStates"]
    assert states["boot"] == [{"url": url, "options": None} for url in (
        "/api/hello", "/admin/settings/mapping", "/admin/providers/codex/models",
        "/admin/providers/kimi/models", "/admin/providers/grok/models", "/admin/settings/log-level",
        "/admin/settings/compaction", "/admin/settings/codex", "/admin/providers/claude/pool/routing", "/health",
    )]
    assert states["draft"] == []
    assert states["saved"] == [{"url": "/admin/settings/codex", "options": {
        "method": "PUT", "headers": {"Content-Type": "application/json"}, "body": '{"service_tier":"fast"}',
    }}]
    assert states["reloaded"] == [{"url": "/admin/settings/codex", "options": None}]
    assert states["mappingSaved"] == [{"url": "/admin/settings/mapping", "options": {
        "method": "PUT", "headers": {"Content-Type": "application/json"},
        "body": '{"model_map":{"opus":"codex:manual:model","haiku":"kimi:manual:model"}}',
    }}]
    assert states["conflict"] == [{"url": "/admin/settings/codex", "options": {
        "method": "PUT", "headers": {"Content-Type": "application/json"}, "body": '{"service_tier":"ultrafast"}',
    }}, {"url": "/admin/settings/codex", "options": None}]
    assert states["final"] == {"tier": "fast", "locked": True,
                               "mapping": {"opus": "codex:manual:model", "haiku": "kimi:manual:model"}}


def test_codex_speed_selector_supports_three_tiers_and_reloads(
    dashboard_runtime_result: dict[str, Any],
) -> None:
    states = dashboard_runtime_result["codexSpeedStates"]
    assert states["selectPresent"] is True
    assert states["validEnvelopes"] == [True, True, True]
    assert states["invalidEnvelopes"] == [False, False, False, False]
    assert states["initial"] == {
        "value": "standard", "live": None, "draft": None, "applyDisabled": True,
    }
    assert [row["request"] for row in states["selections"]] == [
        {"service_tier": "fast"}, {"service_tier": "ultrafast"}, {"service_tier": None},
    ]
    for row, tier, value in zip(
        states["selections"], ["fast", "ultrafast", None], ["fast", "ultrafast", "standard"],
    ):
        assert row["draft"]["draft"] == tier
        assert row["draft"]["applyDisabled"] is False
        assert row["saved"] == {"value": value, "live": tier, "draft": tier, "applyDisabled": True}
    assert states["reloaded"] == {
        "value": "ultrafast", "live": "ultrafast", "draft": "ultrafast", "applyDisabled": True,
    }
    assert states["nonSettingsRequests"] == []


def test_codex_speed_controls_stay_in_general_and_router_uses_shared_connection_test() -> None:
    general = DASHBOARD_HTML.split('id="scard-general"', 1)[1].split('id="scard-accounts"', 1)[0]
    router = DASHBOARD_HTML.split('id="tab-map"', 1)[1].split('id="tab-status"', 1)[0]
    assert '<div class="srow" id="codex-card">' in general
    assert general.index('id="compaction-card"') < general.index('id="codex-card"') < general.index('id="routing-card"')
    assert 'id="codex-fast"' not in DASHBOARD_HTML
    identifiers = re.findall(r'\bid="([^"]+)"', DASHBOARD_HTML)
    assert len(identifiers) == len(set(identifiers))
    for identifier in ("codex-card", "codex-speed", "codex-apply", "codex-reload", "codex-settings-status"):
        assert DASHBOARD_HTML.count(f'id="{identifier}"') == 1
        assert f'id="{identifier}"' in general
        assert f'id="{identifier}"' not in router
    for tier, label in (("standard", "Standard"), ("fast", "Fast"), ("ultrafast", "Ultrafast")):
        assert f'<option value="{tier}">{label}</option>' in general
    notice = re.search(r'<(?:div|span)[^>]*id="codex-consumption"[^>]*>(.*?)</(?:div|span)>', general)
    assert notice is not None
    assert "included allowance" in notice.group(1)
    assert "8x Standard" in notice.group(1)
    assert "purchased credits" in notice.group(1)
    assert "6x Standard" in notice.group(1)
    assert "not a speed guarantee" in notice.group(1)
    assert 'aria-describedby="codex-consumption codex-speed-hint"' in general
    assert '<label class="name" for="codex-speed">Codex speed</label>' in general
    for identifier in ("codex-model-support", "codex-capabilities", "codex-capabilities-status",
                       "codex-capabilities-time", "codex-capabilities-refresh", "codex-capabilities-models",
                       "codex-speed-test", "codex-speed-warning", "codex-speed-result"):
        assert f'id="{identifier}"' not in DASHBOARD_HTML
    connection_test = router.split('<div class="ctest">', 1)[1]
    assert '<label for="ct-in">Model connection test</label>' in connection_test
    assert 'placeholder="provider:model, e.g. codex:your-model"' in connection_test
    assert '<button id="ct-btn">Test</button>' in connection_test
    assert '<div class="cthint">Enter a provider-prefixed target (provider:model). Test sends one real model request to check its response; provider usage limits apply.</div>' in connection_test
    assert "Codex speed" not in connection_test
    for identifier in ("ct-in", "ct-btn"):
        assert f'id="{identifier}"' in router
        assert f'id="{identifier}"' not in general


@pytest.mark.parametrize("tier", [None, "fast", "ultrafast"])
def test_codex_loaded_speed_row_is_compact(
    dashboard_runtime_result: dict[str, Any], tier: str | None,
) -> None:
    row = next(row for row in dashboard_runtime_result["codexSettingsStates"]["loaded"] if row["tier"] == tier)
    state = row["state"]
    assert state["value"] == (tier or "standard")
    assert state["live"] == state["draft"] == tier
    assert state["selectDisabled"] is False
    assert state["applyDisabled"] is True
    assert state["statusHidden"] is True
    assert state["reloadHidden"] is True
    assert state["busy"] == "false"


@pytest.mark.parametrize("tier,expected_hint", [
    (None, "Uses the standard service tier. No acceleration is requested."),
    ("fast", "Fast requests priority processing. Models without advertised Fast support use Standard."),
    ("ultrafast", "Requires advertised Ultrafast support; otherwise Standard applies."),
])
def test_codex_speed_hint_matches_loaded_tier_and_warns_before_ultrafast_use(
    dashboard_runtime_result: dict[str, Any], tier: str | None, expected_hint: str,
) -> None:
    state = next(row["state"] for row in dashboard_runtime_result["codexSettingsStates"]["loaded"] if row["tier"] == tier)
    assert state["hint"] == expected_hint
    assert state["hintHidden"] is False
    assert state["consumptionHidden"] is (tier != "ultrafast")


@pytest.mark.parametrize("live_tier", [None, "fast", "ultrafast"])
@pytest.mark.parametrize("draft_tier", [None, "fast", "ultrafast"])
def test_codex_draft_hint_keeps_live_ultrafast_warning_and_never_sends_a_request(
    dashboard_runtime_result: dict[str, Any], live_tier: str | None, draft_tier: str | None,
) -> None:
    row = next(row for row in dashboard_runtime_result["codexSettingsStates"]["drafts"]
               if row["liveTier"] == live_tier and row["draftTier"] == draft_tier)
    state = row["state"]
    assert state["live"] == live_tier
    assert state["draft"] == draft_tier
    assert state["value"] == (draft_tier or "standard")
    loaded = next(row["state"] for row in dashboard_runtime_result["codexSettingsStates"]["loaded"] if row["tier"] == draft_tier)
    assert state["hint"] == loaded["hint"]
    assert state["hintHidden"] is False
    assert state["consumptionHidden"] is ("ultrafast" not in (live_tier, draft_tier))
    assert state["statusHidden"] is (live_tier == draft_tier)
    assert state["reloadHidden"] is True
    assert state["applyDisabled"] is (live_tier == draft_tier)
    if live_tier != draft_tier:
        assert "Configured speed:" in state["status"]
        assert "Draft speed:" in state["status"]
        assert "(not applied)" in state["status"]
    assert row["requests"] == []


def test_codex_settings_start_disabled_and_reject_locked_or_invalid_events(
    dashboard_runtime_result: dict[str, Any],
) -> None:
    states = dashboard_runtime_result["codexSettingsStates"]
    initial = states["initial"]
    assert initial["hasLoaded"] is False
    assert initial["value"] == ""
    assert initial["selectDisabled"] is True
    assert initial["applyDisabled"] is True
    assert initial["statusHidden"] is False
    assert initial["status"] == "Loading settings…"
    assert initial["reloadHidden"] is True
    assert initial["hintHidden"] is True
    for row in states["locks"]:
        assert row["state"]["locked"] is True
        assert row["state"]["value"] == (row["tier"] or "standard")
        assert row["state"]["draft"] == row["tier"]
        assert row["state"]["selectDisabled"] is True
        assert row["state"]["applyDisabled"] is True
        assert row["state"]["lockVisible"] is True
        assert row["state"]["consumptionHidden"] is (row["tier"] != "ultrafast")
        assert row["state"]["reloadHidden"] is True
        assert row["requests"] == []
    assert states["invalidChange"]["state"]["value"] == "fast"
    assert states["invalidChange"]["state"]["draft"] == "fast"
    assert states["invalidChange"]["requests"] == []


def test_codex_settings_block_events_while_save_is_pending(
    dashboard_runtime_result: dict[str, Any],
) -> None:
    scenario = dashboard_runtime_result["codexSettingsStates"]["pendingSave"]
    for state in (scenario["pendingState"], scenario["afterForcedEvents"]):
        assert state["isSaving"] is True
        assert state["selectDisabled"] is True
        assert state["applyDisabled"] is True
        assert state["draft"] == "ultrafast"
        assert state["statusHidden"] is False
        assert "Saving" in state["status"]
        assert state["applyText"] == "Saving…"
        assert state["reloadHidden"] is True
        assert state["reloadDisabled"] is True
        assert state["consumptionHidden"] is False
        assert state["busy"] == "true"
    assert len(scenario["requests"]) == 1
    assert json.loads(scenario["requests"][0]["options"]["body"]) == {"service_tier": "ultrafast"}
    assert scenario["saved"]["live"] == "ultrafast"
    assert scenario["saved"]["isSaving"] is False


def test_codex_settings_pending_load_shows_progress_and_blocks_draft_save_or_duplicate_load(
    dashboard_runtime_result: dict[str, Any],
) -> None:
    scenario = dashboard_runtime_result["codexSettingsStates"]["pendingLoad"]
    for state in (scenario["pendingState"], scenario["afterForcedEvents"]):
        assert state["isLoading"] is True
        assert state["busy"] == "true"
        assert state["status"] == "Loading settings…"
        assert state["statusHidden"] is False
        assert state["selectDisabled"] is True
        assert state["applyDisabled"] is True
        assert state["reloadDisabled"] is True
        assert state["live"] == state["draft"] == "fast"
    assert scenario["requests"] == [{"url": "/admin/settings/codex", "options": None}]
    assert scenario["loaded"]["isLoading"] is False
    assert scenario["loaded"]["statusHidden"] is True
    assert scenario["loaded"]["selectDisabled"] is False


def test_codex_settings_keep_draft_on_save_errors_and_reload_confirmed_state(
    dashboard_runtime_result: dict[str, Any],
) -> None:
    scenarios = dashboard_runtime_result["codexSettingsStates"]["saveErrors"]
    assert len(scenarios) == 4
    for row in scenarios:
        failed = row["failed"]
        assert failed["live"] == "fast"
        assert failed["draft"] == "ultrafast"
        assert failed["value"] == "ultrafast"
        assert failed["applyDisabled"] is False
        assert failed["isSaving"] is False
        assert "Could not confirm" in failed["status"]
        assert "Reload settings" in failed["status"]
        assert failed["statusHidden"] is False
        assert failed["statusState"] == "error"
        assert failed["reloadHidden"] is False
        assert failed["reloadDisabled"] is False
        assert failed["consumptionHidden"] is False
        assert failed["toastRole"] == "alert"
        assert "APPLIED" not in failed["toast"]
        recovered = row["recovered"]
        assert recovered["value"] == "ultrafast"
        assert recovered["live"] == recovered["draft"] == "ultrafast"
        assert recovered["hasLoaded"] is True
        assert recovered["applyDisabled"] is True
        assert recovered["statusHidden"] is True
        assert recovered["reloadHidden"] is True
    error = next(row for row in scenarios if row["outcome"] == "error")
    assert "&lt;save failed>" in error["failed"]["toast"]


def test_codex_settings_load_errors_disable_editing_until_reload(
    dashboard_runtime_result: dict[str, Any],
) -> None:
    scenarios = dashboard_runtime_result["codexSettingsStates"]["loadErrors"]
    assert len(scenarios) == 3
    for row in scenarios:
        assert row["failed"]["hasLoaded"] is False
        assert row["failed"]["selectDisabled"] is True
        assert row["failed"]["applyDisabled"] is True
        assert "Reload settings" in row["failed"]["status"]
        assert row["failed"]["statusHidden"] is False
        assert row["failed"]["statusState"] == "error"
        assert row["failed"]["reloadHidden"] is False
        assert row["failed"]["reloadDisabled"] is False
        assert row["failed"]["hintHidden"] is True
        assert row["failed"]["toastRole"] == "alert"
        assert row["guardRequests"] == []
        assert row["recovered"]["hasLoaded"] is True
        assert row["recovered"]["value"] == "ultrafast"
        assert row["recovered"]["selectDisabled"] is False
        assert row["recovered"]["statusHidden"] is True
        assert row["recovered"]["reloadHidden"] is True


def test_codex_settings_conflict_uses_only_valid_refresh_and_keeps_failed_lock(
    dashboard_runtime_result: dict[str, Any],
) -> None:
    scenarios = dashboard_runtime_result["codexSettingsStates"]["conflicts"]
    assert len(scenarios) == 5
    for row in scenarios:
        pending = row["pendingRefresh"]
        assert pending["locked"] is True
        assert pending["live"] == "fast"
        assert pending["draft"] == "ultrafast"
        assert pending["selectDisabled"] is True
        assert pending["isSaving"] is True
        assert pending["statusHidden"] is False
        assert "Saving" in pending["status"]
        assert pending["lockVisible"] is True
        assert pending["reloadDisabled"] is True
        assert pending["busy"] == "true"
        assert [request["url"] for request in row["beforeRefreshRequests"]] == [
            "/admin/settings/codex", "/admin/settings/codex",
        ]
        refreshed = row["refreshed"]
        assert refreshed["isSaving"] is False
        if row["outcome"] in ("unlocked", "locked"):
            assert refreshed["live"] is None
            assert refreshed["draft"] is None
            assert refreshed["value"] == "standard"
            assert refreshed["locked"] is (row["outcome"] == "locked")
        else:
            assert refreshed["locked"] is True
            assert refreshed["live"] == "fast"
            assert "Editing remains locked" in refreshed["status"]
            assert refreshed["statusHidden"] is False
            assert refreshed["statusState"] == "error"
            assert refreshed["reloadHidden"] is False
            assert refreshed["reloadDisabled"] is False
            assert refreshed["toastRole"] == "alert"
        assert row["recovered"]["statusHidden"] is True
        assert row["recovered"]["reloadHidden"] is True
        assert row["recovered"]["locked"] is False
        assert row["recovered"]["value"] == "ultrafast"


@pytest.mark.parametrize("outcome", ["saved", "conflict", "reload-error"])
def test_codex_boot_does_not_overwrite_newer_reload_save_or_conflict_lock(
    dashboard_runtime_result: dict[str, Any], outcome: str,
) -> None:
    scenario = next(row for row in dashboard_runtime_result["codexBootRaceStates"] if row["outcome"] == outcome)
    newer = scenario["newer"]
    if outcome == "reload-error":
        assert newer["hasLoaded"] is False
        assert newer["disabled"] is True
        assert "Reload settings" in newer["status"]
    else:
        assert newer["live"] == newer["draft"] == "ultrafast"
        assert newer["value"] == "ultrafast"
        assert newer["locked"] is (outcome == "conflict")
    assert scenario["final"] == newer
    assert all(row["url"] != "/admin/test" for row in scenario["requests"])


@pytest.mark.parametrize("outcome", ["http", "malformed", "network"])
def test_codex_boot_settings_failures_disable_unknown_selection_and_can_reload(
    dashboard_runtime_result: dict[str, Any], outcome: str,
) -> None:
    scenario = next(row for row in dashboard_runtime_result["codexBootFailureStates"] if row["outcome"] == outcome)
    assert scenario["failed"]["hasLoaded"] is False
    assert scenario["failed"]["value"] == ""
    assert scenario["failed"]["disabled"] is True
    assert "Could not load settings" in scenario["failed"]["status"]
    assert "Reload settings" in scenario["failed"]["status"]
    assert scenario["recovered"] == {"hasLoaded": True, "value": "ultrafast", "disabled": False}
    assert all(row["url"] != "/admin/test" for row in scenario["requests"])


def test_codex_long_action_labels_do_not_inherit_fixed_connection_button_width() -> None:
    selectors = "#codex-reload"
    rule = re.search(re.escape(selectors) + r"\{([^}]+)\}", DASHBOARD_CSS)
    assert rule is not None
    assert "width:auto" in rule.group(1)
    assert "padding-inline:14px" in rule.group(1)
    assert "max-width:100%" in rule.group(1)
    assert ".ctrow button{width:112px;flex:none;padding-inline:0;text-align:center}" in DASHBOARD_CSS


@pytest.mark.parametrize("provider", ["kimi", "grok"])
@pytest.mark.parametrize("locked", [False, True])
@pytest.mark.parametrize("authentication", ["none", "valid", "retry"])
@pytest.mark.parametrize("outcome", ["network", "http", "malformed"])
def test_optional_catalog_boot_preserves_core_state_and_authentication(
    dashboard_runtime_result: dict[str, Any], provider: str, locked: bool,
    authentication: str, outcome: str,
) -> None:
    scenario = next(row for row in dashboard_runtime_result["optionalCatalogBoot"]
                    if (row["provider"], row["locked"], row["authentication"], row["outcome"])
                    == (provider, locked, authentication, outcome))
    mapping = {"sonnet": "codex:saved-main", "haiku": "kimi:saved-secondary"}
    assert scenario["initial"] == {"live": {}, "draft": {}, "locked": False, "codexLoaded": False}
    assert set(scenario["decodedBeforeFailure"]) == {
        "/admin/settings/mapping", "/admin/settings/codex", "/admin/settings/log-level",
        "/admin/settings/compaction", "/admin/providers/claude/pool/routing",
    }
    assert scenario["live"] == scenario["draft"] == mapping
    assert scenario["isLocked"] is locked
    assert scenario["isLockVisible"] is locked
    assert {"sonnet", "haiku"}.issubset(scenario["sources"])
    assert set(scenario["targets"]) == set(mapping.values())
    assert scenario["codex"] == {"live": "fast", "draft": "fast", "hasLoaded": True, "value": "fast", "disabled": False}
    assert scenario["compaction"] is None
    assert scenario["routing"] == "disabled"
    assert "Gateway OK" in scenario["health"]
    assert scenario["catalogs"]["codex"] == ["saved-main"]
    assert scenario["catalogs"][provider] == []
    assert scenario["catalogs"]["grok" if provider == "kimi" else "kimi"] == ["peer-suggestion"]
    requests = scenario["requests"]
    assert all(row["method"] == "GET" and row["url"] != "/admin/test" for row in requests)
    assert len(requests) == (18 if authentication == "retry" else 10)
    assert scenario["prompts"] == {"none": 0, "valid": 1, "retry": 2}[authentication]
    health = [row for row in requests if row["url"] == "/health"]
    assert health == [{"url": "/health", "method": "GET", "hasValidToken": authentication != "none"}]
    optional = [row for row in requests if row["url"] == f"/admin/providers/{provider}/models"]
    assert [row["hasValidToken"] for row in optional] == (
        [False, True] if authentication == "retry" else [authentication == "valid"]
    )
    assert scenario["warnings"] == []
    if outcome == "network":
        message = scenario["toast"]["html"]
        assert scenario["toast"]["role"] == "alert"
        assert "SUGGESTIONS UNAVAILABLE" in message
        assert f"GET /admin/providers/{provider}/models" in message
        assert "model suggestions" in message
        assert "manually" in message
    else:
        assert scenario["toast"] == {"html": "", "role": ""}


@pytest.mark.parametrize("name", ["provider-auth-cancel", "provider-upstream-cancel", "provider-auth-reenter", "unclassified-401"])
def test_provider_401_retains_local_token_without_prompt_or_retry(
    dashboard_runtime_result: dict[str, Any], name: str,
) -> None:
    scenario = next(row for row in dashboard_runtime_result["authErrorScopeStates"]["wrappers"] if row["name"] == name)
    assert scenario["status"] == 401
    assert scenario["prompts"] == 0
    assert scenario["requestsAtResponse"] == [{"url": "/admin/providers/codex/models", "hasValidToken": True}]
    assert scenario["tokenRetained"] is True
    assert scenario["tokenCleared"] is False
    assert scenario["subsequentStatus"] == 200
    assert scenario["subsequentRequests"] == [
        {"url": "/admin/settings/codex", "hasValidToken": True}, {"url": "/health", "hasValidToken": True},
    ]
    if name != "unclassified-401":
        assert scenario["body"]["error"]["type"] == "authentication_error"
        assert scenario["body"]["error"]["code"] is None
        assert "Synthetic" in scenario["body"]["error"]["message"]


@pytest.mark.parametrize("name", ["provider-auth", "provider-upstream"])
def test_provider_401_boot_surfaces_provider_failure_and_keeps_authenticated_core(
    dashboard_runtime_result: dict[str, Any], name: str,
) -> None:
    scenario = next(row for row in dashboard_runtime_result["authErrorScopeStates"]["boots"] if row["name"] == name)
    assert scenario["promptsAfterBoot"] == scenario["prompts"] == 1
    assert scenario["tokenRetained"] is True
    assert scenario["subsequentStatus"] == 200
    assert scenario["mapping"] == {"sonnet": "codex:saved-model"}
    assert scenario["tier"] == "fast"
    assert scenario["hasLoaded"] is True
    assert "fixture-identity@example.invalid" in scenario["identity"]
    assert "GET /admin/providers/codex/models" in scenario["feedback"]
    assert "401" in scenario["feedback"]
    assert "&lt;Synthetic" in scenario["feedback"]
    assert len([row for row in scenario["requests"] if row["url"] == "/admin/providers/codex/models"]) == 1
    assert all(row["hasValidToken"] for row in scenario["requests"] if row["url"] != "/api/hello")
    assert all(row["url"] != "/admin/test" for row in scenario["requests"])


@pytest.mark.parametrize("name", ["no-local-auth", "non-admin", "non-401", "local-retry", "local-cancel", "local-repeated-rejection"])
def test_local_token_recovery_remains_bounded_and_respects_existing_guards(
    dashboard_runtime_result: dict[str, Any], name: str,
) -> None:
    scenario = next(row for row in dashboard_runtime_result["authErrorScopeStates"]["wrappers"] if row["name"] == name)
    is_local = name.startswith("local-")
    assert scenario["prompts"] == (1 if is_local else 0)
    assert len(scenario["requestsAtResponse"]) == (2 if name in ("local-retry", "local-repeated-rejection") else 1)
    assert scenario["status"] == (200 if name == "local-retry" else 403 if name == "non-401" else 401)
    assert scenario["tokenCleared"] is (name == "local-cancel")
    assert scenario["tokenRetained"] is (name != "local-cancel")
    assert scenario["subsequentStatus"] == (401 if name == "local-cancel" else 200)
    assert all(row["hasValidToken"] is (name != "local-cancel") for row in scenario["subsequentRequests"])
    if name == "non-admin":
        assert scenario["requestsAtResponse"] == [{"url": "/public/catalog", "hasValidToken": False}]
    if name in ("local-retry", "local-repeated-rejection"):
        assert [row["hasValidToken"] for row in scenario["requestsAtResponse"]] == [False, True]


def test_concurrent_stale_local_rejection_does_not_discard_the_corrected_token(
    dashboard_runtime_result: dict[str, Any],
) -> None:
    scenario = dashboard_runtime_result["authErrorScopeStates"]["concurrent"]
    assert scenario["prompts"] == 1
    assert scenario["correctedStatus"] == scenario["staleStatus"] == 200
    assert scenario["tokenRetained"] is True
    assert scenario["requests"] == [
        {"url": "/admin/settings/log-level", "hasValidToken": False},
        {"url": "/admin/settings/codex", "hasValidToken": False},
        {"url": "/admin/settings/codex", "hasValidToken": True},
        {"url": "/admin/settings/log-level", "hasValidToken": True},
    ]


LOCKABLE_SAVE_OUTCOMES = (
    "success", "success-locked", "http", "network", "conflict-unlocked",
    "conflict-locked", "refresh-http", "refresh-malformed", "refresh-network",
)


@pytest.mark.parametrize("setting", ["compaction", "routing"])
@pytest.mark.parametrize("outcome", LOCKABLE_SAVE_OUTCOMES)
def test_lockable_save_owns_pending_request_across_actual_event_rerenders(
    dashboard_runtime_result: dict[str, Any], setting: str, outcome: str,
) -> None:
    row = next(row for row in dashboard_runtime_result["lockableSaveStates"]
               if (row["setting"], row["outcome"]) == (setting, outcome))
    assert row["beforeClick"] == []
    for phase in ("pending", "rerendered", "afterRepeatedClick", "directGuard"):
        assert row[phase]["requestCount"] == 1
        assert row[phase]["buttonDisabled"] is True
        assert row[phase]["buttonText"] == "…"
    requests = row["requestsBeforeLater"]
    puts = [request for request in requests if request["options"]]
    field = "model" if setting == "compaction" else "mode"
    assert puts == [{"url": row["endpoint"], "options": {
        "method": "PUT", "headers": {"Content-Type": "application/json"},
        "body": json.dumps({field: row["first"]}, separators=(",", ":")),
    }}]
    assert all(request["url"] == row["endpoint"] for request in requests)
    if row["refreshPending"] is not None:
        pending = row["refreshPending"]
        assert pending["requestCount"] == 2
        assert pending["locked"] is pending["buttonDisabled"] is True
        assert pending["buttonText"] == "…"
        assert pending["live"] == row["initial"]
        assert requests[-1] == {"url": row["endpoint"], "options": None}


@pytest.mark.parametrize("setting", ["compaction", "routing"])
@pytest.mark.parametrize("outcome", LOCKABLE_SAVE_OUTCOMES)
def test_lockable_save_settlement_preserves_live_values_errors_and_refresh_locks(
    dashboard_runtime_result: dict[str, Any], setting: str, outcome: str,
) -> None:
    row = next(row for row in dashboard_runtime_result["lockableSaveStates"]
               if (row["setting"], row["outcome"]) == (setting, outcome))
    after = row["after"]
    expected_live = row["first"] if outcome.startswith("success") else row["next"] if outcome.startswith("conflict") else row["initial"]
    is_locked = outcome in ("success-locked", "conflict-locked", "refresh-http", "refresh-malformed", "refresh-network")
    assert after["live"] == expected_live
    assert after["locked"] is after["cardLocked"] is after["selectDisabled"] is is_locked
    if setting == "compaction":
        assert after["customDisabled"] is is_locked
    assert after["buttonText"] == "Apply"
    assert after["buttonDisabled"] is (is_locked or (setting == "routing" and after["draft"] == after["live"]))
    if outcome.startswith("success"):
        assert after["live"] == row["serverAfter"] == row["first"]
        assert "APPLIED" in after["toast"]
    elif outcome.startswith("conflict"):
        assert "LOCKED" in after["toast"] and "&lt;setting locked>" in after["toast"]
    elif outcome == "refresh-network":
        assert "ERROR" in after["toast"] and "Gateway unreachable" in after["toast"]
    elif outcome.startswith("refresh"):
        assert "ERROR" in after["toast"] and "Could not load current state" in after["toast"]
    elif outcome == "http":
        assert "ERROR" in after["toast"] and "&lt;save failed>" in after["toast"]
    else:
        assert "ERROR" in after["toast"] and "Gateway unreachable" in after["toast"]


@pytest.mark.parametrize("setting", ["compaction", "routing"])
@pytest.mark.parametrize("outcome", LOCKABLE_SAVE_OUTCOMES)
def test_lockable_save_allows_later_intentional_save_only_after_unlocked_settlement(
    dashboard_runtime_result: dict[str, Any], setting: str, outcome: str,
) -> None:
    row = next(row for row in dashboard_runtime_result["lockableSaveStates"]
               if (row["setting"], row["outcome"]) == (setting, outcome))
    later_requests = row["requests"][len(row["requestsBeforeLater"]):]
    if row["after"]["locked"]:
        assert later_requests == []
        assert row["later"]["live"] == row["after"]["live"]
        assert row["later"]["buttonDisabled"] is True
    else:
        assert len(later_requests) == 1
        assert later_requests[0]["url"] == row["endpoint"]
        assert later_requests[0]["options"]["method"] == "PUT"
        field = "model" if setting == "compaction" else "mode"
        assert json.loads(later_requests[0]["options"]["body"]) == {field: row["laterValue"]}
        assert row["later"]["live"] == row["laterValue"]
        assert row["later"]["buttonText"] == "Apply"
        assert row["later"]["locked"] is False


@pytest.mark.parametrize("outcome", [
    "refresh-wrong-model", "refresh-wrong-reroute", "refresh-array-reroute", "refresh-wrong-lock",
    "refresh-missing-model", "refresh-missing-reroute", "refresh-http-envelope",
])
def test_dashboard_compaction_409_refresh_failure_stays_locked(
    dashboard_runtime_result: dict[str, Any], outcome: str,
) -> None:
    row = next(row for row in dashboard_runtime_result["lockableSaveStates"]
               if (row["setting"], row["outcome"]) == ("compaction", outcome))
    assert len(row["requestsBeforeLater"]) == 2
    assert row["requestsBeforeLater"][0]["options"]["method"] == "PUT"
    assert row["requestsBeforeLater"][-1] == {"url": "/admin/settings/compaction", "options": None}
    assert "LOCKED" in row["refreshPending"]["toast"]
    for phase in ("refreshPending", "after", "later"):
        state = row[phase]
        assert state["live"] == row["initial"]
        assert state["locked"] is state["cardLocked"] is True
        assert state["providerDisabled"] is True
        assert state["selectDisabled"] is state["customDisabled"] is state["buttonDisabled"] is True
    assert "Could not load current state" in row["after"]["toast"]
    assert row["requests"] == row["requestsBeforeLater"]


def test_dashboard_compaction_409_refresh_accepts_disabled_model_with_reroute_history(
    dashboard_runtime_result: dict[str, Any],
) -> None:
    row = next(row for row in dashboard_runtime_result["lockableSaveStates"]
               if (row["setting"], row["outcome"]) == ("compaction", "conflict-disabled"))
    assert row["refreshPending"]["locked"] is True
    assert row["refreshPending"]["live"] is not None
    assert row["after"]["live"] is None
    assert row["after"]["locked"] is row["after"]["selectDisabled"] is False
    assert row["later"]["live"] == row["laterValue"]


@pytest.mark.parametrize("setting", ["compaction", "routing"])
def test_lockable_save_initial_env_lock_survives_events_and_direct_button_changes(
    dashboard_runtime_result: dict[str, Any], setting: str,
) -> None:
    row = next(row for row in dashboard_runtime_result["lockableSaveStates"]
               if (row["setting"], row["outcome"]) == (setting, "initial-locked"))
    assert row["requests"] == row["beforeClick"] == []
    for phase in ("before", "pending", "rerendered", "afterRepeatedClick", "directGuard"):
        assert row[phase]["live"] == row["initial"]
        assert row[phase]["locked"] is row[phase]["cardLocked"] is row[phase]["buttonDisabled"] is row[phase]["selectDisabled"] is True
        assert row[phase]["buttonText"] == "Apply"


def test_lockable_save_ownership_is_per_setting_not_a_global_save_lock(
    dashboard_runtime_result: dict[str, Any],
) -> None:
    row = dashboard_runtime_result["lockableSaveIndependence"]
    assert row["requests"] == [
        {"url": "/admin/settings/compaction", "options": {"method": "PUT", "headers": {"Content-Type": "application/json"}, "body": '{"model":"claude:claude-sonnet-5"}'}},
        {"url": "/admin/providers/claude/pool/routing", "options": {"method": "PUT", "headers": {"Content-Type": "application/json"}, "body": '{"mode":"fallback"}'}},
    ]
    assert row["pending"] == [{"disabled": True, "text": "…"}] * 2
    assert row["compaction"] == "claude:claude-sonnet-5"
    assert row["routing"] == "fallback"


@pytest.mark.parametrize("catalog", ["unavailable", "failed", "delayed", "available"])
def test_compaction_registered_target_events_and_save_contract(
    dashboard_runtime_result: dict[str, Any], catalog: str,
) -> None:
    row = next(row for row in dashboard_runtime_result["compactionTargetStates"] if row["catalog"] == catalog)
    assert not row.get("missingControl"), "Compaction needs an explicit provider selector"
    for phase in ("beforeMetadata", "afterMetadata"):
        assert row[phase]["provider"] == "vendor"
        assert row[phase]["input"] == "Family:Version"
        assert row[phase]["live"] == "vendor:Family:Version"
    options = row["afterMetadata"]["providerOptions"]
    assert 'value="claude"' in options and 'value="vendor"' in options
    assert all(f'value="{provider}"' in options for provider in ("codex", "kimi", "grok"))
    assert 'value="disabled"' in row["afterMetadata"]["modelOptions"]
    assert 'value="claude-sonnet-5"' not in row["afterMetadata"]["modelOptions"]
    assert row["selected"]["provider"] == "vendor"
    assert row["selected"]["input"] == "  MixedCase:Revision  "
    assert "configured authentication" in row["selected"]["hint"]
    assert row["beforeApplyRequests"] == []
    assert len(row["metadataRequests"]) == (0 if catalog == "unavailable" else 1)
    assert row["pending"]["disabled"] is True
    assert row["pendingRequests"] == [{"url": "/admin/settings/compaction", "options": {
        "method": "PUT", "headers": {"Content-Type": "application/json"},
        "body": '{"model":"vendor:MixedCase:Revision"}',
    }}]
    assert row["saved"]["live"] == "vendor:Canonical:Version"
    assert row["saved"]["provider"] == "vendor"
    assert row["saved"]["input"] == "Canonical:Version"
    for failure in row["failures"]:
        assert failure["state"]["live"] == "vendor:Canonical:Version"
        assert failure["state"]["disabled"] is False
    assert row["disabledDraft"]["provider"] == "vendor"
    assert json.loads(row["disableRequest"]["options"]["body"]) == {"model": None}
    for native in row["native"]:
        assert native["state"]["provider"] == "claude"
        options = native["state"]["modelOptions"]
        assert "claude-haiku" not in options
        assert re.findall(r'<option value="([^"]*)">([^<]*)</option>', options) == [
            ("disabled", "Disabled"),
            ("claude-sonnet-5", "claude-sonnet-5 (recommended)"),
            ("claude-opus-5", "claude-opus-5"),
            ("claude-fable-5", "claude-fable-5"),
            ("custom", "Custom"),
        ]
        assert json.loads(native["request"]["options"]["body"]) == {"model": native["state"]["live"]}
    assert row["native"][-1]["state"]["model"] == "custom"
    assert row["native"][-1]["state"]["input"] == "MyNativeModel"
    assert row["unknown"]["provider"] == "missing"
    assert row["unknown"]["input"] == "Preserve:Case"
    assert row["unknown"]["disabled"] is True
    assert "not registered" in row["unknown"]["hint"]
    assert row["invalidClaude"]["provider"] == "claude"
    assert row["invalidClaude"]["input"] == "vendor:Model"
    assert row["invalidClaude"]["disabled"] is True
    assert "Select the intended provider explicitly" in row["invalidClaude"]["hint"]
    assert row["unknownRequestCount"] == row["invalidClaudeRequestCount"] == row["lockedRequestCount"]
    assert row["locked"]["providerDisabled"] is True
    assert row["final"]["live"] == "vendor:Locked"


def test_compaction_catalog_models_save_provider_qualified_ids(dashboard_runtime_result):
    for row in dashboard_runtime_result["compactionTargetStates"]:
        expected = [("codex", "Codex:Known"), ("kimi", "KimiKnown"),
                    ("grok", "GrokKnown"), ("vendor", "Vendor:Known")]
        assert len(row["catalogChoices"]) == len(expected)
        if row["catalog"] == "available":
            assert ">Vendor:Known</option>" in row["afterCatalog"]["modelOptions"]
            assert row["afterCatalog"]["input"] == "Family:Version"
        for choice, (provider, model) in zip(row["catalogChoices"], expected):
            state = choice["state"]
            assert state["provider"] == provider
            assert choice["renderedOption"]["label"] == model
            assert state["model"] == choice["renderedOption"]["value"]
            assert state["disabled"] is True  # Save owns the button until settled.
            assert json.loads(choice["request"]["options"]["body"]) == {
                "model": provider + ":" + model}


def test_compaction_missing_catalog_allows_manual_ids_and_keeps_saved_target(dashboard_runtime_result):
    for row in dashboard_runtime_result["compactionTargetStates"]:
        initial_options = row["beforeMetadata"]["providerOptions"]
        assert 'value="codex"' in initial_options
        assert 'value="kimi"' not in initial_options
        assert 'value="grok"' not in initial_options
        for choice in row["manualChoices"]:
            state = choice["state"]
            assert state["model"] == "custom"
            assert json.loads(choice["request"]["options"]["body"]) == {
                "model": state["provider"] + ":Manual:Revision"}
            saved = choice["afterCatalogLoss"]
            assert saved["provider"] == state["provider"]
            assert saved["live"] == state["provider"] + ":" + saved["input"]
            assert saved["disabled"] is False


def test_compaction_catalog_control_names_remain_model_ids(dashboard_runtime_result):
    for row in dashboard_runtime_result["compactionTargetStates"]:
        assert [choice["id"] for choice in row["reservedModelChoices"]] == ["disabled", "custom"]
        for choice in row["reservedModelChoices"]:
            assert choice["renderedOption"]["label"] == choice["id"]
            assert json.loads(choice["request"]["options"]["body"]) == {
                "model": "codex:" + choice["id"]}
