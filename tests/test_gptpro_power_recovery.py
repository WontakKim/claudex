import asyncio
import json
from unittest.mock import AsyncMock, call

import pytest

from claudex.gptpro.locators import HealerUnavailable, HealingRefused
from claudex.gptpro.power_recovery import recover_power


_CHOICES = {"kind": "choices", "nested": False, "levels": ["Medium", "Pro"], "selected": "Medium"}
_PRO = {**_CHOICES, "selected": "Pro"}
_SELECT = '{"action":"select_pro"}'
_SUBMENU = {"kind": "submenu", "nested": False}
_OPEN = '{"action":"open_submenu"}'
_SLIDER = {
    "kind": "slider", "nested": False, "min": 0, "max": 5, "position": 5,
    "tokens": ["power", "Pro", "level", "6", "of", "6", "usage"],
}
_INTERPRET = {"action": "interpret_state", "level_index": 1, "position_index": 3, "total_index": 5}
_ORDINAL_FIRST = '{"action":"interpret_state","level_index":4,"position_index":1,"total_index":3}'
_LEVEL_FIRST = '{"action":"interpret_state","level_index":0,"position_index":1,"total_index":3}'


def _slider(position, level, total=5):
    return {
        "kind": "slider", "nested": False, "min": 1, "max": total, "position": position,
        "tokens": ["level", str(position), "/", str(total), level],
    }


def _run(snapshots, replies=(), *, reason="power_missing", performed=True, remaining_seconds=20):
    healer = AsyncMock()
    healer.complete.side_effect = replies
    perform = AsyncMock(return_value=performed)
    result = asyncio.run(recover_power(
        healer=healer, observe=AsyncMock(side_effect=snapshots), perform=perform,
        reason=reason, remaining_seconds=remaining_seconds,
    ))
    return result, healer.complete, perform


def test_explicit_slider_pro_requires_grounded_interpretation():
    result, complete, perform = _run([_SLIDER], [json.dumps(_INTERPRET)], reason="status_format")
    assert result is True
    perform.assert_awaited_once_with("close", _SLIDER)
    system, prompt = complete.await_args.args
    assert all(field in system for field in _INTERPRET)
    assert json.loads(prompt)["snapshot"] == _SLIDER


@pytest.mark.parametrize("changes", [
    {"action": "advance"}, {"script": "click()"}, {"level_index": True}, {"level_index": 1.0},
    {"level_index": -6}, {"level_index": 7}, {"level_index": 0}, {"position_index": 1},
    {"position_index": 5, "total_index": 3}, {"total_index": 3}, {"total_index": "5"},
])
def test_slider_cannot_act_on_wrong_or_untyped_indices(changes):
    result, _, perform = _run([_SLIDER], [json.dumps({**_INTERPRET, **changes})], reason="status_format")
    assert result is False
    perform.assert_not_awaited()


@pytest.mark.parametrize("changes", [
    {"nested": True}, {"min": False}, {"max": 100}, {"position": 6}, {"position": 4}, {"private": "data"},
    {"tokens": ["Pro", "6", "of", "6", "private"]}, {"tokens": ["Pro", 6, "of", "6"]},
    {"tokens": ["Pro", "6", "of", "6", "Medium"]}, {"tokens": ["Pro", "06", "of", "6"]},
    {"tokens": ["Pro", "6", "of", "5"]}, {"tokens": ["Pro", "6", "of", "6"] + ["usage"] * 13},
])
def test_untrusted_slider_evidence_is_not_sent_to_model(changes):
    result, complete, perform = _run([{**_SLIDER, **changes}], [json.dumps(_INTERPRET)], reason="status_format")
    assert result is False
    complete.assert_not_awaited()
    perform.assert_not_awaited()


def test_post_key_continues_only_from_current_position_and_reuses_grounded_layout():
    medium, high, pro = _slider(2, "Medium"), _slider(3, "High"), _slider(4, "Pro")
    result, complete, perform = _run([medium, high, pro], [_ORDINAL_FIRST], reason="post_key")
    assert result is True
    complete.assert_awaited_once()
    assert json.loads(complete.await_args.args[1]) == {
        "goal": "Pro", "reason": "post_key", "previous_action": "advance", "snapshot": medium,
    }
    assert perform.await_args_list == [call("advance", medium), call("advance", high), call("close", pro)]


@pytest.mark.parametrize("following", [
    None, _PRO, _slider(2, "Medium"), _slider(2, "Pro"), _slider(4, "Pro"), _slider(3, "Pro", 6),
    {**_slider(3, "Pro"), "min": 0, "tokens": ["level", "4", "/", "6", "Pro"]},
    {**_slider(3, "Pro"), "tokens": ["level", "2", "/", "5", "Pro"]},
])
def test_post_key_rejects_stalled_skipped_changed_or_invalid_feedback(following):
    start = _slider(2, "Medium")
    result, complete, perform = _run([start, following], [_ORDINAL_FIRST], reason="post_key")
    assert result is False
    complete.assert_awaited_once()
    perform.assert_awaited_once_with("advance", start)


@pytest.mark.parametrize("snapshot,reason", [(_slider(1, "Pro"), "post_key"), (_slider(5, "High"), "status_format")])
def test_impossible_post_key_or_no_remaining_pro_option_cannot_be_recovered(snapshot, reason):
    result, complete, perform = _run([snapshot], [_ORDINAL_FIRST], reason=reason)
    assert result is False
    complete.assert_not_awaited()
    perform.assert_not_awaited()


@pytest.mark.parametrize("notice", [[], ["usage", "limit"], ["usage", "cost"], ["cost"]])
def test_changed_layout_requires_new_grounding_before_close(notice):
    high = _slider(4, "Extra High")
    pro = {**_slider(5, "Pro"), "tokens": ["Pro", "5", "of", "5", *notice]}
    result, complete, perform = _run([high, pro], [_ORDINAL_FIRST, _LEVEL_FIRST], reason="status_format")
    assert result is True
    assert complete.await_count == 2
    assert json.loads(complete.await_args.args[1])["previous_action"] == "advance"
    assert perform.await_args_list == [call("advance", high), call("close", pro)]


@pytest.mark.parametrize("changes_again", [False, True])
def test_third_grounding_is_allowed_but_fourth_cannot_authorize_close(changes_again):
    second = {**_slider(2, "Medium"), "tokens": ["Medium", "2", "of", "5"]}
    pro = _slider(4, "Pro")
    if changes_again:
        pro["tokens"] = ["Pro", "4", "of", "5"]
    snapshots = [_slider(1, "Low"), second, _slider(3, "High"), pro]
    result, complete, perform = _run(snapshots, [_ORDINAL_FIRST, _LEVEL_FIRST] * 2, reason="status_format")
    assert complete.await_count == 3
    assert result is (not changes_again)
    expected = [call("advance", snapshot) for snapshot in snapshots[:3]]
    assert perform.await_args_list == expected + ([] if changes_again else [call("close", pro)])


@pytest.mark.parametrize("total", [5, 6])
def test_five_action_budget_reserves_one_action_for_close(total):
    levels = ["Instant", "Low", "Medium", "High", "Extra High"][:total - 1] + ["Pro"]
    snapshots = [_slider(i, level, total) for i, level in enumerate(levels, 1)]
    result, _, perform = _run(snapshots, [_ORDINAL_FIRST], reason="status_format")
    assert result is (total == 5)
    expected = [call("advance", snapshot) for snapshot in snapshots[:4]]
    assert perform.await_args_list == expected + ([call("close", snapshots[-1])] if total == 5 else [])


def test_open_submenu_requests_fresh_advice_on_linked_choices():
    choices = {**_CHOICES, "nested": True}
    checked = {**_PRO, "nested": True}
    result, complete, perform = _run([_SUBMENU, choices, checked], [_OPEN, _SELECT], reason="shortcut_missing")
    assert result is True
    assert perform.await_args_list == [
        call("open_submenu", _SUBMENU), call("select_pro", choices), call("close", checked),
    ]
    first, second = complete.await_args_list
    assert json.loads(first.args[1])["snapshot"] == _SUBMENU
    assert json.loads(second.args[1]) == {
        "goal": "Pro", "reason": "shortcut_missing", "previous_action": "open_submenu", "snapshot": choices,
    }


@pytest.mark.parametrize("after", [None, _SUBMENU, _PRO, _SLIDER, {**_PRO, "nested": True, "extra": "private"}])
def test_submenu_cannot_continue_without_nested_choices(after):
    result, complete, perform = _run([_SUBMENU, after], [_OPEN], reason="slider_count")
    assert result is False
    complete.assert_awaited_once()
    perform.assert_awaited_once_with("open_submenu", _SUBMENU)


def test_submenu_needs_its_own_advice():
    result, complete, perform = _run([_SUBMENU], [_SELECT], reason="selector_mismatch")
    assert result is False
    complete.assert_awaited_once()
    perform.assert_not_awaited()


def test_select_pro_requires_advice_and_observed_check_before_close():
    result, complete, perform = _run([_CHOICES, _PRO], [_SELECT])
    assert result is True
    assert perform.await_args_list == [call("select_pro", _CHOICES), call("close", _PRO)]
    complete.assert_awaited_once()
    system, prompt = complete.await_args.args
    assert "select_pro" in system and "decline" in system
    assert json.loads(prompt) == {
        "goal": "Pro", "reason": "power_missing", "previous_action": None, "snapshot": _CHOICES,
    }
    assert 0 < complete.await_args.kwargs["timeout_seconds"] <= 20


@pytest.mark.parametrize("closed", [False, True])
def test_checked_pro_requires_successful_guarded_close(closed):
    result, complete, perform = _run([_PRO], performed=closed)
    assert result is closed
    perform.assert_awaited_once_with("close", _PRO)
    complete.assert_not_awaited()


@pytest.mark.parametrize("checked", [
    None, _CHOICES, {**_PRO, "nested": True}, {**_PRO, "levels": ["High", "Pro"]},
])
def test_select_pro_does_not_close_a_missing_unchanged_or_different_group(checked):
    result, _, perform = _run([_CHOICES, checked], [_SELECT])
    assert result is False
    perform.assert_awaited_once_with("select_pro", _CHOICES)


def test_stale_action_is_not_retried():
    result, _, perform = _run([_CHOICES], [_SELECT], performed=False)
    assert result is False
    perform.assert_awaited_once_with("select_pro", _CHOICES)


@pytest.mark.parametrize("snapshot,reason", [
    (None, "power_missing"), ("private", "power_missing"), (_CHOICES, "private"),
    (_CHOICES, "post_key"), ({**_CHOICES, "text": "private"}, "power_missing"),
    ({**_CHOICES, "selected": "private"}, "power_missing"), ({**_PRO, "nested": 1}, "power_missing"),
    ({**_PRO, "levels": ["Pro", "Pro"]}, "power_missing"),
    ({**_PRO, "levels": ["Pro", "private"]}, "power_missing"),
    ({**_CHOICES, "levels": ["Medium", "High"]}, "power_missing"),
    ({**_CHOICES, "levels": ["High", "Pro"]}, "power_missing"),
])
def test_invalid_evidence_never_reaches_model_or_action(snapshot, reason):
    result, complete, perform = _run([snapshot], ['{"action":"decline"}'], reason=reason)
    assert result is False
    complete.assert_not_awaited()
    perform.assert_not_awaited()


@pytest.mark.parametrize("reply", [
    None, "uncertain", '[]', '```json\n' + _SELECT + '\n```', _SELECT + _SELECT,
    '{"action":"decline"}', '{"action":"open_submenu"}', '{"action":"advance"}',
    '{"action":"close"}', '{"action":"select_pro","selector":"#send"}',
    '{"action":"decline","action":"select_pro"}', b'{"action":"select_pro"}',
])
def test_malformed_uncertain_or_mismatched_advice_cannot_act(reply):
    result, _, perform = _run([_CHOICES, _PRO], [reply])
    assert result is False
    perform.assert_not_awaited()


@pytest.mark.parametrize("error", [HealerUnavailable(), HealingRefused(), TimeoutError()])
def test_unavailable_advice_is_not_retried(error):
    result, complete, perform = _run([_CHOICES], [error])
    assert result is False
    complete.assert_awaited_once()
    perform.assert_not_awaited()


def test_missing_healer_cannot_act():
    perform = AsyncMock()
    assert asyncio.run(recover_power(
        healer=None, observe=AsyncMock(return_value=_CHOICES), perform=perform,
        reason="power_missing", remaining_seconds=20,
    )) is False
    perform.assert_not_awaited()


def test_reobserved_selection_still_requires_well_typed_evidence():
    result, _, perform = _run([_CHOICES, {**_PRO, "nested": 0}], [_SELECT])
    assert result is False
    perform.assert_awaited_once_with("select_pro", _CHOICES)


def test_expired_recovery_has_no_side_effects():
    result, complete, perform = _run([_CHOICES, _PRO], [_SELECT], remaining_seconds=0)
    assert result is False
    complete.assert_not_awaited()
    perform.assert_not_awaited()


@pytest.mark.parametrize("elapsed_seconds", [20, 45])
def test_model_calls_share_one_minute_across_steps(monkeypatch, elapsed_seconds):
    now = 100.0
    monkeypatch.setattr(asyncio.BaseEventLoop, "time", lambda self: now)

    def snapshots():
        nonlocal now
        yield _SUBMENU
        now += elapsed_seconds
        yield {**_CHOICES, "nested": True}

    result, complete, _ = _run(snapshots(), [_OPEN, '{"action":"decline"}'], remaining_seconds=120)
    assert result is False
    first, second = [request.kwargs["timeout_seconds"] for request in complete.await_args_list]
    assert 0 < first <= 60
    assert 0 < second <= 60 - elapsed_seconds


@pytest.mark.parametrize("stage", ["observe", "complete", "perform"])
def test_local_timeout_bounds_each_collaborator(stage):
    async def blocked(*args, **kwargs):
        await asyncio.Event().wait()

    healer = AsyncMock()
    healer.complete.return_value = _SELECT
    observe = AsyncMock(return_value=_CHOICES)
    perform = AsyncMock()
    {"observe": observe, "complete": healer.complete, "perform": perform}[stage].side_effect = blocked
    operation = recover_power(
        healer=healer, observe=observe, perform=perform, reason="power_missing", remaining_seconds=0.01,
    )
    assert asyncio.run(asyncio.wait_for(operation, timeout=0.5)) is False
    assert perform.await_count == (1 if stage == "perform" else 0)


def test_cancelled_observation_cannot_be_treated_as_missing_evidence():
    async def observe():
        asyncio.current_task().cancel()
        try:
            await asyncio.sleep(0)
        except asyncio.CancelledError:
            return None

    with pytest.raises(asyncio.CancelledError):
        asyncio.run(recover_power(
            healer=AsyncMock(), observe=observe, perform=AsyncMock(), reason="power_missing", remaining_seconds=10,
        ))


@pytest.mark.parametrize("outer", [False, True])
def test_late_reply_cannot_override_cancellation_or_outer_deadline(outer):
    async def late_reply(*args, **kwargs):
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            return _SELECT

    healer = AsyncMock()
    healer.complete.side_effect = late_reply
    perform = AsyncMock(return_value=True)

    async def run():
        async with asyncio.timeout(0 if outer else 1):
            return await recover_power(
                healer=healer, observe=AsyncMock(side_effect=[_CHOICES, _PRO]), perform=perform,
                reason="power_missing", remaining_seconds=10 if outer else 0.01,
            )

    if outer:
        with pytest.raises(TimeoutError):
            asyncio.run(run())
    else:
        assert asyncio.run(run()) is False
    perform.assert_not_awaited()
