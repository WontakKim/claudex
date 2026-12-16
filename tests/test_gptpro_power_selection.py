"""Ask against a synthetic, portalled ChatGPT composer in Chromium."""

import asyncio
import json
import os
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest
from playwright.async_api import async_playwright

from claudex.gptpro import ask, locators, session


_CONVERSATION_ID = "123e4567-e89b-12d3-a456-426614174000"
_PAGE = """
<html lang="en"><main>
<form data-chatgpt-composer>
  <div class="ProseMirror" contenteditable="true" role="textbox"> </div>
  <button id="picker" type="button" aria-label="Select ChatGPT model" aria-haspopup="menu"
          aria-expanded="false" data-composer-navigation-target="reasoning"
          data-selected-reasoning-effort="medium">
    <span class="level"></span>
  </button>
  <button type="submit">Send</button>
</form>
</main>
<div id="menu" role="menu" aria-labelledby="picker" hidden>
  <button role="menuitem" aria-label="Select model">Models</button>
  <div role="menuitemradio" aria-checked="true">GPT-6</div>
  <div role="menuitem" aria-label="Power" aria-keyshortcuts="ArrowLeft ArrowRight"
       aria-describedby="feedback" tabindex="0" data-reasoning-slider="true">
    <span role="slider" aria-valuemin="0"></span>Power
  </div>
  <span role="status" id="feedback"></span>
</div>
<script>
const config = CONFIG;
let levels = config.levels ?? ['Instant', 'Medium', 'High', 'Extra High', 'Pro'];
let level = config.level ?? 1;
window.actions = [];
const picker = () => document.getElementById('picker');
const menu = document.getElementById('menu');
const feedback = document.getElementById('feedback');
const power = menu.querySelector('[aria-label=Power]');
const slider = power.querySelector('[role=slider]');
if (config.threadComposer) {
  const form = picker().form;
  form.removeAttribute('data-chatgpt-composer');
  form.setAttribute('data-thread-find-composer', '');
  form.setAttribute('data-composer-placement', '');
  form.insertAdjacentHTML('beforebegin', '<form><textarea class="other-editor"></textarea></form>');
}
if (['picker', 'both'].includes(config.drift)) {
  picker().removeAttribute('data-composer-navigation-target');
  picker().className = 'synthetic-account-identifier';
  picker().title = 'synthetic-private-metadata';
  picker().setAttribute('data-synthetic-private-metadata', 'synthetic-private-value');
  const unrelated = picker().cloneNode(true);
  unrelated.id = 'unrelated-picker';
  document.body.append(unrelated);
}
const replaceForm = () => {
  const form = picker().closest('form');
  form.replaceWith(form.cloneNode(true));
};
// A closed picker holds its level alone and gains the caption while its menu is open;
// the 'captioned' variant also keeps the caption while closed. Both forms are supported.
const drawCaption = () => {
  picker().querySelector('.caption')?.remove();
  if (config.closedLabel !== 'captioned' && picker().getAttribute('aria-expanded') !== 'true') return;
  const caption = document.createElement('span');
  caption.className = 'caption';
  caption.append('Thinking effort', document.createElement('br'));
  picker().prepend(caption);
};
const draw = () => {
  picker().querySelector('.level').textContent = config.pickerAlwaysShowsPro ? 'Pro' : levels[level];
  slider.setAttribute('aria-valuemax', levels.length - 1);
  slider.setAttribute('aria-valuenow', level);
  if (config.showSliderLevel) slider.setAttribute('aria-valuetext', levels[level]);
  const ordinal = `${level+1} of ${levels.length}`;
  feedback.textContent = config.statusText ?? `${levels[level]}, ${ordinal}.`;
  if (config.statusFormat === 'level') feedback.textContent = levels[level];
  if (config.statusFormat === 'parentheses') feedback.textContent = `${levels[level]} (${ordinal})`;
  if (config.statusFormat === 'fraction') feedback.textContent = `${levels[level]}, ${level+1}/${levels.length}`;
  if (config.statusFormat === 'notice') feedback.textContent = `Power: ${levels[level]} — level ${ordinal}. Higher usage applies`;
};
// A model badge before the level gives the closed picker a label such as '6 Pro'.
if (config.modelBadge) {
  const badge = Object.assign(document.createElement('span'), {className: 'badge', textContent: config.modelBadge});
  if (config.markedModel) {
    badge.setAttribute('data-model-selection-label', '');
    picker().setAttribute('data-selected-reasoning-effort', config.effort ?? 'ultra');
  }
  picker().querySelector('.level').before(badge, ' ');
}
draw();
drawCaption();
// Power drift removes the control's selector marker and adds a visible copy of the menu
// outside the composer, leaving one contract-satisfying candidate in the linked menu.
const driftPower = () => {
  power.removeAttribute('data-reasoning-slider');
  if (config.dropDescriptionOnDrift) power.removeAttribute('aria-describedby');
  const unrelated = menu.cloneNode(true);
  unrelated.id = 'unrelated-menu';
  unrelated.setAttribute('aria-labelledby', 'unrelated-picker');
  unrelated.querySelector('[role=status]').id = 'unrelated-feedback';
  unrelated.querySelector('[aria-label=Power]').setAttribute('aria-describedby', 'unrelated-feedback');
  unrelated.hidden = false;
  document.body.append(unrelated);
};
if (['power', 'both'].includes(config.drift)) driftPower();
let keyCount = 0;
if (config.noDescription || config.noStatus) power.removeAttribute('aria-describedby');
if (config.noStatus) feedback.remove();
if (config.problem === 'slider-offer') slider.setAttribute('aria-valuetext', 'Try Pro');
if (config.problem === 'slider-range') slider.setAttribute('aria-valuemin', '2');
if (config.problem === 'unsafe-bound') slider.setAttribute('aria-valuemax', '9007199254740993');
if (config.problem === 'disabled-slider') slider.setAttribute('aria-disabled', 'true');
if (config.shortcuts) power.setAttribute('aria-keyshortcuts', config.shortcuts);
if (config.problem === 'wrong-description') power.setAttribute('aria-describedby', 'other');
if (config.problem === 'duplicate-status') feedback.after(Object.assign(feedback.cloneNode(true), {id: ''}));
if (config.problem === 'outside-status') document.body.append(feedback);
if (config.problem === 'other-owner') menu.querySelector('button').setAttribute('aria-describedby', feedback.id);
if (config.problem === 'missing-picker') picker().hidden = true;
if (config.delayedPicker) picker().hidden = true;
window.hydratePicker = () => setTimeout(() => { picker().hidden = false; }, 200);
if (config.problem === 'disabled-picker') picker().disabled = true;
if (config.problem === 'ambiguous-picker') picker().after(picker().cloneNode(true));
if (config.problem === 'wrong-portal') menu.setAttribute('aria-labelledby', 'unrelated-picker');
if (config.problem === 'ambiguous-power') {
  const competing = power.cloneNode(true);
  competing.removeAttribute('aria-describedby');
  power.after(competing);
}
if (config.problem === 'disabled-power') power.setAttribute('aria-disabled', 'true');
const upgrade = document.createElement('button');
upgrade.type = 'button';
upgrade.textContent = 'Upgrade';
upgrade.onclick = () => actions.push(['upgrade']);
menu.append(upgrade);
if (config.problem === 'button-owner') upgrade.append(feedback);
if (config.choices) {
  feedback.remove();
  const group = document.createElement('div');
  group.setAttribute('role', 'radiogroup');
  group.setAttribute('aria-label', 'Thinking effort');
  group.innerHTML = `<button type="button" role="radio" aria-checked="true">Medium</button>
                     <button type="button" role="radio" aria-checked="false">Pro</button>`;
  const [medium, pro] = group.children;
  group.onclick = event => {
    actions.push(['choice', event.target.innerText]);
    if (event.target !== pro || config.stalledChoice) return;
    setTimeout(() => {
      level = levels.indexOf('Pro');
      medium.setAttribute('aria-checked', 'false');
      pro.setAttribute('aria-checked', 'true');
      draw();
    }, 150);
  };
  power.replaceWith(group);
  document.addEventListener('keydown', event => {
    if (event.key !== 'Escape') return;
    const action = ['escape', event.target.innerText];
    if (event.target.matches('[role=radio]')) action.push(event.target.getAttribute('aria-checked'));
    actions.push(action);
  }, true);
  if (config.choices !== 'direct') {
    const trigger = document.createElement('button');
    trigger.type = 'button';
    trigger.id = 'effort';
    trigger.textContent = 'Power';
    trigger.setAttribute('role', 'menuitem');
    trigger.setAttribute('aria-label', 'Power');
    trigger.setAttribute('aria-haspopup', 'menu');
    trigger.setAttribute('aria-expanded', 'false');
    trigger.setAttribute('aria-controls', 'child');
    group.replaceWith(trigger);
    const child = document.createElement('div');
    child.id = 'child';
    child.hidden = true;
    child.setAttribute('role', 'menu');
    child.setAttribute('aria-labelledby', trigger.id);
    child.append(group);
    document.body.append(child);
    trigger.onclick = () => {
      actions.push(['submenu']);
      trigger.setAttribute('aria-expanded', 'true');
      setTimeout(() => { child.hidden = false; }, 150);
    };
    document.addEventListener('keydown', event => {
      if (event.key !== 'Escape' || child.hidden) return;
      child.hidden = true;
      trigger.setAttribute('aria-expanded', 'false');
      if (config.choices === 'disabled-parent') trigger.disabled = true;
      if (config.choices !== 'both') event.stopImmediatePropagation();
    });
  }
}
window.changeProof = () => {
  if (config.boundary === 'rebadged') picker().querySelector('.badge').textContent = '7';
  else if (config.boundary !== 'unreadable') {
    level = 1;
    draw();
  } else picker().querySelector('.level').remove();
};
document.addEventListener('click', event => {
  if (event.target.closest('button') !== picker()) return;
  actions.push(['open', levels[level]]);
  picker().setAttribute('aria-expanded', 'true');
  picker().setAttribute('aria-controls', menu.id);
  menu.hidden = false;
  drawCaption();
});
document.addEventListener('keydown', event => {
  if (config.recordKeys) actions.push(['keydown', event.key]);
  if (event.key === 'Escape' && !menu.hidden) {
    menu.hidden = !config.visibleAfterClose;
    picker().setAttribute('aria-expanded', 'false');
    picker().removeAttribute('aria-controls');
    if (config.revertOnClose) level = 1;
    draw();
    drawCaption();
    if (config.delayedProof) {
      picker().querySelector('.level').textContent = 'Loading';
      setTimeout(draw, 150);
    }
    if (config.replaceForm === 'close') replaceForm();
  }
  if (event.key !== 'Escape' && event.target.closest('[aria-label=Power]')) {
    if (event.key !== 'ArrowRight' || event.target !== power) {
      actions.push(['unexpected-key', event.key]);
      return;
    }
    keyCount += 1;
    actions.push(['key', levels[level]]);
    if (config.stalledKey || (config.stallAfter != null && keyCount > config.stallAfter)) return;
    level = Math.min(level + 1, levels.length - 1);
    if (keyCount === config.noticeOnKey) {
      config.statusFormat = 'notice';
      if (config.dropMarker) power.removeAttribute('data-reasoning-slider');
      if (config.progress === 'stalled') level--;
      if (config.progress === 'jump') level++;
      if (config.progress === 'range') levels.splice(-1, 1);
    }
    draw();
    if (config.replaceForm === 'key') replaceForm();
    if (config.ambiguousOnKey === keyCount) power.after(power.cloneNode(true));
    if (config.driftOnKey === keyCount) {
      driftPower();
      if (config.driftedLevels) {
        levels = config.driftedLevels;
        level = 0;
        draw();
      }
    }
  }
});
document.addEventListener('input', () => actions.push(['input', levels[level]]));
document.addEventListener('submit', event => {
  event.preventDefault();
  actions.push(['send', levels[level]]);
  const echo = document.createElement('div');
  echo.dataset.chatgptSearchUnitKey = 'synthetic:user';
  echo.dataset.chatgptSearchMessageIds = 'synthetic-echo';
  echo.textContent = event.target.querySelector('[contenteditable]').innerText;
  document.querySelector('main').prepend(echo);
});
</script>
"""


async def _run_ask(
    tmp_path: Path, config: dict, *, conversation_id=None, expect_failure=False,
    healer=None, attachment=False, book=None, signed_in=True, errors=None, timeout_seconds=35,
    during_advice=None,
):
    async with async_playwright() as playwright:
        executable = Path(playwright.chromium.executable_path)
        if not executable.is_file() and os.environ.get('GPTPRO_REQUIRE_BROWSER') == '1':
            pytest.fail('Chromium is required; run python -m playwright install --with-deps chromium')
        if not executable.is_file():
            installed = sorted((Path.home() / "Library/Caches/ms-playwright").glob(
                "chromium-*/chrome-mac*/Google Chrome for Testing.app/"
                "Contents/MacOS/Google Chrome for Testing"
            ))
            if not installed:
                pytest.skip("No local Chromium executable available")
            executable = installed[-1]
        browser = await playwright.chromium.launch(executable_path=str(executable), headless=True)
        try:
            page = await browser.new_page()
            if signed_in:
                await page.context.add_cookies([{
                    'name': session.AUTH_COOKIE_PREFIX, 'value': 'synthetic',
                    'domain': '.chatgpt.com', 'path': '/', 'secure': True, 'httpOnly': True,
                }])
            await page.route('**/*', lambda route: route.fulfill(
                content_type='text/html; charset=utf-8', body=_PAGE.replace('CONFIG', json.dumps(config)),
            ))
            book = book or locators.LocatorBook(tmp_path / 'locators.json', healer=healer)
            initial_pending = book.pending.copy()
            execution = ask._AskExecution(
                page, 'Synthetic prompt', None, timeout_seconds=timeout_seconds, conversation_id=conversation_id,
                locator_book=book, attachment_paths=('synthetic.txt',) if attachment else (),
            )
            execution._monitor_completion = AsyncMock(return_value='synthetic response')
            if config.get('delayedPicker'):
                wait_for_composer = execution._wait_for_composer

                async def hydrate_after_form_is_bound():
                    await wait_for_composer()
                    await page.evaluate('() => { hydratePicker(); }')

                execution._wait_for_composer = hydrate_after_form_is_bound
            if config.get('boundary'):
                revalidate = execution._revalidate_attachment_observation

                async def change_after_revalidation():
                    await revalidate()
                    await page.evaluate('changeProof()')

                execution._revalidate_attachment_observation = change_after_revalidation
            if config.get('beforeInput'):
                baseline_users = execution._stable_pre_submit_user_ids

                async def change_after_baseline_users():
                    users = await baseline_users()
                    await page.evaluate('changeProof()')
                    return users

                execution._stable_pre_submit_user_ids = change_after_baseline_users
            if config.get('invalidateHealed'):
                healer.after_hint = lambda: page.evaluate(
                    "document.querySelector('[aria-label=Power]').setAttribute('aria-disabled', 'true')"
                )
            if during_advice:
                async def advise(*args, **kwargs):
                    await during_advice(page, book)
                    return healer.complete.return_value

                healer.complete.side_effect = advise

            async def attach_files(*args, on_settlement, **kwargs):
                await page.evaluate("actions.push(['attach', levels[level]])")
                on_settlement(ask.attachments.AttachmentObservation(
                    AsyncMock(return_value=None), AsyncMock(),
                ))
                return {'synthetic.txt': (0, 1)}

            upload = patch.object(ask.attachments, 'attach_files', attach_files) if attachment else nullcontext()
            with upload:
                if expect_failure:
                    with pytest.raises(ask.GptProAskError) as error:
                        await execution.run()
                    expected = (
                        expect_failure if isinstance(expect_failure, str)
                        else 'session_expired' if not signed_in
                        else 'submit_failed' if config.get('boundary') else 'locator_unresolved'
                    )
                    assert error.value.failure == expected
                    assert execution.evidence.submission == 'not_attempted'
                    assert book.pending == initial_pending
                    if errors is not None:
                        errors.append(str(error.value))
                else:
                    outcome = await execution.run()
                    assert outcome.text == 'synthetic response'
                    assert execution.evidence.submission == 'confirmed'
            return await page.evaluate('actions')
        finally:
            await browser.close()


@pytest.mark.parametrize('replacement', ['close', 'key'])
def test_medium_is_promoted_before_first_input_on_replaced_composer(tmp_path, replacement):
    actions = asyncio.run(_run_ask(tmp_path, {'replaceForm': replacement}))
    assert actions[:4] == [
        ['open', 'Medium'], ['key', 'Medium'], ['key', 'High'], ['key', 'Extra High'],
    ]
    assert actions[4:-1] and all(action == ['input', 'Pro'] for action in actions[4:-1])
    assert actions[-1] == ['send', 'Pro']


@pytest.mark.parametrize('closed_label', ['level', 'captioned'])
def test_pro_is_verified_on_a_closed_picker_with_or_without_its_caption(tmp_path, closed_label):
    actions = asyncio.run(_run_ask(tmp_path, {'closedLabel': closed_label}))
    assert actions[:4] == [
        ['open', 'Medium'], ['key', 'Medium'], ['key', 'High'], ['key', 'Extra High'],
    ]
    assert actions[4:-1] and all(action == ['input', 'Pro'] for action in actions[4:-1])
    assert actions[-1] == ['send', 'Pro']


def test_a_picker_label_of_pro_is_not_proof_while_power_reports_another_level(tmp_path):
    actions = asyncio.run(_run_ask(tmp_path, {'pickerAlwaysShowsPro': True}))
    assert actions[:4] == [
        ['open', 'Medium'], ['key', 'Medium'], ['key', 'High'], ['key', 'Extra High'],
    ]
    assert actions[-1] == ['send', 'Pro']


@pytest.mark.parametrize('model_badge', [None, '6'])
def test_power_that_reverts_when_the_menu_closes_never_receives_input(tmp_path, model_badge):
    healer = _LabelHealer()
    config = {'revertOnClose': True, 'modelBadge': model_badge}
    actions = asyncio.run(_run_ask(tmp_path, config, expect_failure=True, healer=healer))
    assert actions[:4] == [
        ['open', 'Medium'], ['key', 'Medium'], ['key', 'High'], ['key', 'Extra High'],
    ]
    assert all(action[0] in ('open', 'key') for action in actions)
    assert healer.calls == []


class _LabelHealer:
    def __init__(self, shows_level='yes'):
        self.calls = []
        self.shows_level = shows_level

    async def complete(self, system, prompt, timeout_seconds):
        self.calls.append(prompt)
        return json.dumps({'shows_level': self.shows_level})


def test_separate_pro_effort_next_to_a_marked_model_needs_no_label_judgment(tmp_path):
    healer = _LabelHealer('uncertain')
    config = {'threadComposer': True, 'level': 4, 'modelBadge': '6.3 Astra', 'markedModel': True}
    actions = asyncio.run(_run_ask(tmp_path, config, healer=healer))
    assert actions[0] == ['open', 'Pro']
    assert actions[1:-1] and all(action == ['input', 'Pro'] for action in actions[1:-1])
    assert actions[-1] == ['send', 'Pro']
    assert healer.calls == []


@pytest.mark.parametrize('conflict', [
    {'modelBadge': '6.3 Astra Pro', 'revertOnClose': True},
    {'modelBadge': '6.3 Astra', 'effort': 'medium'},
])
def test_marked_model_cannot_override_conflicting_effort(tmp_path, conflict):
    healer = _LabelHealer('yes')
    config = {'level': 4, 'markedModel': True, **conflict}
    actions = asyncio.run(_run_ask(tmp_path, config, healer=healer, expect_failure=True))
    assert actions == [['open', 'Pro']]
    assert healer.calls == []


def test_an_unrecognized_picker_label_is_judged_once_and_reused(tmp_path):
    healer = _LabelHealer()
    book = locators.LocatorBook(tmp_path / 'locators.json', healer=healer)
    for _ in range(2):
        actions = asyncio.run(_run_ask(tmp_path, {'level': 4, 'modelBadge': '6'}, book=book))
        assert actions[0] == ['open', 'Pro']
        assert actions[1:-1] and all(action == ['input', 'Pro'] for action in actions[1:-1])
        assert actions[-1] == ['send', 'Pro']
    assert len(healer.calls) == 1
    assert json.loads(healer.calls[0].splitlines()[-1]) == {'level': 'Pro', 'label_lines': ['6 Pro']}
    assert 'Synthetic prompt' not in healer.calls[0]


@pytest.mark.parametrize('shows_level', ['no', 'uncertain', None])
def test_an_unrecognized_picker_label_never_receives_input_without_a_confirming_judgment(
    tmp_path, shows_level,
):
    healer = _LabelHealer(shows_level) if shows_level else None
    actions = asyncio.run(_run_ask(
        tmp_path, {'level': 4, 'modelBadge': '6'}, expect_failure=True, healer=healer,
    ))
    assert actions and all(action == ['open', 'Pro'] for action in actions)
    assert healer is None or len(healer.calls) == 1


@pytest.mark.parametrize('boundary', ['changed', 'rebadged'])
def test_a_judged_picker_label_that_changes_before_send_aborts_without_another_judgment(
    tmp_path, boundary,
):
    healer = _LabelHealer()
    config = {'level': 4, 'modelBadge': '6', 'boundary': boundary}
    actions = asyncio.run(_run_ask(
        tmp_path, config, conversation_id=_CONVERSATION_ID, expect_failure=True, healer=healer,
    ))
    assert actions[0] == ['open', 'Pro']
    assert actions[1:] and all(action == ['input', 'Pro'] for action in actions[1:])
    assert len(healer.calls) == 1


@pytest.mark.parametrize('boundary', ['changed', 'unreadable'])
def test_send_aborts_without_reselection_or_refill_after_final_check(tmp_path, boundary):
    actions = asyncio.run(_run_ask(tmp_path, {'level': 4, 'boundary': boundary},
                                   conversation_id=_CONVERSATION_ID, expect_failure=True))
    assert actions[0] == ['open', 'Pro']
    assert actions[1:] and all(action == ['input', 'Pro'] for action in actions[1:])


@pytest.mark.parametrize('conversation_id', [None, _CONVERSATION_ID])
def test_already_pro_is_confirmed_in_the_menu_and_not_changed(tmp_path, conversation_id):
    actions = asyncio.run(_run_ask(tmp_path, {'level': 4}, conversation_id=conversation_id))
    assert actions[0] == ['open', 'Pro']
    assert actions[1:-1] and all(action == ['input', 'Pro'] for action in actions[1:-1])
    assert actions[-1] == ['send', 'Pro']


class _StructuralHealer:
    def __init__(self, *, after_hint=None):
        self.calls = []
        self.after_hint = after_hint

    async def complete(self, system, prompt, timeout_seconds):
        self.calls.append(prompt)
        candidates = json.loads(prompt.split('\n', 1)[1])
        assert len(candidates) == 1
        assert 'synthetic-' not in prompt and 'Synthetic prompt' not in prompt
        if self.after_hint:
            await self.after_hint()
        return '{"status":"selected","candidate":0}'


@pytest.mark.parametrize('config', [
    pytest.param({'noDescription': True}, id='unique-status'),
    pytest.param({'shortcuts': 'ArrowRight'}, id='right-shortcut'),
    pytest.param({'statusFormat': 'parentheses'}, id='ordinal-parentheses'),
    pytest.param({'statusFormat': 'fraction'}, id='ordinal-fraction'),
    pytest.param({'noStatus': True, 'showSliderLevel': True}, id='slider-only'),
    pytest.param({'showSliderLevel': True, 'statusFormat': 'level'}, id='level-only-with-slider'),
])
def test_power_feedback_recovers_locally(tmp_path, config):
    healer = _StructuralHealer()
    actions = asyncio.run(_run_ask(tmp_path, config, healer=healer))
    assert actions[:4] == [
        ['open', 'Medium'], ['key', 'Medium'], ['key', 'High'], ['key', 'Extra High'],
    ]
    assert actions[4:-1] and all(action == ['input', 'Pro'] for action in actions[4:-1])
    assert actions[-1] == ['send', 'Pro']
    assert healer.calls == []


@pytest.mark.parametrize('config', [
    pytest.param({'shortcuts': 'ArrowLeft'}, id='no-right-shortcut'),
    pytest.param({'problem': 'wrong-description'}, id='wrong-link'),
    pytest.param({'noDescription': True, 'problem': 'duplicate-status'}, id='ambiguous-status'),
    pytest.param({'noDescription': True, 'problem': 'outside-status'}, id='outside-menu'),
    pytest.param({'noDescription': True, 'problem': 'other-owner'}, id='other-owner'),
    pytest.param({'noDescription': True, 'problem': 'button-owner'}, id='button-owner'),
    pytest.param({'noDescription': True, 'statusText': 'Pro, 5 of 5.'}, id='wrong-position'),
    pytest.param({'noDescription': True, 'statusText': 'System update, 2 of 5.'}, id='unrelated-ordinal'),
    pytest.param({'statusText': 'Pro (2 of 4)'}, id='ordinal-wrong-total'),
    pytest.param({'statusText': 'Upgrade to Pro, 2 of 5.'}, id='ordinal-not-a-level'),
    pytest.param({'noStatus': True}, id='slider-numbers-only'),
    pytest.param({'statusFormat': 'level'}, id='level-only-without-slider-text'),
    pytest.param({'showSliderLevel': True, 'statusText': 'Pro'}, id='level-only-conflict'),
    pytest.param({'noStatus': True, 'problem': 'slider-offer'}, id='slider-offer'),
    pytest.param({'showSliderLevel': True, 'statusText': 'Pro, 2 of 5.'}, id='slider-conflict'),
    pytest.param({'showSliderLevel': True, 'statusText': 'Medium, 2 of 4.'}, id='slider-wrong-count'),
    pytest.param({'showSliderLevel': True, 'statusText': 'unknown'}, id='slider-bad-status'),
    pytest.param({'showSliderLevel': True, 'noStatus': True, 'problem': 'slider-range'}, id='slider-range'),
    pytest.param({'showSliderLevel': True, 'noStatus': True, 'problem': 'unsafe-bound'}, id='unsafe-bound'),
    pytest.param({'problem': 'disabled-slider'}, id='disabled-slider'),
])
def test_unverified_power_feedback_never_receives_a_key_or_prompt(tmp_path, config):
    healer = _StructuralHealer()
    actions = asyncio.run(_run_ask(
        tmp_path, {**config, 'pickerAlwaysShowsPro': True, 'recordKeys': True},
        expect_failure=True, healer=healer,
    ))
    assert actions == [['open', 'Medium']]
    assert healer.calls == []


def test_thread_composer_takes_priority_over_a_saved_selector_for_an_unrelated_editor(tmp_path):
    book = locators.LocatorBook(tmp_path / 'locators.json')
    book.record_success('en', 'composer', 'form textarea.other-editor')
    actions = asyncio.run(_run_ask(tmp_path, {'threadComposer': True, 'level': 4}, book=book))
    assert actions[0] == ['open', 'Pro']
    assert actions[-1] == ['send', 'Pro']


@pytest.mark.parametrize('thread_composer', [False, True])
def test_pro_with_a_usage_notice_is_verified_without_changing_the_level(tmp_path, thread_composer):
    config = {
        'threadComposer': thread_composer,
        'levels': ['Instant', 'Low', 'Medium', 'High', 'Extra High', 'Pro'], 'level': 5,
        'statusText': 'Pro, 6 of 6. Consumes usage faster',
    }
    actions = asyncio.run(_run_ask(tmp_path, config))
    assert actions[0] == ['open', 'Pro']
    assert actions[1:-1] and all(action == ['input', 'Pro'] for action in actions[1:-1])
    assert actions[-1] == ['send', 'Pro']


@pytest.mark.parametrize(('status', 'reason'), [
    ('Pro, 6 of 6. synthetic-private-notice', 'status_format'),
    ('Pro, 5 of 6.', 'status_range'),
    ('Pro, 5 of 6. Consumes usage faster', 'status_range'),
])
def test_power_failure_logs_the_rejection_and_locator_decision_without_page_text(tmp_path, caplog, status, reason):
    config = {
        'levels': ['Instant', 'Low', 'Medium', 'High', 'Extra High', 'Pro'], 'level': 5,
        'statusText': status,
    }
    errors = []
    actions = asyncio.run(_run_ask(tmp_path, config, expect_failure=True, errors=errors))
    assert actions == [['open', 'Pro']]
    assert errors == ['the ChatGPT Power control is unavailable']
    messages = [record.getMessage() for record in caplog.records
                if record.name == ask.__name__ and 'Power unavailable' in record.getMessage()]
    assert len(messages) == 1
    for detail in (f'reason={reason}', 'linked_menu=True', 'matched=1', 'eligible=0',
                   'candidates=0', 'verdict=wait', 'rediscovery=skipped'):
        assert detail in messages[0]
    assert status not in caplog.text
    assert 'synthetic-private-notice' not in caplog.text
    assert 'Synthetic prompt' not in caplog.text


_NOTICE_ADVICE = '{"action":"interpret_state","level_index":1,"position_index":3,"total_index":5}'


def test_changed_power_notice_is_grounded_before_attachments_and_input(tmp_path):
    healer = AsyncMock()
    healer.complete.return_value = _NOTICE_ADVICE
    actions = asyncio.run(_run_ask(tmp_path, {'statusFormat': 'notice'}, healer=healer, attachment=True))
    healer.complete.assert_awaited_once()
    assert json.loads(healer.complete.await_args.args[1]) == {
        'goal': 'Pro', 'reason': 'status_format', 'previous_action': None,
        'snapshot': {
            'kind': 'slider', 'nested': False, 'min': 0, 'max': 4, 'position': 1,
            'tokens': ['power', 'Medium', 'level', '2', 'of', '5', 'usage'],
        },
    }
    assert actions[:5] == [
        ['open', 'Medium'], ['key', 'Medium'], ['key', 'High'], ['key', 'Extra High'], ['attach', 'Pro'],
    ]
    assert actions[5:-1] and all(action == ['input', 'Pro'] for action in actions[5:-1])
    assert actions[-1] == ['send', 'Pro']
    assert not (tmp_path / 'locators.json').exists()


@pytest.mark.parametrize('gate', ['backoff', 'pending', 'picker-backoff', 'picker-pending', 'deadline', 'no-healer'])
def test_changed_notice_cannot_bypass_power_recovery_gates(tmp_path, gate):
    healer = AsyncMock()
    healer.complete.return_value = _NOTICE_ADVICE
    book = locators.LocatorBook(tmp_path / 'locators.json', healer=None if gate == 'no-healer' else healer)
    if gate.endswith(('pending', 'backoff')):
        target = 'picker' if gate.startswith('picker-') else 'power'
        book.pending['en', target] = locators.RediscoveredLocator('[role=menuitem]', 'other', 'en')
        if gate.endswith('backoff'):
            book.record_failure('en', target, 'unverified', 'other')
    actions = asyncio.run(_run_ask(
        tmp_path, {'statusFormat': 'notice'}, book=book, expect_failure=True, attachment=True,
        timeout_seconds=locators.MINIMUM_REDISCOVERY_SECONDS if gate == 'deadline' else 35,
    ))
    assert actions == [['open', 'Medium']]
    healer.complete.assert_not_awaited()


@pytest.mark.parametrize(('change', 'failure'), [
    ('form', 'locator_unresolved'), ('status', 'locator_unresolved'), ('backoff', 'locator_unresolved'),
    ('signout', 'session_expired'), ('challenge', 'challenge'), ('modal', 'locator_unresolved'),
])
def test_changed_notice_advice_is_rechecked_before_any_action(tmp_path, change, failure):
    async def invalidate(page, book):
        await page.evaluate("""() => {
          for (const type of ['click', 'keydown']) {
            document.addEventListener(type, () => actions.push([type]), true);
          }
        }""")
        if change == 'signout':
            await page.context.clear_cookies()
        elif change == 'backoff':
            book.pending['en', 'power'] = locators.RediscoveredLocator('div', 'other', 'en')
            book.record_failure('en', 'power', 'unverified', 'other')
        else:
            await page.evaluate({
                'form': 'replaceForm()',
                'status': 'level = 2; draw()',
                'challenge': 'document.title = "Verifying synthetic-private-account"',
                'modal': 'document.body.insertAdjacentHTML("beforeend", "<div role=dialog>Upgrade</div>")',
            }[change])

    healer = AsyncMock()
    healer.complete.return_value = _NOTICE_ADVICE
    errors = []
    actions = asyncio.run(_run_ask(
        tmp_path, {'statusFormat': 'notice'}, healer=healer, expect_failure=failure, attachment=True,
        during_advice=invalidate, errors=errors,
    ))
    healer.complete.assert_awaited_once()
    assert actions == [['open', 'Medium']]
    assert 'synthetic-private-account' not in errors[0]


def test_power_choices_wait_for_checked_pro_before_dismissal(tmp_path):
    healer = AsyncMock()
    healer.complete.return_value = '{"action":"select_pro"}'
    actions = asyncio.run(_run_ask(tmp_path, {'choices': 'direct'}, healer=healer))
    healer.complete.assert_awaited_once()
    assert json.loads(healer.complete.await_args.args[1])['snapshot'] == {
        'kind': 'choices', 'nested': False, 'levels': ['Medium', 'Pro'], 'selected': 'Medium',
    }
    assert actions[:3] == [['open', 'Medium'], ['choice', 'Pro'], ['escape', 'Pro', 'true']]
    assert actions[3:-1] and all(action == ['input', 'Pro'] for action in actions[3:-1])
    assert actions[-1] == ['send', 'Pro']


@pytest.mark.parametrize('collapse', ['child', 'both', 'disabled-parent'])
def test_nested_power_menu_only_closes_a_verified_parent(tmp_path, collapse):
    healer = AsyncMock()
    healer.complete.side_effect = ['{"action":"open_submenu"}', '{"action":"select_pro"}']
    actions = asyncio.run(_run_ask(
        tmp_path, {'choices': collapse}, healer=healer, expect_failure=collapse == 'disabled-parent',
    ))
    assert [json.loads(call.args[1])['snapshot'] for call in healer.complete.await_args_list] == [
        {'kind': 'submenu', 'nested': False},
        {'kind': 'choices', 'nested': True, 'levels': ['Medium', 'Pro'], 'selected': 'Medium'},
    ]
    expected = [['open', 'Medium'], ['submenu'], ['choice', 'Pro'], ['escape', 'Pro', 'true']]
    if collapse == 'disabled-parent':
        assert actions == expected
        return
    if collapse == 'child':
        expected.append(['escape', 'Power'])
    assert actions[:len(expected)] == expected
    assert actions[len(expected):-1] and all(action == ['input', 'Pro'] for action in actions[len(expected):-1])
    assert actions[-1] == ['send', 'Pro']


@pytest.mark.parametrize('config', [
    {'stalledChoice': True, 'pickerAlwaysShowsPro': True}, {'visibleAfterClose': True},
    {'revertOnClose': True}, {'replaceForm': 'close'}, {'beforeInput': True}, {'boundary': 'changed'},
])
def test_power_choices_never_replace_independent_proof(tmp_path, config):
    healer = AsyncMock()
    healer.complete.return_value = '{"action":"select_pro"}'
    actions = asyncio.run(_run_ask(
        tmp_path, {'choices': 'direct', **config}, healer=healer, expect_failure=True,
        attachment=not ('beforeInput' in config or 'boundary' in config),
    ))
    healer.complete.assert_awaited_once()
    expected = [['open', 'Medium'], ['choice', 'Pro']]
    if not config.get('stalledChoice'):
        expected.append(['escape', 'Pro', 'true'])
    if 'boundary' in config:
        assert actions[:3] == expected
        assert actions[3:] and all(action == ['input', 'Pro'] for action in actions[3:])
    else:
        assert actions == expected


@pytest.mark.parametrize('proof', ['delayed', 'label', 'rejected'])
def test_recovered_menu_needs_closed_picker_proof_to_save_picker(tmp_path, proof, caplog):
    healer = AsyncMock()
    replies = ['{"status":"selected","candidate":0}', _NOTICE_ADVICE]
    if proof != 'delayed':
        replies.append('{"shows_level":"yes"}' if proof == 'label' else '{"shows_level":"uncertain"}')
    healer.complete.side_effect = replies
    config = {
        'drift': 'picker', 'level': 4, 'statusFormat': 'notice',
        'delayedProof': proof == 'delayed', 'modelBadge': None if proof == 'delayed' else '6',
    }
    actions = asyncio.run(_run_ask(tmp_path, config, healer=healer, expect_failure=proof == 'rejected'))
    assert healer.complete.await_count == len(replies)
    book = locators.LocatorBook(tmp_path / 'locators.json')
    assert book.selector_for('en', 'power') == locators.SEED_SELECTORS['power']
    if proof == 'rejected':
        assert actions == [['open', 'Pro']]
        assert book.selector_for('en', 'picker') == locators.SEED_SELECTORS['picker']
    else:
        assert actions[-1] == ['send', 'Pro']
        assert book.selector_for('en', 'picker') != locators.SEED_SELECTORS['picker']
        assert 'Power unavailable' not in caplog.text


def test_challenge_during_recovered_picker_judgment_blocks_attachments(tmp_path):
    healer = AsyncMock()

    async def challenge_during_judgment(page, book):
        if healer.complete.await_count == 2:
            await page.evaluate('document.title = "Verifying"')
            healer.complete.return_value = '{"shows_level":"yes"}'

    healer.complete.return_value = _NOTICE_ADVICE
    actions = asyncio.run(_run_ask(
        tmp_path, {'level': 4, 'statusFormat': 'notice', 'modelBadge': '6'}, healer=healer,
        during_advice=challenge_during_judgment, expect_failure='challenge', attachment=True,
    ))
    assert actions == [['open', 'Pro']]
    assert healer.complete.await_count == 2


@pytest.mark.parametrize('notice_on_key', [1, 3])
def test_post_key_notice_continues_from_the_verified_position(tmp_path, notice_on_key):
    healer = AsyncMock()
    healer.complete.return_value = _NOTICE_ADVICE
    actions = asyncio.run(_run_ask(
        tmp_path, {'noticeOnKey': notice_on_key, 'delayedProof': True}, healer=healer,
    ))
    healer.complete.assert_awaited_once()
    prompt = json.loads(healer.complete.await_args.args[1])
    assert prompt['reason'] == 'post_key' and prompt['previous_action'] == 'advance'
    assert prompt['snapshot']['position'] == 1 + notice_on_key
    assert actions[:4] == [
        ['open', 'Medium'], ['key', 'Medium'], ['key', 'High'], ['key', 'Extra High'],
    ]
    assert actions[4:-1] and all(action == ['input', 'Pro'] for action in actions[4:-1])
    assert actions[-1] == ['send', 'Pro']


@pytest.mark.parametrize('change', [
    {'progress': 'stalled'}, {'progress': 'jump'}, {'progress': 'range'},
    {'replaceForm': 'key'}, {'drift': 'power'},
])
def test_post_key_notice_does_not_excuse_lost_proof(tmp_path, change):
    healer = AsyncMock()
    healer.complete.side_effect = ['{"status":"selected","candidate":0}', _NOTICE_ADVICE]
    actions = asyncio.run(_run_ask(
        tmp_path, {'noticeOnKey': 1, **change}, healer=healer, expect_failure=True, attachment=True,
    ))
    assert actions == [['open', 'Medium'], ['key', 'Medium']]
    if change.get('drift'):
        healer.complete.assert_awaited_once()
        book = locators.LocatorBook(tmp_path / 'locators.json')
        assert book.refusal('en', 'power') is not None
        assert book.selector_for('en', 'power') == locators.SEED_SELECTORS['power']
    else:
        healer.complete.assert_not_awaited()


def test_post_key_recovery_cannot_prove_a_vanished_builtin_selector(tmp_path):
    healer = AsyncMock()
    healer.complete.return_value = _NOTICE_ADVICE
    book = locators.LocatorBook(tmp_path / 'locators.json', healer=healer)
    recorded = '[role="menuitem"][data-old-power]'
    book.record_success('en', 'power', recorded)
    actions = asyncio.run(_run_ask(tmp_path, {'noticeOnKey': 1, 'dropMarker': True}, book=book))
    healer.complete.assert_awaited_once()
    assert actions[-1] == ['send', 'Pro']
    assert book.selector_for('en', 'power') == recorded
    assert not book.pending


@pytest.mark.parametrize('reply', ['{"action":"decline"}', '{"action":"select_pro","target":"synthetic-private"}'])
def test_refused_or_invalid_menu_advice_stops_before_attachment(tmp_path, caplog, reply):
    healer = AsyncMock()
    healer.complete.return_value = reply
    actions = asyncio.run(_run_ask(
        tmp_path, {'choices': 'direct'}, healer=healer, attachment=True, expect_failure=True,
    ))
    healer.complete.assert_awaited_once()
    assert actions == [['open', 'Medium']]
    assert 'synthetic-private' not in caplog.text and 'Synthetic prompt' not in caplog.text


def test_an_unfamiliar_intermediate_level_with_a_verified_ordinal_can_advance(tmp_path):
    actions = asyncio.run(_run_ask(tmp_path, {'levels': ['Instant', 'Standard', 'Pro']}))
    assert actions[:2] == [['open', 'Standard'], ['key', 'Standard']]
    assert actions[2:-1] and all(action == ['input', 'Pro'] for action in actions[2:-1])
    assert actions[-1] == ['send', 'Pro']


def test_picker_drift_heals_only_the_composer_control_after_proof(tmp_path):
    healer = _StructuralHealer()
    actions = asyncio.run(_run_ask(tmp_path, {'drift': 'picker'}, healer=healer))
    assert len(healer.calls) == 1
    assert actions[0] == ['open', 'Medium'] and actions[-1] == ['send', 'Pro']
    assert locators.LocatorBook(tmp_path / 'locators.json').selector_for('en', 'picker') != (
        locators.SEED_SELECTORS['picker']
    )


def test_a_signed_out_browser_is_session_expired_without_locator_rediscovery(tmp_path):
    healer = _StructuralHealer()
    actions = asyncio.run(_run_ask(
        tmp_path, {'drift': 'picker'}, expect_failure=True, healer=healer, signed_in=False,
    ))
    assert actions == []
    assert healer.calls == []


@pytest.mark.parametrize('drift', ['power', 'both'])
def test_power_drift_heals_in_the_linked_menu_ignoring_other_portals(tmp_path, drift):
    async def assert_not_cached():
        assert not (tmp_path / 'locators.json').exists()

    healer = _StructuralHealer(after_hint=assert_not_cached)
    actions = asyncio.run(_run_ask(tmp_path, {'drift': drift}, healer=healer))
    assert len(healer.calls) == (2 if drift == 'both' else 1)
    assert actions[0] == ['open', 'Medium'] and actions[-1] == ['send', 'Pro']
    assert locators.LocatorBook(tmp_path / 'locators.json').selector_for('en', 'power') != (
        locators.SEED_SELECTORS['power']
    )


_LEGACY_POWER_SELECTOR = '[role="menuitem"][aria-label="Power"][aria-keyshortcuts][aria-describedby]'


def test_deterministic_power_fallback_does_not_need_a_healer(tmp_path):
    book = locators.LocatorBook(tmp_path / 'locators.json')
    book.record_success('en', 'power', _LEGACY_POWER_SELECTOR)
    actions = asyncio.run(_run_ask(tmp_path, {'noDescription': True}, book=book))
    assert actions[0] == ['open', 'Medium'] and actions[-1] == ['send', 'Pro']


@pytest.mark.parametrize('drift', [
    pytest.param({'drift': 'power', 'dropDescriptionOnDrift': True}, id='open'),
    pytest.param({'driftOnKey': 1, 'dropDescriptionOnDrift': True}, id='after-key'),
    pytest.param({'noDescription': True, 'driftOnKey': 1}, id='after-built-in-fallback'),
])
def test_combined_power_drift_heals_once_and_reuses_the_proven_selector(tmp_path, drift):
    healer = _StructuralHealer()
    book = locators.LocatorBook(tmp_path / 'locators.json', healer=healer)
    book.record_success('en', 'power', _LEGACY_POWER_SELECTOR)
    config = {**drift, 'shortcuts': 'ArrowRight', 'statusFormat': 'parentheses'}
    for current_book in (book, None):
        actions = asyncio.run(_run_ask(tmp_path, config, book=current_book))
        assert actions[:4] == [
            ['open', 'Medium'], ['key', 'Medium'], ['key', 'High'], ['key', 'Extra High'],
        ]
        assert actions[4:-1] and all(action == ['input', 'Pro'] for action in actions[4:-1])
        assert actions[-1] == ['send', 'Pro']
    assert len(healer.calls) == 1
    assert 'Medium' not in healer.calls[0] and 'High' not in healer.calls[0]


def test_combined_power_drift_with_ambiguous_status_cannot_be_healed(tmp_path):
    healer = _StructuralHealer()
    config = {'driftOnKey': 1, 'dropDescriptionOnDrift': True, 'problem': 'duplicate-status'}
    actions = asyncio.run(_run_ask(tmp_path, config, expect_failure=True, healer=healer))
    assert actions == [['open', 'Medium'], ['key', 'Medium']]
    assert healer.calls == []


def test_power_change_after_setup_aborts_before_first_input(tmp_path):
    actions = asyncio.run(_run_ask(tmp_path, {'level': 4, 'beforeInput': True}, expect_failure=True))
    assert actions == [['open', 'Pro']]


@pytest.mark.parametrize('problem', [
    'missing-picker', 'disabled-picker', 'ambiguous-picker', 'wrong-portal',
    'ambiguous-power', 'disabled-power',
])
def test_missing_ambiguous_disabled_or_unowned_control_never_sends(tmp_path, problem):
    healer = _StructuralHealer()
    actions = asyncio.run(_run_ask(tmp_path, {'problem': problem}, expect_failure=True, healer=healer))
    assert actions == ([['open', 'Medium']] if problem.endswith('power') or problem == 'wrong-portal' else [])
    assert healer.calls == []


def test_no_healer_means_no_unverified_click(tmp_path):
    actions = asyncio.run(_run_ask(tmp_path, {'drift': 'picker'}, expect_failure=True))
    assert actions == []


def test_pro_is_not_inferred_from_the_highest_position_or_gpt_model(tmp_path):
    actions = asyncio.run(_run_ask(tmp_path, {'levels': ['Instant', 'Medium', 'High']}, expect_failure=True))
    assert actions == [['open', 'Medium'], ['key', 'Medium']]


def test_pro_is_accepted_when_not_the_highest_position(tmp_path):
    config = {'levels': ['Instant', 'Medium', 'Pro', 'Another level']}
    actions = asyncio.run(_run_ask(tmp_path, config, conversation_id=_CONVERSATION_ID))
    assert actions[:2] == [['open', 'Medium'], ['key', 'Medium']]
    assert actions[2:-1] and all(action == ['input', 'Pro'] for action in actions[2:-1])
    assert actions[-1] == ['send', 'Pro']


def test_a_healer_hint_is_not_authority_to_use_a_changed_control(tmp_path):
    healer = _StructuralHealer()
    config = {'drift': 'power', 'invalidateHealed': True}
    actions = asyncio.run(_run_ask(tmp_path, config, expect_failure=True, healer=healer))
    assert actions == [['open', 'Medium']]
    assert len(healer.calls) == 1
    assert locators.LocatorBook(tmp_path / 'locators.json').selector_for('en', 'power') == (
        locators.SEED_SELECTORS['power']
    )


def test_a_healed_power_control_that_does_not_move_is_not_cached_and_backs_off(tmp_path):
    healer = _StructuralHealer()
    config = {'drift': 'power', 'stalledKey': True}
    actions = asyncio.run(_run_ask(tmp_path, config, expect_failure=True, healer=healer))
    assert actions[0] == ['open', 'Medium']
    key_attempts = actions[1:]
    assert 1 <= len(key_attempts) <= 10
    assert all(action == ['key', 'Medium'] for action in key_attempts)
    book = locators.LocatorBook(tmp_path / 'locators.json')
    assert book.selector_for('en', 'power') == locators.SEED_SELECTORS['power']
    assert book.refusal('en', 'power') is not None

    actions = asyncio.run(_run_ask(tmp_path, config, expect_failure=True, healer=healer))
    assert actions == [['open', 'Medium']]
    assert len(healer.calls) == 1


def test_power_that_drifts_after_a_key_is_rediscovered_and_selection_resumes(tmp_path):
    healer = _StructuralHealer()
    actions = asyncio.run(_run_ask(tmp_path, {'driftOnKey': 1}, healer=healer))
    assert actions[:4] == [
        ['open', 'Medium'], ['key', 'Medium'], ['key', 'High'], ['key', 'Extra High'],
    ]
    assert actions[4:-1] and all(action == ['input', 'Pro'] for action in actions[4:-1])
    assert actions[-1] == ['send', 'Pro']
    assert len(healer.calls) == 1
    assert locators.LocatorBook(tmp_path / 'locators.json').selector_for('en', 'power') != (
        locators.SEED_SELECTORS['power']
    )


@pytest.mark.parametrize(('key_before_drift', 'expected_keys'), [
    (2, [['key', 'Medium'], ['key', 'High'], ['key', 'Extra High']]),
    (3, [['key', 'Medium'], ['key', 'High'], ['key', 'Extra High']]),
])
def test_a_rediscovered_power_control_resumes_from_its_current_level(
    tmp_path, key_before_drift, expected_keys,
):
    healer = _StructuralHealer()
    # Level Medium needs three keys to reach Pro. Drift on the second key leaves the control at
    # Extra High, so exactly one further key is verified from that position. Drift on the third
    # leaves it at Pro, where another key would be an unneeded change.
    config = {'driftOnKey': key_before_drift}
    actions = asyncio.run(_run_ask(tmp_path, config, healer=healer))
    assert [action for action in actions if action[0] == 'key'] == expected_keys
    assert actions[0] == ['open', 'Medium'] and actions[-1] == ['send', 'Pro']
    assert actions[1:-1] and all(action[0] in ('key', 'input') for action in actions[1:-1])
    assert len(healer.calls) == 1
    assert locators.LocatorBook(tmp_path / 'locators.json').selector_for('en', 'power') != (
        locators.SEED_SELECTORS['power']
    )


def test_a_rediscovered_power_control_that_stops_moving_fails_once_without_caching(tmp_path):
    healer = _StructuralHealer()
    errors = []
    # The first key moves Medium to High and drifts the control; the rediscovered control
    # then ignores every further key.
    config = {'driftOnKey': 1, 'stallAfter': 1}
    actions = asyncio.run(_run_ask(
        tmp_path, config, expect_failure=True, healer=healer, errors=errors,
    ))
    assert actions[0] == ['open', 'Medium']
    key_attempts = [action for action in actions[1:] if action[0] == 'key']
    assert key_attempts == [['key', 'Medium'], ['key', 'High']]
    assert len(healer.calls) == 1
    book = locators.LocatorBook(tmp_path / 'locators.json')
    assert book.selector_for('en', 'power') == locators.SEED_SELECTORS['power']
    assert book.refusal('en', 'power') is not None
    assert not book.pending
    # The rediscovered selector matches the control, which ignores keys; it is not replaced again.
    assert errors == [
        'ChatGPT Power did not advance as verified '
        '(selector matches=1, contract matches=1, page candidates=1, lang=en)'
    ]


@pytest.mark.parametrize('problem', ['ambiguous', 'backoff'])
def test_post_key_power_recovery_needs_one_candidate_and_an_available_healer(tmp_path, problem):
    config = {'driftOnKey': 1} if problem == 'backoff' else {'ambiguousOnKey': 1}
    healer = _StructuralHealer()
    book = locators.LocatorBook(tmp_path / 'locators.json', healer=healer)
    if problem == 'backoff':
        # An earlier post-key rediscovery whose control then stopped moving leaves the backoff.
        asyncio.run(_run_ask(
            tmp_path, {'driftOnKey': 1, 'stallAfter': 1}, expect_failure=True, book=book,
        ))
        assert locators.LocatorBook(tmp_path / 'locators.json').refusal('en', 'power') is not None
        assert len(healer.calls) == 1
        healer.calls.clear()
    errors = []
    actions = asyncio.run(_run_ask(
        tmp_path, config, expect_failure=True, book=book, errors=errors,
    ))
    assert actions == [['open', 'Medium'], ['key', 'Medium']]
    assert healer.calls == []
    assert book.selector_for('en', 'power') == locators.SEED_SELECTORS['power']
    # An ambiguous control is not a failed rediscovery, so it must not start a backoff.
    assert (book.refusal('en', 'power') is not None) is (problem == 'backoff')


def test_a_rediscovered_power_control_resumes_from_its_new_range(tmp_path):
    healer = _StructuralHealer()
    # The first key drifts the control and replaces the five-level range with three levels
    # at index zero (Low), so selection resumes from the new range and position.
    actions = asyncio.run(_run_ask(tmp_path, {
        'driftOnKey': 1, 'driftedLevels': ['Low', 'High', 'Pro'],
    }, healer=healer))
    assert [action for action in actions if action[0] == 'key'] == [
        ['key', 'Medium'], ['key', 'Low'], ['key', 'High'],
    ]
    assert actions[0] == ['open', 'Medium'] and actions[-1] == ['send', 'Pro']
    assert len(healer.calls) == 1
    assert locators.LocatorBook(tmp_path / 'locators.json').selector_for('en', 'power') != (
        locators.SEED_SELECTORS['power']
    )


def test_picker_can_hydrate_after_the_composer(tmp_path):
    actions = asyncio.run(_run_ask(tmp_path, {'level': 4, 'delayedPicker': True}))
    assert actions[0] == ['open', 'Pro']
    assert actions[1:-1] and all(action == ['input', 'Pro'] for action in actions[1:-1])
    assert actions[-1] == ['send', 'Pro']


@pytest.mark.parametrize('is_available', [True, False])
def test_attachments_wait_for_pro_selection(tmp_path, is_available):
    config = {} if is_available else {'levels': ['Instant', 'Medium']}
    actions = asyncio.run(_run_ask(tmp_path, config, attachment=True, expect_failure=not is_available))
    if not is_available:
        assert actions == [['open', 'Medium']]
        return
    assert actions[:5] == [
        ['open', 'Medium'], ['key', 'Medium'], ['key', 'High'], ['key', 'Extra High'], ['attach', 'Pro'],
    ]
    assert actions[5:-1] and all(action == ['input', 'Pro'] for action in actions[5:-1])
    assert actions[-1] == ['send', 'Pro']


def test_a_power_control_that_still_matches_is_not_rediscovered_after_an_unverified_key(tmp_path):
    healer = _StructuralHealer()
    errors = []
    asyncio.run(_run_ask(tmp_path, {'stalledKey': True}, expect_failure=True, healer=healer, errors=errors))
    assert healer.calls == []
    assert not (tmp_path / 'locators.json').exists()
    assert len(errors) == 1
    assert 'Power did not advance as verified' in errors[0]
    assert 'still fails after rediscovery' not in errors[0]
