"""Form-bound Power evidence and action targets in isolated Chromium."""

import os
from pathlib import Path

import pytest
from playwright.sync_api import sync_playwright

from claudex.gptpro import power_snapshot, selectors


_ARGS = {
    'composerSelector': selectors.COMPOSER_SELECTOR,
    'pickerSelector': selectors.MODEL_PICKER_SELECTOR,
    'powerSelector': selectors.POWER_SELECTOR,
}
_PAGE = """
<form data-thread-find-composer>
  <div class="ProseMirror" role="textbox" contenteditable="true">Private draft</div>
  <button type="button" id="picker" data-composer-navigation-target="reasoning"
          aria-expanded="true" aria-label="Select ChatGPT model" aria-haspopup="menu"
          aria-controls="portal">Pro</button>
  <button type="submit">Send</button>
</form>
<div id="portal" role="menu" aria-labelledby="picker">
  <div role="menuitemradio" aria-checked="true">Synthetic private model</div>
  <button type="button">Upgrade</button>
  {contents}
</div>
"""
_SLIDER = """
<div id="power" role="menuitem" aria-label="Power" tabindex="-1" aria-keyshortcuts="ArrowRight"
     aria-describedby="private-status" data-reasoning-slider="true">Power
  <span role="slider" aria-valuemin="0" aria-valuemax="4" aria-valuenow="1"></span>
</div>
<span id="private-status" role="status">Level 2 / 5: Medium</span>
"""
_TRIGGER = """
<button id="effort" type="button" role="menuitem" aria-label="Thinking effort"
        aria-haspopup="menu" aria-expanded="false">Thinking effort</button>
"""
_SUBMENU = {'kind': 'submenu', 'nested': False}
_GROUP = """
<div role="radiogroup" aria-label="Power">
  <div id="medium" role="radio" aria-checked="true">Medium</div>
  <button type="button" id="pro" role="radio" aria-checked="false">Pro</button>
</div>
"""
_CHOICES = {'kind': 'choices', 'nested': False, 'levels': ['Medium', 'Pro'], 'selected': 'Medium'}
_MEDIUM = {
    'kind': 'slider', 'nested': False, 'tokens': ['level', '2', '/', '5', 'Medium'],
    'min': 0, 'max': 4, 'position': 1,
}


@pytest.fixture(scope='module')
def browser():
    with sync_playwright() as playwright:
        executable = Path(playwright.chromium.executable_path)
        if not executable.is_file() and os.environ.get('GPTPRO_REQUIRE_BROWSER') != '1':
            pytest.skip('No local Chromium executable available')
        with playwright.chromium.launch(executable_path=str(executable), headless=True) as browser:
            yield browser


@pytest.fixture
def page(browser):
    with browser.new_page(offline=True) as page:
        yield page


def _render(page, contents):
    page.set_content(_PAGE.format(contents=contents))
    return page.query_selector('form')


def _observe(form):
    return form.evaluate(power_snapshot.POWER_SNAPSHOT_JS, _ARGS)


def _target(form, expected, action):
    args = {**_ARGS, 'expected': expected, 'action': action}
    return form.evaluate_handle(power_snapshot.POWER_TARGET_JS, args).as_element()


def test_rearranged_ordinal_only_returns_bounded_power_evidence(page):
    form = _render(page, _SLIDER)
    assert _observe(form) == _MEDIUM


@pytest.mark.parametrize(('status', 'tokens'), [
    ('Power: Pro — level 6 of 6. Higher usage applies', ['power', 'Pro', 'level', '6', 'of', '6', 'usage']),
    ('6/6 — Pro. Increased usage applies.', ['6', '/', '6', 'Pro', 'usage']),
    ('Pro, 6 of 6. Consumes usage faster.', ['Pro', '6', 'of', '6', 'usage']),
    ('Pro, 6 of 6. Usage limits may apply.', ['Pro', '6', 'of', '6', 'usage', 'limit']),
    ('Pro, 6 of 6 — Additional usage costs may apply.', ['Pro', '6', 'of', '6', 'usage', 'cost']),
    ('Pro, 6 of 6; Cost may be higher.', ['Pro', '6', 'of', '6', 'cost']),
    ('Pro (6 of 6)', ['Pro', '6', 'of', '6']),
    ('Extra High, 6 of 6.', ['Extra High', '6', 'of', '6']),
])
def test_only_semantic_tokens_survive_ordinal_and_notice_variations(page, status, tokens):
    form = _render(page, _SLIDER.replace('max="4"', 'max="5"').replace('now="1"', 'now="5"'))
    page.locator('[role=status]').evaluate('(node, text) => node.textContent = text', status)
    assert _observe(form) == {
        'kind': 'slider', 'nested': False, 'tokens': tokens, 'min': 0, 'max': 5, 'position': 5,
    }


@pytest.mark.parametrize('status', [
    'Pro', 'Pro, 2 of 5. Higher usage applies for private-account', 'Do not use Pro, 2 of 5.',
    'Upgrade to Pro, 2 of 5', 'Medium, 2 of 5. Choose Pro', 'Pro, 2 of 5. 3 more',
    'Pro, -2 of 5', 'Pro, 5 of 5', 'Pro, 2 of 4', 'Pro, 2 of 5. Higher usage applies. Send',
    'Extra_High, 2 of 5', 'Pro, 2 of 5. usage usage usage',
    'Pro, 2 of 5. No usage applies.', 'Pro, 2 of 5. Usage notice click here.',
    'Pro, 2 of 5. Additional usage for account@example.test.', 'Pro, 2 of 5. Usage may increase 10%',
    'Pro, 2 of 5. <a href="/upgrade">Higher usage applies</a>',
    'Pro, 2 of 5. <span hidden>Higher usage applies</span>',
])
def test_private_conflicting_or_unverified_status_is_not_evidence(page, status):
    form = _render(page, _SLIDER.replace('Level 2 / 5: Medium', status))
    assert _observe(form) is None


def test_only_the_linked_status_can_supply_evidence_among_multiple_idrefs(page):
    contents = _SLIDER.replace('describedby="private-status"', 'describedby="details private-status"')
    form = _render(page, contents + '<p id="details">Synthetic private description</p>')
    assert _observe(form) == _MEDIUM
    assert _target(form, _MEDIUM, 'advance').get_attribute('id') == 'power'
    page.evaluate('details.setAttribute("role", "status")')
    assert _observe(form) is None
    page.evaluate('document.body.append(details)')
    assert _target(form, _MEDIUM, 'advance') is None
    page.evaluate('power.setAttribute("aria-describedby", "private-status private-status")')
    assert _observe(form) is None


def test_slider_action_is_bound_to_fresh_evidence_not_picker_or_max(page):
    form = _render(page, _SLIDER)
    assert _target(form, dict(reversed(_MEDIUM.items())), 'advance').get_attribute('id') == 'power'
    for action in ('close', 'select_pro', 'open_submenu', 'click'):
        assert _target(form, _MEDIUM, action) is None
    for stale in ({}, {**_MEDIUM, 'selector': 'button'}, {**_MEDIUM, 'tokens': ['Pro']}):
        assert _target(form, stale, 'advance') is None
    page.locator('[role=slider]').evaluate("node => node.setAttribute('aria-valuenow', '4')")
    status = page.locator('[role=status]')
    status.evaluate("node => node.textContent = 'Level 5 / 5: High'")
    maximum = _observe(form)
    assert _target(form, _MEDIUM, 'advance') is None
    assert _target(form, maximum, 'advance') is None
    assert _target(form, maximum, 'close') is None
    status.evaluate("node => node.textContent = 'Level 5 / 5: Pro'")
    pro = _observe(form)
    assert _target(form, pro, 'advance') is None
    assert _target(form, pro, 'close').get_attribute('id') == 'power'
    status.evaluate("node => node.textContent = 'Pro, 5 of 5.'")
    assert _target(form, pro, 'close') is None


@pytest.mark.parametrize('mutation', [
    'document.forms[0].replaceWith(document.forms[0].cloneNode(true))',
    'document.forms[0].hidden = true',
    'picker.setAttribute("aria-expanded", "false")',
    'portal.setAttribute("aria-labelledby", "foreign")',
    'picker.after(picker.cloneNode(true))',
    'portal.after(portal.cloneNode(true))',
    'power.after(power.cloneNode(true))',
    'power.removeAttribute("aria-keyshortcuts")',
    'power.removeAttribute("tabindex")',
    'power.setAttribute("aria-disabled", "true")',
    'power.removeAttribute("aria-describedby")',
    'power.insertAdjacentHTML("beforeend", "<button>Upgrade</button>")',
    'power.firstChild.textContent = "Upgrade"',
    'feedback.setAttribute("aria-label", "Pro")',
    'slider.setAttribute("aria-valuetext", "Pro")',
    'slider.setAttribute("aria-valuemax", "100")',
    'slider.setAttribute("aria-valuenow", "6")',
    'slider.setAttribute("aria-disabled", "true")',
    'slider.hidden = true',
    'feedback.remove(); slider.setAttribute("aria-valuetext", "Medium")',
    'feedback.hidden = true',
    'feedback.after(feedback.cloneNode(true))',
    'document.body.append(feedback)',
    'portal.querySelector("button").setAttribute("aria-describedby", feedback.id)',
    'portal.querySelector("button").append(feedback)',
])
def test_no_snapshot_or_stale_target_after_loss_of_ownership_or_safety(page, mutation):
    form = _render(page, _SLIDER)
    page.evaluate('''() => {
        const feedback = document.querySelector('[role=status]');
        const slider = document.querySelector('[role=slider]');
    ''' + mutation + '}')
    assert _target(form, _MEDIUM, 'advance') is None
    assert _observe(form) is None


@pytest.mark.parametrize('name', ['Thinking effort', 'Power'])
def test_only_open_the_verified_submenu_trigger(page, name):
    form = _render(page, _TRIGGER.replace('Thinking effort', name))
    assert _observe(form) == _SUBMENU
    for action in ('advance', 'select_pro', 'close'):
        assert _target(form, _SUBMENU, action) is None
    assert _target(form, _SUBMENU, 'open_submenu').get_attribute('id') == 'effort'
    page.evaluate('effort.setAttribute("aria-expanded", "true")')
    assert _target(form, _SUBMENU, 'open_submenu') is None
    assert _observe(form) is None


@pytest.mark.parametrize('contents', [
    _TRIGGER + _SLIDER, _TRIGGER + _TRIGGER.replace('id="effort"', ''),
    _TRIGGER.replace('type="button"', 'type="submit"'), _TRIGGER.replace('type="button"', 'type="button" disabled'),
    _TRIGGER.replace('type="button"', 'type="button" aria-disabled="true"'),
    _TRIGGER.replace('>Thinking effort', '>Upgrade'), _TRIGGER.replace('menuitem', 'button'),
    _TRIGGER.replace('>Thinking effort', '><a href="/upgrade">Thinking effort</a>'),
    _TRIGGER.replace('aria-haspopup="menu"', 'aria-haspopup="dialog"'),
    _TRIGGER.replace('aria-expanded="false"', ''),
    _SLIDER.replace('role="menuitem"', 'role="menuitem" aria-haspopup="menu" aria-expanded="false"'),
])
def test_no_ambiguous_unsafe_or_unverified_submenu(page, contents):
    form = _render(page, contents)
    assert _observe(form) is None
    assert _target(form, _SUBMENU, 'open_submenu') is None


@pytest.mark.parametrize(('group', 'option', 'name'), [
    ('radiogroup', 'radio', 'Power'), ('group', 'menuitemradio', 'Thinking effort'),
])
def test_choices_require_fresh_checked_pro_not_just_a_click(page, group, option, name):
    contents = _GROUP.replace('radiogroup', group).replace('"radio"', f'"{option}"').replace('Power', name)
    form = _render(page, contents)
    assert _observe(form) == _CHOICES
    target = _target(form, _CHOICES, 'select_pro')
    assert target.get_attribute('id') == 'pro'
    target.click()
    assert _target(form, _CHOICES, 'close') is None
    page.evaluate('medium.setAttribute("aria-checked", "false"); pro.setAttribute("aria-checked", "true")')
    selected = {**_CHOICES, 'selected': 'Pro'}
    assert _observe(form) == selected
    assert _target(form, _CHOICES, 'select_pro') is None
    assert _target(form, selected, 'select_pro') is None
    assert _target(form, selected, 'close').get_attribute('id') == 'pro'
    page.evaluate('portal.remove()')
    assert _target(form, selected, 'close') is None


@pytest.mark.parametrize('mutation', [
    'pro.hidden = true', 'medium.remove()', 'pro.remove()', 'pro.disabled = true',
    'pro.type = "submit"', 'pro.textContent = "Try Pro"', 'pro.textContent = "Upgrade to Pro"',
    'pro.setAttribute("aria-label", "Private account")', 'pro.setAttribute("aria-haspopup", "menu")',
    'pro.innerHTML = "<a href=/upgrade>Pro</a>"', 'pro.innerHTML = "<button>Pro</button>"',
    'pro.after(pro.cloneNode(true))', 'medium.textContent = "Synthetic private option"',
    'medium.setAttribute("aria-checked", "mixed")', 'medium.setAttribute("aria-checked", "false")',
    'pro.setAttribute("aria-checked", "true")', 'pro.removeAttribute("aria-checked")',
    'group.setAttribute("aria-label", "Other")', 'group.after(group.cloneNode(true))',
    'group.setAttribute("aria-disabled", "true")',
    'pro.setAttribute("data-href", "/upgrade")', 'pro.setAttribute("aria-description", "Upgrade")',
    'pro.setAttribute("aria-selected", "true")', 'pro.setAttribute("aria-hidden", "true")',
    'pro.innerHTML = "Pro<span role=slider></span>"', 'pro.innerHTML = "<span tabindex=0>Pro</span>"',
    'pro.style.cssText = "width:0;height:0;border:0;padding:0"',
    'pro.setAttribute("aria-describedby", "offer"); portal.querySelector("button").id = "offer"',
])
def test_choices_reject_ambiguous_disabled_or_unsafe_options(page, mutation):
    form = _render(page, _GROUP)
    page.evaluate('() => {const group = pro.parentElement; ' + mutation + '}')
    assert _observe(form) is None
    assert _target(form, _CHOICES, 'select_pro') is None


@pytest.mark.parametrize('other', [_TRIGGER, _SLIDER], ids=['trigger', 'slider'])
def test_choices_do_not_override_a_competing_power_control(page, other):
    form = _render(page, _GROUP + other)
    assert _observe(form) is None
    assert _target(form, _CHOICES, 'select_pro') is None


def _render_nested(page, contents):
    form = _render(page, _TRIGGER)
    page.evaluate('''contents => {
        effort.setAttribute('aria-controls', 'child');
        effort.setAttribute('aria-expanded', 'true');
        document.body.insertAdjacentHTML('beforeend',
          `<div role="menu" id="child" aria-labelledby="effort">${contents}</div>`);
    }''', contents)
    return form


def test_only_one_bidirectionally_linked_nested_menu_is_eligible(page):
    form = _render_nested(page, _GROUP)
    nested = {**_CHOICES, 'nested': True}
    assert _observe(form) == nested
    assert _target(form, _CHOICES, 'select_pro') is None
    assert _target(form, nested, 'select_pro').get_attribute('id') == 'pro'
    page.evaluate('medium.setAttribute("aria-checked", "false"); pro.setAttribute("aria-checked", "true")')
    selected = {**nested, 'selected': 'Pro'}
    assert _target(form, selected, 'close').get_attribute('id') == 'pro'
    page.evaluate('effort.setAttribute("aria-expanded", "false")')
    assert _target(form, selected, 'close') is None
    assert _observe(form) is None
    page.evaluate('child.hidden = true')
    assert _target(form, _SUBMENU, 'open_submenu').get_attribute('id') == 'effort'


@pytest.mark.parametrize('mutation', [
    'effort.removeAttribute("aria-controls")', 'child.setAttribute("aria-labelledby", "foreign")',
    'child.after(child.cloneNode(true))', 'child.hidden = true', 'effort.disabled = true',
    'child.setAttribute("role", "dialog")', 'effort.id = "different"',
])
def test_nested_owner_and_content_are_reverified_before_action(page, mutation):
    form = _render_nested(page, _GROUP)
    page.evaluate(mutation)
    assert _observe(form) is None
    assert _target(form, {**_CHOICES, 'nested': True}, 'select_pro') is None


def test_nested_submenu_never_traverses_another_trigger(page):
    form = _render_nested(page, _TRIGGER.replace('id="effort"', 'id="other"'))
    assert _observe(form) is None
