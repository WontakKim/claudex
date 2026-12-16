"""Bounded evidence from the current composer's open Power menu."""

from claudex.gptpro.attachments import COMPOSER_FORM_CURRENT_JS
from claudex.gptpro.selectors import PRO_CONTROLS_JS


_POWER_EVIDENCE_JS = r"""
(form, args) => {
  if (!(__CURRENT__)(form, args.composerSelector)) return null;
  const ui = (__CONTROLS__)(form, args.pickerSelector, '*');
  const usable = node => node instanceof HTMLElement &&
    node.checkVisibility({opacityProperty: true, visibilityProperty: true}) &&
    !node.closest('[hidden], [inert], [aria-hidden="true"], :disabled, [disabled], [aria-disabled="true"], ' +
      '[data-disabled], dialog, [role="dialog"], nav, aside, a, [href], [data-href], [role="link"], label, [formaction]');
  const visible = node => {
    if (!usable(node)) return false;
    const rect = node.getBoundingClientRect();
    return rect.width > 0 && rect.height > 0;
  };
  const uniqueId = node => node?.id && !/\s/.test(node.id) &&
    document.querySelectorAll('#' + CSS.escape(node.id)).length === 1;
  const references = (owner, attribute, node) => uniqueId(node) &&
    owner.getAttribute(attribute)?.split(/\s+/).includes(node.id) &&
    document.querySelectorAll(`[${attribute}~="${CSS.escape(node.id)}"]`).length === 1;
  const interactive = 'button, input, select, textarea, a, [href], label, [contenteditable], ' +
    '[role="button"], [role="link"], [role^="menuitem"], [role="radio"]';
  const safeTarget = node => visible(node) && node.matches('div, span, li, button[type="button"]') &&
    !node.matches('[aria-selected], [aria-pressed], [aria-description], [aria-labelledby], [popovertarget]') &&
    !node.parentElement.closest(interactive) && !node.querySelector(interactive);
  // Playwright press must focus the verified element, not dispatch to the prior active control.
  const focusable = node => node.matches('button') || /^-?\d+$/.test(node.getAttribute('tabindex'));
  const linkedMenu = (owner, menu) => visible(menu) && menu.matches('[role="menu"]') &&
    menu.getAttribute('aria-labelledby') === owner.id && references(owner, 'aria-controls', menu) &&
    references(menu, 'aria-labelledby', owner);
  if (!usable(ui.picker) || !linkedMenu(ui.picker, ui.menu)) return null;
  const effortNames = ['Power', 'Thinking effort'];
  const label = node => {
    const text = node.innerText.trim();
    const name = node.getAttribute('aria-label') ?? text;
    if (node.hasAttribute('aria-describedby') || node.querySelector('[role="slider"], [tabindex], [data-href]')) return null;
    return (!text || text === name) && (!node.title || node.title === name) ? name : null;
  };
  const levels = ['Instant', 'Low', 'Medium', 'High', 'Extra High', 'Pro'];
  const controlIn = menu => {
    const controls = [...menu.querySelectorAll('[role="menuitem"], [role="group"], [role="radiogroup"]')]
      .filter(node => node.closest('[role="menu"]') === menu && (effortNames.includes(node.getAttribute('aria-label')) ||
        (node.matches('[role="menuitem"]') && effortNames.includes(node.innerText?.trim()))));
    return controls.length === 1 ? controls[0] : null;
  };
  const choices = (group, nested) => {
    if (!visible(group) || !group.matches('[role="group"], [role="radiogroup"]') ||
        group.hasAttribute('aria-labelledby')) return null;
    const role = group.matches('[role="group"]') ? 'menuitemradio' : 'radio';
    const options = [...group.children];
    if (!options.length || options.length > levels.length || options.some(option =>
        !safeTarget(option) || option.getAttribute('role') !== role || option.hasAttribute('aria-haspopup') ||
        !['true', 'false'].includes(option.getAttribute('aria-checked')))) return null;
    const names = options.map(label);
    const target = options[names.indexOf('Pro')];
    const checked = options.filter(option => option.getAttribute('aria-checked') === 'true');
    if (!target || !focusable(target) || checked.length !== 1 || new Set(names).size !== names.length ||
        !names.every(name => levels.includes(name))) return null;
    const snapshot = {kind: 'choices', nested, levels: names, selected: label(checked[0])};
    return {snapshot, target, action: checked[0] === target ? 'close' : 'select_pro'};
  };
  const power = controlIn(ui.menu);
  if (!power) return null;
  if (!power.matches('[role="menuitem"]')) return choices(power, false);
  if (!safeTarget(power) || !focusable(power)) return null;
  if (power.hasAttribute('aria-haspopup')) {
    if (!power.matches('[aria-haspopup="menu"]') || !effortNames.includes(label(power))) return null;
    const menu = document.getElementById(power.getAttribute('aria-controls'));
    const expanded = power.getAttribute('aria-expanded');
    if (expanded === 'true' && linkedMenu(power, menu)) return choices(controlIn(menu), true);
    if (expanded !== 'false' || usable(menu)) return null;
    return {snapshot: {kind: 'submenu', nested: false}, target: power, action: 'open_submenu'};
  }
  if (power !== ui.powers[0] || (ui.powerIssue && ui.powerIssue !== 'status_format')) return null;
  const slider = power.querySelector('[role="slider"]');
  const ids = power.getAttribute('aria-describedby')?.trim().split(/\s+/);
  if (!ids || new Set(ids).size !== ids.length) return null;
  const descriptions = ids.map(id => document.getElementById(id));
  if (!descriptions.every(uniqueId)) return null;
  const statuses = descriptions.filter(node => node.matches('[role="status"]'));
  const [status] = statuses;
  if (statuses.length !== 1 || !usable(slider) || !visible(status) || status.matches('[aria-label], [aria-labelledby]') ||
      !references(power, 'aria-describedby', status) || status.closest('[role="menu"]') !== ui.menu ||
      (status.closest(interactive) && status.closest(interactive) !== power) || status.textContent.length > 160 ||
      status.querySelector(interactive) || ![...status.querySelectorAll('*')].every(usable)) return null;
  const [min, max, position] = ['aria-valuemin', 'aria-valuemax', 'aria-valuenow']
    .map(name => Number(slider.getAttribute(name)));
  if (max > 99 || max - min >= 99) return null;

  const text = status.textContent.trim().replace(/\s+/g, ' ').replace(/\.$/, '');
  // Retain only semantic tokens from a short usage notice. Unknown words invalidate the whole status.
  const suffix = /(?:[.;,] | [—–-] )([a-z]+(?: [a-z]+){1,7})$/i.exec(text);
  const words = suffix?.[1].toLowerCase().split(' ').map(word => word.replace(/^(limit|cost)s$/, '$1')) || [];
  const notice = words.filter(word => ['usage', 'cost', 'limit', 'notice'].includes(word));
  const modifiers = /^(additional|higher|increased|more|greater|may|be|apply|applies|consumes|consumed|faster|increase|increases)$/;
  if (notice.length && (!notice.some(word => word === 'usage' || word === 'cost') ||
      new Set(words).size !== words.length || !words.every(word => notice.includes(word) || modifiers.test(word)))) return null;
  const body = (notice.length ? text.slice(0, suffix.index) : text).replace(/\//g, ' / ').replace(/ [—–-] /g, ' ');
  const tokens = (body.match(/\bExtra High\b|[^ ,:()]+/g) || [])
    .map(word => /^(level|power|of)$/i.test(word) ? word.toLowerCase() : word);
  const ordinal = tokens.indexOf(String(position - min + 1));
  if (ordinal < 0 || !['of', '/'].includes(tokens[ordinal + 1]) ||
      tokens[ordinal + 2] !== String(max - min + 1)) return null;
  const labels = tokens.toSpliced(ordinal, 3);
  const names = labels.filter(token => !['power', 'level'].includes(token));
  if (names.length !== 1 || !levels.includes(names[0]) || new Set(labels).size !== labels.length ||
      (slider.hasAttribute('aria-valuetext') && slider.getAttribute('aria-valuetext').trim() !== names[0])) return null;
  const caption = power.contains(status) ? power.innerText.replace(status.innerText, '') : power.innerText;
  if (!['', 'Power', names[0], `Power ${names[0]}`].includes(caption.trim().replace(/\s+/g, ' '))) return null;
  tokens.push(...notice);
  const snapshot = {kind: 'slider', nested: false, tokens, min, max, position};
  const action = names[0] === 'Pro' ? 'close' : position < max ? 'advance' : null;
  return {snapshot, target: power, action};
}
""".replace('__CURRENT__', COMPOSER_FORM_CURRENT_JS).replace('__CONTROLS__', PRO_CONTROLS_JS)

POWER_SNAPSHOT_JS = '(form, args) => (' + _POWER_EVIDENCE_JS + ')(form, args)?.snapshot ?? null'

POWER_TARGET_JS = """
(form, args) => {
  const current = (__EVIDENCE__)(form, args);
  const expected = args.expected;
  if (!current?.action || current.action !== args.action || !expected) return null;
  const keys = Object.keys(current.snapshot);
  return keys.length === Object.keys(expected).length && keys.every(key =>
    JSON.stringify(expected[key]) === JSON.stringify(current.snapshot[key])) ? current.target : null;
}
""".replace('__EVIDENCE__', _POWER_EVIDENCE_JS)
