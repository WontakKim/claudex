"""DOM selectors and page probes used by the gptpro ask runner."""

from __future__ import annotations

import json

# Accessible names are localized; composer controls match structure only.
_COMPOSER_FORMS = ('form[data-chatgpt-composer]', 'form[data-thread-find-composer]')


def _in_composer_form(selector: str) -> str:
    return ', '.join(f'{form} {selector}' for form in _COMPOSER_FORMS)


COMPOSER_SELECTOR = _in_composer_form('div.ProseMirror[contenteditable="true"][role="textbox"]')
SEND_BUTTON_SELECTOR = _in_composer_form('button[type="submit"]')
MODEL_PICKER_SELECTOR = 'button[data-composer-navigation-target="reasoning"]'
POWER_SELECTOR = '[role="menuitem"][data-reasoning-slider="true"]'
# The composer's trailing slot is voice (type=button with a data-state tooltip
# trigger) when empty, submit when text is present, and stop (type=button without
# data-state) while streaming. Accessible names are localized; match structure.
STOP_BUTTON_SELECTOR = _in_composer_form(
    'button.size-token-button-composer[type="button"]:not([data-state])'
)
# Message units carry a search-unit key whose prefix ("fallback-turn-N") is
# index-based and changes between renders; only the ":user"/":assistant"
# suffix is stable, so units are addressed by suffix match. The message-ids
# attribute holds one id on a user unit and space-separated ids on an
# assistant unit — probes read it on user units only, where it is the anchor.
USER_MESSAGE_SELECTOR = '[data-chatgpt-search-unit-key$=":user"]'
ASSISTANT_MESSAGE_SELECTOR = '[data-chatgpt-search-unit-key$=":assistant"]'
MESSAGE_ID_ATTRIBUTE = "data-chatgpt-search-message-ids"
MODAL_SELECTOR = '[id*="modal"], [role="dialog"]'

CHALLENGE_DOM_PROBE_JS = r"""
() => {
  const markers = [];
  try {
    if (document.querySelector(
      '#challenge-form, #challenge-running, #challenge-error-title, #cf-chl-widget'
    )) {
      markers.push('challenge-form');
    }
    if (document.querySelector('iframe[src*="challenges.cloudflare.com"]')) {
      markers.push('turnstile-iframe');
    }
    const title = (document.title || '').toLowerCase();
    if (
      title.includes('just a moment') ||
      title.includes('attention required') ||
      title.includes('verifying') ||
      title.includes('security check')
    ) {
      markers.push(`interstitial-title:${document.title}`);
    }
  } catch (_) {
    return [];
  }
  return markers;
}
"""

TOP_LEVEL_ROLE_PREDICATE_JS = (
    "(node) => !node.parentElement?.closest('[data-chatgpt-search-unit-key]')"
)

TOP_LEVEL_USER_IDS_PROBE_JS = r"""
(args) => {
  const isTopLevel = __TOP_LEVEL_ROLE_PREDICATE__;
  return Array.from(document.querySelectorAll(args.userSelector))
    .filter(isTopLevel)
    .map((node) => node.getAttribute(args.idAttribute))
    .filter((id) => typeof id === 'string' && id.length > 0);
}
""".replace("__TOP_LEVEL_ROLE_PREDICATE__", TOP_LEVEL_ROLE_PREDICATE_JS)

COMPOSER_READBACK_PROBE_JS = r"""
(args) => {
  const composer = document.querySelector(args.selector);
  if (!composer) return null;
  if (typeof composer.value === 'string') return composer.value;
  if (typeof composer.innerText === 'string') return composer.innerText;
  return composer.textContent;
}
"""

VISIBLE_MODAL_PROBE_JS = r"""
(args) => Array.from(document.querySelectorAll(args.modalSelector)).some((element) => {
  const style = getComputedStyle(element);
  const rect = element.getBoundingClientRect();
  return style.display !== 'none' &&
    style.visibility !== 'hidden' &&
    Number(style.opacity) !== 0 &&
    rect.width > 0 && rect.height > 0;
})
"""

SEND_DIALOG_PROBE_JS = r"""
(args) => {
  const visible = element => {
    const rect = element.getBoundingClientRect();
    return rect.width > 0 && rect.height > 0 &&
      element.checkVisibility({opacityProperty: true, visibilityProperty: true}) &&
      !element.closest('[hidden], [inert], [aria-hidden="true"]');
  };
  const content = '[data-chatgpt-search-unit-key], [data-message-author-role], [contenteditable], ' +
    '[role="textbox"], article, pre, code, blockquote, nav, aside, [role="menu"]';
  const dialogs = [...document.querySelectorAll('[role="dialog"], [role="alertdialog"], dialog')]
    .filter(element => visible(element) && !element.closest(content));
  if (!dialogs.length) return 'none';
  if (dialogs.length !== 1 || window !== top || location.origin !== args.origin) return 'blocked';
  const dialog = dialogs[0];
  if (dialog.querySelector(content)) return 'blocked';

  // innerText includes screen-reader-only labels and zero-opacity text.
  const displayedText = root => {
    const walker = document.createTreeWalker(root, NodeFilter.SHOW_TEXT);
    const parts = [];
    while (walker.nextNode()) {
      const owner = walker.currentNode.parentElement;
      if (visible(owner) && !owner.closest('.sr-only') && getComputedStyle(owner).clipPath === 'none') {
        parts.push(walker.currentNode.data);
      }
    }
    return parts.join(' ').trim().replace(/\s+/g, ' ');
  };
  const lines = dialog.innerText.trim().split(/\n+/).map(line => line.trim());
  const heading = lines[0];
  const displayed = displayedText(dialog);
  if (!displayed.startsWith(heading)) return 'blocked';
  if (/^(?:your )?session (?:has )?expired[.!]?$/i.test(heading) ||
      /^(?:please )?(?:log|sign) in(?: to (?:ChatGPT|continue)| again)?[.!]?$/i.test(heading)) {
    return 'login';
  }
  if (/^(?:Pro (?:usage )?|usage )limit reached[.!]?$/i.test(heading) ||
      /^you(?:['’]ve| have) (?:reached|hit) (?:your|the) (?:Pro (?:usage )?|usage )limit(?: for Pro)?[.!]?$/i.test(heading)) {
    // Only an unambiguous clock reading may leave the page, never arbitrary dialog content.
    const resetTime = /^(?:your (?:usage )?limit )?resets at ((?:1[0-2]|0?[1-9]):[0-5]\d [AP]M)\.?$/i;
    const resets = lines.filter(line => displayed.includes(line)).map(line => resetTime.exec(line)).filter(Boolean);
    return {limitReached: true, reset: resets.length === 1 ? resets[0][1] : null};
  }
  const title = 'Pro consumes usage faster';
  const notice = 'Pro thinks more to help with challenging tasks, so you may reach your usage limit sooner.';
  const advisory = `${title} ${title} ${notice} Adjust effort Got it Close dialog`;
  if (!dialog.matches('[role="dialog"]') || dialog.closest('form') || lines.join(' ') !== advisory ||
      !displayed.includes(notice) || dialog.querySelector(
        'form, input, select, textarea, a[href], iframe, [role="button"]:not(button), button[role]:not([role="button"])'
      )) {
    return 'blocked';
  }
  const buttons = [...dialog.querySelectorAll('button')];
  const labels = ['Adjust effort', 'Got it', 'Close dialog'];
  if (buttons.length !== labels.length || buttons.some((button, index) =>
      !visible(button) || button.innerText.trim() !== labels[index])) return 'blocked';
  const button = buttons[1];
  if (displayedText(button) !== 'Got it' || button.form ||
      button.matches(':disabled, [type="submit"], [form], [aria-labelledby], [data-disabled]') ||
      button.closest('[aria-disabled="true"]') || (button.ariaLabel && button.ariaLabel !== 'Got it')) return 'blocked';
  const rect = button.getBoundingClientRect();
  if (!button.contains(document.elementFromPoint(rect.left + rect.width / 2, rect.top + rect.height / 2))) {
    return 'blocked';
  }
  if (!args.form) return 'advisory';

  // Recheck ownership and the untouched draft in the same DOM task as the only click.
  const editors = document.querySelectorAll(args.composerSelector);
  const normalize = value => value.replace(/\r\n?/g, '\n').replace(/\n+/g, '\n');
  if (location.pathname !== args.path || editors.length !== 1 || editors[0].closest('form') !== args.form ||
      normalize(editors[0].value ?? editors[0].innerText) !== normalize(args.prompt) ||
      [...document.querySelectorAll(args.userSelector)].some(user =>
        !args.preIds.includes(user.getAttribute(args.idAttribute)))) return 'blocked';
  button.click();
  return 'acknowledged';
}
"""

SEND_BUTTON_READY_PROBE_JS = r"""
(args) => {
  const button = document.querySelector(args.selector);
  if (!button || button.disabled || button.getAttribute('aria-disabled') === 'true') {
    return false;
  }
  const style = getComputedStyle(button);
  let rect = button.getBoundingClientRect();
  if (
    style.display === 'none' || style.visibility === 'hidden' ||
    style.pointerEvents === 'none' || Number(style.opacity) === 0 ||
    rect.width <= 0 || rect.height <= 0
  ) {
    return false;
  }
  let centerX = rect.left + rect.width / 2;
  let centerY = rect.top + rect.height / 2;
  if (centerX < 0 || centerX >= innerWidth || centerY < 0 || centerY >= innerHeight) {
    button.scrollIntoView({ block: 'nearest', inline: 'nearest' });
    rect = button.getBoundingClientRect();
    centerX = rect.left + rect.width / 2;
    centerY = rect.top + rect.height / 2;
  }
  if (centerX < 0 || centerX >= innerWidth || centerY < 0 || centerY >= innerHeight) {
    return false;
  }
  const topElement = document.elementFromPoint(centerX, centerY);
  return topElement === button || (topElement !== null && button.contains(topElement));
}
"""

USER_ECHO_PROBE_JS = r"""
(args) => {
  const isTopLevel = __TOP_LEVEL_ROLE_PREDICATE__;
  const preIds = new Set(args.preIds);
  const matches = Array.from(document.querySelectorAll(args.userSelector))
    .filter(isTopLevel)
    .filter((node) => {
      const id = node.getAttribute(args.idAttribute);
      const text = node.textContent || '';
      return id && !preIds.has(id) && text.includes(args.nonceMarker);
    })
    .map((node) => node.getAttribute(args.idAttribute));
  return matches.length === 1 ? matches[0] : null;
}
""".replace("__TOP_LEVEL_ROLE_PREDICATE__", TOP_LEVEL_ROLE_PREDICATE_JS)

RELOCK_USER_ECHO_PROBE_JS = r"""
(args) => {
  const isTopLevel = __TOP_LEVEL_ROLE_PREDICATE__;
  const matches = Array.from(document.querySelectorAll(args.userSelector))
    .filter(isTopLevel)
    .filter((node) => {
      const id = node.getAttribute(args.idAttribute);
      return id && (node.textContent || '').includes(args.nonceMarker);
    })
    .map((node) => node.getAttribute(args.idAttribute));
  return matches.length === 1 ? matches[0] : null;
}
""".replace("__TOP_LEVEL_ROLE_PREDICATE__", TOP_LEVEL_ROLE_PREDICATE_JS)

TURN_STATE_PROBE_JS = r"""
(args) => {
  const isTopLevel = __TOP_LEVEL_ROLE_PREDICATE__;
  const users = Array.from(document.querySelectorAll(args.userSelector))
    .filter(isTopLevel);
  const lockedUser = users.find(
    (node) => node.getAttribute(args.idAttribute) === args.lockedUserId
  );
  const hasStop = document.querySelector(args.stopSelector) !== null;
  if (!lockedUser) {
    return {
      anchorPresent: false,
      assistantExists: false,
      assistantTextLength: 0,
      assistantMutationKey: '0:0',
      hasStop,
    };
  }

  const messages = Array.from(document.querySelectorAll(
    `${args.userSelector}, ${args.assistantSelector}`
  )).filter(isTopLevel);
  const assistantNodes = [];
  let isPastLockedUser = false;
  for (const node of messages) {
    if (!isPastLockedUser) {
      isPastLockedUser = node === lockedUser;
      continue;
    }
    if (node.matches(args.userSelector)) break;
    if (node.matches(args.assistantSelector)) assistantNodes.push(node);
  }

  let length = 0;
  let hash = 2166136261;
  for (const node of assistantNodes) {
    const text = node.textContent || '';
    length += text.length;
    for (let index = 0; index < text.length; index += 1) {
      hash ^= text.charCodeAt(index);
      hash = Math.imul(hash, 16777619);
    }
  }
  return {
    anchorPresent: true,
    assistantExists: assistantNodes.length > 0,
    assistantTextLength: length,
    assistantMutationKey: `${length}:${hash >>> 0}`,
    hasStop,
  };
}
""".replace("__TOP_LEVEL_ROLE_PREDICATE__", TOP_LEVEL_ROLE_PREDICATE_JS)

PAGE_FETCH_PROBE_JS = r"""
async (args) => {
  if (location.origin !== args.origin) {
    return {
      status: 0,
      headers: {},
      text: '',
      json: null,
      fetchError: `Untrusted page origin ${location.origin}`,
      timedOut: false,
    };
  }
  let timedOut = false;
  const controller = new AbortController();
  const timer = setTimeout(() => {
    timedOut = true;
    controller.abort();
  }, args.timeoutMs);
  try {
    const response = await fetch(args.url, {
      method: 'GET',
      headers: args.headers,
      credentials: 'include',
      signal: controller.signal,
    });
    const text = await response.text();
    let json = null;
    try {
      json = text ? JSON.parse(text) : null;
    } catch (_) {
      json = null;
    }
    return {
      status: response.status,
      headers: Object.fromEntries(response.headers.entries()),
      text,
      json,
      fetchError: null,
      timedOut: false,
    };
  } catch (error) {
    const name = error && error.name ? String(error.name) : 'Error';
    const message = error && error.message ? String(error.message) : String(error);
    return {
      status: 0,
      headers: {},
      text: '',
      json: null,
      fetchError: timedOut
        ? `Timeout: request exceeded ${args.timeoutMs}ms`
        : `${name}: ${message}`,
      timedOut,
    };
  } finally {
    clearTimeout(timer);
  }
}
"""

# args.maxBytes limits the body accepted for base64 encoding, not the bytes
# read: a chunk can cross the limit before the probe aborts. Redirects are refused
# so credentials and signed URLs never follow a response to another location.
FILE_DOWNLOAD_PROBE_JS = r"""
async (args) => {
  const failure = (fetchError, timedOut) => ({
    status: 0,
    headers: {},
    bodyBase64: null,
    byteLength: 0,
    tooLarge: false,
    redirected: false,
    url: '',
    fetchError,
    timedOut,
  });
  if (location.origin !== args.origin) {
    return failure(`Untrusted page origin ${location.origin}`, false);
  }
  let timedOut = false;
  const controller = new AbortController();
  const timer = setTimeout(() => {
    timedOut = true;
    controller.abort();
  }, args.timeoutMs);
  try {
    const response = await fetch(args.url, {
      method: 'GET',
      headers: args.headers,
      credentials: 'include',
      redirect: 'error',
      signal: controller.signal,
    });
    const result = {
      status: response.status,
      headers: Object.fromEntries(response.headers.entries()),
      bodyBase64: null,
      byteLength: 0,
      tooLarge: false,
      redirected: response.redirected,
      url: response.url,
      fetchError: null,
      timedOut: false,
    };
    const declaredLength = Number(response.headers.get('content-length'));
    if (Number.isFinite(declaredLength) && declaredLength > args.maxBytes) {
      result.tooLarge = true;
      controller.abort();
      return result;
    }
    const chunks = [];
    let total = 0;
    if (response.body) {
      const reader = response.body.getReader();
      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        total += value.byteLength;
        if (total > args.maxBytes) {
          result.tooLarge = true;
          result.byteLength = total;
          controller.abort();
          return result;
        }
        chunks.push(value);
      }
    }
    const bytes = new Uint8Array(total);
    let offset = 0;
    for (const chunk of chunks) {
      bytes.set(chunk, offset);
      offset += chunk.byteLength;
    }
    let binary = '';
    for (let index = 0; index < bytes.length; index += 0x8000) {
      binary += String.fromCharCode.apply(null, bytes.subarray(index, index + 0x8000));
    }
    result.bodyBase64 = btoa(binary);
    result.byteLength = total;
    return result;
  } catch (error) {
    const name = error && error.name ? String(error.name) : 'Error';
    const message = error && error.message ? String(error.message) : String(error);
    return failure(
      timedOut ? `Timeout: request exceeded ${args.timeoutMs}ms` : `${name}: ${message}`,
      timedOut,
    );
  } finally {
    clearTimeout(timer);
  }
}
"""


# The Power menu is rendered in a portal, not inside the composer. IDs are
# checked locally in both directions, never used as persistent selectors.
PRO_CONTROLS_JS = r"""
(form, pickerSelector, powerSelector) => {
  const visible = element => {
    const rect = element.getBoundingClientRect();
    return rect.width > 0 && rect.height > 0 &&
      element.checkVisibility({opacityProperty: true, visibilityProperty: true}) &&
      !element.closest('[hidden], [inert], [role="dialog"], dialog, nav, aside');
  };
  const enabled = element => !element.matches(':disabled, [aria-disabled="true"], [data-disabled]');
  const matches = (element, selector) => {
    try { return element.matches(selector); } catch (_) { return false; }
  };
  const labelLines = element => element.innerText.split('\n').map(line => line.trim()).filter(Boolean);
  const pickers = [...form.querySelectorAll('button[type="button"][aria-haspopup="menu"]')]
    .filter(element => element.form === form && visible(element) &&
      /^(true|false)$/.test(element.getAttribute('aria-expanded')) &&
      (element.getAttribute('aria-label') === 'Select ChatGPT model' ||
       labelLines(element)[0] === 'Thinking effort'));
  const picker = pickers.length === 1 && matches(pickers[0], pickerSelector) &&
    enabled(pickers[0]) ? pickers[0] : null;
  const expanded = picker?.getAttribute('aria-expanded') === 'true';
  const lines = picker ? labelLines(picker) : [];
  let pickerLabel = lines.join('\n');
  let pickerLevel = lines.length === 2 && lines[0] === 'Thinking effort' ? lines[1]
    : lines.length === 1 ? lines[0] : null;
  const modelLabels = picker?.querySelectorAll('[data-model-selection-label]');
  if (!expanded && modelLabels?.length) {
    // The model name may itself contain Pro. Only its separate effort label can
    // confirm the open menu's selection; a text judgment must not override it.
    const model = modelLabels[0];
    const effort = model.nextElementSibling;
    const isPro = modelLabels.length === 1 && visible(model) && !model.closest('[aria-hidden="true"]') &&
      effort?.matches('span') && visible(effort) && !effort.closest('[aria-hidden="true"]') &&
      effort.innerText.trim() === 'Pro' && pickerLabel === `${model.innerText.trim()} Pro` &&
      picker.getAttribute('data-selected-reasoning-effort') === 'ultra';
    pickerLevel = isPro ? 'Pro' : null;
    pickerLabel = null;
  }
  const controls = expanded && picker.id && picker.getAttribute('aria-controls');
  const menus = controls ? [...document.querySelectorAll('[role="menu"]')]
    .filter(element => element.id === controls && visible(element) &&
      element.getAttribute('aria-labelledby') === picker.id) : [];
  const menu = menus.length === 1 ? menus[0] : null;
  const powers = menu ? [...menu.querySelectorAll('[role="menuitem"][aria-label="Power"]')]
    .filter(element => element.closest('[role="menu"]') === menu && visible(element)) : [];
  // Only fixed rejection codes may reach the log, never menu text or element identifiers.
  const describePower = () => {
    if (!picker) return 'picker_unavailable';
    if (!expanded) return 'picker_closed';
    if (!menu) return 'menu_unlinked';
    if (powers.length !== 1) return powers.length ? 'power_ambiguous' : 'power_missing';
    const element = powers[0];
    if (!matches(element, powerSelector)) return 'selector_mismatch';
    if (!enabled(element)) return 'power_disabled';
    const sliders = [...element.querySelectorAll('[role="slider"]')];
    const keys = (element.getAttribute('aria-keyshortcuts') || '').split(/\s+/);
    if (!keys.includes('ArrowRight')) return 'shortcut_missing';
    if (sliders.length !== 1) return 'slider_count';
    const slider = sliders[0];
    if (!enabled(slider)) return 'slider_disabled';
    const numbers = ['aria-valuemin', 'aria-valuemax', 'aria-valuenow'].map(name => slider.getAttribute(name));
    if (!numbers.every(value => /^\d+$/.test(value) && Number.isSafeInteger(Number(value)))) return 'slider_values';
    const [min, max, position] = numbers.map(Number);
    if (min > position || position > max) return 'slider_range';

    const descriptions = element.getAttribute('aria-describedby')?.split(/\s+/);
    const statuses = [...menu.querySelectorAll('[role="status"]')].filter(status =>
      status.closest('[role="menu"]') === menu &&
      (!descriptions || (status.id && descriptions.includes(status.id))));
    if (statuses.length > 1) return 'status_ambiguous';
    if (descriptions && !statuses.length) return 'status_link_broken';
    const status = statuses[0];
    if (!descriptions && status) {
      const owner = status.closest('[role^="menuitem"], button, [role="button"], a[href], [role="link"]');
      if (!visible(status) || (owner && owner !== element) ||
          (status.id && menu.querySelector(`[aria-describedby~="${CSS.escape(status.id)}"]`))) return 'status_unowned';
    }

    // Without a linked ordinal, arbitrary menu text cannot establish an effort name.
    const knownEffort = /^(Instant|Low|Medium|High|Extra High|Pro)$/;
    const sliderLevel = slider.getAttribute('aria-valuetext')?.trim();
    const text = status?.textContent.trim().replace(/\s+\(([^()]+)\)\.?$/, ', $1');
    if (!status || text === sliderLevel) {
      if (!knownEffort.test(sliderLevel)) return 'slider_level_unknown';
      return {level: sliderLevel, min, max, position};
    }
    const match = /^([^,]+),\s*(\d+)(?:\s+of\s+|\s*\/\s*)(\d+)(?:\.\s+Consumes usage faster)?\.?$/.exec(text);
    if (!match) return 'status_format';
    if (Number(match[2]) !== position - min + 1 || Number(match[3]) !== max - min + 1) return 'status_range';
    const level = match[1].trim();
    if (!descriptions && !knownEffort.test(level)) return 'status_level_unknown';
    if (!/^[A-Za-z]+(?:[ -][A-Za-z]+)*$/.test(level) ||
        (level !== 'Pro' && /\bPro\b/i.test(level))) return 'status_level_invalid';
    if (sliderLevel !== undefined && sliderLevel !== level) return 'level_conflict';
    return {level, min, max, position};
  };
  const result = describePower();
  const powerIssue = typeof result === 'string' ? result : null;
  const feedback = powerIssue ? null : result;
  return {picker, power: feedback ? powers[0] : null, pickers, powers, menu, expanded, pickerLevel,
    pickerLabel, feedback, powerIssue};
}
"""


# Composers are visible editable roots in forms outside dialogs, navigation,
# message units, and search areas; known composer forms constrain eligibility when
# present, otherwise generic forms qualify. Send buttons qualify only in the form
# of exactly one selector-matched composer that satisfies this same predicate.
LOCATOR_CONTRACT_JS = r"""
(target, composerSelector) => {
  const composerForms = __COMPOSER_FORMS__;
  const isVisibleCandidate = (element) => {
    const style = getComputedStyle(element);
    const rect = element.getBoundingClientRect();
    return !(
      style.display === 'none' || style.visibility === 'hidden' ||
      Number(style.opacity) === 0 || rect.width <= 0 || rect.height <= 0 ||
      element.closest('[role="dialog"], dialog, nav, aside')
    );
  };
  const isEligibleComposer = (element) => {
    if (!isVisibleCandidate(element)) return false;
    if (
      element.closest('__MESSAGE_UNIT_SELECTOR__, [role="search"], search') ||
      element.getAttribute('type') === 'search'
    ) return false;
    const form = element.closest('form');
    if (form === null) return false;
    if (
      !composerForms.some(selector => form.matches(selector)) &&
      composerForms.some(selector => document.querySelector(selector))
    ) return false;
    return element.getAttribute('contenteditable') === 'true' ||
      element.tagName === 'TEXTAREA';
  };
  if (target === 'composer') return isEligibleComposer;
  let composerForm = null;
  if (target === 'send') {
    try {
      const composers = document.querySelectorAll(composerSelector);
      if (composers.length === 1 && isEligibleComposer(composers[0])) {
        composerForm = composers[0].closest('form');
      }
    } catch (_) {
      // An invalid composer selector cannot establish form ownership.
    }
  }
  return (element) => target === 'send' && isVisibleCandidate(element) &&
    element.tagName === 'BUTTON' && element.type === 'submit' &&
    composerForm !== null && element.form === composerForm;
}
""".replace("__MESSAGE_UNIT_SELECTOR__", USER_MESSAGE_SELECTOR.split("$=", 1)[0] + "]").replace(
    "__COMPOSER_FORMS__", json.dumps(_COMPOSER_FORMS),
)

# Match only in the semantic scope, even when an unrelated portal or form has
# identical markup. Rediscovery receives fixed structural selectors, not DOM values.
PRO_LOCATOR_SCOPE_JS = r"""
(args, composerContract) => {
  let composers;
  try { composers = document.querySelectorAll(args.composerSelector); }
  catch (_) { return null; }
  if (composers.length !== 1 || !composerContract(composers[0])) return null;
  const form = composers[0].closest('form');
  const ui = (__CONTROLS__)(form, args.target === 'power' ? args.pickerSelector : '*', '*');
  if (args.target === 'power') {
    return {candidates: ui.powers, control: ui.power,
      selector: '[role="menuitem"][aria-label="Power"][aria-keyshortcuts]'};
  }
  return {
    candidates: ui.pickers, control: ui.picker,
    selector: 'button[type="button"][aria-haspopup="menu"][aria-expanded]'
  };
}
""".replace("__CONTROLS__", PRO_CONTROLS_JS)

LOCATOR_CHECK_PROBE_JS = r"""
(args) => {
  if (args.target === 'picker' || args.target === 'power') {
    const scope = (__PRO_SCOPE__)(args, __LOCATOR_CONTRACT__('composer'));
    let matches = [];
    let invalidSelector = false;
    try {
      document.querySelector(args.selector);
      matches = scope?.candidates.filter(element => element.matches(args.selector)) || [];
    } catch (_) { invalidSelector = true; }
    return {invalidSelector, matched: matches.length,
      eligible: Number(matches.includes(scope?.control)),
      candidates: scope?.candidates.length > 1 ? scope.candidates.length : Number(!!scope?.control),
      lang: document.documentElement.lang || ''};
  }
  const contract = __LOCATOR_CONTRACT__(args.target, args.composerSelector);
  let invalidSelector = false;
  let matches = [];
  try {
    matches = Array.from(document.querySelectorAll(args.selector));
  } catch (_) {
    invalidSelector = true;
  }
  const pool = args.target === 'composer' ? '[contenteditable="true"], textarea' : 'button';
  return {
    invalidSelector,
    matched: matches.length,
    eligible: matches.filter(contract).length,
    candidates: Array.from(document.querySelectorAll(pool)).filter(contract).length,
    lang: document.documentElement.lang || '',
  };
}
""".replace("__LOCATOR_CONTRACT__", "(" + LOCATOR_CONTRACT_JS + ")").replace(
    "__PRO_SCOPE__", PRO_LOCATOR_SCOPE_JS,
)

# Candidates expose structural metadata and aria-label UI labels, never conversation text,
# input values, or element IDs. Element and form data attributes expose names only
# (excluding data-state), never data-* values.
LOCATOR_CANDIDATES_PROBE_JS = r"""
(args) => {
  if (args.target === 'picker' || args.target === 'power') {
    const scope = (__PRO_SCOPE__)(args, __LOCATOR_CONTRACT__('composer'));
    const candidates = scope?.control?.matches(scope.selector)
      ? [{index: 0, selector: scope.selector, ...(args.target === 'picker'
          ? {tag: 'button', popup: 'menu', inComposer: true}
          : {role: 'menuitem', containsSlider: true, inLinkedMenu: true})}]
      : [];
    return {candidates};
  }
  const contract = __LOCATOR_CONTRACT__(args.target, args.composerSelector);
  const dataNames = (element) => Array.from(element.attributes)
    .map(attribute => attribute.name)
    .filter(name => name.startsWith('data-') && name !== 'data-state');
  const presence = (element) => dataNames(element).map(name => `[${CSS.escape(name)}]`).join('');
  const compile = (element) => {
    const form = element.closest('form') || element.form;
    const scope = form ? 'form' + presence(form) + ' ' : '';
    let base = element.tagName.toLowerCase();
    for (const name of ['role', 'type', 'contenteditable']) {
      if (element.hasAttribute(name)) base += `[${name}="${CSS.escape(element.getAttribute(name))}"]`;
    }
    const stableClasses = Array.from(element.classList)
      .filter(name => !name.includes(':') && !/focus|active|hover|open|closed|selected|disabled|checked/i.test(name))
      .slice(0, 3).map(name => '.' + CSS.escape(name)).join('');
    for (const selector of [scope + base, scope + base + presence(element),
                           scope + base + presence(element) + stableClasses]) {
      const matches = document.querySelectorAll(selector);
      if (matches.length === 1 && matches[0] === element) return selector;
    }
    return null;
  };
  const pool = args.target === 'composer' ? '[contenteditable="true"], textarea' : 'button';
  const fraction = (value, size) => Math.round(value / Math.max(1, size) * 100) / 100;
  const candidates = Array.from(document.querySelectorAll(pool)).filter(contract).map((element, index) => {
    const form = element.closest('form') || element.form;
    const ancestors = [];
    let ancestor = element.parentElement;
    while (ancestor && ancestors.length < 6) {
      const role = ancestor.getAttribute('role');
      ancestors.push(ancestor.tagName.toLowerCase() + (role ? `[role=${role}]` : ''));
      ancestor = ancestor.parentElement;
    }
    const rect = element.getBoundingClientRect();
    return {
      index, selector: compile(element), tag: element.tagName.toLowerCase(),
      type: element.getAttribute('type') || '', role: element.getAttribute('role') || '',
      ariaLabel: (element.getAttribute('aria-label') || '').slice(0, 80),
      dataAttributes: dataNames(element),
      classes: Array.from(element.classList).slice(0, 6),
      formDataAttributes: form ? dataNames(form) : [], ancestry: ancestors.join(' < '),
      box: {x: fraction(rect.x, innerWidth), y: fraction(rect.y, innerHeight),
            width: fraction(rect.width, innerWidth), height: fraction(rect.height, innerHeight)},
      disabled: element.disabled === true || element.getAttribute('aria-disabled') === 'true',
    };
  });
  return {lang: document.documentElement.lang || '', candidates};
}
""".replace("__LOCATOR_CONTRACT__", "(" + LOCATOR_CONTRACT_JS + ")").replace(
    "__PRO_SCOPE__", PRO_LOCATOR_SCOPE_JS,
)
