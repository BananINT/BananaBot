/*
 * BananaBot web admin: progressive enhancement, loaded as a module.
 *
 * The server renders plain, working HTML (forms, inputs, buttons, dialogs).
 * Nothing here is required for the page to work. Part 1 only touches the DOM
 * and needs no network; part 2 imports Material Web and, only once a component
 * has really loaded, swaps the matching native control for it. If an import
 * fails (offline LAN, blocked CDN) the native page simply stays.
 *
 * No dynamic text is ever put through innerHTML: values are copied with
 * properties and textContent.
 */

const $$ = (selector, root = document) => [...root.querySelectorAll(selector)];

// ── Part 1: enhancements that need no library ────────────────────────────────

/** Show the icon font's ligature names as icons only once it is really loaded. */
async function detectIconFont() {
  try {
    const faces = await document.fonts.load('24px "Material Symbols Outlined"');
    if (faces.length) document.documentElement.classList.add('icons-ready');
  } catch { /* stays text-free: icons stay hidden */ }
}

/** Forms marked data-confirm ask through their native <dialog> before posting. */
function setUpConfirmDialogs() {
  for (const form of $$('form[data-confirm]')) {
    const dialog = document.getElementById(form.dataset.confirm);
    if (!(dialog instanceof HTMLDialogElement) || typeof dialog.showModal !== 'function') continue;
    form.addEventListener('submit', (event) => {
      event.preventDefault();
      if (dialog.open) return;
      dialog.addEventListener('close', () => {
        const confirmed = dialog.returnValue === 'confirm';
        dialog.returnValue = ''; // Esc sets no value; do not let a stale one leak
        if (confirmed) form.submit(); // submit() skips this handler: no loop
        else form.dispatchEvent(new CustomEvent('confirm-cancelled'));
      }, { once: true });
      dialog.showModal();
    });
  }
}

/** Live "n / max" counter under textareas that have a maxlength. */
function setUpCounters() {
  $$('textarea[maxlength]').forEach((area, index) => {
    const counter = document.createElement('div');
    counter.className = 'counter';
    counter.id = `counter-${index}`;
    counter.setAttribute('aria-live', 'polite');
    const update = () => { counter.textContent = `${area.value.length} / ${area.maxLength} characters`; };
    area.addEventListener('input', update);
    area.setAttribute('aria-describedby', [area.getAttribute('aria-describedby'), counter.id].filter(Boolean).join(' '));
    area.after(counter);
    update();
  });
}

/** The settings filter is rendered hidden; with JS it is shown and filters rows. */
function setUpFilter() {
  const box = document.querySelector('[data-filter-box]');
  const input = box?.querySelector('input');
  if (!box || !input) return;
  const rows = $$('.row[data-filter]');
  const cards = $$('[data-filter-card]');
  const empty = document.getElementById('filter-empty');
  box.hidden = false;
  input.addEventListener('input', () => {
    const terms = input.value.toLowerCase().split(/\s+/).filter(Boolean);
    let shown = 0;
    for (const row of rows) {
      const hay = row.dataset.filter;
      row.hidden = !terms.every((t) => hay.includes(t));
      if (!row.hidden) shown += 1;
    }
    for (const card of cards) card.hidden = !card.querySelector('.row[data-filter]:not([hidden])');
    if (empty) empty.hidden = shown > 0;
  });
}

// ── Part 2: Material Web components, swapped in when they load ───────────────

// One import, not one per component: esm.run serves every entry point as its own
// self-contained bundle, so importing several components separately defines
// shared elements (md-focus-ring, md-elevation, ...) more than once and the
// second define() throws. all.js is a single bundle that defines each once.
const COMPONENTS_ENTRY = '@material/web/all.js';

const BUTTON_TAGS = {
  filled: 'md-filled-button',
  tonal: 'md-filled-tonal-button',
  outlined: 'md-outlined-button',
  text: 'md-text-button',
};
const NATIVE_ONLY_CLASSES = new Set(['btn', ...Object.keys(BUTTON_TAGS)]);

const defined = (tag) => Boolean(customElements.get(tag));
const labelText = (control) => control.labels?.[0]?.textContent?.trim() ?? '';

/** Put `replacement` where `native` was, keeping its id so <label for> still works. */
function swap(native, replacement) {
  const id = native.id;
  native.replaceWith(replacement);
  if (id) replacement.id = id;
}

function upgradeSwitches() {
  if (!defined('md-switch')) return;
  for (const button of $$('button[data-md=switch]')) {
    const form = button.form;
    if (!form) continue;
    const toggle = document.createElement('md-switch');
    toggle.selected = button.getAttribute('aria-checked') === 'true';
    const label = labelText(button);
    if (label) toggle.setAttribute('aria-label', label);
    // The hidden value=on/off input already holds the *next* state, so a change
    // only has to submit the form (through the confirm dialog when it has one).
    toggle.addEventListener('change', () => form.requestSubmit());
    form.addEventListener('confirm-cancelled', () => { toggle.selected = !toggle.selected; });
    swap(button, toggle);
  }
}

function upgradeTextFields() {
  if (!defined('md-outlined-text-field')) return;
  for (const input of $$('input[data-md=text]')) {
    const field = document.createElement('md-outlined-text-field');
    field.type = input.type;
    field.name = input.name;
    field.value = input.value;
    field.required = input.required;
    if (input.maxLength >= 0) field.maxLength = input.maxLength;
    if (input.pattern) field.pattern = input.pattern;
    if (input.placeholder) field.placeholder = input.placeholder;
    if (input.inputMode) field.inputMode = input.inputMode;
    if (input.autocomplete) field.autocomplete = input.autocomplete;
    for (const cls of input.classList) field.classList.add(cls);
    const label = input.labels?.[0];
    if (label && input.dataset.labelVisible === undefined) {
      field.label = label.textContent.trim();
      label.hidden = true;
    } else if (label) {
      field.setAttribute('aria-label', label.textContent.trim()); // the row already shows the label
    }
    const describedBy = input.getAttribute('aria-describedby');
    if (describedBy) field.setAttribute('aria-describedby', describedBy);
    swap(input, field);
  }
}

function upgradeSelects() {
  if (!defined('md-outlined-select') || !defined('md-select-option')) return;
  for (const select of $$('select[data-md=select]')) {
    const field = document.createElement('md-outlined-select');
    field.name = select.name;
    field.required = select.required;
    const label = select.labels?.[0];
    if (label) { field.label = label.textContent.trim(); label.hidden = true; }
    for (const option of select.options) {
      const item = document.createElement('md-select-option');
      item.value = option.value;
      item.selected = option.selected;
      const headline = document.createElement('div');
      headline.slot = 'headline';
      headline.textContent = option.textContent;
      item.append(headline);
      field.append(item);
    }
    swap(select, field);
  }
}

function upgradeButtons() {
  // Buttons that carry a name/value (settings Set/Clear) stay native: the
  // value they submit is what tells the server which one was pressed.
  for (const button of $$('button[data-md]:not([data-md=switch])')) {
    const tag = BUTTON_TAGS[button.dataset.md];
    if (!tag || !defined(tag) || button.name || !button.form) continue;
    const replacement = document.createElement(tag);
    replacement.textContent = button.textContent.trim();
    replacement.type = button.type || 'submit';
    for (const cls of button.classList) if (!NATIVE_ONLY_CLASSES.has(cls)) replacement.classList.add(cls);
    swap(button, replacement);
  }
}

async function loadMaterial() {
  await import(COMPONENTS_ENTRY);
  try {
    const { styles } = await import('@material/web/typography/md-typescale-styles.js');
    if (styles?.styleSheet) document.adoptedStyleSheets.push(styles.styleSheet);
  } catch { /* the page has its own typography */ }
  await Promise.all(['md-switch', 'md-outlined-text-field', 'md-outlined-select', 'md-filled-button']
    .map((tag) => Promise.race([customElements.whenDefined(tag), new Promise((r) => setTimeout(r, 3000))])));
  upgradeSwitches();
  upgradeTextFields();
  upgradeSelects();
  upgradeButtons();
  document.documentElement.classList.add('md-ready');
}

detectIconFont();
setUpConfirmDialogs();
setUpCounters();
setUpFilter();
loadMaterial().catch(() => { /* native controls stay */ });
