/*
 * BananaBot web admin: progressive enhancement, loaded as a module.
 *
 * The server renders plain, working HTML (forms, inputs, buttons, dialogs,
 * inline SVG icons, native selects). Nothing here is required for the page to
 * work, and nothing swaps a control for another one: that would risk layout
 * shifts. This script only adds behaviour to what is already on the page.
 *
 * No dynamic text is ever put through innerHTML: values are copied with
 * properties and textContent.
 */

const $$ = (selector, root = document) => [...root.querySelectorAll(selector)];

// ── Enhancements ─────────────────────────────────────────────────────────────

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

/** Live "n / max" text in the server-rendered [data-counter-for] line (its height is reserved). */
function setUpCounters() {
  for (const counter of $$('[data-counter-for]')) {
    const area = document.getElementById(counter.dataset.counterFor);
    if (!(area instanceof HTMLTextAreaElement)) continue;
    const update = () => { counter.textContent = `${area.value.length} / ${area.maxLength} characters`; };
    area.addEventListener('input', update);
    update();
  }
}

/** The settings filter is rendered in place (CSS hides it without scripting); this makes it filter rows. */
function setUpFilter() {
  const box = document.querySelector('[data-filter-box]');
  const input = box?.querySelector('input');
  if (!box || !input) return;
  const rows = $$('.row[data-filter]');
  const cards = $$('[data-filter-card]');
  const empty = document.getElementById('filter-empty');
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

/** The model filter is rendered in place (CSS hides it without scripting); it hides non-matching options and empty groups. */
function setUpModelFilters() {
  for (const box of $$('[data-model-filter]')) {
    const input = box.querySelector('input');
    const select = input && document.getElementById(input.dataset.for);
    if (!(select instanceof HTMLSelectElement)) continue;
    input.addEventListener('input', () => {
      const terms = input.value.toLowerCase().split(/\s+/).filter(Boolean);
      for (const option of $$('option', select)) {
        option.hidden = option.value !== '' && !terms.every((t) => option.value.toLowerCase().includes(t));
      }
      for (const group of $$('optgroup', select)) group.hidden = !group.querySelector('option:not([hidden])');
    });
  }
}

setUpConfirmDialogs();
setUpCounters();
setUpModelFilters();
setUpFilter();
