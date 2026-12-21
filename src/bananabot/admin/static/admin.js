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

/** "Show password" buttons reveal the field they name. */
function setUpPasswordToggles() {
  for (const button of $$('button[data-shows]')) {
    const input = document.getElementById(button.dataset.shows);
    if (!(input instanceof HTMLInputElement)) continue;
    button.addEventListener('click', () => {
      const shown = input.type === 'password';
      input.type = shown ? 'text' : 'password';
      button.setAttribute('aria-pressed', String(shown));
    });
    // Back to a password field before posting, so browsers store it as one.
    input.form?.addEventListener('submit', () => { input.type = 'password'; });
  }
}

/** A page marked data-live shows things that change by themselves (an approval
 *  waiting, a chat just linked): reload it when the server's key differs. */
function setUpLiveReload() {
  const mark = document.querySelector('[data-live]');
  if (!mark) return;
  setInterval(async () => {
    if (document.hidden || document.querySelector('dialog[open]')) return;
    try {
      const response = await fetch('/live', { redirect: 'error' });
      if (response.ok && await response.text() !== mark.dataset.live) location.reload();
    } catch { /* signed out or restarting: the next click will tell */ }
  }, 4000);
}

setUpConfirmDialogs();
setUpPasswordToggles();
setUpLiveReload();
setUpCounters();
setUpModelFilters();
setUpFilter();
