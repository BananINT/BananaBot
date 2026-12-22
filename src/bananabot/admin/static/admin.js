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
  const rows = $$('[data-filter]');
  const cards = $$('[data-filter-card]');
  const empty = document.getElementById('filter-empty');
  const folds = $$('[data-filter-fold]').map((fold) => ({ fold, open: fold.open }));
  // A field that fails its check must be visible, or the browser blocks Save in silence.
  document.addEventListener('invalid', (event) => {
    const row = event.target.closest('[data-filter]');
    if (row) row.hidden = false;
    const fold = event.target.closest('details');
    if (fold) fold.open = true;
  }, { capture: true });
  input.addEventListener('input', () => {
    const terms = input.value.toLowerCase().split(/\s+/).filter(Boolean);
    let shown = 0;
    for (const row of rows) {
      const hay = row.dataset.filter;
      row.hidden = !terms.every((t) => hay.includes(t));
      if (!row.hidden) shown += 1;
    }
    for (const card of cards) card.hidden = !card.querySelector('[data-filter]:not([hidden])');
    // A match inside a fold opens it; clearing the filter puts it back.
    for (const { fold, open } of folds) {
      const match = fold.querySelector('[data-filter]:not([hidden])') !== null;
      fold.hidden = !match;
      fold.open = terms.length ? match : open;
    }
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

/** Every action posts a form and comes back to a page. When it is the same page,
 *  put the admin back where they were instead of at the top. */
function setUpReturnToPlace() {
  const KEY = 'return-to-place';
  let saved = null;
  try {
    saved = JSON.parse(sessionStorage.getItem(KEY));
    sessionStorage.removeItem(KEY);
  } catch { /* storage blocked: start at the top */ }
  // A refused form: the field to fix comes first (autofocus put the focus there).
  const wrong = document.querySelector('[aria-invalid=true]');
  if (wrong) {
    wrong.focus({ preventScroll: true });
    wrong.scrollIntoView({ block: 'center', behavior: 'instant' });
  } else if (saved?.path === location.pathname && !location.hash) {
    // Line up the control itself: a banner or a cleared filter moves what is above it.
    const control = saved.id && document.getElementById(saved.id);
    if (control) for (let d = control.closest('details'); d; d = d.parentElement.closest('details')) d.open = true;
    const top = control ? scrollY + control.getBoundingClientRect().top - saved.controlTop : saved.y;
    scrollTo({ top, behavior: 'instant' });
    control?.focus({ preventScroll: true });
  }
  const forget = () => { try { sessionStorage.removeItem(KEY); } catch { /* same */ } };
  document.addEventListener('submit', (event) => {
    const form = event.target;
    if (form.method !== 'post') return; // a dialog's own buttons
    // Keyboard users continue from the control they used, or its field.
    const control = event.submitter?.id ? event.submitter : form.querySelector('[id]');
    try {
      sessionStorage.setItem(KEY, JSON.stringify({
        path: location.pathname, y: scrollY, id: control?.id, controlTop: control?.getBoundingClientRect().top,
      }));
    } catch { /* same */ }
  }, { capture: true });
  document.addEventListener('confirm-cancelled', forget, { capture: true });
}

/** An error the server reported stops marking its field once the value changes. */
function setUpErrorsThatClear() {
  for (const field of $$('[aria-invalid=true]')) {
    field.addEventListener('input', () => {
      field.removeAttribute('aria-invalid');
      document.getElementById(`${field.id}-error`)?.remove();
      const ids = (field.getAttribute('aria-describedby') ?? '').split(' ').filter((id) => id !== `${field.id}-error`);
      if (ids.length && ids[0]) field.setAttribute('aria-describedby', ids.join(' '));
      else field.removeAttribute('aria-describedby');
    }, { once: true });
  }
}

/** "Dismiss" on the banner that reports the last action. */
function setUpDismiss() {
  for (const button of $$('[data-dismiss]')) {
    button.addEventListener('click', () => button.closest('.banner').remove());
  }
}

/** Something typed but not saved yet, which a reload would lose. */
const hasUnsavedInput = () =>
  document.querySelector('[aria-invalid]') !== null
  || $$('input:not([type=hidden]), textarea').some((field) => field.value !== field.defaultValue);

/** A page marked data-live shows things that change by themselves (an approval
 *  waiting, a chat just linked): reload it when the server's key differs. What
 *  the bot is doing changes too often for that, so only its text is replaced. */
function setUpLiveReload() {
  const mark = document.querySelector('[data-live]');
  if (!mark) return;
  setInterval(async () => {
    if (document.hidden || document.querySelector('dialog[open]')) return;
    try {
      const response = await fetch('/live', { redirect: 'error' });
      if (!response.ok) return;
      const { key, activity } = await response.json();
      const line = document.querySelector('[data-activity]');
      if (line && line.textContent !== activity) line.textContent = activity;
      if (key !== mark.dataset.live && !hasUnsavedInput()) location.reload();
    } catch { /* signed out or restarting: the next click will tell */ }
  }, 4000);
}

/** After "Restart the bot": open the dashboard once the new process answers. It
 *  knows no session, so it sends `/live` to the sign-in page; the old one does not. */
function setUpRestartWait() {
  const line = document.querySelector('[data-restarting]');
  if (!line) return;
  const started = Date.now();
  const timer = setInterval(async () => {
    try {
      const response = await fetch('/live');
      if (response.ok && response.redirected) {
        clearInterval(timer);
        location.replace('/');
        return;
      }
    } catch { /* still away */ }
    if (Date.now() - started > 60_000) line.textContent = 'This takes longer than usual. Check the bot\'s logs where it runs.';
  }, 2000);
}

setUpReturnToPlace();
setUpRestartWait();
setUpDismiss();
setUpConfirmDialogs();
setUpPasswordToggles();
setUpLiveReload();
setUpCounters();
setUpModelFilters();
setUpFilter();
setUpErrorsThatClear();
