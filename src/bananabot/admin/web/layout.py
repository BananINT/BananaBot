"""layout.py — the page shell and the HTML helpers every page shares.

Everything dynamic is escaped through e(); pages build markup from these
helpers (rows, cards, chips, buttons, switch rows, confirm dialogs).
"""
from __future__ import annotations

import html
import re
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any
from urllib.parse import urlsplit

from aiohttp import web

from bananabot import runtime_settings
from bananabot import account
from bananabot.admin import registry
from bananabot.admin.icons import DEFAULT_ICON, ICON, VIEW_BOX

if TYPE_CHECKING:
    from bananabot.admin.web.auth import Session

_FONT_LINKS = (
    "<link rel=preconnect href=https://fonts.googleapis.com>"
    "<link rel=preconnect href=https://fonts.gstatic.com crossorigin>"
    "<link rel=stylesheet href=\"https://fonts.googleapis.com/css2?family=Roboto:wght@400;500;700&amp;display=swap\">"
)

# (path, label, Material Symbols icon)
_NAV = (
    ("/", "Overview", "dashboard"),
    ("/social", "Social", "forum"),
    ("/models", "Models", "psychology"),
    ("/voice", "Voice", "record_voice_over"),
    ("/tools", "Tools", "build"),
    ("/personas", "Personas", "theater_comedy"),
    ("/settings", "Settings", "tune"),
)

_SWITCH_ICONS = {
    "footer": "dock_to_bottom", "mermaid": "account_tree", "math": "function", "table": "table_chart",
    "show_thinking": "psychology_alt", "show_artifacts": "inventory_2", "show_tools": "construction",
    "banter": "chat_bubble", "bot_replies": "smart_toy", "auto_memory": "memory",
    "external_web_fallback": "travel_explore", "external_chart_fallback": "bar_chart",
    "transcription": "mic", "voice_replies": "record_voice_over", "live_transcript": "closed_caption",
}


def e(value: Any) -> str:
    """Escape for HTML text and attribute values. Everything dynamic goes
    through this: persona prompts, MCP and model names are admin-controlled
    but may come from third parties (a model's own name, an MCP server)."""
    return html.escape("" if value is None else str(value), quote=True)


def _document(title: str, body: str) -> str:
    # The page is fully usable from this markup alone. admin.css only styles it;
    # admin.js adds small behaviours. It blocks rendering (where supported) so the
    # scroll position it restores is there on the first paint.
    return (
        "<!doctype html><html lang=en><head><meta charset=utf-8>"
        '<meta name=viewport content="width=device-width,initial-scale=1,viewport-fit=cover">'
        '<meta name=color-scheme content="light dark">'
        f"<title>{e(title)} · BananaBot admin</title>"
        f"{_FONT_LINKS}"
        '<link rel=stylesheet href="/static/admin.css">'
        '<script type=module blocking=render src="/static/admin.js"></script>'
        f"</head><body>{body}</body></html>"
    )


def _html(markup: str, status: int = 200) -> web.Response:
    return web.Response(text=markup, status=status, content_type="text/html", charset="utf-8")


def _csrf(session: Session) -> str:
    return f'<input type=hidden name=csrf value="{e(session.csrf)}">'


def _post_form(session: Session, action: str, inner: str, *, cls: str = "", confirm: str = "") -> str:
    attrs = (f" class={cls}" if cls else "") + (f' data-confirm="{e(confirm)}"' if confirm else "")
    return f'<form method=post action="{e(action)}"{attrs}>{_csrf(session)}{inner}</form>'


_KIND_ICONS = {
    "chat": "chat", "image": "image", "embedding": "database",
    "transcription": "hearing", "speech": "record_voice_over", "music": "music_note",
}

# Pages a form may send the admin back to after a POST. Fixed list, compared
# exactly: nothing from the request is ever used as a redirect target.
_RETURN_PATHS = frozenset({"/", "/settings", "/social", "/voice"})


def _icon(name: str) -> str:
    """An inline Material Symbol; an unknown name draws the default icon."""
    path = ICON.get(name) or ICON[DEFAULT_ICON]
    return f'<svg class=icon viewBox="{VIEW_BOX}" aria-hidden=true focusable=false><path d="{e(path)}"/></svg>'


def _plain(label: str) -> str:
    """A registry label without its leading emoji/symbols ("📝 Footer" -> "Footer").
    The Discord panel keeps the emoji; the web page draws icons instead."""
    return re.sub(r"^[\W_]+", "", label).strip() or label


def _return_to(data: Any, default: str) -> str:
    target = _field(data, "return_to")
    return target if target in _RETURN_PATHS else default


def _return_field(path: str) -> str:
    return f'<input type=hidden name=return_to value="{e(path)}">' if path else ""


def _button(
    text: str, kind: str = "tonal", *, name: str = "", value: str = "", cls: str = "", extra: str = "", icon: str = "",
    about: str = "",
) -> str:
    """A native submit button. `kind` (filled/tonal/outlined/text) picks the look
    in admin.css. `about` names what it acts on, for screen readers: use it when
    the page repeats the same button ("Set: Tool timeout")."""
    if about:
        extra += f' aria-label="{e(text)}: {e(about)}"'
    attrs = f' name={name} value={value}' if name else ""
    return f'<button class="btn {kind}{f" {cls}" if cls else ""}"{attrs}{extra}>{_icon(icon) if icon else ""}{e(text)}</button>'


def _link_button(text: str, href: str, kind: str = "text", *, icon: str = "") -> str:
    return f'<a class="btn {kind}" href="{e(href)}">{_icon(icon) if icon else ""}{e(text)}</a>'


def _chip(text: str, cls: str = "", *, icon: str = "") -> str:
    return f'<span class="chip{f" {cls}" if cls else ""}">{_icon(icon) if icon else ""}{e(text)}</span>'


def _row(
    label: str, support: str = "", control: str = "", *, icon: str = "", avatar: bool = False,
    label_for: str = "", tags: str = "", filter_text: str = "",
) -> str:
    """One list row: leading icon, label with supporting text, control(s).
    `avatar` puts the icon in a round tonal badge (list entries). `support`,
    `control` and `tags` are markup the caller has already escaped."""
    lead = (f'<span class=avatar>{_icon(icon)}</span>' if avatar else _icon(icon)) if icon else ""
    tag = "label" if label_for else "span"
    target = f' for="{e(label_for)}"' if label_for else ""
    data = f' data-filter="{e(filter_text.lower())}"' if filter_text else ""
    return (
        f'<div class=row{data}>{lead}<div class=grow><div class=head><{tag} class=label{target}>{e(label)}</{tag}>{tags}</div>'
        f'{f"<p class=support>{support}</p>" if support else ""}</div>'
        f'{f"<div class=control>{control}</div>" if control else ""}</div>'
    )


def _card(title: str, inner: str, *, cls: str = "", attrs: str = "", icon: str = "") -> str:
    """A card; an empty `title` draws no heading (a page's only card must not
    repeat the page title, nor a one-row card its row's label)."""
    heading = f'<h2{" class=with-icon" if icon else ""}>{_icon(icon) if icon else ""}{e(title)}</h2>' if title else ""
    return f'<section class="card{f" {cls}" if cls else ""}"{attrs}>{heading}{inner}</section>'


def _field(data: Any, name: str) -> str:
    """A form value as a string ('' if absent or an uploaded file)."""
    value = data.get(name, "")
    return value if isinstance(value, str) else ""


class Draft:
    """What a refused form held, so the page can show it again: its values and
    a message per wrong field. An empty one is a form nobody submitted."""

    def __init__(self, values: dict[str, str] | None = None, errors: dict[str, str] | None = None) -> None:
        self.values = values
        self.errors = errors or {}

    def value(self, name: str, stored: str = "") -> str:
        return stored if self.values is None else self.values.get(name, stored)

    def checked(self, name: str, stored: bool = False) -> bool:
        return stored if self.values is None else name in self.values

    def attrs(self, name: str, field_id: str, hint_id: str = "") -> str:
        """The field's description, and its error state (which takes the focus)."""
        wrong = name in self.errors
        ids = " ".join(i for i in (f"{field_id}-error" if wrong else "", hint_id) if i)
        return (f' aria-describedby="{e(ids)}"' if ids else "") + (" aria-invalid=true autofocus" if wrong else "")

    def message(self, name: str, field_id: str) -> str:
        return f'<p class=field-error id="{e(field_id)}-error">{e(self.errors[name])}</p>' if name in self.errors else ""


_NO_DRAFT = Draft()


def _field_box(name: str, label: str, control: str, hint: str, draft: Draft) -> str:
    return (
        f'<div class=field><label for="f-{name}">{e(label)}</label>{control}{draft.message(name, f"f-{name}")}'
        + (f'<p class=hint id="f-{name}-hint">{e(hint)}</p>' if hint else "") + "</div>"
    )


def _text_input(
    name: str, label: str, value: str = "", *, hint: str = "", type: str = "text", extra: str = "",
    draft: Draft = _NO_DRAFT,
) -> str:
    """A labelled outlined field: <label for> above a native input. `label`,
    `value` and `hint` are escaped here; `extra` is code-controlled attributes.
    With a `draft`, what was typed replaces `value` and its error is shown."""
    described = draft.attrs(name, f"f-{name}", f"f-{name}-hint" if hint else "")
    shown = "" if type == "password" else draft.value(name, value)
    return _field_box(
        name, label, f'<input type={type} id="f-{name}" name={name} value="{e(shown)}"{described} {extra}>', hint, draft,
    )


def _text_area(
    name: str, label: str, value: str = "", *, hint: str = "", extra: str = "", draft: Draft = _NO_DRAFT,
    counter: str = "",
) -> str:
    """`_text_input` for several lines. `counter` is the id of a line that counts its characters."""
    described = draft.attrs(name, f"f-{name}", f"f-{name}-hint" if hint else counter)
    # The newline after the tag is dropped by the parser: it keeps one that starts the value.
    return _field_box(
        name, label, f'<textarea id="f-{name}" name={name}{described} {extra}>\n{e(draft.value(name, value))}</textarea>',
        hint, draft,
    )


def _id_input(stored: str, draft: Draft, max_length: int, *, name: str = "id", label: str = "ID") -> str:
    """The name something is stored under: chosen once, then fixed."""
    if stored:
        return (
            f'<div class=field><span class=label>{e(label)}</span><input type=hidden name={name} value="{e(stored)}">'
            f"<input type=hidden name=editing value=1><code>{e(stored)}</code></div>"
        )
    return _text_input(
        name, label, hint="Letters, digits, - and _ only.", draft=draft,
        extra=f'required maxlength={max_length} pattern="[A-Za-z0-9_\\-]+" autocapitalize=none spellcheck=false',
    )


def _password_input(
    name: str, label: str, autocomplete: str, *, hint: str = "", required: bool = True, draft: Draft = _NO_DRAFT,
) -> str:
    """A labelled password field with a "Show" button, which CSS hides without
    scripting. `autocomplete` tells a password manager which password it is."""
    new = autocomplete == "new-password"
    hint = hint or (f"At least {account.PASSWORD_MIN_LENGTH} characters." if new else "")
    extra = f"autocomplete={autocomplete}" + (" required" if required else "") + (
        f" minlength={account.PASSWORD_MIN_LENGTH}" if new else ""
    )
    field = _text_input(name, label, type="password", hint=hint, extra=extra, draft=draft)
    show = (
        f'<button type=button class="btn text show-password" data-shows="f-{e(name)}" aria-pressed=false>Show password</button>'
    )
    return field.removesuffix("</div>") + show + "</div>"


def _live(key: str) -> str:
    """Marks a page that admin.js reloads when `/live` answers another `key`."""
    return f'<div data-live="{e(key)}" hidden></div>'


def _confirm_dialog(dialog_id: str, title: str, body: str, confirm_label: str) -> str:
    """A closed native modal dialog; admin.js opens it for forms whose
    data-confirm names it. Without JS the guarded form simply posts directly."""
    return (
        f'<dialog id="{e(dialog_id)}" aria-labelledby="{e(dialog_id)}-title">'
        f'<h2 id="{e(dialog_id)}-title">{e(title)}</h2><p>{e(body)}</p>'
        '<form method=dialog>'
        '<button class="btn text" value=cancel autofocus>Cancel</button>'
        f'<button class="btn filled danger" value=confirm>{e(confirm_label)}</button>'
        "</form></dialog>"
    )


def _banner(kind: str, text: str) -> str:
    """The result of the last action. It stays until dismissed or the next page."""
    look, role = ("err", "alert") if kind == "error" else ("ok", "status")
    return (
        f'<div class="banner {look}"><span role={role}>{e(text)}</span>'
        '<button type=button class="btn text" data-dismiss>Dismiss</button></div>'
    )


def _page(session: Session, title: str, content: str, *, current: str = "/") -> web.Response:
    nav = "".join(
        f'<a href="{href}"{" aria-current=page" if href == current else ""}>'
        f'<span class=pill>{_icon(icon)}</span><span class=label>{e(label)}</span></a>'
        for href, label, icon in _NAV
    )
    flashes = "".join(_banner(kind, text) for kind, text in session.flashes)
    session.flashes.clear()
    status = _chip("Lockdown", "error", icon="lock") if registry.is_locked() else ""
    me = _link_button(account.name(), "/account", icon="person")
    logout = _post_form(session, "/logout", _button("Sign out", "text"))
    return _html(_document(
        title,
        '<a class=skip href="#main">Skip to content</a>'
        f'<header class=app-bar><span class=brand>{_icon("smart_toy")}BananaBot</span>{status}<span class=spacer></span>{me}{logout}</header>'
        f'<div class=shell><nav class=nav aria-label="Sections">{nav}</nav>'
        f'<main id=main><h1>{e(title)}</h1><div class=banners>{flashes}</div>{content}</main></div>',
    ))


def _redirect(location: str) -> web.HTTPSeeOther:
    return web.HTTPSeeOther(location=location)



def _toggle_form(
    session: Session, action: str, hidden: dict[str, str], on: bool, cid: str, *, confirm: str = "",
    name: str = "", disabled: bool = False,
) -> str:
    """A switch as a native form: a role=switch button that posts the *next*
    state in the hidden `value`. Native, drawn by admin.css. `name` is what it
    switches, where no <label> beside it says so in full."""
    fields = "".join(f'<input type=hidden name="{e(k)}" value="{e(v)}">' for k, v in hidden.items())
    nxt = "off" if on else "on"
    button = (
        f'<button type=submit class=toggle id="{e(cid)}" role=switch aria-checked={"true" if on else "false"}'
        + (f' aria-label="{e(name)}"' if name else "") + (" disabled" if disabled else "") + ">"
        f'<span class=thumb></span><span class=sr-only>Turn {nxt}</span></button>'
    )
    return _post_form(session, action, f"{fields}<input type=hidden name=value value={nxt}>{button}", confirm=confirm)


def _reach(sw: registry.Switch, platforms: Sequence[Any]) -> str:
    """Where a switch has no effect, for one that needs a platform capability."""
    without = [p.label for p in platforms if not sw.requires <= p.capabilities]
    if not without:
        return ""
    if len(without) == len(platforms):
        return "No connected platform supports this; the setting is kept for when one does."
    return f"Not on {', '.join(without)}."


def _restart_form(session: Session) -> str:
    """The Restart button and the dialog it asks through."""
    return _post_form(session, "/restart", _button("Restart the bot", "outlined", icon="restart_alt"), confirm="confirm-restart") + (
        _confirm_dialog(
            "confirm-restart", "Restart the bot?",
            "Replies in progress stop, and it is away for a few seconds. You sign in again afterwards.", "Restart",
        )
    )


def _switch_row(
    session: Session, sw: registry.Switch, group: str, *, return_to: str = "", filter_text: str = "",
    platforms: Sequence[Any] = (),
) -> str:
    on = bool(sw.getter())
    cid = f"sw-{sw.key}"
    label, note = _plain(sw.label), _reach(sw, platforms)
    hidden = {"key": sw.key, "group": group}
    if return_to:
        hidden["return_to"] = return_to
    return _row(
        label, e(sw.description) + (f"<br>{e(note)}" if note else ""), _toggle_form(session, "/switch", hidden, on, cid),
        icon=_SWITCH_ICONS.get(sw.key, "toggle_on"), label_for=cid, filter_text=filter_text,
    )


# Settings stored in a unit nobody types: (stored units per shown unit, shown unit).
_SHOWN_UNITS = {"max_attachment_bytes": (1024 * 1024, "MB")}


def _shown(key: str, value: Any) -> str:
    """A setting's value as its field shows it; "" when unset."""
    if value is None:
        return ""
    return f"{value / _SHOWN_UNITS[key][0]:g}" if key in _SHOWN_UNITS else str(value)


def _setting_row(key: str, filter_text: str, draft: Draft) -> str:
    v = registry.describe_setting(key)
    scale, unit = _SHOWN_UNITS.get(key, (1, ""))
    low, high = v.minimum / scale if scale > 1 else v.minimum, v.maximum / scale if scale > 1 else v.maximum
    whole = runtime_settings.SETTINGS[key].kind is int and scale == 1
    bounded = high < 2**40  # some limits only stop an overflow
    default = f"{_shown(key, v.default)} {unit}".strip() if v.default is not None else "automatic"
    allowed = f"{low:,g} to {high:,.10g}" if bounded else ""
    upper = f' max="{high:.10g}"' if bounded else ""
    cid = f"setting-{key}"
    reset = (
        _button("Reset", "text", name="reset", value=key, extra=" form=reset-setting", about=v.label)
        if v.current != v.default else ""
    )
    field = (
        f'<input type=number id="{e(cid)}" name="{e(cid)}" value="{e(draft.value(cid, _shown(key, v.current)))}" class=num '
        f'min="{low:g}"{upper} step={1 if whole else "any"} '
        f'inputmode={"numeric" if whole else "decimal"} autocomplete=off{draft.attrs(cid, cid, f"{cid}-hint")}>'
    )
    return _row(
        v.label,
        f'<span id="{e(cid)}-hint">{e(v.help)} Default {e(default)}{f" ({allowed})" if allowed else ""}.</span>{draft.message(cid, cid)}',
        reset + field, label_for=cid, filter_text=f"{v.label} {v.help} {key} {filter_text}" if filter_text else "",
    )


def _settings_form(
    session: Session, name: str, keys: Sequence[str], *, return_to: str = "", filter_text: str = "",
    draft: Draft = _NO_DRAFT,
) -> str:
    """The runtime settings of one card with a single Save. The page must also
    carry `_reset_form`, which the Reset buttons post."""
    save = _button("Save", "tonal", extra=f" id=save-{e(keys[0])}", about=name)
    return _post_form(session, "/settings", (
        _return_field(return_to) + "".join(_setting_row(key, filter_text, draft) for key in keys)
        + f'<div class=actions>{save}</div>'
    ), cls="settings")


def _reset_form(session: Session, *, return_to: str = "") -> str:
    """What every Reset button on the page belongs to. Separate from the cards'
    forms, so Enter in a field saves instead of pressing the first Reset."""
    return f'<form id=reset-setting method=post action="/settings">{_csrf(session)}{_return_field(return_to)}</form>'


def _safe_url(url: str) -> str:
    """A URL for display: no credentials, no query string (either may be a token)."""
    try:
        parts = urlsplit(url)
        host = parts.hostname or ""
        if ":" in host:
            host = f"[{host}]"
        netloc = host + (f":{parts.port}" if parts.port else "")
    except ValueError:
        return "(unreadable URL)"
    shown = f"{parts.scheme}://{netloc}{parts.path}" if netloc else "(unreadable URL)"
    return shown + ("?…" if parts.query or parts.fragment else "")
