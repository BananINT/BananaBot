"""models.py — the Models page (targets) and the providers it lists and edits."""
from __future__ import annotations

import unicodedata
from typing import Any

from aiohttp import web

from bananabot.admin.web.auth import APP_HOST, REQ_SESSION, Session, _flash
from bananabot.admin.web.layout import (
    _KIND_ICONS, _button, _card, _chip, _confirm_dialog, _field, _icon, _link_button, _page, _post_form, _redirect,
    _row, _text_input, e,
)


# What each target does, in the words of someone choosing a model for it.
_JOBS: dict[str, tuple[str, str]] = {
    "chat": ("Chat", "Answers messages"),
    "image": ("Images", "Draws and edits pictures"),
    "embedding": ("Knowledge search", "Finds saved notes and documents"),
    "transcription": ("Speech to text", "Hears voice messages and audio"),
    "speech": ("Text to speech", "Speaks replies out loud"),
    "music": ("Music", "Composes songs"),
}


def _client(request: web.Request) -> Any:
    return request.app[APP_HOST].llm_client()


def _selected_provider(kind: str) -> str:
    """What the provider select shows as chosen, as in the Discord panel."""
    from bananabot.model_targets import is_local_speech, targets

    if kind == "speech" and is_local_speech():
        return "piper"
    return targets.info(kind).selection


def _provider_choices(kind: str, selected: str) -> list[tuple[str, str]]:
    """(value, label) for the provider select of one target: the same options
    and order as the Discord panel's _ProviderSelect. Plain names, no emoji."""
    from bananabot.model_kinds import can_serve
    from bananabot.model_targets import DEFAULT, INHERIT, targets
    from bananabot.provider_manager import list_providers

    choices: list[tuple[str, str]] = []
    if kind == "speech":
        choices.append(("piper", "Piper (local voices)"))
    if kind != "chat":
        choices.append((INHERIT, "Same as chat"))
    default = targets[kind].default_provider
    if default is not None:
        choices.append((DEFAULT, default.name if default.name.startswith("Default") else f"{default.name} (default)"))
    for p in list_providers():
        # A provider with no endpoint for this target isn't a choice; the
        # current binding stays listed so the select can still show it.
        if not can_serve(p.engine, kind) and p.id != selected:
            continue
        choices.append((p.id, f"{p.name} · {p.engine.upper()} @ {p.host}"))
    return choices


def _model_picker(kind: str, current: str | None, client: Any) -> str:
    """The model controls of one target: filter box, a native select grouped
    like the Discord panel's prefix groups, and a details block for a name
    that is not in the catalog. With no catalog it is just the text field."""
    from bananabot.model_cache import model_cache

    typed = (
        '<div class=field><label for="custom-{k}">{label}</label>'
        '<input type=text id="custom-{k}" name=custom_model placeholder="model name" '
        'autocomplete=off autocapitalize=none spellcheck=false></div>'
    )
    try:
        catalog = model_cache.get_cached_available_sync(kind, client)
        groups = model_cache.get_model_groups(kind, client) if catalog else {}
    except Exception:
        catalog, groups = [], {}
    if not catalog:
        return (
            typed.format(k=e(kind), label="Model name")
            + '<p class=hint>No model list yet. Refresh it below, or type a name.</p>'
        )
    marked = False
    seen: set[str] = set()
    parts: list[str] = []
    for group, models in groups.items():
        label = "Loaded" if group.startswith("⭐") else group
        options = []
        for m in models:
            is_current = bool(current) and m == current and not marked
            marked = marked or is_current
            seen.add(m)
            options.append(f'<option value="{e(m)}"{" selected" if is_current else ""}>{e(m)}</option>')
        if options:
            parts.append(f'<optgroup label="{e(label)}">{"".join(options)}</optgroup>')
    if current and current not in seen:
        parts.insert(0, f'<optgroup label="Current"><option value="{e(current)}" selected>{e(current)}</option></optgroup>')
        marked = True
    placeholder = f'<option value=""{"" if marked else " selected"}>Select a model</option>'
    sid = f"model-{e(kind)}"
    return (
        f'<div class=field data-model-filter><label for="filter-{e(kind)}">Filter models</label>'
        f'<input type=search id="filter-{e(kind)}" data-for="{sid}" autocomplete=off autocapitalize=none spellcheck=false></div>'
        f'<div class=field><label for="{sid}">Model</label>'
        f'<select id="{sid}" name=model>{placeholder}{"".join(parts)}</select></div>'
        '<details class=typed><summary>Type a model name</summary>'
        + typed.format(k=e(kind), label="Model name (used instead of the list)")
        + "</details>"
    )


def _voice_controls(session: Session, kind: str, hidden: str) -> str:
    """Speech only: the Piper default voice, or the provider's voice name."""
    from bananabot import audio_state
    from bananabot.model_targets import is_local_speech

    if kind != "speech":
        return ""
    if is_local_speech():
        from bananabot.tools.speech_tools import VOICES

        current = audio_state.get_default_voice()
        options = "".join(
            f'<option value="{e(name)}"{" selected" if name == current else ""}>{e(spec.label)}</option>'
            for name, spec in VOICES.items()
        )
        return _post_form(session, "/models/voice", (
            '<div class=field><label for=default-voice>Default voice</label>'
            f'<select id=default-voice name=voice>{options}</select></div>' + _button("Save voice", "tonal")
        ), cls="inline-form")
    return _post_form(session, "/models/provider_voice", (
        '<div class=field><label for=provider-voice>Provider voice</label>'
        f'<input type=text id=provider-voice name=voice value="{e(audio_state.get_provider_voice())}" maxlength=100 '
        f'placeholder="e.g. alloy, nova (blank for {e(audio_state.DEFAULT_PROVIDER_VOICE)})" '
        'autocomplete=off autocapitalize=none spellcheck=false></div>' + _button("Save voice", "tonal")
    ), cls="inline-form")


def _summary(kind: str, info: Any, local: bool) -> tuple[str, str]:
    """(the model in use, where it runs) for a closed row; the model is "" when none is set."""
    if local:
        from bananabot import audio_state
        from bananabot.tools.speech_tools import VOICES

        voice = audio_state.get_default_voice()
        return (VOICES[voice].label if voice in VOICES else voice), "Piper, local voices"
    return info.model or "", "Same provider as chat" if info.inherited else info.provider.name


def _target_row(session: Session, kind: str, client: Any, opened: bool) -> str:
    """One job of the bot: what serves it, opening to the controls that change it."""
    from bananabot.model_targets import is_local_speech, targets

    label, purpose = _JOBS[kind]
    info = targets.info(kind)
    local = kind == "speech" and is_local_speech()
    model, where = _summary(kind, info, local)
    now = f"<span class=now>{e(model)}</span>" if model else _chip("No model", "error" if kind == "chat" else "")
    summary = (
        f'<summary class=row>{_icon(_KIND_ICONS[kind])}<span class=grow><span class=label>{e(label)}</span>'
        f'<span class=support>{e(purpose)}</span></span>'
        f'<span class=serves>{now}<span class=support>{e(where)}</span></span>{_icon("expand_more")}</summary>'
    )

    hidden = f'<input type=hidden name=kind value="{e(kind)}">'
    selected = _selected_provider(kind)
    options = "".join(
        f'<option value="{e(v)}"{" selected" if v == selected else ""}>{e(text)}</option>'
        for v, text in _provider_choices(kind, selected)
    )
    provider = _post_form(session, "/models/provider", (
        hidden + f'<div class=field><label for="provider-{e(kind)}">Provider</label>'
        f'<select id="provider-{e(kind)}" name=provider>{options}</select></div>'
        + _button("Change provider", "tonal", about=label)
    ), cls="model-form")
    actions = _post_form(session, "/models/test", hidden + _button("Test connection", "outlined", about=label))
    if local:
        choice = _voice_controls(session, kind, hidden)
    else:
        choice = _post_form(session, "/models/select", (
            hidden + _model_picker(kind, info.model, client) + _button("Use this model", "tonal", about=label)
        ), cls="model-form") + _voice_controls(session, kind, hidden)
        actions += _post_form(session, "/models/refresh", hidden + _button("Refresh model list", "text", about=label))
        if kind in ("chat", "image"):  # these can be loaded on the server without being set here
            actions += _post_form(session, "/models/clear", hidden + _button("Unload model", "text", cls="danger", about=label))
        elif targets[kind].binding.model:
            actions += _post_form(session, "/models/clear", hidden + _button("Reset model", "text", about=label))
    return (
        f'<details class=target id="{e(kind)}"{" open" if opened else ""}>{summary}'
        f'<div class=model-grid>{provider}<div>{choice}</div></div><div class=actions>{actions}</div></details>'
    )


def _used_by(provider_id: str) -> str:
    """The jobs a provider serves now, as "Used for chat, images"."""
    from bananabot.model_targets import TARGET_KINDS, is_local_speech, targets

    jobs = [
        _JOBS[kind][0].lower() for kind in TARGET_KINDS
        if not (kind == "speech" and is_local_speech()) and targets.info(kind).provider.id == provider_id
    ]
    return f"Used for {', '.join(jobs)}" if jobs else ""


def _providers_section(session: Session) -> str:
    from bananabot.provider_manager import list_providers

    rows, dialogs = [], []
    for p in list_providers():
        if p.is_builtin:
            controls = ""
        else:
            dialog_id = f"confirm-delete-{p.id}"
            controls = (
                f'<a class="btn text" href="/providers/edit?id={e(p.id)}">Edit</a>'
                + _post_form(
                    session, "/providers/delete",
                    f'<input type=hidden name=id value="{e(p.id)}">{_button("Delete", "text", cls="danger", about=p.name)}',
                    confirm=dialog_id,
                )
            )
            dialogs.append(_confirm_dialog(
                dialog_id, "Delete this provider?",
                f"{p.name} will be removed permanently. This cannot be undone.", "Delete",
            ))
        rows.append(_row(
            p.name,
            f'{e(p.engine)} · {e(p.root_url)} · API key: {"set" if p.api_key else "none"}'
            + (f"<br>{e(used)}" if (used := _used_by(p.id)) else ""),
            controls, icon="cloud", avatar=True,
            tags=f'<span class=tags>{_chip("built-in" if p.is_builtin else "custom", "" if p.is_builtin else "tonal")}</span>',
        ))
    return _card(
        "Providers",
        f'<div class=actions>{_link_button("New provider", "/providers/edit", "filled", icon="add")}</div>'
        + "".join(rows) + "".join(dialogs),
        attrs=" id=providers", icon="hub",
    )


async def models_page(request: web.Request) -> web.Response:
    from bananabot.model_targets import TARGET_KINDS

    session: Session = request[REQ_SESSION]
    client = _client(request)
    rows = []
    for kind in TARGET_KINDS:
        try:
            rows.append(_target_row(session, kind, client, opened=request.query.get("open") == kind))
        except Exception as exc:
            rows.append(_row(_JOBS[kind][0], f"Unavailable: {e(exc)}", icon=_KIND_ICONS[kind]))
    jobs = _card("", "".join(rows), attrs=' aria-label="What each job uses"')
    return _page(session, "Models", jobs + _providers_section(session), current="/models")


def _back(kind: str | None) -> web.HTTPSeeOther:
    """To the page with the row just used still open."""
    return _redirect(f"/models?open={kind}" if kind else "/models")


def _report(request: web.Request, ok: bool, message: str) -> None:
    """Show a result written for Discord, without its markdown and emoji."""
    plain = "".join(c for c in message if c not in "*`\ufe0f" and unicodedata.category(c) != "So")
    _flash(request, "ok" if ok else "error", " ".join(plain.split()))


def _valid_kind(request_data: Any) -> str | None:
    from bananabot.model_targets import TARGET_KINDS

    kind = _field(request_data, "kind")
    return kind if kind in TARGET_KINDS else None


async def models_provider(request: web.Request) -> web.Response:
    from bananabot import audio_state
    from bananabot.model_targets import targets

    data = await request.post()
    kind = _valid_kind(data)
    provider_id = _field(data, "provider")
    if kind is None:
        _flash(request, "error", "Unknown model target.")
    elif provider_id not in {v for v, _ in _provider_choices(kind, _selected_provider(kind))}:
        _flash(request, "error", "Unknown provider for this target.")
    else:
        try:
            if kind == "speech":
                audio_state.set_speech_backend("piper" if provider_id == "piper" else "provider")
            if provider_id == "piper":
                _flash(request, "ok", "Speech now uses Piper (local voices).")
            else:
                ok, message = await targets.assign_provider(kind, provider_id)
                _report(request, ok, message)
        except Exception as exc:
            _flash(request, "error", f"Could not change the provider: {exc}")
    raise _back(kind)


async def models_select(request: web.Request) -> web.Response:
    from bananabot.model_targets import targets

    data = await request.post()
    kind = _valid_kind(data)
    if kind is None:
        _flash(request, "error", "Unknown model target.")
        raise _back(kind)
    # A typed name wins over the list.
    model = _field(data, "custom_model").strip() or _field(data, "model").strip()
    if not model:
        _flash(request, "error", "Choose or type a model name first.")
    else:
        ok, message = await targets.select_model(kind, model, client=_client(request))
        _report(request, ok, message)
    raise _back(kind)


async def models_clear(request: web.Request) -> web.Response:
    from bananabot.model_targets import targets

    data = await request.post()
    kind = _valid_kind(data)
    if kind is None:
        _flash(request, "error", "Unknown model target.")
    else:
        ok, message = await targets.clear_model(kind, client=_client(request))
        _report(request, ok, message)
    raise _back(kind)


async def models_refresh(request: web.Request) -> web.Response:
    from bananabot.model_cache import model_cache

    data = await request.post()
    kind = _valid_kind(data)
    if kind is None:
        _flash(request, "error", "Unknown model target.")
    else:
        try:
            found = await model_cache.get_available_models(kind, _client(request), force_refresh=True)
            _flash(request, "ok", f"{len(found)} model(s) found for {kind}.")
        except Exception as exc:
            _flash(request, "error", f"Could not refresh the catalog: {exc}")
    raise _back(kind)


async def models_test(request: web.Request) -> web.Response:
    from bananabot import model_targets

    data = await request.post()
    kind = _valid_kind(data)
    if kind is None:
        _flash(request, "error", "Unknown model target.")
    else:
        try:
            ok, message = await model_targets.test_target(kind)
            _report(request, ok, message)
        except Exception as exc:
            _flash(request, "error", f"Test failed: {exc}")
    raise _back(kind)


async def models_voice(request: web.Request) -> web.Response:
    from bananabot import audio_state

    data = await request.post()
    try:
        audio_state.set_default_voice(_field(data, "voice"))
        _flash(request, "ok", "Default voice updated.")
    except ValueError as exc:
        _flash(request, "error", str(exc))
    raise _back("speech")


async def models_provider_voice(request: web.Request) -> web.Response:
    from bananabot import audio_state

    data = await request.post()
    audio_state.set_provider_voice(_field(data, "voice")[:100])
    _flash(request, "ok", "Provider voice updated.")
    raise _back("speech")


# Providers --------------------------------------------------------------------

async def providers_page(request: web.Request) -> web.Response:
    raise _redirect("/models#providers")


async def provider_edit(request: web.Request) -> web.Response:
    from bananabot.engines import _ENGINES
    from bananabot.provider_manager import get_provider

    session: Session = request[REQ_SESSION]
    pid = request.query.get("id", "")
    provider = get_provider(pid) if pid else None
    if pid and (provider is None or provider.is_builtin):
        _flash(request, "error", "That provider can't be edited.")
        raise _redirect("/models#providers")
    current_engine = provider.engine if provider else "openai"
    engines = "".join(
        f'<option value="{e(name)}"{" selected" if name == current_engine else ""}>{e(name)}</option>'
        for name in _ENGINES
    )
    if provider:
        id_input = (
            f'<div class=field><span class=label>ID</span><input type=hidden name=id value="{e(provider.id)}">'
            f"<code>{e(provider.id)}</code></div>"
        )
    else:
        id_input = _text_input(
            "id", "ID", hint="Letters, digits, - and _ only.",
            extra='required maxlength=64 pattern="[A-Za-z0-9_\\-]+" autocapitalize=none spellcheck=false',
        )
    # The stored key is never put back into the page: blank keeps it.
    key_hint = "A key is saved. Leave blank to keep it." if provider and provider.api_key else "No key saved."
    clear_box = (
        '<label><input type=checkbox name=clear_api_key value=1> remove the saved key</label>'
        if provider and provider.api_key
        else ""
    )
    form = (
        id_input
        + _text_input("name", "Name", provider.name if provider else "", extra="required maxlength=80")
        + _text_input("icon", "Icon", provider.icon if provider else "🔌", hint="An emoji shown next to the name on Discord.", extra="maxlength=16")
        + f'<div class=field><label for=f-engine>Engine</label><select id=f-engine name=engine>{engines}</select></div>'
        + _text_input(
            "host", "Address", provider.root_url if provider else "",
            extra='required maxlength=300 placeholder="http://host:1234" inputmode=url autocapitalize=none spellcheck=false',
        )
        + _text_input(
            "default_model", "Default model", (provider.default_model or "") if provider else "",
            hint="Optional. The chat model used when Chat is pointed at this provider.",
            extra="maxlength=200 autocomplete=off autocapitalize=none spellcheck=false",
        )
        # Write-only: a plain password field (so password managers see it) that
        # is never filled in from the stored key.
        + _text_input(
            "api_key", "API key (write-only)", hint=key_hint, type="password",
            extra="autocomplete=new-password",
        )
        + clear_box
        + f'<div class=actions>{_button("Save", "filled")}<a class="btn text" href="/models#providers">Cancel</a></div>'
    )
    content = _card("", _post_form(session, "/providers/save", form))  # titled by the page
    if provider:
        content += _post_form(
            session, "/providers/delete",
            f'<input type=hidden name=id value="{e(provider.id)}">{_button("Delete this provider", "outlined", cls="danger")}',
            confirm="confirm-delete",
        )
        content += _confirm_dialog(
            "confirm-delete", "Delete this provider?",
            f"{provider.name} will be removed permanently. This cannot be undone.", "Delete",
        )
    return _page(session, "Edit provider" if provider else "New provider", content, current="/models")


async def provider_save(request: web.Request) -> web.Response:
    from bananabot.engines import _ENGINES
    from bananabot.model_targets import targets
    from bananabot.provider_manager import get_provider, save_custom_provider

    data = await request.post()
    slug = _field(data, "id").strip()
    existing = get_provider(slug) if slug else None
    if existing is not None and existing.is_builtin:
        _flash(request, "error", f"'{slug}' is a built-in provider.")
        raise _redirect("/models")
    engine = _field(data, "engine").strip().lower()
    if engine not in _ENGINES:
        engine = "openai"
    api_key = _field(data, "api_key").strip()
    if not api_key and existing is not None and not _field(data, "clear_api_key"):
        api_key = existing.api_key
    # An absent field keeps the stored default model; a blank one clears it.
    default_model = _field(data, "default_model").strip() if "default_model" in data else (
        existing.default_model if existing else None
    )
    # Save first; nothing is ever deleted here, so a failed save leaves the
    # previous provider exactly as it was.
    try:
        saved = save_custom_provider(
            id=slug, name=_field(data, "name"), engine=engine, host=_field(data, "host"),
            api_key=api_key, icon=_field(data, "icon"), default_model=default_model or None,
        )
    except Exception as exc:
        _flash(request, "error", f"Could not save the provider: {exc}")
        raise _redirect("/models")
    try:
        # Targets already on this provider pick up the edit, as in the Discord panel.
        await targets.on_provider_saved(saved.id)
    except Exception as exc:
        _flash(request, "error", f"Saved provider {saved.name}, but applying it failed: {exc}")
    else:
        _flash(request, "ok", f"Saved provider {saved.name}.")
    raise _redirect("/models")


async def provider_delete(request: web.Request) -> web.Response:
    from bananabot.model_targets import targets
    from bananabot.provider_manager import delete_custom_provider

    data = await request.post()
    pid = _field(data, "id")
    try:
        delete_custom_provider(pid)
        await targets.on_provider_deleted(pid)
        _flash(request, "ok", "Provider deleted.")
    except Exception as exc:
        _flash(request, "error", str(exc))
    raise _redirect("/models")


ROUTES = [
    web.get("/models", models_page),
    web.post("/models/select", models_select),
    web.post("/models/clear", models_clear),
    web.post("/models/refresh", models_refresh),
    web.post("/models/provider", models_provider),
    web.post("/models/test", models_test),
    web.post("/models/voice", models_voice),
    web.post("/models/provider_voice", models_provider_voice),
    web.get("/providers", providers_page),
    web.get("/providers/edit", provider_edit),
    web.post("/providers/save", provider_save),
    web.post("/providers/delete", provider_delete),
]
