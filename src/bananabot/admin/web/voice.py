"""voice.py — the Voice page: how the bot sounds, voice messages and voice calls."""
from __future__ import annotations

from typing import Any

from aiohttp import web

from bananabot.admin import registry
from bananabot.admin.web.auth import APP_HOST, REQ_SESSION, Session, _draft, _flash
from bananabot.admin.web.layout import (
    Draft, _button, _card, _field, _link_button, _page, _post_form, _redirect, _reset_form, _row, _settings_form,
    _switch_row, e,
)


def _voice_row(session: Session) -> str:
    """The voice it speaks with: a Piper voice, or the provider's name for one."""
    from bananabot import audio_state
    from bananabot.model_targets import is_local_speech

    if is_local_speech():
        from bananabot.tools.speech_tools import VOICES

        current = audio_state.get_default_voice()
        options = "".join(
            f'<option value="{e(name)}"{" selected" if name == current else ""}>{e(spec.label)}</option>'
            for name, spec in VOICES.items()
        )
        return _row(
            "Voice", "Used unless someone asks for another one.",
            _post_form(session, "/voice/voice", (
                f'<select id=default-voice name=voice>{options}</select>' + _button("Save", "tonal", about="Voice")
            )), icon="record_voice_over", label_for="default-voice",
        )
    return _row(
        "Voice", f"A name your speech provider knows, such as alloy or nova. Blank means {e(audio_state.DEFAULT_PROVIDER_VOICE)}.",
        _post_form(session, "/voice/provider_voice", (
            f'<input type=text id=provider-voice name=voice value="{e(audio_state.get_provider_voice())}" maxlength=100 '
            'autocomplete=off autocapitalize=none spellcheck=false>' + _button("Save", "tonal", about="Voice")
        )), icon="record_voice_over", label_for="provider-voice",
    )


def _engine_row(kind: str, label: str) -> str:
    from bananabot.model_targets import is_local_speech, targets

    info = targets.info(kind)
    if kind == "speech" and is_local_speech():
        now = "Piper, local voices"
    else:
        now = f"{info.model or 'No model chosen'} · {info.provider.name}"
    return _row(label, e(now), _link_button("Change", f"/models?open={kind}"), icon="psychology")


def _persona_row(session: Session) -> str:
    from bananabot import persona_manager as pm

    current = pm.get_voice_persona_id()
    options = f'<option value=""{"" if current else " selected"}>Same as in chat</option>' + "".join(
        f'<option value="{e(p.id)}"{" selected" if p.id == current else ""}>{e(p.name)}</option>' for p in pm.list_personas()
    )
    return _row(
        "Persona in calls", "Who the bot is when it talks in a call.",
        _post_form(session, "/voice/persona", (
            f"<select id=voice-persona name=id>{options}</select>" + _button("Save", "tonal", about="Persona in calls")
        )), icon="theater_comedy", label_for="voice-persona",
    )


def _switches(session: Session, keys: tuple[str, ...], platforms: list[Any]) -> str:
    return "".join(
        _switch_row(session, sw, "audio", return_to="/voice", platforms=platforms)
        for sw in registry.switches("audio") if sw.key in keys
    )


def _settings(session: Session, name: str, keys: tuple[str, ...], draft: Draft) -> str:
    return _settings_form(session, name, keys, return_to="/voice", draft=draft)


async def voice_page(request: web.Request) -> web.Response:
    session: Session = request[REQ_SESSION]
    platforms, draft = request.app[APP_HOST].platforms(), _draft(request)
    return _page(session, "Voice", "".join([
        '<p class="support page-note">Changes apply at once.</p>',
        _card("Speaking and listening", (
            _voice_row(session) + _engine_row("speech", "Speaks with") + _engine_row("transcription", "Listens with")
        )),
        _card("Voice messages", (
            _switches(session, registry.VOICE_MESSAGE_SWITCH_KEYS, platforms)
            + _settings(session, "Voice messages", registry.VOICE_MESSAGE_SETTING_KEYS, draft)
        ), icon="mic"),
        _card("Voice calls", (
            _persona_row(session) + _row(
                "Tools in calls", "Fewer tools make spoken answers faster.",
                _link_button("Choose", "/tools"), icon="build",
            )
            + _switches(session, registry.VOICE_CALL_SWITCH_KEYS, platforms)
            + _settings(session, "Voice calls", registry.VOICE_CALL_SETTING_KEYS, draft)
        ), icon="call"),
        _reset_form(session, return_to="/voice"),
    ]), current="/voice")


async def voice_post(request: web.Request) -> web.Response:
    from bananabot import audio_state

    try:
        audio_state.set_default_voice(_field(await request.post(), "voice"))
        _flash(request, "ok", "Voice saved.")
    except ValueError as exc:
        _flash(request, "error", str(exc))
    raise _redirect("/voice")


async def provider_voice_post(request: web.Request) -> web.Response:
    from bananabot import audio_state

    audio_state.set_provider_voice(_field(await request.post(), "voice")[:100])
    _flash(request, "ok", "Voice saved.")
    raise _redirect("/voice")


async def persona_post(request: web.Request) -> web.Response:
    from bananabot import persona_manager as pm

    try:
        pm.set_voice_persona(_field(await request.post(), "id") or None)
        _flash(request, "ok", "Persona in calls saved.")
    except ValueError as exc:
        _flash(request, "error", str(exc))
    raise _redirect("/voice")


ROUTES = [
    web.get("/voice", voice_page),
    web.post("/voice/voice", voice_post),
    web.post("/voice/provider_voice", provider_voice_post),
    web.post("/voice/persona", persona_post),
]
