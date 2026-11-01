"""
Tests for audio: decoding, effects, tunes, Opus packets, transcription via
the Transcription provider, the attachment pipeline, and the audio tools.
"""
from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import av
import discord
import numpy as np
import openai
import pytest

from bananabot import attachments, audio
from bananabot.config import config
from bananabot.context import named_blob
from bananabot.router_state import is_target_inherited, switch_provider
from bananabot.tools import audio_tools


@pytest.fixture(autouse=True)
def fresh_transcripts():
    audio.clear_transcript_cache()
    yield
    audio.clear_transcript_cache()


def _tone(seconds: float = 1.0, rate: int = 48_000) -> bytes:
    t = np.arange(int(seconds * rate), dtype=np.float32) / rate
    return audio.encode_mp3((0.3 * np.sin(2 * np.pi * 440 * t)).reshape(1, -1), rate)


class _FakeAttachment:
    def __init__(self, filename: str, content_type: str | None, id: int = 123456789012345678) -> None:
        self.filename = filename
        self.content_type = content_type
        self.size = 0
        self.url = "http://unused"
        self.id = id


# ── Decoding & encoding ───────────────────────────────────────────────────────


def test_decode_stops_at_the_cap() -> None:
    decoded = audio.decode(_tone(3.0), max_seconds=1.0)
    assert decoded.truncated is True
    assert decoded.seconds == pytest.approx(1.0)


def test_decode_without_audio_says_so() -> None:
    with pytest.raises(audio.AudioError):
        audio.decode(b"definitely not audio")
    assert audio.has_audio_stream(b"junk") is False
    assert audio.has_audio_stream(_tone()) is True


def test_opus_packets_are_20ms_stereo_frames() -> None:
    packets, truncated = audio.opus_packets(_tone(1.0))
    assert truncated is False
    decoder = av.CodecContext.create("libopus", "r")
    sizes = {f.samples for p in packets for f in decoder.decode(av.Packet(p))}
    assert sizes == {audio.OPUS_FRAME_SAMPLES}


# ── Effects ───────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("name", list(audio.EFFECTS))
def test_every_effect_renders(name: str) -> None:
    mp3, seconds = audio.apply_effects(_tone(0.5), [name])
    assert mp3 and seconds > 0
    assert audio.decode(mp3).seconds > 0


def test_effect_parsing() -> None:
    assert audio.parse_effects("Nightcore + reverb, 8-bit") == ["nightcore", "reverb", "8bit"]
    with pytest.raises(audio.AudioError, match="unknown"):
        audio.parse_effects("nightcore, kazoo")
    with pytest.raises(audio.AudioError):
        audio.parse_effects("")


def test_effect_window() -> None:
    _, seconds = audio.apply_effects(_tone(3.0), ["fast"], start=1.0, end=2.5)
    assert seconds == pytest.approx(1.0, abs=0.1)  # 1.5s at 1.5x speed
    with pytest.raises(audio.AudioError):
        audio.apply_effects(_tone(1.0), ["fast"], start=2.0)


# ── Tunes ─────────────────────────────────────────────────────────────────────


def test_tune_notation() -> None:
    parsed = audio.parse_tune("A4/4 R/8 C4+E4+G4/2 F#5/8. Bb3", tempo=120)
    assert parsed[0][0] == [pytest.approx(440.0)]
    assert parsed[1] == ([], pytest.approx(0.25))
    assert len(parsed[2][0]) == 3
    assert parsed[3][1] == pytest.approx(0.375)
    assert parsed[4][1] == pytest.approx(0.5)  # default quarter


def test_tune_rejects_nonsense() -> None:
    with pytest.raises(audio.AudioError):
        audio.parse_tune("H4", 120)
    with pytest.raises(audio.AudioError):
        audio.render_tune("C1/1 " * 200, 30, "square")  # far over the length cap


def test_tool_instrument_schema_matches_synth() -> None:
    assert set(audio_tools.InstrumentName.__args__) == set(audio.INSTRUMENTS)


# ── Transcription via the provider ────────────────────────────────────────────


def _client(create: AsyncMock) -> MagicMock:
    client = MagicMock()
    client.audio.transcriptions.create = create
    return client


@pytest.mark.asyncio
async def test_transcribe_reads_verbose_segments() -> None:
    response = SimpleNamespace(
        text="bonjour tout le monde",
        language="french",
        segments=[{"start": 0.0, "end": 1.0, "text": " bonjour"}, {"start": 1.0, "end": 2.0, "text": "tout le monde "}],
    )
    create = AsyncMock(return_value=response)
    with patch.object(audio, "_get_transcription_client", return_value=_client(create)):
        transcript = await audio.transcribe(_tone(2.0))
    kwargs = create.call_args.kwargs
    assert kwargs["model"] == config.transcription_model
    assert kwargs["response_format"] == "verbose_json"
    assert transcript.text == "bonjour tout le monde"
    assert transcript.timestamped() == "[0:00] bonjour\n[0:01] tout le monde"
    assert "language: french" in transcript.header()


@pytest.mark.asyncio
async def test_transcribe_falls_back_to_plain_json() -> None:
    bad = openai.BadRequestError("no verbose", response=MagicMock(status_code=400), body=None)
    create = AsyncMock(side_effect=[bad, SimpleNamespace(text="hello")])
    with patch.object(audio, "_get_transcription_client", return_value=_client(create)):
        transcript = await audio.transcribe(_tone(1.0), language="en")
    assert create.call_args.kwargs["response_format"] == "json"
    assert create.call_args.kwargs["language"] == "en"
    assert transcript.text == "hello"


@pytest.mark.asyncio
async def test_transcribe_failure_is_an_audio_error() -> None:
    create = AsyncMock(side_effect=ConnectionError("refused"))
    with patch.object(audio, "_get_transcription_client", return_value=_client(create)):
        with pytest.raises(audio.AudioError, match="could not be reached"):
            await audio.transcribe(_tone(1.0))


@pytest.mark.asyncio
async def test_transcription_target_dedicated_and_inherit() -> None:
    assert is_target_inherited("transcription") is True
    with patch("bananabot.router_state.save_dict"), \
         patch("bananabot.router_state.save_persisted_model"), \
         patch("bananabot.audio.reset_transcription_client") as mock_reset:
        success, msg = await switch_provider(
            None,
            target="transcription",
            engine_name="openai",
            host="http://whisper-box:8000",
            api_key="stt-key",
            model="Systran/faster-whisper-small",
        )
        assert success is True
        assert config.transcription.host == "whisper-box:8000"
        assert config.transcription_model == "Systran/faster-whisper-small"
        assert is_target_inherited("transcription") is False
        assert mock_reset.called

        success, msg = await switch_provider(None, target="transcription", inherit=True)
        assert success is True
        assert config.transcription == config.chat
    config.transcription_model = "whisper-1"


# ── Attachment pipeline ───────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "filename, content_type",
    [("voice-message.ogg", "audio/ogg"), ("song.mp3", None), ("memo.m4a", "application/octet-stream")],
)
def test_audio_dispatch(filename, content_type) -> None:
    assert attachments._handler_for(_FakeAttachment(filename, content_type)) is attachments._handle_audio


def test_scrollback_audio_is_named_as_audio() -> None:
    blob = named_blob(_FakeAttachment("voice-message.ogg", "audio/ogg"))
    assert blob.kind == "AUDIO"


@pytest.mark.asyncio
async def test_voice_message_becomes_a_transcript(monkeypatch) -> None:
    monkeypatch.setattr(attachments, "_download", lambda a: asyncio.sleep(0, result=_tone(1.0)))
    transcript = audio.Transcript("fr", 1.0, False, [audio.Segment(0, 1, "salut")])
    with patch("bananabot.audio.transcribe", AsyncMock(return_value=transcript)):
        blobs = await attachments.process_attachment(_FakeAttachment("voice-message.ogg", "audio/ogg"))
    assert [b.kind for b in blobs] == ["AUDIO_TEXT"]
    assert "salut" in blobs[0].text and "language: fr" in blobs[0].text


@pytest.mark.asyncio
async def test_transcription_can_be_turned_off(monkeypatch) -> None:
    monkeypatch.setattr(attachments, "_download", lambda a: asyncio.sleep(0, result=_tone(1.0)))
    transcribe = AsyncMock()
    with patch("bananabot.audio_state.is_transcription_enabled", return_value=False), \
         patch("bananabot.audio.transcribe", transcribe):
        blobs = await attachments.process_attachment(_FakeAttachment("voice-message.ogg", "audio/ogg"))
    assert not transcribe.called
    assert blobs[0].kind == "AUDIO" and "turned off" in blobs[0].text


@pytest.mark.asyncio
async def test_unreachable_transcription_is_reported(monkeypatch) -> None:
    monkeypatch.setattr(attachments, "_download", lambda a: asyncio.sleep(0, result=_tone(1.0)))
    with patch("bananabot.audio.transcribe", AsyncMock(side_effect=audio.AudioError("service down"))):
        blobs = await attachments.process_attachment(_FakeAttachment("voice-message.ogg", "audio/ogg"))
    assert blobs[0].kind == "AUDIO" and "service down" in blobs[0].text


# ── Tools ─────────────────────────────────────────────────────────────────────


@pytest.fixture
def collecting():
    audio_tools.start_collecting()
    yield
    audio_tools.take_pending()


def _found(filename: str = "voice-message.ogg", content_type: str = "audio/ogg"):
    from bananabot.tools.attachment_lookup import Found

    return Found(_FakeAttachment(filename, content_type), SimpleNamespace(author=SimpleNamespace(display_name="Alice")))


@pytest.mark.asyncio
async def test_edit_audio_attaches_an_mp3(collecting) -> None:
    with patch.object(audio_tools, "_find_clip", AsyncMock(return_value=(_found(), _tone(1.0)))), \
         patch.object(audio_tools, "destination_upload_limit", return_value=10 * 1024 * 1024):
        result = await audio_tools.edit_audio("123456789012345678", "nightcore, echo")
    assert "attached" in result
    [clip] = audio_tools.take_pending()
    assert clip.filename == "voice-message_nightcore_echo.mp3"


@pytest.mark.asyncio
async def test_edit_audio_unknown_effect(collecting) -> None:
    with patch.object(audio_tools, "_find_clip", AsyncMock(return_value=(_found(), _tone(1.0)))):
        result = await audio_tools.edit_audio("1", "kazoo")
    assert result.startswith("Error") and audio_tools.take_pending() == []


@pytest.mark.asyncio
async def test_compose_tune_attaches(collecting) -> None:
    result = await audio_tools.compose_tune("C4/8 E4/8 G4/4", tempo=140, instrument="pluck")
    assert "attached" in result
    assert audio_tools.take_pending()[0].filename == "tune.mp3"


@pytest.mark.asyncio
async def test_transcribe_audio_tool_tags_the_result() -> None:
    transcript = audio.Transcript("en", 2.0, False, [audio.Segment(0, 1, "hi"), audio.Segment(1, 2, "there")])
    with patch.object(audio_tools, "_find_clip", AsyncMock(return_value=(_found(), b"x"))), \
         patch.object(audio_tools, "transcribe_cached", AsyncMock(return_value=transcript)):
        result = await audio_tools.transcribe_audio("123456789012345678")
    assert result.startswith("<AUDIO_TEXT")
    assert "[0:00] hi\n[0:01] there" in result and "Alice" in result


# ── Voice player ──────────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_voice_queue_plays_in_order() -> None:
    from bananabot import voice_player

    played = []

    vc = MagicMock()
    vc.guild = SimpleNamespace(id=42, name="g")
    vc.channel = SimpleNamespace(mention="#vc")
    vc.is_connected.return_value = True
    vc.is_playing.side_effect = lambda: bool(played) and played[-1][1] is None
    vc.play.side_effect = lambda source, after: played.append([source, None, after])

    first = await voice_player.enqueue(vc, "one", _tone(0.2))
    second = await voice_player.enqueue(vc, "two", _tone(0.2))
    assert first.startswith("Playing one") and second.startswith("Queued two")
    assert voice_player.describe_queue(vc.guild).splitlines()[0].startswith("▶️ one")

    source = played[0][0]
    assert source.is_opus() and source.read()
    played[0][1] = "done"
    played[0][2](None)  # discord.py's after-callback
    await asyncio.sleep(0)
    assert len(played) == 2
    assert voice_player.player_for(vc.guild).current.label == "two"
    voice_player._players.clear()


# ── Transcript cache ──────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_one_clip_is_transcribed_once() -> None:
    transcript = audio.Transcript("fr", 1.0, False, [audio.Segment(0, 1, "salut")])
    mock = AsyncMock(return_value=transcript)
    with patch.object(audio, "transcribe", mock):
        assert await audio.transcribe_cached("42", b"x") is transcript
        assert await audio.transcribe_cached("42", b"x") is transcript
        await audio.transcribe_cached("42", b"x", "en")  # another language is another transcript
    assert mock.await_count == 2


# ── Speech: provider backend ──────────────────────────────────────────────────


def _wav(seconds: float = 0.5, rate: int = 22_050) -> bytes:
    import io
    import wave

    t = np.arange(int(seconds * rate)) / rate
    pcm = (0.3 * np.sin(2 * np.pi * 220 * t) * 32767).astype("<i2").tobytes()
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(pcm)
    return buf.getvalue()


@pytest.mark.asyncio
async def test_provider_speech_request_shape() -> None:
    client = MagicMock()
    client.audio.speech.create = AsyncMock(return_value=SimpleNamespace(content=b"RIFF..."))
    with patch.object(audio, "_get_speech_client", return_value=client):
        assert await audio.synthesize_with_provider("hi", "nova", speed=1.5) == b"RIFF..."
    kwargs = client.audio.speech.create.call_args.kwargs
    assert kwargs == {
        "model": config.speech_model, "voice": "nova", "input": "hi",
        "response_format": "wav", "speed": 1.5,
    }


@pytest.mark.asyncio
async def test_provider_backend_speaks_with_effect_voices() -> None:
    import io
    import wave

    from bananabot.tools import speech_tools

    provider = AsyncMock(return_value=_wav())
    with patch("bananabot.audio_state.get_speech_backend", return_value="provider"), \
         patch("bananabot.audio_state.get_provider_voice", return_value="alloy"), \
         patch("bananabot.audio.synthesize_with_provider", provider):
        data = await speech_tools.synthesize_speech("salut", "chipmunk")
    # Chipmunk is pitch 1.6: asked 1/1.6 as fast, then played back 1.6x.
    assert provider.call_args.kwargs["speed"] == pytest.approx(1 / 1.6)
    with wave.open(io.BytesIO(data)) as w:
        assert w.getframerate() == int(24_000 * 1.6)


@pytest.mark.asyncio
async def test_provider_failure_falls_back_to_piper() -> None:
    from bananabot.tools import speech_tools

    with patch("bananabot.audio_state.get_speech_backend", return_value="provider"), \
         patch("bananabot.audio.synthesize_with_provider", AsyncMock(side_effect=audio.AudioError("down"))), \
         patch.object(speech_tools, "_synthesize_sync", return_value=b"piper") as piper:
        assert await speech_tools.synthesize_speech("salut") == b"piper"
    assert piper.called


def test_default_voice_is_the_admins() -> None:
    from bananabot.tools.speech_tools import VOICES, resolve_voice

    with patch("bananabot.audio_state.get_default_voice", return_value="ryan"):
        assert resolve_voice(None) is VOICES["ryan"]
        assert resolve_voice("siwis") is VOICES["siwis"]


@pytest.mark.asyncio
async def test_speech_target_dedicated_and_reset() -> None:
    from bananabot.router_state import reset_provider

    with patch("bananabot.router_state.save_dict"), \
         patch("bananabot.router_state.save_persisted_model"), \
         patch("bananabot.audio.reset_speech_client") as mock_reset:
        success, _ = await switch_provider(
            None, target="speech", engine_name="openai", host="http://kokoro:8880", model="kokoro",
        )
        assert success and config.speech.host == "kokoro:8880" and config.speech_model == "kokoro"
        assert is_target_inherited("speech") is False and mock_reset.called

        success, _ = await reset_provider(None, "speech")
        assert success and config.speech == config.chat
        assert config.speech_model == "tts-1"


# ── Speakable text ────────────────────────────────────────────────────────────


def test_speakable_strips_markup() -> None:
    reply = (
        "## Answer\n**Yes**, see [the docs](https://x.y) or https://example.com\n"
        "```py\nprint(1)\n```\nuse `pip` <@123> <:banana:456>"
    )
    text = audio.speakable(reply, 1000)
    assert text == "Answer\nYes, see the docs or\n(code omitted)\nuse pip"
    assert audio.speakable("word " * 400, 50).endswith("…")


@pytest.mark.asyncio
async def test_spoken_reply_skips_the_footer() -> None:
    from bananabot import generation
    from bananabot.helpers import FOOTER_DELIMITER

    synth = AsyncMock(return_value=b"wav")
    with patch("bananabot.tools.speech_tools.synthesize_speech", synth):
        assert await generation._spoken_reply(f"Bonjour !\n-# {FOOTER_DELIMITER}model x") == b"wav"
        assert await generation._spoken_reply("```\ncode\n```") == b"wav"
    assert synth.call_args_list[0].args[0] == "Bonjour !"


# ── Admin panel ───────────────────────────────────────────────────────────────


def _buttons(container):
    return [
        child for row in container.children if isinstance(row, discord.ui.ActionRow)
        for child in row.children
    ]


def test_audio_tab_has_every_control() -> None:
    from bananabot.admin_panel import (
        _AudioProviderButton,
        _AudioTestButton,
        _DefaultVoiceSelect,
        _LeaveVoiceButton,
        _SettingsButton,
        _ToggleButton,
        _build_container,
    )

    container = _build_container(active_tab="audio")
    items = _buttons(container)
    toggles = {b.setting for b in items if isinstance(b, _ToggleButton)}
    assert toggles == {"transcription", "auto_transcribe", "speech_backend", "voice_replies"}
    assert {b.target for b in items if isinstance(b, _AudioTestButton)} == {"transcription", "speech"}
    assert {b.target for b in items if isinstance(b, _AudioProviderButton)} == {"transcription", "speech"}
    assert any(isinstance(b, _DefaultVoiceSelect) for b in items)
    assert any(isinstance(b, _LeaveVoiceButton) and b.disabled for b in items)
    settings = next(b for b in items if isinstance(b, _SettingsButton))
    assert set(settings.keys) == {
        "max_transcription_seconds", "max_voice_playback_seconds",
        "voice_volume_percent", "voice_idle_disconnect_seconds",
    }


def test_providers_tab_offers_both_audio_targets() -> None:
    from bananabot.admin_panel import _TargetSelectButton, _build_container

    container = _build_container(active_tab="providers", selected_target="speech")
    targets = {b.target for b in _buttons(container) if isinstance(b, _TargetSelectButton)}
    assert {"transcription", "speech"} <= targets
    texts = "\n".join(i.content for i in container.children if isinstance(i, discord.ui.TextDisplay))
    assert "🗣️ Text-to-Speech" in texts


@pytest.mark.asyncio
async def test_provider_button_jumps_to_the_target() -> None:
    from bananabot.admin_panel import AdminPanelView, _AudioProviderButton

    view = AdminPanelView(admin_id=1, initial_tab="audio")
    view.refresh = AsyncMock()
    button = _AudioProviderButton("speech")
    button._view = view
    await button.callback(MagicMock())
    assert view.active_tab == "providers" and view.selected_target == "speech"


def test_audio_settings_clear_to_code_defaults() -> None:
    from bananabot import runtime_settings

    with patch("bananabot.runtime_settings.save_dict"), \
         patch("bananabot.runtime_settings.load_dict", return_value={}):
        assert runtime_settings.set_setting("voice_volume_percent", "150") == ""
        assert config.voice_volume_percent == 150
        assert runtime_settings.set_setting("voice_volume_percent", "300")  # out of range
        runtime_settings.clear_setting("voice_volume_percent")
    assert config.voice_volume_percent == 100


# ── Commands ──────────────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_audio_commands_and_menus_serialize() -> None:
    from discord.ext import commands

    bot = commands.Bot(command_prefix="!", intents=discord.Intents.default())
    for cog in ("bananabot.cogs.audio", "bananabot.cogs.voice"):
        await bot.load_extension(cog)
    payloads = [c.to_dict(bot.tree) for c in bot.tree.get_commands()]
    payloads += [c.to_dict(bot.tree) for c in bot.tree.get_commands(type=discord.AppCommandType.message)]
    names = {p["name"] for p in payloads}
    assert {"audio", "voice", "Transcribe audio", "Read aloud"} <= names
    audio_group = next(p for p in payloads if p["name"] == "audio")
    assert {o["name"] for o in audio_group["options"]} == {"transcribe", "effects", "tune"}


@pytest.mark.asyncio
async def test_effects_autocomplete_extends_a_chain() -> None:
    from bananabot.cogs.audio import _effects_autocomplete

    choices = await _effects_autocomplete(MagicMock(), "nightcore, rev")
    assert {c.value for c in choices} == {"nightcore, reverb", "nightcore, reverse"}


@pytest.mark.asyncio
async def test_gateway_routing_error_explains_itself() -> None:
    error = openai.BadRequestError(
        "Error code: 400 - Invalid speech model: aztek/x. Use format: provider/model",
        response=MagicMock(status_code=400), body=None,
    )
    client = MagicMock()
    client.audio.speech.create = AsyncMock(side_effect=error)
    with patch.object(audio, "_get_speech_client", return_value=client):
        with pytest.raises(audio.AudioError, match="AUDIO_REMOTE_PROVIDER_NODES"):
            await audio.synthesize_with_provider("hi", "alloy")


@pytest.mark.asyncio
async def test_a_501_on_verbose_json_falls_back_once_and_is_remembered() -> None:
    refusal = openai.InternalServerError(
        "verbose_json reports the language", response=MagicMock(status_code=501), body=None,
    )
    refusal.status_code = 501
    create = AsyncMock(side_effect=[refusal, SimpleNamespace(text="one"), SimpleNamespace(text="two")])
    audio.reset_transcription_client()
    with patch.object(audio, "_get_transcription_client", return_value=_client(create)):
        assert (await audio.transcribe(_tone(1.0))).text == "one"
        assert (await audio.transcribe(_tone(1.0))).text == "two"
    formats = [c.kwargs["response_format"] for c in create.call_args_list]
    assert formats == ["verbose_json", "json", "json"]
    audio.reset_transcription_client()


@pytest.mark.asyncio
async def test_a_real_server_error_is_not_retried() -> None:
    boom = openai.InternalServerError("boom", response=MagicMock(status_code=500), body=None)
    boom.status_code = 500
    create = AsyncMock(side_effect=boom)
    audio.reset_transcription_client()
    with patch.object(audio, "_get_transcription_client", return_value=_client(create)):
        with pytest.raises(audio.AudioError, match="failed"):
            await audio.transcribe(_tone(1.0))
    assert create.await_count == 1
