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
async def test_transcription_target_dedicated_and_inherit(fresh_targets) -> None:
    from bananabot.provider_manager import delete_custom_provider, save_custom_provider

    assert fresh_targets["transcription"].inherited is True
    save_custom_provider("whisper_box", "Whisper", "openai", "http://whisper-box:8000", api_key="stt-key")
    try:
        with patch("bananabot.audio.reset_transcription_client") as mock_reset:
            success, msg = await fresh_targets.assign_provider("transcription", "whisper_box")
            assert success is True
            success, msg = await fresh_targets.select_model("transcription", "Systran/faster-whisper-small")
            assert success is True
            assert config.transcription.host == "whisper-box:8000"
            assert config.transcription_model == "Systran/faster-whisper-small"
            assert fresh_targets["transcription"].inherited is False
            assert mock_reset.called

            success, msg = await fresh_targets.assign_provider("transcription", "inherit")
            assert success is True
            assert config.transcription == config.chat
            assert config.transcription_model == "whisper-1"
    finally:
        delete_custom_provider("whisper_box")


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


def _found(filename: str = "voice-message.ogg", content_type: str = "audio/ogg"):
    from bananabot.tools.attachment_lookup import Found

    return Found(_FakeAttachment(filename, content_type), SimpleNamespace(author=SimpleNamespace(display_name="Alice")))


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


@pytest.mark.asyncio
async def test_robot_voices_skip_the_provider() -> None:
    from bananabot.tools import speech_tools

    provider = AsyncMock(return_value=_wav())
    with patch("bananabot.audio_state.get_speech_backend", return_value="provider"), \
         patch("bananabot.audio.synthesize_with_provider", provider), \
         patch.object(speech_tools, "_synthesize_sync", return_value=b"piper"):
        assert await speech_tools.synthesize_speech("salut", "bonzi_tom") == b"piper"
    provider.assert_not_called()


def test_default_voice_is_the_admins() -> None:
    from bananabot.tools.speech_tools import VOICES, resolve_voice

    with patch("bananabot.audio_state.get_default_voice", return_value="ryan"):
        assert resolve_voice(None) is VOICES["ryan"]
        assert resolve_voice("siwis") is VOICES["siwis"]


@pytest.mark.asyncio
async def test_speech_target_dedicated_and_reset(fresh_targets) -> None:
    from bananabot.provider_manager import delete_custom_provider, save_custom_provider

    save_custom_provider("kokoro_box", "Kokoro", "openai", "http://kokoro:8880")
    try:
        with patch("bananabot.audio.reset_speech_client") as mock_reset:
            success, _ = await fresh_targets.assign_provider("speech", "kokoro_box")
            assert success
            success, _ = await fresh_targets.select_model("speech", "kokoro")
            assert success and config.speech.host == "kokoro:8880" and config.speech_model == "kokoro"
            assert fresh_targets["speech"].inherited is False and mock_reset.called

            success, _ = await fresh_targets.reset("speech")
            assert success and config.speech == config.chat
            assert config.speech_model == "tts-1"
    finally:
        delete_custom_provider("kokoro_box")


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


def test_providers_tab_offers_both_audio_targets() -> None:
    from bananabot.admin_panel import _TargetSelectButton, _build_container

    container = _build_container(active_tab="providers", selected_target="speech")
    targets = {b.target for b in _buttons(container) if isinstance(b, _TargetSelectButton)}
    assert {"transcription", "speech"} <= targets
    texts = "\n".join(i.content for i in container.children if isinstance(i, discord.ui.TextDisplay))
    assert "🗣️ Text-to-Speech" in texts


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


# ── Voice receive ─────────────────────────────────────────────────────────────


def _opus_frame() -> bytes:
    """One real 20 ms Opus frame of a tone, as a Discord client would send."""
    codec = av.CodecContext.create("libopus", "w")
    codec.sample_rate, codec.layout, codec.format = 48_000, "stereo", av.AudioFormat("flt")
    codec.bit_rate = 64_000
    codec.open()
    t = np.arange(960 * 6) / 48_000
    tone = np.repeat((0.3 * np.sin(2 * np.pi * 440 * t)).astype(np.float32), 2).reshape(1, -1)
    packets = []
    for i in range(6):
        frame = av.AudioFrame.from_ndarray(tone[:, i * 1920:(i + 1) * 1920], format="flt", layout="stereo")
        frame.sample_rate, frame.pts = 48_000, i * 960
        packets += [bytes(p) for p in codec.encode(frame)]
    return packets[-1]


def _discord_packet(key: bytes, payload: bytes, ssrc: int = 1234, seq: int = 7, counter: int = 3) -> bytes:
    """A voice packet built the way Discord's rtpsize mode does: header and the
    extension preamble in the clear as AAD, extension body encrypted with the
    payload, 4-byte nonce counter on the end."""
    import struct

    import nacl.secret

    header = bytearray(12)
    header[0] = 0x90  # version 2, extension bit
    header[1] = 0x78
    struct.pack_into(">HII", header, 2, seq, 960 * seq, ssrc)
    preamble = struct.pack(">HH", 0xBEDE, 1)
    extension_body = b"\x10\x80\x00\x00"  # one word of extension data
    aad = bytes(header) + preamble
    nonce = struct.pack(">I", counter) + bytes(20)
    sealed = nacl.secret.Aead(key).encrypt(extension_body + payload, aad, nonce).ciphertext
    return aad + sealed + nonce[:4]


def test_rtp_parse_and_decrypt_round_trip() -> None:
    from bananabot.voice_receive import decrypt_xchacha20_rtpsize, parse_rtp

    key = bytes(range(32))
    packet = _discord_packet(key, b"opus-frame")
    rtp = parse_rtp(packet)
    assert rtp.ssrc == 1234 and rtp.sequence == 7 and rtp.extension_words == 1
    assert decrypt_xchacha20_rtpsize(key, rtp) == b"opus-frame"
    assert parse_rtp(b"\x80\xc9" + bytes(30)) is None  # RTCP receiver report
    assert parse_rtp(b"\x00" * 8) is None


def _receiving_client(key: bytes, dave=None):
    import threading

    from bananabot.voice_receive import ReceivingVoiceClient

    vc = object.__new__(ReceivingVoiceClient)
    vc.ssrc_users, vc._speakers, vc._speakers_lock = {}, {}, threading.Lock()
    vc._warned_mode = False
    vc.stats = {}
    vc._connection = SimpleNamespace(
        secret_key=list(key), mode="aead_xchacha20_poly1305_rtpsize",
        dave_session=dave, dave_protocol_version=1 if dave else 0,
        add_socket_listener=lambda cb: None, remove_socket_listener=lambda cb: None,
    )
    return vc


@pytest.mark.asyncio
async def test_a_packet_becomes_pcm_for_its_speaker() -> None:
    key = bytes(range(32))
    vc = _receiving_client(key)
    heard = []
    vc.start_listening(lambda user, pcm: heard.append((user, pcm)))
    await vc._ws_hook(None, {"op": 5, "d": {"ssrc": 1234, "user_id": "42", "speaking": 1}})

    frame = _opus_frame()
    for seq in range(3):
        vc._on_packet(_discord_packet(key, frame, seq=seq, counter=seq))
    await asyncio.sleep(0)
    assert [u for u, _ in heard] == [42, 42, 42]
    assert heard[-1][1].shape == (960,) and float(np.abs(heard[-1][1]).max()) > 0.05

    vc._on_packet(_discord_packet(key, b"\xf8\xff\xfe", seq=9))  # silence frame
    vc._on_packet(_discord_packet(key, frame, ssrc=999, seq=10))  # unknown speaker
    await asyncio.sleep(0)
    assert len(heard) == 3

    await vc._ws_hook(None, {"op": 13, "d": {"user_id": "42"}})
    assert 1234 not in vc.ssrc_users


@pytest.mark.asyncio
async def test_dave_frames_are_decrypted_per_sender() -> None:
    key = bytes(range(32))
    frame = _opus_frame()
    dave = MagicMock()
    dave.decrypt.return_value = frame
    vc = _receiving_client(key, dave=dave)
    heard = []
    vc.start_listening(lambda user, pcm: heard.append(user))
    vc.ssrc_users[1234] = 42
    vc._on_packet(_discord_packet(key, b"dave-encrypted"))
    await asyncio.sleep(0)
    assert heard == [42]
    user_id, _media, payload = dave.decrypt.call_args.args
    assert user_id == 42 and payload == b"dave-encrypted"


# ── Live session ──────────────────────────────────────────────────────────────


def _live_session(humans: int = 1):
    from bananabot.live_session import LiveSession

    members = [SimpleNamespace(bot=False, display_name=f"h{i}") for i in range(humans)]
    guild = SimpleNamespace(id=7, name="g", me=SimpleNamespace(display_name="BananaBot"),
                            get_member=lambda uid: SimpleNamespace(display_name="Alice"))
    vc = SimpleNamespace(guild=guild, channel=SimpleNamespace(id=5, name="vc", members=members),
                         is_connected=lambda: True)
    bot = SimpleNamespace(user=SimpleNamespace(display_name="BananaBot"), client=object())
    return LiveSession(bot, vc)


def _speech(seconds: float, loud: bool = True) -> list[np.ndarray]:
    level = 0.2 if loud else 0.0
    return [np.full(960, level, dtype=np.float32) for _ in range(int(seconds / 0.02))]


def _fake_generate(reply: str):
    async def generate(**kwargs):
        on_update = kwargs["on_update"]
        for end in range(1, len(reply) + 1):
            await on_update(reply[:end], "m", "writing")
        return SimpleNamespace(reply=reply)
    return generate


@pytest.mark.asyncio
async def test_live_clips_jump_ahead_of_music() -> None:
    from bananabot import voice_player

    vc = MagicMock()
    vc.guild = SimpleNamespace(id=99, name="g")
    vc.channel = SimpleNamespace(mention="#vc")
    vc.is_connected.return_value = True
    vc.is_playing.return_value = True
    player = voice_player.player_for(vc.guild)
    player.current = voice_player.Clip("song 0", [b"x"])
    with patch("bananabot.voice_player.opus_packets", return_value=([b"x"], False)):
        await voice_player.enqueue(vc, "song 1", b"")
        await voice_player.enqueue(vc, "song 2", b"")
        await voice_player.enqueue(vc, "live a", b"", live=True)
        await voice_player.enqueue(vc, "live b", b"", live=True)
    assert [c.label for c in player.queue] == ["live a", "live b", "song 1", "song 2"]
    voice_player._players.clear()


@pytest.mark.asyncio
async def test_voice_commands_serialize_with_live() -> None:
    from discord.ext import commands

    bot = commands.Bot(command_prefix="!", intents=discord.Intents.default())
    await bot.load_extension("bananabot.cogs.voice")
    voice = next(c.to_dict(bot.tree) for c in bot.tree.get_commands() if c.name == "voice")
    assert {"live", "join", "say", "play", "skip", "stop", "queue", "leave"} == {o["name"] for o in voice["options"]}


@pytest.mark.asyncio
async def test_live_speech_goes_up_as_wav() -> None:
    import io
    import wave

    create = AsyncMock(return_value=SimpleNamespace(text="salut"))
    with patch.object(audio, "_get_transcription_client", return_value=_client(create)):
        transcript = await audio.transcribe_samples(np.zeros(48_000, np.float32), 48_000)
    name, data, mime = create.call_args.kwargs["file"]
    assert (name, mime) == ("speech.wav", "audio/wav")
    with wave.open(io.BytesIO(data)) as w:
        assert w.getframerate() == 16_000 and w.getnframes() == 16_000
    assert transcript.text == "salut" and transcript.seconds == pytest.approx(1.0)


# ── Effects ───────────────────────────────────────────────────────────────────


def _voice_like(seconds: float = 2.0) -> bytes:
    """Mono, speech-ish: a wobbling fundamental with harmonics and gaps."""
    t = np.arange(int(48_000 * seconds)) / 48_000
    f = 160 + 40 * np.sin(2 * np.pi * 3 * t)
    tone = sum(np.sin(2 * np.pi * np.cumsum(f * k) / 48_000) / k for k in (1, 2, 3, 4))
    gate = (np.sin(2 * np.pi * 2 * t) > -0.6).astype(float)
    return audio.encode_mp3((0.25 * tone * gate).astype(np.float32).reshape(1, -1), 48_000)


# Expected length relative to the source, for the effects that change it.
_LENGTH = {"nightcore": 0.8, "slowed": 1 / 0.82, "fast": 1 / 1.5, "slow": 1 / 0.75}
# Seconds of echo tail an effect may add after the source ends.
_TAIL = {"echo": 1.3, "reverb": 0.6, "slowed": 0.6}


@pytest.mark.parametrize("name", list(audio.EFFECTS))
def test_every_effect_is_clean_and_audible(name: str) -> None:
    source = _voice_like()
    src = audio.decode(source, channels=1).samples
    mp3, seconds = audio.apply_effects(source, [name])
    out = audio.decode(mp3, channels=1).samples
    assert np.isfinite(out).all() and np.abs(out).max() <= 1.0
    expected = src.shape[1] / 48_000 * _LENGTH.get(name, 1.0)
    assert expected - 0.3 <= seconds <= expected * 1.12 + 0.3 + _TAIL.get(name, 0.0)
    if name not in ("earrape", "normalize"):
        # Brought back near the source's loudness, not left 10 dB down.
        assert audio._rms(out) == pytest.approx(audio._rms(src), rel=0.45)
    if name != "normalize":  # a source already near -16 LUFS is left almost as is
        n = min(out.shape[1], src.shape[1])
        assert not np.allclose(out[:, :n], src[:, :n], atol=1e-2)


def test_pitch_effects_move_the_pitch_not_the_length() -> None:
    t = np.arange(48_000 * 2) / 48_000
    tone = audio.encode_mp3((0.3 * np.sin(2 * np.pi * 440 * t)).astype(np.float32).reshape(1, -1), 48_000)

    def peak(mp3: bytes) -> float:
        d = audio.decode(mp3, channels=1).samples[0]
        return float(np.fft.rfftfreq(len(d), 1 / 48_000)[np.argmax(np.abs(np.fft.rfft(d)))])

    for name, ratio in (("chipmunk", 1.6), ("deep", 0.7), ("nightcore", 1.25)):
        mp3, seconds = audio.apply_effects(tone, [name])
        assert peak(mp3) == pytest.approx(440 * ratio, rel=0.03)
        if name != "nightcore":
            assert seconds == pytest.approx(2.0, abs=0.15)


def test_vibrato_is_deterministic() -> None:
    """FFmpeg's vibrato starts on uninitialised memory; the pre-roll hides it."""
    src = audio.decode(_voice_like(), channels=1).samples
    runs = [audio._filter(src.copy(), 48_000, [("vibrato", "f=6:d=0.5")]) for _ in range(6)]
    assert all(np.array_equal(runs[0], r) for r in runs[1:])
    assert runs[0].shape == src.shape


def test_mono_is_upmixed_at_full_level() -> None:
    mono = audio.decode(_voice_like(), channels=1).samples
    stereo = audio.decode(_voice_like(), channels=2).samples
    assert stereo.shape[0] == 2 and np.array_equal(stereo[0], stereo[1])
    assert audio._rms(stereo) == pytest.approx(audio._rms(mono), rel=0.01)


def test_unknown_effect_is_refused() -> None:
    with pytest.raises(audio.AudioError, match="unknown effect"):
        audio.apply_effects(_voice_like(), ["kazoo"])


@pytest.mark.asyncio
async def test_voice_say_and_play_offer_every_effect() -> None:
    from discord.ext import commands

    bot = commands.Bot(command_prefix="!", intents=discord.Intents.default())
    await bot.load_extension("bananabot.cogs.voice")
    voice = next(c.to_dict(bot.tree) for c in bot.tree.get_commands() if c.name == "voice")
    for sub in ("say", "play"):
        options = next(o for o in voice["options"] if o["name"] == sub)["options"]
        effect = next(o for o in options if o["name"] == "effect")
        assert [c["value"] for c in effect["choices"]] == list(audio.EFFECTS)


def test_receive_counts_what_happens_to_packets() -> None:
    key = bytes(range(32))
    vc = _receiving_client(key)
    vc._on_audio, vc._loop = (lambda *a: None), asyncio.new_event_loop()
    vc._on_packet(_discord_packet(key, b"x"))  # nobody mapped to this SSRC yet
    vc.ssrc_users[1234] = 42
    vc._on_packet(_discord_packet(bytes(32), b"x"))  # wrong key
    assert vc.take_stats() == {"packets": 2, "unknown_speaker": 1, "transport_failed": 1}
    assert vc.take_stats() == {}
    vc._loop.close()


# ── Admin panel: Features, Providers, Personas ────────────────────────────────


def _items(container):
    def walk(item):
        yield item
        for child in getattr(item, "children", []) or []:
            yield from walk(child)
    return list(walk(container))


def test_features_fits_audio_under_the_component_cap() -> None:
    from bananabot.admin_panel import _MusicLibrarySelect, _SettingsButton, _SwitchSelect, _build_container

    items = _items(_build_container(active_tab="features"))
    assert len(items) <= 40
    groups = {i.group for i in items if isinstance(i, _SwitchSelect)}
    assert groups == {"formatting", "traces", "moderation", "audio"}
    assert any(isinstance(i, _MusicLibrarySelect) for i in items)
    audio_settings = next(i for i in items if isinstance(i, _SettingsButton) and i.label == "Audio & voice")
    assert "live_silence_ms" in audio_settings.keys


def test_no_audio_tab_anymore() -> None:
    from bananabot.admin_panel import _TabButton, _build_container

    tabs = {i.tab_name for i in _items(_build_container()) if isinstance(i, _TabButton)}
    assert tabs == {"providers", "features", "tools", "personas", "diagnostics"}


@pytest.mark.asyncio
async def test_switch_select_sets_exactly_what_is_ticked() -> None:
    from bananabot import audio_state
    from bananabot.admin_panel import AdminPanelView, _SwitchSelect

    view = AdminPanelView(admin_id=1, initial_tab="features")
    view.refresh = AsyncMock()
    select = _SwitchSelect("audio")
    select._view = view
    select._values = ["transcription"]
    with patch("bananabot.persisted_state.save_flag"):
        before = (audio_state.is_voice_replies_enabled(), audio_state.is_live_transcript_enabled())
        await select.callback(MagicMock())
        assert audio_state.is_transcription_enabled() is True
        assert audio_state.is_voice_replies_enabled() is False
        assert audio_state.is_live_transcript_enabled() is False
        audio_state.set_voice_replies_enabled(before[0])
        audio_state.set_live_transcript_enabled(before[1])
    view.refresh.assert_awaited_once()


def test_speech_lists_piper_first_and_picks_voices_for_it() -> None:
    from bananabot.admin_panel import _DefaultVoiceSelect, _ModelSelect, _ProviderSelect, _ProviderVoiceButton, _build_container

    with patch("bananabot.audio_state.get_speech_backend", return_value="piper"):
        items = _items(_build_container(active_tab="providers", selected_target="speech"))
    select = next(i for i in items if isinstance(i, _ProviderSelect))
    assert select.options[0].value == "piper" and select.options[0].default
    assert any(isinstance(i, _DefaultVoiceSelect) for i in items)
    assert not any(isinstance(i, (_ModelSelect, _ProviderVoiceButton)) for i in items)

    with patch("bananabot.audio_state.get_speech_backend", return_value="provider"):
        items = _items(_build_container(active_tab="providers", selected_target="speech"))
    assert any(isinstance(i, _ProviderVoiceButton) for i in items)
    assert not any(isinstance(i, _DefaultVoiceSelect) for i in items)

    chat = _items(_build_container(active_tab="providers", selected_target="chat"))
    assert all(o.value != "piper" for i in chat if isinstance(i, _ProviderSelect) for o in i.options)


@pytest.mark.asyncio
async def test_choosing_piper_or_a_provider_sets_the_speech_backend() -> None:
    from bananabot.admin_panel import AdminPanelView, _ProviderSelect
    from bananabot.provider_manager import list_providers

    view = AdminPanelView(admin_id=1, initial_tab="providers")
    view.refresh = AsyncMock()
    select = _ProviderSelect("speech", list_providers(), selected_id="piper")
    select._view = view
    interaction = MagicMock()
    interaction.response.is_done.return_value = True
    with patch("bananabot.audio_state.set_speech_backend") as backend, \
         patch("bananabot.model_targets.targets.assign_provider", AsyncMock(return_value=(True, "ok"))) as assign:
        select._values = ["piper"]
        await select.callback(interaction)
        backend.assert_called_with("piper")
        assign.assert_not_called()
        select._values = ["openai"]
        await select.callback(interaction)
        backend.assert_called_with("provider")
        assert assign.call_args.args == ("speech", "openai")


@pytest.mark.asyncio
async def test_speech_test_button_tests_piper_when_local() -> None:
    from bananabot.model_targets import test_target

    with patch("bananabot.audio_state.get_speech_backend", return_value="piper"), \
         patch("bananabot.tools.speech_tools.test_piper_probe", AsyncMock(return_value=(True, "piper ok"))):
        assert await test_target("speech") == (True, "piper ok")


def test_persona_tab_shows_the_prompt_and_voice_button() -> None:
    from bananabot.admin_panel import _PersonaVoiceButton, _build_container

    items = _items(_build_container(active_tab="personas"))
    texts = "\n".join(i.content for i in items if isinstance(i, discord.ui.TextDisplay))
    assert "```" in texts and "🎙️ Voice:" in texts
    assert any(isinstance(i, _PersonaVoiceButton) for i in items)


def test_prompt_block_is_bounded_and_fence_safe() -> None:
    from bananabot.admin_panel import _prompt_block

    block = _prompt_block("```inject```" + "x" * 5000)
    assert block.startswith("```\n") and block.endswith("\n```")
    assert block.count("```") == 2 and len(block) < 1700


def test_voice_persona_overrides_then_follows_the_default() -> None:
    from bananabot import persona_manager

    with patch("bananabot.persona_manager.load_str", return_value="nope-not-a-persona"):
        assert persona_manager.get_voice_persona_id() is None
        assert persona_manager.resolve_voice_persona().id == persona_manager.resolve_persona().id
    other = next(p for p in persona_manager.list_personas() if p.id != persona_manager.get_global_default_persona_id())
    with patch("bananabot.persona_manager.load_str", side_effect=lambda key, default="": other.id if key == "voice_persona" else default):
        assert persona_manager.resolve_voice_persona().id == other.id


# ── Music library ─────────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_local_music_folder_is_a_library(tmp_path) -> None:
    from bananabot.tools import music_tools

    (tmp_path / "banana_rave-2.mp3").write_bytes(b"mp3!")
    (tmp_path / "notes.txt").write_text("not music")
    with patch.object(music_tools, "MUSIC_DIR", tmp_path), \
         patch.object(music_tools, "get_music_library", return_value=music_tools.LOCAL):
        tracks = await music_tools._fetch_manifest()
        assert [t.title for t in tracks] == ["Banana rave 2"]
        assert await music_tools.download_track(tracks[0], 1024, "the limit") == b"mp3!"
        too_big = await music_tools.download_track(tracks[0]._replace(bytes=5 * 1024 * 1024), 1024, "the limit")
        assert too_big.startswith("Error")


def test_music_library_defaults_to_bananint_and_validates() -> None:
    from bananabot.tools import music_tools

    with patch("bananabot.tools.music_tools.load_str", return_value=""):
        assert music_tools.get_music_library() == "https://bananint.fr/audio/manifest.json"
    with patch("bananabot.tools.music_tools.save_str") as save:
        music_tools.set_music_library("local")
        music_tools.set_music_library("https://example.com/m.json")
        music_tools.set_music_library("")
        assert [c.args[1] for c in save.call_args_list] == ["local", "https://example.com/m.json", ""]
        with pytest.raises(ValueError):
            music_tools.set_music_library("/etc/passwd")


# ── Live: hearing, deciding, being cut off ────────────────────────────────────


def _said(words: str) -> audio.Transcript:
    return audio.Transcript("", 1.0, False, [audio.Segment(0, 1, words)])


def _utterance(user: int = 42):
    return (user, np.zeros(960 * 40, np.float32), 0.0)


async def _run_turn(session, batch, answer, transcripts):
    with patch("bananabot.audio.transcribe_samples", AsyncMock(side_effect=transcripts)) as stt, \
         patch("bananabot.rate_limiter.check_rate_limit", AsyncMock(return_value=(True, 0))), \
         patch.object(session, "_answer", answer), patch.object(session, "_mirror"):
        await session._turn(batch)
    return stt


def test_a_turn_ends_when_the_speaker_goes_quiet() -> None:
    session = _live_session()
    with patch.object(session, "bot_is_speaking", return_value=False):
        for frame in _speech(0.6):
            session._on_audio(42, frame)
    talker = session._talkers[42]
    talker.last_voice -= 2.0
    session._finish(talker)
    user, pcm, ended = session._utterances.get_nowait()
    assert user == 42 and pcm.shape[0] == 960 * 30 and ended == talker.last_voice


def test_too_little_voice_is_not_a_turn() -> None:
    session = _live_session()
    with patch.object(session, "bot_is_speaking", return_value=False):
        for frame in _speech(0.3) + _speech(1.0, loud=False):  # a "hm", then room tone
            session._on_audio(42, frame)
    session._finish(session._talkers[42])
    assert session._utterances.empty()


def test_talking_over_the_bot_cuts_it_off() -> None:
    session = _live_session()
    with patch.object(session, "bot_is_speaking", return_value=True), \
         patch("bananabot.voice_player.interrupt_live") as interrupt:
        for frame in _speech(0.2):
            session._on_audio(42, frame)
        assert not interrupt.called  # a cough's worth isn't an interruption
        for frame in _speech(0.4):
            session._on_audio(42, frame)
    interrupt.assert_called_once()
    assert session._cut.is_set()


@pytest.mark.asyncio
async def test_every_line_goes_in_and_the_model_decides() -> None:
    session = _live_session(humans=3)
    answer = AsyncMock(return_value=([], None))
    await _run_turn(session, [_utterance(1), _utterance(2)], answer, [_said("t'as vu ça"), _said("ouais")])
    assert answer.await_count == 1
    assert [t.text for t in session.history] == ["t'as vu ça", "ouais"]


def test_the_prompt_is_persona_then_context() -> None:
    session = _live_session()
    persona = SimpleNamespace(system_prompt="You are a pirate.")
    with patch("bananabot.persona_manager.resolve_voice_persona", return_value=persona):
        prompt = session._system_prompt()
    assert prompt.startswith("PERSONA:\nYou are a pirate.\n\nCONTEXT:\n")
    assert "HISTORY:" not in prompt and "PASS" not in prompt and "<M" not in prompt


async def _answer_with(session, reply: str, *, before_speaking=None):
    spoken = []

    async def enqueue(vc, label, data, *, live=False, text="", queued=None):
        from bananabot.voice_player import Clip

        spoken.append(text)
        if queued is not None:
            queued.append(Clip(label, [b"x"], live=live, text=text))

    async def synth(text, voice=None):
        return text.encode()

    with patch("bananabot.generation.generate_response", _fake_generate(reply)), \
         patch("bananabot.voice_player.enqueue", enqueue), \
         patch("bananabot.tools.speech_tools.synthesize_speech", synth), \
         patch.object(session, "_system_prompt", return_value="sys"):
        clips, _ = await session._answer(before_speaking=before_speaking)
    return clips, spoken


@pytest.mark.asyncio
async def test_each_sentence_is_spoken_as_it_lands() -> None:
    session = _live_session()
    clips, spoken = await _answer_with(session, "Salut toi. Ça va ? Bien")
    assert spoken == ["Salut toi.", "Ça va ?", "Bien"] and len(clips) == 3


@pytest.mark.asyncio
@pytest.mark.parametrize("reply", ["", "   ", "...", "…", "(silence)", "PASS"])
async def test_an_empty_turn_is_silence(reply: str) -> None:
    session = _live_session()
    clips, spoken = await _answer_with(session, reply)
    assert clips == [] and spoken == []


@pytest.mark.asyncio
async def test_rate_limit_only_counts_spoken_turns() -> None:
    session = _live_session()
    gate = AsyncMock(return_value=True)
    await _answer_with(session, "", before_speaking=gate)
    assert gate.await_count == 0
    await _answer_with(session, "Oui. Clairement.", before_speaking=gate)
    assert gate.await_count == 1
    clips, spoken = await _answer_with(session, "Oui.", before_speaking=AsyncMock(return_value=False))
    assert clips == [] and spoken == []


def test_an_interrupted_line_is_cut_where_it_stopped() -> None:
    from bananabot.live_session import Turn
    from bananabot.voice_player import Clip

    first = Clip("live", [b"x"] * 10, live=True, text="Je pense que tu as tort.")
    second = Clip("live", [b"x"] * 10, live=True, text="Et voici pourquoi.")
    turn = Turn("BananaBot", "", is_bot=True, clips=[first, second])
    assert turn.said() == "Je pense que tu as tort. Et voici pourquoi."
    first.heard, second.heard = 0.5, 0.0
    assert turn.said() == "Je pense que—"


@pytest.mark.asyncio
async def test_interrupt_live_stops_the_clip_and_drops_the_rest() -> None:
    from bananabot import voice_player

    guild = SimpleNamespace(id=314, name="g", voice_client=None)
    player = voice_player.player_for(guild)
    player.current = voice_player.Clip("live", [b"x"] * 10, live=True, text="un deux trois quatre")
    player.current.position = 5
    player.queue.extend([
        voice_player.Clip("live", [b"x"], live=True, text="cinq"),
        voice_player.Clip("song", [b"x"]),
    ])
    queued_live = player.queue[0]
    assert voice_player.interrupt_live(guild) is True
    assert player.current.heard == 0.5 and queued_live.heard == 0.0
    assert [c.label for c in player.queue] == ["song"]  # music stays queued
    voice_player._players.clear()


@pytest.mark.asyncio
async def test_a_cut_off_reply_stops_generating() -> None:
    session = _live_session()
    started = asyncio.Event()

    async def slow_generate(**kwargs):
        await kwargs["on_update"]("Alors en fait. ", "m", "writing")
        started.set()
        await asyncio.sleep(10)
        return SimpleNamespace(reply="never")

    spoken = []

    async def enqueue(vc, label, data, *, live=False, text="", queued=None):
        from bananabot.voice_player import Clip

        spoken.append(text)
        queued.append(Clip(label, [b"x"], live=True, text=text))

    async def synth(text, voice=None):
        return b"wav"

    with patch("bananabot.generation.generate_response", slow_generate), \
         patch("bananabot.voice_player.enqueue", enqueue), \
         patch("bananabot.voice_player.interrupt_live"), \
         patch("bananabot.tools.speech_tools.synthesize_speech", synth), \
         patch.object(session, "_system_prompt", return_value="sys"):
        answering = asyncio.create_task(session._answer())
        await started.wait()
        await asyncio.sleep(0)
        session._interrupted_by(42)
        clips, _ = await asyncio.wait_for(answering, 2)
    assert spoken == ["Alors en fait."] and len(clips) == 1


@pytest.mark.asyncio
async def test_hesitations_reach_the_model_in_the_sessions_language() -> None:
    session = _live_session(humans=2)
    session.language = "fr"
    answer = AsyncMock(return_value=([], None))
    stt = await _run_turn(session, [_utterance(), _utterance(7)], answer, [_said("嗯。"), _said("")])
    assert [t.text for t in session.history] == ["嗯。"]  # empty skipped, hesitation kept
    assert all(call.args[2] == "fr" for call in stt.call_args_list)


# ── Voice tools ───────────────────────────────────────────────────────────────


def test_voice_tool_families_default_small_and_persist() -> None:
    from bananabot.tools import families

    with patch("bananabot.persisted_state.load_dict", return_value={}):
        assert families.voice_families() == {"time", "math", "voice_channel"}
    with patch("bananabot.persisted_state.load_dict", return_value={"enabled": []}):
        assert families.voice_families() == set()  # cleared is cleared, not the default
    with patch("bananabot.persisted_state.save_dict") as save:
        families.set_voice_families({"web_search", "time"})
    save.assert_called_once_with("voice_tool_families", {"enabled": ["time", "web_search"]})


def test_voice_tools_need_the_family_on_globally_and_never_include_mcp() -> None:
    from bananabot.tools import TOOL_FAMILIES, families

    with patch.object(families, "voice_families", return_value={"time", "math"}), \
         patch.object(families, "_disabled_families", {"math"}), \
         patch("bananabot.mcp_client.get_mcp_tools", side_effect=AssertionError("no MCP in voice")):
        tools = families.voice_tools(TOOL_FAMILIES)
    assert tools == TOOL_FAMILIES["time"]


@pytest.mark.asyncio
async def test_live_answers_with_voice_tools_as_the_speaker_and_posts_their_files() -> None:
    from bananabot.tools.discord_context import current

    session = _live_session()
    seen = {}

    async def gen(**kwargs):
        ctx = current()
        seen.update(tools=kwargs["tools"], requester=ctx.requester_id, channel=ctx.channel)
        return SimpleNamespace(reply="")

    sentinel = [lambda: None]
    with patch("bananabot.generation.generate_response", gen), \
         patch("bananabot.tools.families.voice_tools", return_value=sentinel), \
         patch("bananabot.tools.file_collector.drain_all_pending_files", return_value=[("chart.png", b"png")]), \
         patch.object(session, "_post_files") as post, \
         patch.object(session, "_system_prompt", return_value="sys"):
        await session._answer(speaker=42)
    assert seen["tools"] == sentinel and seen["requester"] == 42 and seen["channel"] is session.vc.channel
    post.assert_called_once_with([("chart.png", b"png")])


# ── Admin panel polish ────────────────────────────────────────────────────────


def test_tools_tab_has_emojis_voice_tools_and_no_hint() -> None:
    from bananabot.admin_panel import _FamilySelect, _VoiceFamilySelect, _build_container

    items = _items(_build_container(active_tab="tools"))
    family = next(i for i in items if isinstance(i, _FamilySelect))
    assert all(not o.label[0].isascii() for o in family.options)  # each starts with an emoji
    voice = next(i for i in items if isinstance(i, _VoiceFamilySelect))
    assert {o.value for o in voice.options} == {o.value for o in family.options}
    texts = "\n".join(i.content for i in items if isinstance(i, discord.ui.TextDisplay))
    assert "Add MCP Server" not in texts and "Voice Tools" in texts


def test_persona_tab_layout() -> None:
    from bananabot.admin_panel import (
        _PersonaCreateButton, _PersonaDeleteButton, _PersonaEditButton, _PersonaSetGlobalButton,
        _PersonaVoiceButton, _build_container,
    )

    container = _build_container(active_tab="personas")
    texts = [i.content for i in container.children if isinstance(i, discord.ui.TextDisplay)]
    header = next(t for t in texts if "Persona Manager" in t)
    assert header.splitlines()[1].startswith("-# ⭐ Default:") and "🎙️ Voice:" in header
    rows = [[type(b) for b in r.children] for r in container.children if isinstance(r, discord.ui.ActionRow)]
    assert [_PersonaSetGlobalButton, _PersonaVoiceButton] in rows
    assert [_PersonaCreateButton, _PersonaEditButton, _PersonaDeleteButton] in rows


def test_no_gateway_dashboard_link() -> None:
    from bananabot.admin_panel import _build_container

    container = _build_container(active_tab="providers", selected_target="chat")
    texts = "\n".join(i.content for i in _items(container) if isinstance(i, discord.ui.TextDisplay))
    assert "Dashboard" not in texts
