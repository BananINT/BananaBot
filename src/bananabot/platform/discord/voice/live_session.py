"""Talking with the bot in a voice channel (/voice live).

One session per guild, on top of voice_receive (hearing) and voice_player
(speaking). A turn is:

  1. turn-taking   Discord only transmits while someone talks, so a speaker's
                   turn ends when their packets stop for live_silence_ms; a
                   ticker watches for that, since silence sends nothing.
  2. transcribe    the utterance's PCM goes to the Transcription provider, in
                   the session's language when one was given.
  3. decide        every transcript goes into the conversation and the chat
                   model decides whether to speak; an empty reply is silence.
                   Lines said while it was busy are taken together, once.
  4. answer        the chat model streams with thinking off and only the voice
                   tool families (Tools page; never MCP), and each sentence is
                   spoken as soon as it is complete. Files a tool makes are
                   posted in the voice channel's text chat.

Someone who starts talking while the bot speaks cuts it off, as with a
person: the sentence playing stops where it is, the rest is dropped, a reply
still being written is abandoned, and the bot's line in the history is cut
at that point so the model knows how much of it was heard.

The session's own turns are its context — not the text channel's history,
which costs a fetch and a long prompt on every turn. Each exchange is also
written into the voice channel's text chat, so there is a record.
"""
from __future__ import annotations

import asyncio
import re
import time
from collections import deque
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import discord
import numpy as np

from bananabot.settings.config import config
from bananabot.log import get_logger
from bananabot.platform.discord.voice.voice_receive import RATE, ReceivingVoiceClient

if TYPE_CHECKING:
    from bananabot.platform.discord.bot import BananaBot

log = get_logger(__name__)

FRAME_SECONDS = 0.02

# Frames quieter than this (RMS of float PCM) are background, not speech.
# Discord clients gate their own mic already, so this only has to catch
# breathing and keyboard clatter that slips through.
SPEECH_RMS = 0.008

# Voiced audio a turn needs before it's sent for transcription: coughs,
# clicks and a lone "hm" fall short, and they're what a speech model is
# most likely to turn into words that were never said.
MIN_VOICED_SECONDS = 0.4
# One utterance is cut here even if the speaker never pauses.
MAX_UTTERANCE_SECONDS = 30.0
# Voiced audio that cuts the bot off when it's talking: long enough that a
# cough or a laugh doesn't, short enough to feel like being interrupted.
BARGE_IN_SECONDS = 0.3

TICK_SECONDS = 0.05
# How often the receive counters are logged while anything is being heard.
STATS_SECONDS = 30.0
HISTORY_TURNS = 16

# A sentence is ready to speak once it ends in terminal punctuation followed
# by whitespace; the last one is spoken when the stream ends.
_SENTENCE_END = re.compile(r"(?<=[.!?…])\s+")

# Replies that mean "nothing to say" from a model that wrote something
# anyway: a lone ellipsis, "(silence)", "PASS".
_QUIET = re.compile(r"\W*(?:pass|silence|\.\.\.|…)?\W*", re.IGNORECASE)

CONTEXT = (
    "You are talking out loud with people in a Discord voice channel. Everything you write is "
    "read aloud, so your answers are plain unformatted speech: a few short sentences, in the "
    "language you are spoken to. Each line you receive is a person's name and what they said, "
    "transcribed from their voice, so read it for what they meant. You hear the whole channel "
    "and choose when to speak: answer what is said to you, join in when you have something to "
    "add, and end your turn without a word when you would rather listen. A line of yours that "
    "ends in a dash is where someone started talking and you stopped."
)

@dataclass
class _Talker:
    user_id: int
    chunks: list[np.ndarray] = field(default_factory=list)
    voiced: int = 0  # loud frames in this utterance
    last_voice: float = 0.0
    active: bool = False
    cut_in: bool = False  # this utterance has already cut the bot off


@dataclass
class Turn:
    name: str
    text: str
    is_bot: bool = False
    # A bot turn's spoken clips: its text is whatever of them was heard.
    clips: list = field(default_factory=list)

    def said(self) -> str:
        if not self.clips:
            return self.text
        return " ".join(part for part in (c.spoken_text() for c in self.clips) if part)


class LiveSession:
    def __init__(self, bot: "BananaBot", vc: ReceivingVoiceClient, language: str | None = None) -> None:
        self.bot = bot
        self.vc = vc
        self.guild = vc.guild
        self.language = language
        self.history: deque[Turn] = deque(maxlen=HISTORY_TURNS)
        self._talkers: dict[int, _Talker] = {}
        # (user_id, pcm, when they stopped talking)
        self._utterances: asyncio.Queue[tuple[int, np.ndarray, float]] = asyncio.Queue()
        self._tasks: list[asyncio.Task] = []
        # The reply being written, and the signal that it was talked over.
        self._generation: asyncio.Task | None = None
        self._cut = asyncio.Event()
        self.started_at = time.monotonic()

    # ── Lifecycle ─────────────────────────────────────────────────────────

    async def start(self) -> None:
        # A deafened bot is sent no audio at all.
        await self.guild.change_voice_state(channel=self.vc.channel, self_deaf=False)
        self.vc.start_listening(self._on_audio)
        loop = asyncio.get_running_loop()
        self._tasks = [loop.create_task(self._tick()), loop.create_task(self._worker())]
        lang = f", language {self.language}" if self.language else ""
        log.info(f"🎙️ Live session started in #{self.vc.channel.name} ({self.guild.name}{lang}).")

    async def stop(self) -> None:
        self.vc.stop_listening()
        for task in self._tasks:
            task.cancel()
        self._tasks = []
        if self.vc.is_connected():
            try:
                await self.guild.change_voice_state(channel=self.vc.channel, self_deaf=True)
            except discord.HTTPException:
                pass
        log.info(f"🎙️ Live session ended in {self.guild.name}.")

    # ── Hearing ───────────────────────────────────────────────────────────

    def bot_is_speaking(self) -> bool:
        from bananabot.platform.discord.voice import voice_player

        player = voice_player.player_for(self.guild)
        return bool(
            (player.current is not None and player.current.live)
            or any(clip.live for clip in player.queue)
        )

    def _on_audio(self, user_id: int, pcm: np.ndarray) -> None:
        now = time.monotonic()
        talker = self._talkers.get(user_id)
        if talker is None:
            talker = self._talkers[user_id] = _Talker(user_id)
        loud = float(np.sqrt(np.mean(pcm * pcm))) >= SPEECH_RMS
        if not talker.active:
            if not loud:
                return
            talker.active, talker.chunks, talker.voiced, talker.cut_in = True, [], 0, False
        talker.chunks.append(pcm)
        if loud:
            talker.voiced += 1
            talker.last_voice = now
            if (
                not talker.cut_in
                and talker.voiced * FRAME_SECONDS >= BARGE_IN_SECONDS
                and self.bot_is_speaking()
            ):
                talker.cut_in = True
                self._interrupted_by(user_id)
        if sum(c.shape[0] for c in talker.chunks) >= MAX_UTTERANCE_SECONDS * RATE:
            self._finish(talker)

    def _interrupted_by(self, user_id: int) -> None:
        """Stop talking: someone has started to."""
        from bananabot.platform.discord.voice import voice_player

        self._cut.set()
        voice_player.interrupt_live(self.guild)
        if self._generation is not None and not self._generation.done():
            self._generation.cancel()
        log.info(f"🎙️ {self._name(user_id)} cut me off; stopped talking.")

    def _finish(self, talker: _Talker) -> None:
        talker.active = False
        if talker.voiced * FRAME_SECONDS >= MIN_VOICED_SECONDS:
            self._utterances.put_nowait((talker.user_id, np.concatenate(talker.chunks), talker.last_voice))
        talker.chunks, talker.voiced = [], 0

    async def _tick(self) -> None:
        last_report = time.monotonic()
        while True:
            await asyncio.sleep(TICK_SECONDS)
            if time.monotonic() - last_report >= STATS_SECONDS:
                last_report = time.monotonic()
                stats = self.vc.take_stats()
                if stats:
                    log.info("🎙️ Voice receive: " + ", ".join(f"{k} {v}" for k, v in sorted(stats.items())))
            cutoff = time.monotonic() - config.live_silence_ms / 1000.0
            for talker in list(self._talkers.values()):
                if talker.active and talker.last_voice < cutoff:
                    self._finish(talker)

    # ── Answering ─────────────────────────────────────────────────────────

    async def _worker(self) -> None:
        while True:
            # Everything said while the last answer was being produced is
            # taken in one go, so the bot answers the conversation as it now
            # is rather than working through a backlog line by line.
            batch = [await self._utterances.get()]
            while not self._utterances.empty():
                batch.append(self._utterances.get_nowait())
            try:
                await self._turn(batch)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                log.error(f"Live turn failed: {exc}", exc_info=True)

    def _name(self, user_id: int) -> str:
        member = self.guild.get_member(user_id)
        return member.display_name if member else f"user {user_id}"

    async def _turn(self, batch: list[tuple[int, np.ndarray, float]]) -> None:
        from bananabot.audio.audio import transcribe_samples
        from bananabot.settings.flags import is_locked
        from bananabot.access.account import is_admin
        from bananabot.access.rate_limiter import check_rate_limit

        transcripts = await asyncio.gather(
            *(transcribe_samples(pcm, RATE, self.language) for _, pcm, _ in batch), return_exceptions=True
        )
        heard = time.monotonic()
        speaker: int | None = None
        for (user_id, pcm, _), transcript in zip(batch, transcripts):
            name = self._name(user_id)
            seconds = pcm.shape[0] / RATE
            if isinstance(transcript, BaseException):
                log.warning(f"Live transcription of {name} failed: {transcript}")
                continue
            text = transcript.text.strip()
            if not text:
                log.info(f"🎙️ Heard {name} ({seconds:.1f}s) but the transcript was empty.")
                continue
            self._mirror(f"🎙️ **{name}:** {text}")
            log.info(f"🎙️ Heard {name} ({seconds:.1f}s): {text!r}")
            self.history.append(Turn(name, text))
            speaker = user_id
        if speaker is None:
            return

        if is_locked() and not is_admin(speaker):
            log.info("🎙️ Not answering: the bot is locked down.")
            return

        # Only what the bot actually says counts against the rate limit:
        # listening to two people talk shouldn't spend their requests.
        async def may_speak() -> bool:
            allowed, _ = await check_rate_limit(speaker)
            if not allowed:
                log.info(f"🎙️ Not answering {self._name(speaker)}: rate limited.")
            return allowed

        clips, first_audio = await self._answer(before_speaking=may_speak, speaker=speaker)
        ended = max(item[2] for item in batch)
        done = time.monotonic()
        if not clips:
            log.info(f"🎙️ Stayed quiet (decided in {1000 * (done - heard):.0f}ms).")
            return
        turn = Turn(self.bot.user.display_name, "", is_bot=True, clips=clips)
        self.history.append(turn)
        if turn.said():
            self._mirror(f"🍌 {turn.said()}")
        log.info(
            f"🎙️ Live turn ({self._name(speaker)}): transcribe {1000 * (heard - ended):.0f}ms, "
            f"first audio {1000 * ((first_audio or done) - ended):.0f}ms after they stopped, "
            f"total {1000 * (done - ended):.0f}ms."
        )

    def _messages(self) -> list:
        from bananabot.pipeline.context import ChatMessage

        messages = []
        for turn in self.history:
            said = turn.said()
            if turn.is_bot:
                if said:
                    messages.append(ChatMessage(role="assistant", content=said))
            else:
                messages.append(ChatMessage(role="user", content=f"{turn.name}: {said}"))
        return messages

    def _system_prompt(self) -> str:
        from bananabot.knowledge.persona_manager import resolve_voice_persona

        persona = resolve_voice_persona()
        return f"PERSONA:\n{persona.system_prompt.strip()}\n\nCONTEXT:\n{CONTEXT}"

    async def _answer(self, *, before_speaking=None, speaker: int | None = None) -> tuple[list, float | None]:
        """Stream the reply, speaking each sentence as it completes.

        Returns the clips that were queued (none when the model stayed quiet,
        wasn't allowed to speak, or was cut off before its first sentence)
        and when the first was queued. `before_speaking` is asked once, just
        before the first sentence is spoken.
        """
        from bananabot.pipeline.generation import generate_response

        self._cut.clear()
        sentences: asyncio.Queue[str | None] = asyncio.Queue()
        spoken_upto = 0
        clips: list = []
        first_audio: list[float] = []

        def take_sentences(text: str, final: bool) -> None:
            nonlocal spoken_upto
            pending = text[spoken_upto:]
            parts = _SENTENCE_END.split(pending)
            complete = parts if final else parts[:-1]
            for part in complete:
                if part.strip() and not _QUIET.fullmatch(part.strip()):
                    sentences.put_nowait(part.strip())
            consumed = len(pending) if final else len(pending) - len(parts[-1])
            spoken_upto += consumed

        async def on_update(text: str, _model: str, state: str) -> None:
            if state == "writing":
                take_sentences(text, final=False)

        async def generate():
            from bananabot.tools import TOOL_FAMILIES
            from bananabot.platform.discord.request import bind_discord
            from bananabot.tools.families import voice_tools
            from bananabot.tools.file_collector import drain_all_pending_files, start_all_collecting

            from bananabot.platform.discord.adapter import discord_adapter_for

            tools = voice_tools(TOOL_FAMILIES, adapter=discord_adapter_for(self.bot)) or None
            # Tools run as the person who spoke, in the voice channel: that's
            # who "play something" plays for, and where its files go.
            name = self._name(speaker) if speaker else ""

            # The engine drains a tool's files the moment the call returns and
            # hands them here; without this callback they were dropped, and
            # the drain below found nothing. Posted as they come, since the
            # picture is what the spoken reply is talking about.
            async def on_files(files: list[tuple[str, bytes]]) -> None:
                self._post_files(files)

            with bind_discord(self.bot, self.vc.channel, speaker or 0, name):
                start_all_collecting()
                result = await generate_response(
                    client=self.bot.client,
                    system_prompt=self._system_prompt(),
                    messages=self._messages(),
                    username=name or "voice",
                    bot_name=self.bot.user.display_name,
                    on_update=on_update,
                    channel_id=self.vc.channel.id,
                    tools=tools,
                    enable_thinking=False,
                    show_artifacts=False,
                    update_interval=0.1,
                    on_file_attachments=on_files,
                )
                # Anything an engine that doesn't drain per call left behind.
                files = drain_all_pending_files()
            if files:
                self._post_files(files)
            return result

        talker = asyncio.create_task(self._speak_all(sentences, clips, first_audio, before_speaking))
        self._generation = asyncio.create_task(generate())
        try:
            result = await self._generation
            take_sentences(result.reply, final=True)
        except asyncio.CancelledError:
            if not self._cut.is_set():
                raise  # the session is ending, not an interruption
        finally:
            self._generation = None
            sentences.put_nowait(None)
            allowed = await talker
        if not allowed:
            return [], None
        return clips, (first_audio[0] if first_audio else None)

    async def _speak_all(
        self, sentences: asyncio.Queue, clips: list, first_audio: list[float], before_speaking=None
    ) -> bool:
        """Speak sentences until the queue's None; False if `before_speaking` said no."""
        from bananabot.platform.discord.voice import voice_player
        from bananabot.audio.audio import speakable
        from bananabot.tools.speech_tools import MAX_SPEECH_CHARS, synthesize_speech

        allowed: bool | None = None if before_speaking else True
        while (sentence := await sentences.get()) is not None:
            text = speakable(sentence, MAX_SPEECH_CHARS)
            if not text or self._cut.is_set():
                continue  # drain: nothing more goes out once talked over
            if allowed is None:
                allowed = await before_speaking()
            if not allowed:
                continue
            try:
                wav = await synthesize_speech(text)
            except Exception as exc:
                log.warning(f"Live speech failed: {exc}")
                continue
            if not self.vc.is_connected() or self._cut.is_set():
                continue
            await voice_player.enqueue(self.vc, "live reply", wav, live=True, text=text, queued=clips)
            if not first_audio:
                first_audio.append(time.monotonic())
        return allowed is not False

    def _post_files(self, files: list[tuple[str, bytes]]) -> None:
        """What a tool made (an image, a chart, a track), into the channel chat."""
        import io

        async def send() -> None:
            try:
                await self.vc.channel.send(
                    files=[discord.File(io.BytesIO(data), filename=name) for name, data in files[:10]],
                    silent=True,
                )
            except discord.HTTPException as exc:
                log.warning(f"Could not post a voice tool's files: {exc}")

        asyncio.get_running_loop().create_task(send())

    def _mirror(self, text: str) -> None:
        from bananabot.audio.audio_state import is_live_transcript_enabled

        if not is_live_transcript_enabled():
            return

        async def send() -> None:
            try:
                await self.vc.channel.send(
                    text[:2000], silent=True, allowed_mentions=discord.AllowedMentions.none()
                )
            except discord.HTTPException as exc:
                log.debug(f"Could not mirror the live transcript: {exc}")

        asyncio.get_running_loop().create_task(send())


_sessions: dict[int, LiveSession] = {}


def session_for(guild: discord.Guild) -> LiveSession | None:
    return _sessions.get(guild.id)


async def start(bot: "BananaBot", vc: ReceivingVoiceClient, language: str | None = None) -> LiveSession:
    existing = _sessions.get(vc.guild.id)
    if existing is not None:
        existing.language = language or existing.language
        return existing
    session = _sessions[vc.guild.id] = LiveSession(bot, vc, language)
    await session.start()
    return session


async def stop(guild: discord.Guild) -> bool:
    session = _sessions.pop(guild.id, None)
    if session is None:
        return False
    await session.stop()
    return True
