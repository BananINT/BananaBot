"""
live_session.py — talking with the bot in a voice channel (/voice live).

One session per guild, on top of voice_receive (hearing) and voice_player
(speaking). A turn is:

  1. turn-taking   Discord only transmits while someone talks, so a speaker's
                   turn ends when their packets stop for live_silence_ms; a
                   ticker watches for that, since silence sends nothing.
  2. transcribe    the utterance's PCM goes to the Transcription provider.
  3. decide        alone with the bot, every utterance is for it; with company,
                   only those that say its name — or that talk over it.
  4. answer        the chat model streams with thinking and tools off, and
                   each sentence is spoken as soon as it is complete, so the
                   bot starts talking long before the reply is finished.

The bot doesn't yield the floor. Someone who talks while it is speaking
doesn't stop it; they get answered next, told off for it, and the more often
they do it the angrier it gets.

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

import discord
import numpy as np

from bananabot.config import config
from bananabot.log import get_logger
from bananabot.voice_receive import RATE, ReceivingVoiceClient

log = get_logger(__name__)

# Frames quieter than this (RMS of float PCM) are background, not speech.
# Discord clients gate their own mic already, so this only has to catch
# breathing and keyboard clatter that slips through.
SPEECH_RMS = 0.008

# Shorter than this is a cough or a click, not something to answer.
MIN_UTTERANCE_SECONDS = 0.35
# One utterance is cut here even if the speaker never pauses.
MAX_UTTERANCE_SECONDS = 30.0

TICK_SECONDS = 0.05

# Name parts too common to count as being called by name.
_GENERIC_NAME_PARTS = {"bot", "the", "assistant", "chat", "official"}
HISTORY_TURNS = 16

# A sentence is ready to speak once it ends in terminal punctuation followed
# by whitespace; the last one is spoken when the stream ends.
_SENTENCE_END = re.compile(r"(?<=[.!?…])\s+")

LIVE_PROMPT = """LIVE VOICE: You are talking out loud with people in a Discord voice channel. \
Everything you write is read aloud by text-to-speech, so answer in one to three short spoken \
sentences: no markdown, lists, emojis, links or code, and no stage directions. Answer in the \
language you are spoken to. Each line you get is "name: words", transcribed from speech, so \
expect transcription mistakes and read past them.

You own this conversation. Nobody talks over you. When a line says someone interrupted you, \
put them in their place before anything else — get angry, and angrier each time the same \
person does it again."""


@dataclass
class _Talker:
    user_id: int
    chunks: list[np.ndarray] = field(default_factory=list)
    samples: int = 0
    last_voice: float = 0.0
    active: bool = False
    talked_over: bool = False  # started while the bot was speaking


@dataclass
class Turn:
    name: str
    text: str
    is_bot: bool = False


class LiveSession:
    def __init__(self, bot: discord.Client, vc: ReceivingVoiceClient) -> None:
        self.bot = bot
        self.vc = vc
        self.guild = vc.guild
        self.history: deque[Turn] = deque(maxlen=HISTORY_TURNS)
        self.interruptions: dict[int, int] = {}
        self._talkers: dict[int, _Talker] = {}
        self._utterances: asyncio.Queue[tuple[int, np.ndarray, bool]] = asyncio.Queue()
        self._tasks: list[asyncio.Task] = []
        self.started_at = time.monotonic()

    # ── Lifecycle ─────────────────────────────────────────────────────────

    async def start(self) -> None:
        # A deafened bot is sent no audio at all.
        await self.guild.change_voice_state(channel=self.vc.channel, self_deaf=False)
        self.vc.start_listening(self._on_audio)
        loop = asyncio.get_running_loop()
        self._tasks = [loop.create_task(self._tick()), loop.create_task(self._worker())]
        log.info(f"🎙️ Live session started in #{self.vc.channel.name} ({self.guild.name}).")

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
        from bananabot import voice_player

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
            talker.active = True
            talker.chunks, talker.samples = [], 0
            talker.talked_over = self.bot_is_speaking()
        talker.chunks.append(pcm)
        talker.samples += pcm.shape[0]
        if loud:
            talker.last_voice = now
        if talker.samples >= MAX_UTTERANCE_SECONDS * RATE:
            self._finish(talker)

    def _finish(self, talker: _Talker) -> None:
        talker.active = False
        if talker.samples >= MIN_UTTERANCE_SECONDS * RATE:
            self._utterances.put_nowait(
                (talker.user_id, np.concatenate(talker.chunks), talker.talked_over)
            )
        talker.chunks, talker.samples = [], 0

    async def _tick(self) -> None:
        while True:
            await asyncio.sleep(TICK_SECONDS)
            cutoff = time.monotonic() - config.live_silence_ms / 1000.0
            for talker in list(self._talkers.values()):
                if talker.active and talker.last_voice < cutoff:
                    self._finish(talker)

    # ── Answering ─────────────────────────────────────────────────────────

    async def _worker(self) -> None:
        while True:
            user_id, pcm, talked_over = await self._utterances.get()
            ended = time.monotonic()
            try:
                await self._turn(user_id, pcm, talked_over, ended)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                log.error(f"Live turn failed: {exc}", exc_info=True)

    def _name(self, user_id: int) -> str:
        member = self.guild.get_member(user_id)
        return member.display_name if member else f"user {user_id}"

    def _humans_present(self) -> int:
        members = getattr(self.vc.channel, "members", None) or []
        return sum(1 for m in members if not m.bot)

    def _says_our_name(self, text: str) -> bool:
        """Whether `text` calls the bot by name — whole ("BananaBot", however
        the transcriber spaces it) or by a distinctive part of it ("banana")."""
        lowered = text.lower()
        compact = re.sub(r"\W+", "", lowered)
        names = {self.bot.user.display_name, getattr(self.guild.me, "display_name", "") or ""}
        for name in filter(None, names):
            if re.sub(r"\W+", "", name.lower()) in compact:
                return True
            # "BananaBot" -> banana, bot; "the_banana" -> the, banana
            parts = re.findall(r"[A-Z]?[a-z]+|[A-Z]+(?![a-z])|\d+", name)
            if any(len(p) >= 4 and p.lower() not in _GENERIC_NAME_PARTS and p.lower() in lowered for p in parts):
                return True
        return False

    async def _turn(self, user_id: int, pcm: np.ndarray, talked_over: bool, ended: float) -> None:
        from bananabot.audio import AudioError, transcribe_samples
        from bananabot.lockdown_state import is_locked
        from bananabot.permissions import is_admin
        from bananabot.rate_limiter import check_rate_limit

        try:
            transcript = await transcribe_samples(pcm, RATE)
        except AudioError as exc:
            log.warning(f"Live transcription failed: {exc}")
            return
        text = transcript.text.strip()
        heard = time.monotonic()
        if len(text) < 2:
            return
        name = self._name(user_id)
        self._mirror(f"🎙️ **{name}:** {text}")

        addressed = talked_over or self._humans_present() <= 1 or self._says_our_name(text)
        if not addressed:
            self.history.append(Turn(name, text))
            return
        if is_locked() and not is_admin(user_id):
            return
        allowed, _ = await check_rate_limit(user_id)
        if not allowed:
            log.info(f"Live: {name} is rate limited; not answering.")
            self.history.append(Turn(name, text))
            return

        line = text
        if talked_over:
            count = self.interruptions[user_id] = self.interruptions.get(user_id, 0) + 1
            again = "" if count == 1 else f" That's {count} times now."
            line += f"\n[{name} just talked over you while you were speaking.{again}]"
        self.history.append(Turn(name, line))

        reply, first_audio = await self._answer()
        if reply:
            self.history.append(Turn(self.bot.user.display_name, reply, is_bot=True))
            self._mirror(f"🍌 {reply}")
        done = time.monotonic()
        log.info(
            f"🎙️ Live turn ({name}): transcribe {1000 * (heard - ended):.0f}ms, "
            f"first audio {1000 * ((first_audio or done) - ended):.0f}ms after they stopped, "
            f"total {1000 * (done - ended):.0f}ms."
        )

    def _messages(self) -> list:
        from bananabot.context import ChatMessage

        messages = []
        for turn in self.history:
            if turn.is_bot:
                messages.append(ChatMessage(role="assistant", content=turn.text))
            else:
                messages.append(ChatMessage(role="user", content=f"{turn.name}: {turn.text}"))
        return messages

    def _system_prompt(self) -> str:
        from bananabot.context import system_block
        from bananabot.persona_manager import resolve_persona

        persona = resolve_persona(channel_id=self.vc.channel.id)
        return f"{system_block(persona.system_prompt, self.bot.user.display_name)}\n\n{LIVE_PROMPT}"

    async def _answer(self) -> tuple[str, float | None]:
        """Stream the reply, speaking each sentence as it completes.
        Returns the reply and when its first audio was queued."""
        from bananabot.audio import speakable
        from bananabot.generation import generate_response
        from bananabot.tools.speech_tools import MAX_SPEECH_CHARS

        sentences: asyncio.Queue[str | None] = asyncio.Queue()
        spoken_upto = 0
        first_audio: list[float] = []

        def take_sentences(text: str, final: bool) -> None:
            nonlocal spoken_upto
            pending = text[spoken_upto:]
            parts = _SENTENCE_END.split(pending)
            complete = parts if final else parts[:-1]
            for part in complete:
                if part.strip():
                    sentences.put_nowait(part.strip())
            consumed = len(pending) if final else len(pending) - len(parts[-1])
            spoken_upto += consumed

        async def on_update(text: str, _model: str, state: str) -> None:
            if state == "writing":
                take_sentences(text, final=False)

        speaker = asyncio.create_task(self._speak_all(sentences, first_audio))
        try:
            result = await generate_response(
                client=self.bot.client,
                system_prompt=self._system_prompt(),
                messages=self._messages(),
                username="voice",
                bot_name=self.bot.user.display_name,
                on_update=on_update,
                channel_id=self.vc.channel.id,
                tools=None,
                enable_thinking=False,
                show_artifacts=False,
                update_interval=0.1,
            )
            reply = speakable(result.reply, MAX_SPEECH_CHARS * 2)
            take_sentences(result.reply, final=True)
        finally:
            sentences.put_nowait(None)
            await speaker
        return reply, (first_audio[0] if first_audio else None)

    async def _speak_all(self, sentences: asyncio.Queue, first_audio: list[float]) -> None:
        from bananabot import voice_player
        from bananabot.audio import speakable
        from bananabot.tools.speech_tools import MAX_SPEECH_CHARS, synthesize_speech

        while (sentence := await sentences.get()) is not None:
            text = speakable(sentence, MAX_SPEECH_CHARS)
            if not text:
                continue
            try:
                wav = await synthesize_speech(text)
            except Exception as exc:
                log.warning(f"Live speech failed: {exc}")
                continue
            if not self.vc.is_connected():
                return
            await voice_player.enqueue(self.vc, "live reply", wav, live=True)
            if not first_audio:
                first_audio.append(time.monotonic())

    def _mirror(self, text: str) -> None:
        from bananabot.audio_state import is_live_transcript_enabled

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


async def start(bot: discord.Client, vc: ReceivingVoiceClient) -> LiveSession:
    existing = _sessions.get(vc.guild.id)
    if existing is not None:
        return existing
    session = _sessions[vc.guild.id] = LiveSession(bot, vc)
    await session.start()
    return session


async def stop(guild: discord.Guild) -> bool:
    session = _sessions.pop(guild.id, None)
    if session is None:
        return False
    await session.stop()
    return True
