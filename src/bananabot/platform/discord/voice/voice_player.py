"""
voice_player.py — playing clips into Discord voice channels, one queue per guild.

Shared by the /voice commands (platform/discord/cogs/voice.py) and the model's voice tools
(tools/voice_tools.py), so a song queued by one and a line spoken by the
other wait their turn in the same line rather than talking over each other.

Clips are encoded to Opus up front (audio.opus_packets) and handed to
discord.py as an `is_opus()` source: discord.py then sends the packets as
they are and never builds its own encoder, which is what would otherwise
need the system libopus. Encoding a whole clip first costs a moment before
it starts; in exchange playback can't stutter on a busy CPU.
"""
from __future__ import annotations

import asyncio
from collections import deque
from dataclasses import dataclass, field

import discord

from bananabot.audio.audio import AudioError, format_seconds, opus_packets
from bananabot.settings.config import config
from bananabot.log import get_logger

log = get_logger(__name__)

# How long to linger after the queue runs dry is config.voice_idle_disconnect_seconds
# (admin panel): long enough that a follow-up request doesn't pay for a
# reconnect, short enough that an idle bot doesn't sit in the channel forever.

OPUS_FRAME_SECONDS = 0.02


class _PacketSource(discord.AudioSource):
    def __init__(self, clip: "Clip") -> None:
        self._clip = clip

    def read(self) -> bytes:
        clip = self._clip
        if clip.position >= len(clip.packets):
            return b""
        packet = clip.packets[clip.position]
        clip.position += 1
        return packet

    def is_opus(self) -> bool:
        return True


@dataclass
class Clip:
    label: str
    packets: list[bytes]
    # Spoken by a live session (live_session.py): plays ahead of music, and
    # is what "the bot is talking" means when someone talks over it.
    live: bool = False
    # What a live clip says, and — once it's been cut off — how much of it
    # was heard (0.0 for a clip dropped before it played).
    text: str = ""
    heard: float | None = None
    position: int = 0  # packets sent so far

    def spoken_text(self) -> str:
        """The words that actually went out: all of them unless interrupted."""
        if self.heard is None:
            return self.text
        words = self.text.split()
        kept = words[: int(len(words) * self.heard)]
        return " ".join(kept) + "—" if kept else ""

    @property
    def seconds(self) -> float:
        return len(self.packets) * OPUS_FRAME_SECONDS


@dataclass
class GuildPlayer:
    guild_id: int
    queue: deque[Clip] = field(default_factory=deque)
    current: Clip | None = None
    idle_task: asyncio.Task | None = None


_players: dict[int, GuildPlayer] = {}


def player_for(guild: discord.Guild) -> GuildPlayer:
    return _players.setdefault(guild.id, GuildPlayer(guild.id))


def _voice_client(guild: discord.Guild) -> discord.VoiceClient | None:
    vc = guild.voice_client
    return vc if isinstance(vc, discord.VoiceClient) and vc.is_connected() else None


async def connect(member: discord.Member) -> discord.VoiceClient | str:
    """The guild's voice client, in `member`'s channel; an error string if not possible."""
    voice = getattr(member, "voice", None)
    channel = getattr(voice, "channel", None)
    if channel is None:
        return "You need to be in a voice channel first."

    me = member.guild.me
    perms = channel.permissions_for(me) if me else None
    if perms is not None and not (perms.connect and perms.speak):
        return f"I don't have permission to connect and speak in {channel.mention}."

    from bananabot.platform.discord.voice.voice_receive import ReceivingVoiceClient

    vc = _voice_client(member.guild)
    try:
        if vc is None:
            # Always the receiving client, so /voice live can start listening
            # without a reconnect; it hears nothing until asked to.
            vc = await channel.connect(cls=ReceivingVoiceClient, self_deaf=True)
            log.info(f"🔊 Joined voice channel #{channel.name} in {member.guild.name}.")
        elif vc.channel != channel:
            await vc.move_to(channel)
            log.info(f"🔊 Moved to voice channel #{channel.name} in {member.guild.name}.")
    except (discord.ClientException, asyncio.TimeoutError, RuntimeError) as exc:
        log.warning(f"Could not join voice in {member.guild.name}: {exc}")
        return f"Could not join {channel.mention}: {exc}"
    return vc


async def enqueue(
    vc: discord.VoiceClient, label: str, data: bytes, *, live: bool = False, text: str = "",
    queued: list | None = None,
) -> str:
    """Encode `data` and queue it; returns a line saying what happened.
    A live clip goes ahead of every queued non-live one. The Clip itself is
    appended to `queued` when given, so a caller can tell later how much of
    it was heard."""
    try:
        packets, truncated = await asyncio.to_thread(
            opus_packets, data, config.max_voice_playback_seconds,
            config.voice_volume_percent / 100.0,
        )
    except AudioError as exc:
        return f"Could not play {label}: {exc}"
    if not packets:
        return f"{label} has no audio to play."

    player = player_for(vc.guild)
    clip = Clip(label, packets, live=live, text=text)
    if queued is not None:
        queued.append(clip)
    if live:
        position = next((i for i, queued in enumerate(player.queue) if not queued.live), len(player.queue))
        player.queue.insert(position, clip)
    else:
        player.queue.append(clip)
    if player.idle_task:
        player.idle_task.cancel()
        player.idle_task = None
    cut = f" (first {format_seconds(clip.seconds)} only)" if truncated else ""
    if vc.is_playing() or player.current is not None:
        return f"Queued {label}{cut} at position {len(player.queue)}."
    _play_next(vc)
    return f"Playing {label} ({format_seconds(clip.seconds)}){cut} in {vc.channel.mention}."


def _play_next(vc: discord.VoiceClient) -> None:
    player = player_for(vc.guild)
    if not vc.is_connected():
        player.queue.clear()
        player.current = None
        return
    if not player.queue:
        player.current = None
        if config.voice_idle_disconnect_seconds > 0:
            player.idle_task = asyncio.get_running_loop().create_task(_idle_disconnect(vc))
        return

    player.current = player.queue.popleft()
    loop = asyncio.get_running_loop()

    def after(error: Exception | None) -> None:
        # Called on discord.py's player thread.
        if error:
            log.warning(f"Voice playback error in {vc.guild.name}: {error}")
        loop.call_soon_threadsafe(_play_next, vc)

    vc.play(_PacketSource(player.current), after=after)


def interrupt_live(guild: discord.Guild) -> bool:
    """Cut the bot off mid-sentence: the live clip playing stops where it is,
    queued live clips are dropped, and each records how much was heard.
    Music queued behind them is left alone. True if anything was cut."""
    player = player_for(guild)
    cut = False
    for clip in [c for c in player.queue if c.live]:
        clip.heard = 0.0
        player.queue.remove(clip)
        cut = True
    current = player.current
    if current is not None and current.live:
        current.heard = current.position / max(1, len(current.packets))
        cut = True
        vc = _voice_client(guild)
        if vc is not None:
            vc.stop()  # fires `after`, which moves on to whatever is next
    return cut


async def _idle_disconnect(vc: discord.VoiceClient) -> None:
    seconds = config.voice_idle_disconnect_seconds
    try:
        await asyncio.sleep(seconds)
    except asyncio.CancelledError:
        return
    player = player_for(vc.guild)
    if vc.is_connected() and not vc.is_playing() and not player.queue:
        await vc.disconnect()
        log.info(f"🔇 Left voice in {vc.guild.name} after {seconds}s idle.")


def skip(guild: discord.Guild) -> str:
    vc = _voice_client(guild)
    player = player_for(guild)
    if vc is None or player.current is None:
        return "Nothing is playing."
    label = player.current.label
    vc.stop()  # fires `after`, which starts the next clip
    return f"Skipped {label}."


def stop(guild: discord.Guild) -> str:
    vc = _voice_client(guild)
    player = player_for(guild)
    dropped = len(player.queue)
    player.queue.clear()
    if vc is None or player.current is None:
        return "Nothing is playing."
    vc.stop()
    return f"Stopped, and cleared {dropped} queued clip(s)." if dropped else "Stopped."


async def leave(guild: discord.Guild) -> str:
    from bananabot.platform.discord.voice import live_session

    await live_session.stop(guild)
    vc = _voice_client(guild)
    player = player_for(guild)
    player.queue.clear()
    player.current = None
    if player.idle_task:
        player.idle_task.cancel()
        player.idle_task = None
    if vc is None:
        return "I'm not in a voice channel."
    await vc.disconnect()
    return "Left the voice channel."


def describe_queue(guild: discord.Guild) -> str:
    player = player_for(guild)
    if player.current is None and not player.queue:
        return "Nothing is playing."
    lines = []
    if player.current is not None:
        lines.append(f"▶️ {player.current.label} ({format_seconds(player.current.seconds)})")
    lines += [
        f"{i}. {clip.label} ({format_seconds(clip.seconds)})"
        for i, clip in enumerate((c for c in player.queue if not c.live), 1)
    ]
    return "\n".join(lines)


@dataclass
class Session:
    guild: str
    channel: str
    now_playing: str | None
    queued: int
    live: bool = False


def sessions(bot: discord.Client) -> list[Session]:
    """Every voice channel the bot is in right now, for the admin panel."""
    out = []
    for vc in bot.voice_clients:
        if not isinstance(vc, discord.VoiceClient) or not vc.is_connected():
            continue
        from bananabot.platform.discord.voice.live_session import session_for

        player = player_for(vc.guild)
        out.append(Session(
            guild=vc.guild.name,
            channel=getattr(vc.channel, "name", "?"),
            now_playing=player.current.label if player.current else None,
            queued=len(player.queue),
            live=session_for(vc.guild) is not None,
        ))
    return out


async def leave_all(bot: discord.Client) -> int:
    """Leave every voice channel; returns how many were left."""
    left = 0
    for vc in list(bot.voice_clients):
        guild = getattr(vc, "guild", None)
        if guild is not None:
            await leave(guild)
            left += 1
    return left


def is_alone(vc: discord.VoiceClient) -> bool:
    """Nobody but bots left listening in the bot's channel."""
    members = getattr(vc.channel, "members", None) or []
    return not any(not m.bot for m in members)
