"""
Thin on purpose. Each method resolves the native object (channel, message)
from the namespaced id and makes one discord.py call; the policy — splitting,
retries, what to do on failure — stays in the core. `start`/`stop` run and close
the client on the loop `bootstrap.run` owns.

One adapter per client (`discord_adapter_for`): it holds nothing but the
client, but identity matters for callers that compare or key by adapter.
"""
from __future__ import annotations

import asyncio
import io
import re
import weakref
from typing import TYPE_CHECKING, Any

import discord

from bananabot.interfaces.adapter import (
    AdapterNeedsSetup,
    AdapterStartError,
    ConnectionStatus,
    Contact,
    ContactDirectory,
    Content,
    DeclaresCommands,
    Limits,
    Mentions,
    NativeApprovals,
    OutgoingFile,
    PlatformAdapter,
    ReportsLatency,
    UploadLimits,
)
from bananabot.interfaces.capabilities import (
    Commands,
    Directory,
    Editable,
    History,
    Polls,
    Threads,
    Voice,
    VoiceOverview,
)
from bananabot.platform.discord import PLATFORM
from bananabot.platform.discord.convert import to_conversation, to_message, to_user
from bananabot.interfaces.messages import (
    Conversation,
    Message,
    MessageRef,
    User,
    make_id,
    native_int,
    split_id,
)

if TYPE_CHECKING:
    from bananabot.interfaces.approvals import ApprovalChannel
    from bananabot.interfaces.commands import CommandSpec
    from bananabot.interfaces.reply import ReplySink

# Discord's text cap, and the default (non-boosted) upload cap.
_MAX_MESSAGE_LEN = 2000
_MAX_UPLOAD_BYTES = 25 * 1024 * 1024


def _files(content: Content) -> list[discord.File]:
    return [discord.File(io.BytesIO(f.data), filename=f.filename) for f in content.files]


# A leading unicode or custom emoji on a poll answer ("🍕 Pizza", "<:banana:123> Banana").
_EMOJI_PREFIX_RE = re.compile(
    r"^([\U00010000-\U0010ffff\u2600-\u27bf\u2300-\u23ff\u2b50\u2b55\u200d\ufe0f]+|<a?:[a-zA-Z0-9_]+:[0-9]+>)\s*(.*)$"
)


def _parse_answer_emoji(answer_text: str) -> tuple[str, str | None]:
    """Split a leading emoji off an answer: (cleaned_text, emoji or None)."""
    text = answer_text.strip()
    match = _EMOJI_PREFIX_RE.match(text)
    if match:
        emoji_candidate, rest = match.group(1).strip(), match.group(2).strip()
        if rest:
            return rest, emoji_candidate
    return text, None


def _client_ready(client: Any) -> bool:
    """A logged-in, ready client. Only reads attributes: no network calls."""
    if client is None or getattr(client, "user", None) is None:
        return False
    is_ready = getattr(client, "is_ready", None)
    try:
        return bool(is_ready()) if callable(is_ready) else True
    except Exception:
        return False


class DiscordAdapter(
    PlatformAdapter,
    Editable,
    History,
    Threads,
    Polls,
    Directory,
    Commands,
    Voice,
    VoiceOverview,  # includes VoiceChannels
    Mentions,
    NativeApprovals,
    ContactDirectory,
    ConnectionStatus,
    UploadLimits,
    DeclaresCommands,
    ReportsLatency,
):
    name = PLATFORM
    limits = Limits(_MAX_MESSAGE_LEN, _MAX_UPLOAD_BYTES, "discord")

    def __init__(self, client: discord.Client) -> None:
        self.client = client

    # ── identity & lifecycle ──────────────────────────────────────────────────

    @property
    def self_user(self) -> User:
        return to_user(self.client.user)

    def mention(self, user_id: str, name: str = "") -> str:
        """How to ping a user in a message: `<@id>`."""
        return f"<@{native_int(user_id)}>"

    @property
    def connected(self) -> bool:
        """Logged in and ready (attribute reads only, no network)."""
        return _client_ready(self.client)

    async def start(self) -> None:
        """Log in and run the gateway until the client closes. The loop
        belongs to `bootstrap.run`, so this is `client.start`, not `run`."""
        from bananabot.platform.catalog import credential
        from bananabot.platform.discord.spec import MISSING_TOKEN, TOKEN

        token = credential(PLATFORM, TOKEN.key)
        if not token:
            raise AdapterNeedsSetup(MISSING_TOKEN)
        try:
            await self.client.start(token)
        except discord.LoginFailure as exc:
            raise AdapterStartError("Discord rejected the bot token.") from exc
        except discord.PrivilegedIntentsRequired as exc:
            raise AdapterStartError(
                "Discord refused the Message Content intent; enable it for the bot "
                "in the Discord Developer Portal, then restart."
            ) from exc
        finally:
            # `Client.close` awaits one closing task shared by every caller, so
            # a cancel landing here must not reach it (shield), and a client
            # that is already closed needs nothing.
            if not self.client.is_closed():
                await asyncio.shield(self.client.close())

    async def stop(self) -> None:
        await self.client.close()

    # ── addressing ────────────────────────────────────────────────────────────

    def is_addressed(self, message: Message) -> bool:
        """Mirrors platform/discord/cogs/ask.py:on_message — a DM, an @mention, or a voice note
        replying to one of ours (a voice message can't hold an @mention)."""
        me = self.client.user
        if message.author.id == make_id(PLATFORM, me.id):
            return False
        raw = message.raw
        # The old rule was `not message.guild`, which also covers group DMs
        # (no guild at all); the neutral kind only knows 1:1 DMs.
        if message.conversation.kind == "dm" or (
            hasattr(raw, "guild") and getattr(raw, "guild") is None
        ):
            return True
        content = getattr(raw, "content", "") or ""
        if (
            any(m.id == make_id(PLATFORM, me.id) for m in message.mentions)
            or f"<@{me.id}>" in content
            or f"<@!{me.id}>" in content
        ):
            return True
        is_voice = any(a.is_voice for a in message.attachments)
        reference = getattr(raw, "reference", None)
        resolved = getattr(reference, "resolved", None) if reference else None
        return is_voice and getattr(getattr(resolved, "author", None), "id", None) == me.id

    def reply_sink(self, message: Message) -> "ReplySink":
        """The sink for answering a Discord message: the same one the cog has
        always built from the `discord.Message` itself."""
        from bananabot.platform.discord.reply import DiscordReplySink

        return DiscordReplySink.from_target(self.client, message.raw)

    # ── native lookups ────────────────────────────────────────────────────────

    async def _channel(self, conversation_id: str) -> Any:
        cid = native_int(conversation_id)
        channel = self.client.get_channel(cid)
        if channel is None:
            channel = await self.client.fetch_channel(cid)
        return channel

    async def _message(self, ref: MessageRef) -> discord.Message:
        channel = await self._channel(ref.conversation_id)
        return await channel.fetch_message(native_int(ref.id))

    def _ref(self, message: discord.Message) -> MessageRef:
        return MessageRef(make_id(PLATFORM, message.id), make_id(PLATFORM, message.channel.id))

    # ── PlatformAdapter ───────────────────────────────────────────────────────

    async def send(
        self, conversation: Conversation, content: Content, reply_to: MessageRef | None = None
    ) -> MessageRef:
        channel = await self._channel(conversation.id)
        reference = (
            discord.MessageReference(
                message_id=native_int(reply_to.id),
                channel_id=native_int(reply_to.conversation_id),
                fail_if_not_exists=False,
            )
            if reply_to is not None
            else None
        )
        sent = await channel.send(
            content.text or None, files=_files(content) or None, reference=reference
        )
        return self._ref(sent)

    # ── Editable ──────────────────────────────────────────────────────────────

    async def edit(self, ref: MessageRef, content: Content) -> None:
        message = await self._message(ref)
        await message.edit(content=content.text or None)

    async def delete(self, ref: MessageRef) -> None:
        await (await self._message(ref)).delete()

    # ── History ───────────────────────────────────────────────────────────────

    async def fetch_history(
        self, conversation: Conversation, limit: int, before: str | None = None
    ) -> list[Message]:
        channel = await self._channel(conversation.id)
        before_obj = discord.Object(id=native_int(before)) if before else None
        bot_id = self.client.user.id
        return [
            to_message(m, bot_id=bot_id)
            async for m in channel.history(limit=limit, before=before_obj)
        ]

    async def fetch_message(self, ref: MessageRef) -> Message | None:
        try:
            message = await self._message(ref)
        except (discord.NotFound, discord.HTTPException):
            return None
        return to_message(message, bot_id=self.client.user.id)

    # ── Threads ───────────────────────────────────────────────────────────────

    async def create_thread(self, ref: MessageRef, name: str) -> Conversation:
        thread = await (await self._message(ref)).create_thread(name=name)
        return to_conversation(thread)

    # ── Approvals ─────────────────────────────────────────────────────────────

    async def approval_channel(self, conversation: Conversation) -> "ApprovalChannel":
        """Approval prompts here are a message answered with ✅ / ❌ reactions
        (the cog feeds them to `AuthorizationManager.handle_reaction`)."""
        from bananabot.platform.discord.approvals import DiscordReactionApprovals

        return DiscordReactionApprovals(await self._channel(conversation.id))

    # ── Polls ─────────────────────────────────────────────────────────────────

    async def create_poll(
        self,
        conversation: Conversation,
        question: str,
        answers: list[str],
        *,
        duration_hours: int = 24,
        multiple: bool = False,
    ) -> MessageRef:
        from datetime import timedelta

        poll = discord.Poll(
            question=question, duration=timedelta(hours=duration_hours), multiple=multiple
        )
        for answer in answers:
            text, emoji = _parse_answer_emoji(answer)
            if len(text) > 55:
                text = text[:52] + "..."
            if not text:
                text, emoji = answer[:55], None
            try:
                if emoji:
                    poll.add_answer(text=text, emoji=emoji)
                else:
                    poll.add_answer(text=text)
            except Exception:
                # Fallback to plain text if the emoji doesn't parse.
                poll.add_answer(text=answer[:55])
        channel = await self._channel(conversation.id)
        try:
            return self._ref(await channel.send(poll=poll))
        except discord.Forbidden as err:
            raise PermissionError("not allowed to send polls here") from err

    # ── Directory ─────────────────────────────────────────────────────────────

    async def find_member(self, conversation: Conversation, query: str) -> list[User]:
        channel = await self._channel(conversation.id)
        guild = getattr(channel, "guild", None)
        if guild is None:
            return []
        needle = query.lower()
        return [
            to_user(m)
            for m in guild.members
            if needle in m.display_name.lower() or needle in m.name.lower()
        ]

    async def find_channel(self, conversation: Conversation, query: str) -> list[Conversation]:
        channel = await self._channel(conversation.id)
        guild = getattr(channel, "guild", None)
        if guild is None:
            return []
        needle = query.lower().lstrip("#")
        pool = list(guild.channels) + list(getattr(guild, "threads", []))
        return [
            to_conversation(c)
            for c in pool
            if not isinstance(c, discord.CategoryChannel)
            and needle in (getattr(c, "name", "") or "").lower()
        ]

    async def find_role(self, conversation: Conversation, query: str) -> list[str]:
        channel = await self._channel(conversation.id)
        guild = getattr(channel, "guild", None)
        if guild is None:
            return []
        needle = query.lower().lstrip("@")
        return [r.name for r in guild.roles if not r.is_default() and needle in r.name.lower()]

    # ── Contacts ──────────────────────────────────────────────────────────────

    async def find_contacts(self, query: str, requester_id: str) -> list[Contact]:
        """People and text channels by name or id, limited to what the person
        asking could reach themselves: a member finds who and what they can see
        in the servers they share with the bot; someone from another platform
        finds channels open to everyone; the admin finds everything."""
        from bananabot.access.account import is_admin

        platform, native = split_id(requester_id)
        admin = is_admin(requester_id)
        needle = query.lower()

        def matches(item: Any, *names: str | None) -> bool:
            return needle == str(item.id) or any(needle in n.lower() for n in names if n)

        found: dict[str, Contact] = {}
        for guild in self.client.guilds:
            viewer: Any = guild.default_role
            if platform == PLATFORM and not admin:
                viewer = guild.get_member(int(native))
                if viewer is None:
                    continue
            for member in guild.members:
                if not member.bot and matches(member, member.display_name, member.name):
                    pid = make_id(PLATFORM, member.id)
                    found.setdefault(pid, Contact(pid, member.display_name, "person", "Discord", member.name))
            for channel in guild.text_channels:
                if not matches(channel, channel.name):
                    continue
                allowed = channel.permissions_for(viewer)
                if admin or (allowed.view_channel and allowed.send_messages):
                    cid = make_id(PLATFORM, channel.id)
                    found[cid] = Contact(cid, channel.name, "channel", guild.name)
        return list(found.values())

    async def open_contact(self, contact: Contact) -> Conversation:
        if contact.kind == "channel":
            return to_conversation(await self._channel(contact.id))
        uid = native_int(contact.id)
        user = self.client.get_user(uid) or await self.client.fetch_user(uid)
        return to_conversation(user.dm_channel or await user.create_dm())

    # ── Commands ──────────────────────────────────────────────────────────────

    # Neutral commands Discord serves natively, by name. A new neutral command
    # must be added here (with its slash command in a cog) or the contract
    # test fails: that is the point.
    native_commands = frozenset(
        {"help", "ftg", "info", "tldr", "translate", "reminders", "roast", "summary"}
    )
    # Neutral commands left as `!name` text here too: linking the admin's chat
    # is the same message on every platform.
    text_commands = frozenset({"link"})

    async def register_commands(self, specs: "list[CommandSpec]") -> set[str]:
        """Discord already serves every neutral command through its cogs, so
        nothing is added to the tree here: `help`, `ftg`, `tldr`, `translate`
        and `reminders` are slash commands, `roast` and `summary` the 🍌 and 📝
        reactions, `info` the "Reply details" message menu. Those are reported
        as served, so typing `!help` into Discord chat runs nothing; a new
        neutral command gets its native form in a cog, not here."""
        return set(self.native_commands)

    # ── Voice ─────────────────────────────────────────────────────────────────

    async def send_voice(
        self, conversation: Conversation, audio: bytes, duration: float
    ) -> MessageRef:
        """Sent as an audio file attachment; `duration` is unused because
        Discord derives it from the file."""
        content = Content(files=(OutgoingFile("voice.ogg", audio),))
        return await self.send(conversation, content)

    # ── VoiceChannels ─────────────────────────────────────────────────────────
    # Thin wrappers over voice_player, which owns the queueing and idle logic.

    async def _member(self, conversation: Conversation, user: User) -> Any:
        guild = getattr((await self._channel(conversation.id)), "guild", None)
        if guild is None:
            return None
        uid = native_int(user.id)
        member = guild.get_member(uid)
        if member is None:
            try:
                member = await guild.fetch_member(uid)
            except discord.HTTPException:
                return None
        return member

    async def join_voice(self, conversation: Conversation, user: User) -> str | None:
        from bananabot.platform.discord.voice import voice_player

        if getattr(await self._channel(conversation.id), "guild", None) is None:
            return "voice channels only exist in servers, not here."
        member = await self._member(conversation, user)
        if member is None:
            return "could not find the requester in this server."
        result = await voice_player.connect(member)
        return result if isinstance(result, str) else None

    async def play_audio(self, conversation: Conversation, label: str, audio: bytes) -> str:
        from bananabot.platform.discord.voice import voice_player

        channel = await self._channel(conversation.id)
        guild = getattr(channel, "guild", None)
        vc = guild.voice_client if guild is not None else None
        if vc is None:
            return "not connected to a voice channel."
        return await voice_player.enqueue(vc, label, audio)

    async def leave_voice(self, conversation: Conversation) -> str:
        from bananabot.platform.discord.voice import voice_player

        guild = getattr(await self._channel(conversation.id), "guild", None)
        if guild is None:
            return "voice channels only exist in servers."
        return await voice_player.leave(guild)

    def voice_sessions(self) -> list:
        from bananabot.platform.discord.voice import voice_player

        return voice_player.sessions(self.client)

    async def leave_all_voice(self) -> int:
        from bananabot.platform.discord.voice import voice_player

        return await voice_player.leave_all(self.client)

    @property
    def latency(self) -> float | None:
        """Gateway latency in seconds (nan before the first heartbeat)."""
        return getattr(self.client, "latency", None)

    # ── Per-conversation limits ───────────────────────────────────────────────

    def upload_limit_for(self, conversation: Conversation) -> int:
        """The guild's own upload allowance (boosts raise it). DMs and unknown
        channels get 10 MB — deliberately below `limits.max_upload_bytes`, to
        keep what the image tools have always assumed there. Uses the bound
        request's live channel when it is the one asked about, else the cache,
        so it never blocks."""
        from bananabot.platform.discord.request import handles

        channel = handles().channel
        if channel is None or make_id(PLATFORM, getattr(channel, "id", 0)) != conversation.id:
            channel = self.client.get_channel(native_int(conversation.id))
        guild = getattr(channel, "guild", None)
        return int(getattr(guild, "filesize_limit", 10 * 1024 * 1024))

_ADAPTERS: "weakref.WeakKeyDictionary[Any, DiscordAdapter]" = weakref.WeakKeyDictionary()


def discord_adapter_for(client: Any) -> DiscordAdapter:
    """The one adapter for `client`. Falls back to an uncached adapter for a
    client that can't be weak-referenced (a test double using __slots__)."""
    try:
        return _ADAPTERS.setdefault(client, DiscordAdapter(client))
    except TypeError:
        return DiscordAdapter(client)
