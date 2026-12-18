"""
adapter.py — `DiscordAdapter`, the Discord implementation of `PlatformAdapter`
and of every optional capability Discord genuinely has.

Thin on purpose. Each method resolves the native object (channel, message)
from the namespaced id and makes one discord.py call; the policy — splitting,
retries, what to do on failure — stays in the core. `start`/`stop` are no-ops
until the entry point hands the client's lifecycle to the adapter.

One adapter per client (`discord_adapter_for`): it holds nothing but the
client, but identity matters for callers that compare or key by adapter.
"""
from __future__ import annotations

import asyncio
import io
import weakref
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from typing import Any, AsyncIterator

import discord

from bananabot.platform.adapter import Content, Limits, OutgoingFile
from bananabot.platform.discord import PLATFORM
from bananabot.platform.discord.convert import to_conversation, to_message, to_user
from bananabot.platform.model import (
    Conversation,
    Message,
    MessageRef,
    User,
    make_id,
    native_int,
)

# Discord's text cap, and the default (non-boosted) upload cap.
_MAX_MESSAGE_LEN = 2000
_MAX_UPLOAD_BYTES = 25 * 1024 * 1024


def _files(content: Content) -> list[discord.File]:
    return [discord.File(io.BytesIO(f.data), filename=f.filename) for f in content.files]


class DiscordAdapter:
    name = PLATFORM
    limits = Limits(_MAX_MESSAGE_LEN, _MAX_UPLOAD_BYTES, "discord")

    def __init__(self, client: discord.Client) -> None:
        self.client = client

    # ── identity & lifecycle ──────────────────────────────────────────────────

    @property
    def self_user(self) -> User:
        return to_user(self.client.user)

    async def start(self) -> None:
        """No-op: main.py still runs the client."""

    async def stop(self) -> None:
        """No-op: main.py still owns the client's shutdown."""

    # ── addressing ────────────────────────────────────────────────────────────

    def is_addressed(self, message: Message) -> bool:
        """Mirrors cogs/ask.py:on_message — a DM, an @mention, or a voice note
        replying to one of ours (a voice message can't hold an @mention)."""
        me = self.client.user
        if message.author.id == make_id(PLATFORM, me.id):
            return False
        if message.conversation.kind == "dm":
            return True
        raw = message.raw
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

    # ── Typing ────────────────────────────────────────────────────────────────

    def typing(self, conversation: Conversation) -> AbstractAsyncContextManager[None]:
        @asynccontextmanager
        async def _typing() -> AsyncIterator[None]:
            channel = await self._channel(conversation.id)
            async with channel.typing():
                yield

        return _typing()

    # ── Threads ───────────────────────────────────────────────────────────────

    async def create_thread(self, ref: MessageRef, name: str) -> Conversation:
        thread = await (await self._message(ref)).create_thread(name=name)
        return to_conversation(thread)

    # ── Reactions ─────────────────────────────────────────────────────────────

    async def add_reaction(self, ref: MessageRef, emoji: str) -> None:
        await (await self._message(ref)).add_reaction(emoji)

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
            poll.add_answer(text=answer)
        channel = await self._channel(conversation.id)
        return self._ref(await channel.send(poll=poll))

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

    # ── Commands ──────────────────────────────────────────────────────────────

    async def register_commands(self, commands: list[Any]) -> None:
        """Adds app commands to the client's tree and syncs it."""
        tree = getattr(self.client, "tree", None)
        if tree is None:
            raise RuntimeError("this Discord client has no command tree")
        for command in commands:
            tree.add_command(command)
        await tree.sync()

    # ── Voice ─────────────────────────────────────────────────────────────────

    async def send_voice(
        self, conversation: Conversation, audio: bytes, duration: float
    ) -> MessageRef:
        """Sent as an audio file attachment; `duration` is unused because
        Discord derives it from the file."""
        content = Content(files=(OutgoingFile("voice.ogg", audio),))
        return await self.send(conversation, content)

    # ── Interactive ───────────────────────────────────────────────────────────

    async def prompt(
        self,
        conversation: Conversation,
        text: str,
        options: list[tuple[str, str]],
        *,
        to: User | None = None,
        timeout: float = 120.0,
    ) -> str | None:
        """Buttons labelled by option, answered by `to` (anyone when None)."""
        channel = await self._channel(conversation.id)
        loop = asyncio.get_running_loop()
        answer: asyncio.Future[str] = loop.create_future()
        view = discord.ui.View(timeout=timeout)

        def make_button(option_id: str, label: str) -> discord.ui.Button:
            button: discord.ui.Button = discord.ui.Button(label=label)

            async def callback(interaction: discord.Interaction) -> None:
                if to is not None and make_id(PLATFORM, interaction.user.id) != to.id:
                    await interaction.response.send_message("Not for you.", ephemeral=True)
                    return
                if not answer.done():
                    answer.set_result(option_id)
                await interaction.response.defer()

            button.callback = callback  # type: ignore[assignment]
            return button

        for option_id, label in options:
            view.add_item(make_button(option_id, label))
        message = await channel.send(text, view=view)
        try:
            return await asyncio.wait_for(answer, timeout)
        except asyncio.TimeoutError:
            return None
        finally:
            view.stop()
            try:
                await message.edit(view=None)
            except discord.HTTPException:
                pass


_ADAPTERS: "weakref.WeakKeyDictionary[Any, DiscordAdapter]" = weakref.WeakKeyDictionary()


def discord_adapter_for(client: Any) -> DiscordAdapter:
    """The one adapter for `client`. Falls back to an uncached adapter for a
    client that can't be weak-referenced (a test double using __slots__)."""
    try:
        return _ADAPTERS.setdefault(client, DiscordAdapter(client))
    except TypeError:
        return DiscordAdapter(client)
