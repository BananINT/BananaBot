"""
The Discord `ReplySink`, one class per kind of thing a request can come from:

  - `discord.Message` (`DiscordReplySink`): the first message is a reply to it,
    later ones plain channel sends.
  - `discord.Interaction` (`InteractionReplySink`): the first message is the
    interaction's original response (edited into place, then re-read), later
    ones are followups, and private notices are ephemeral followups.
  - `ChannelTarget` (`ChannelReplySink`): a request nobody sent (a reminder,
    banter): every message is a plain channel send.

`DiscordReplySink.from_target` picks the class.
"""
from __future__ import annotations

import asyncio
import io
from contextlib import contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Awaitable, Callable, Iterable, Iterator

import discord

from bananabot.log import get_logger
from bananabot.interfaces.adapter import Content
from bananabot.platform.discord import PLATFORM
from bananabot.platform.discord.convert import to_conversation
from bananabot.interfaces.messages import Conversation, MessageRef, User, make_id
from bananabot.interfaces.reply import (
    CancelledOperation,
    EmptyMessageRejected,
    MessageGone,
    ReplySink,
    SentMessage,
)

if TYPE_CHECKING:
    from bananabot.interfaces.request import RequestContext

log = get_logger(__name__)

# What `LiveView` hands the raw `send_first=` / `send_next=` callables.
RawSender = Callable[..., Awaitable[Any]]


@dataclass
class ChannelTarget:
    """A request nobody sent: the bot addressing a channel on its own account.

    `run_managed_request` reads who asked and where to answer off the
    Interaction or Message that triggered it. A reminder has neither — it is
    fired by a clock, hours after the request that scheduled it, and that
    request may have been a slash command (no message to reply to) or a
    message since deleted. Carrying the same three facts by hand keeps every
    other part of the pipeline — the queue, the channel lock, /ftg, the live
    view, the context budget — exactly as it is for a request with a person
    behind it.

    The reply is a plain message rather than a reply-to-something, which is
    also the honest rendering: there is nothing in the channel it answers.
    """

    channel: discord.abc.Messageable
    requester_id: int
    requester_name: str

    @property
    def guild(self) -> discord.Guild | None:
        return getattr(self.channel, "guild", None)


def _body(content: str, files: list[discord.File] | None) -> str:
    """Discord refuses a message that is empty without files."""
    return (content or "").strip() or ("\u200b" if files else "...")


def _discord_files(content: Content) -> list[discord.File] | None:
    """Fresh `discord.File`s for one request: a File's buffer is consumed by
    the call it is sent with, so every attempt needs its own."""
    if not content.files:
        return None
    return [discord.File(io.BytesIO(f.data), filename=f.filename) for f in content.files]


_CAPABILITIES: frozenset[str] | None = None


def _discord_capabilities() -> frozenset[str]:
    """What the Discord adapter implements, computed once. Protocol checks
    only look at the class, so no client is needed."""
    global _CAPABILITIES
    if _CAPABILITIES is None:
        from bananabot.platform.capabilities import capabilities_of
        from bananabot.platform.discord.adapter import DiscordAdapter

        _CAPABILITIES = capabilities_of(DiscordAdapter(None))  # type: ignore[arg-type]
    return _CAPABILITIES


class DiscordReplySink(ReplySink):

    def __init__(
        self,
        *,
        bot: Any = None,
        target: Any = None,
        channel: Any = None,
        guild: discord.Guild | None = None,
        extra_users: Iterable[Any] = (),
        requester_id: int = 0,
        requester_name: str = "",
        send_first: RawSender,
        send_next: RawSender,
        can_thread: bool = False,
    ) -> None:
        # Imported here: DiscordAdapter pulls in the whole adapter module, which
        # nothing about building a sink should have to wait for at import time.
        from bananabot.platform.discord.adapter import DiscordAdapter

        self.limits = DiscordAdapter.limits
        self.capabilities = _discord_capabilities()
        self.bot = bot
        self.target = target
        self.channel = channel
        self._guild = guild
        self._extra_users = list(extra_users)
        self._requester_id = requester_id
        self._first = send_first
        self._next = send_next
        # Threads hang off a guild message; a DM has nowhere to put one.
        self.thread_here = can_thread
        self.conversation: Conversation = to_conversation(channel)
        self.requester = (
            User(make_id(PLATFORM, requester_id), requester_name or "") if requester_id else None
        )

    # ── Construction ──────────────────────────────────────────────────────

    @classmethod
    def from_target(
        cls,
        bot: Any,
        target: discord.Interaction | discord.Message | ChannelTarget,
        requester_id: int | None = None,
        requester_name: str | None = None,
    ) -> "DiscordReplySink":
        """The sink for a request's trigger. `requester_id` overrides who the
        request is attributed to (a reaction's target is the message reacted
        to, not the reactor)."""
        if isinstance(target, discord.Interaction):
            kind: type[DiscordReplySink] = InteractionReplySink
        elif isinstance(target, ChannelTarget):
            kind = ChannelReplySink
        else:
            kind = DiscordReplySink
        if requester_id is None:
            requester_id, requester_name = kind._asker(target)
        channel = target.channel
        send_first, send_next = kind._senders(target, channel)

        known_users: list[Any] = []
        author = kind._author(target)
        if author:
            known_users.append(author)
        if getattr(target, "mentions", None):
            known_users.extend(getattr(target, "mentions"))

        return kind(
            bot=bot,
            target=target,
            channel=channel,
            guild=getattr(channel, "guild", None) or getattr(target, "guild", None),
            extra_users=known_users,
            requester_id=requester_id,
            requester_name=requester_name or "",
            send_first=send_first,
            send_next=send_next,
            # Threads hang off a guild message; a DM has nowhere to put one.
            can_thread=bool(target.guild),
        )

    # ── What differs by trigger ───────────────────────────────────────────

    @staticmethod
    def _asker(target: Any) -> tuple[int, str]:
        return target.author.id, target.author.display_name

    @staticmethod
    def _author(target: Any) -> Any:
        return getattr(target, "author", None)

    @staticmethod
    def _senders(target: Any, channel: Any) -> tuple[RawSender, RawSender]:
        """The raw first and later send of a reply to `target`."""

        async def send_first(content: str, files: list[discord.File] | None = None) -> discord.Message:
            content = _body(content, files)
            return await target.reply(content, files=files or None, suppress_embeds=True)

        async def send_next(content: str, files: list[discord.File] | None = None) -> discord.Message:
            content = _body(content, files)
            return await target.channel.send(content, files=files or None, suppress_embeds=True)

        return send_first, send_next

    @property
    def _error_fallback(self) -> Any:
        """Where a private error goes when the requester can't be DMed."""
        return self.target

    @property
    def bot_name(self) -> str:  # type: ignore[override]
        user = getattr(self.bot, "user", None)
        return user.display_name if user else ""

    # ── Keys ──────────────────────────────────────────────────────────────

    @property
    def channel_key(self) -> int:
        return self.channel.id

    @property
    def requester_key(self) -> int:
        return self._requester_id

    @property
    def anchor_native_id(self) -> int:
        return self.target.id if isinstance(self.target, discord.Message) else 0

    # ── Sending ───────────────────────────────────────────────────────────

    def _sent(self, message: Any) -> SentMessage:
        # getattr: the lightweight fakes the tests hand in have no id.
        ref = MessageRef(make_id(PLATFORM, getattr(message, "id", 0)), self.conversation.id)
        return SentMessage(ref, message)

    @staticmethod
    def _reraise_empty(err: discord.HTTPException) -> None:
        # 50006: "Cannot send an empty message".
        if err.code == 50006:
            raise EmptyMessageRejected() from err
        raise err

    async def send_first(self, content: Content) -> SentMessage:
        try:
            return self._sent(await self._first(content.text, _discord_files(content)))
        except discord.HTTPException as err:
            self._reraise_empty(err)
            raise  # unreachable; keeps type checkers honest

    async def send_next(self, content: Content) -> SentMessage:
        try:
            return self._sent(await self._next(content.text, _discord_files(content)))
        except discord.HTTPException as err:
            self._reraise_empty(err)
            raise

    async def edit(self, sent: SentMessage, content: Content) -> SentMessage:
        message = sent.raw
        kwargs: dict = {"content": content.text}
        if content.files:
            # `attachments` defaults to a sentinel meaning "leave alone";
            # passing None/[] would clear whatever is already there.
            kwargs["attachments"] = _discord_files(content)
        if not isinstance(message, discord.InteractionMessage):
            kwargs["suppress"] = True
        try:
            await message.edit(**kwargs)
        except TypeError:
            kwargs.pop("suppress", None)
            await message.edit(**kwargs)
        except discord.NotFound as err:
            # Target message was deleted during generation; the caller
            # recovers by creating a new message.
            raise MessageGone() from err
        except discord.RateLimited as rl:
            log.debug(f"Discord rate limited live edit: {rl.retry_after}s")
        except discord.HTTPException as err:
            if err.code == 50006:
                kwargs["content"] = "​"
                try:
                    await message.edit(**kwargs)
                except Exception:
                    pass
            elif err.status == 429:
                log.debug(f"Discord 429 rate limit on edit: {err}")
            else:
                raise
        return sent

    def format_outgoing(self, text: str) -> str:
        from bananabot.platform.discord.mentions import resolve_discord_mentions

        guild = self._guild
        if guild is None:
            try:
                from bananabot.platform.discord.request import current_discord

                guild = current_discord().guild
            except Exception:
                guild = None
        return resolve_discord_mentions(text, guild, self._extra_users)

    async def typing_loop(self) -> None:
        """Send typing indicator repeatedly until cancelled."""
        try:
            while True:
                await self.channel.typing()
                await asyncio.sleep(8)
        except asyncio.CancelledError:
            pass
        except Exception:
            pass

    # ── Beyond the reply ──────────────────────────────────────────────────

    async def post_trace(self, first: SentMessage, name: str, text: str) -> None:
        from bananabot.rendering.markdown_text import split_message

        thread = await first.raw.create_thread(name=name, auto_archive_duration=60)
        # Send logs in chunks if needed
        for chunk in split_message(text, self.limits.max_message_len):
            await thread.send(content=chunk)

    async def notice_private(self, text: str) -> None:
        from bananabot.platform.discord.private_notices import send_private_error

        await send_private_error(self.bot, self._requester_id, text, fallback=self._error_fallback)

    async def notify_cancelled(self, op: CancelledOperation) -> None:
        from bananabot.platform.discord.private_notices import send_cancellation_dms

        await send_cancellation_dms(self.bot, op, self.channel)

    def environment_note(self) -> str:
        from bananabot.platform.discord.channel_prompt import environment_tag

        return environment_tag(self.target)

    @contextmanager
    def bind_request(self, anchor_message_id: int = 0) -> Iterator["RequestContext"]:
        from bananabot.platform.discord.request import bind_discord

        name = self.requester.name if self.requester is not None else ""
        with bind_discord(
            self.bot, self.channel, self._requester_id, name,
            anchor_message_id=anchor_message_id,
        ) as ctx:
            yield ctx


class InteractionReplySink(DiscordReplySink):
    shows_progress = True  # Discord shows its own "thinking" bubble

    @staticmethod
    def _asker(target: discord.Interaction) -> tuple[int, str]:
        return target.user.id, target.user.display_name

    @staticmethod
    def _author(target: discord.Interaction) -> Any:
        return target.user

    @staticmethod
    def _senders(target: discord.Interaction, channel: Any) -> tuple[RawSender, RawSender]:
        async def send_first(content: str, files: list[discord.File] | None = None) -> discord.Message:
            kwargs: dict = {"content": _body(content, files)}
            if files:
                kwargs["attachments"] = files
            await target.edit_original_response(**kwargs)
            return await target.original_response()

        async def send_next(content: str, files: list[discord.File] | None = None) -> discord.Message:
            kwargs: dict = {"content": _body(content, files), "wait": True, "suppress_embeds": True}
            if files:
                kwargs["files"] = files
            return await target.followup.send(**kwargs)

        return send_first, send_next

    @property
    def channel_key(self) -> int:
        return self.target.channel_id

    async def notice_private(self, text: str) -> None:
        await self.target.followup.send(text, ephemeral=True)

    async def notice_ephemeral(self, text: str) -> None:
        await self.target.followup.send(text, ephemeral=True)

    async def report_error(self, text: str, *, started: bool) -> None:
        if not started:
            await self.target.edit_original_response(content=text)
        else:
            await self.target.followup.send(text, ephemeral=True)


class ChannelReplySink(DiscordReplySink):
    @staticmethod
    def _asker(target: ChannelTarget) -> tuple[int, str]:
        return target.requester_id, target.requester_name

    @staticmethod
    def _senders(target: ChannelTarget, channel: Any) -> tuple[RawSender, RawSender]:
        async def send(content: str, files: list[discord.File] | None = None) -> discord.Message:
            content = _body(content, files)
            return await channel.send(content, files=files or None, suppress_embeds=True)

        return send, send

    @property
    def _error_fallback(self) -> Any:
        return self.channel

    def environment_note(self) -> str:
        from bananabot.platform.discord.channel_prompt import environment_tag

        # A ChannelTarget is not a thing environment_tag can read a channel
        # off, so it is handed the channel itself — the branch it already has
        # for a bare Messageable.
        return environment_tag(self.channel)
