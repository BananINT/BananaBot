"""
reply.py — the Discord `ReplySink`.

Everything here moved out of `generation.run_managed_request` and
`LiveView._show` unchanged: which method answers for which kind of target, the
kwargs each call carries, and how each Discord failure is handled. The point of
the move is that the core above no longer needs to know there *is* an
interaction to answer or a message to reply to.

Three kinds of target, as before:

  - `discord.Interaction`: the first message is the interaction's original
    response (edited into place, then re-read), later ones are followups, and
    private notices are ephemeral followups.
  - `discord.Message`: the first message is a reply to it, later ones plain
    channel sends.
  - `ChannelTarget`: a request nobody sent (a reminder, banter): every message
    is a plain channel send.
"""
from __future__ import annotations

import asyncio
import io
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Awaitable, Callable, Iterable, Iterator

import discord

from bananabot.log import get_logger
from bananabot.platform.adapter import Content
from bananabot.platform.discord import PLATFORM
from bananabot.platform.discord.convert import to_conversation
from bananabot.platform.model import Conversation, MessageRef, User, make_id
from bananabot.platform.reply import (
    EmptyMessageRejected,
    MessageGone,
    ReplySink,
    SentMessage,
)

log = get_logger(__name__)

# What `LiveView` hands the legacy `send_first=` / `send_next=` callables.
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
        self._is_interaction = isinstance(target, discord.Interaction)
        self._is_self = isinstance(target, ChannelTarget)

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
        is_interaction = isinstance(target, discord.Interaction)
        is_self = isinstance(target, ChannelTarget)
        if requester_id is None:
            if is_interaction:
                requester_id, requester_name = target.user.id, target.user.display_name
            elif is_self:
                requester_id, requester_name = target.requester_id, target.requester_name
            else:
                requester_id, requester_name = target.author.id, target.author.display_name
        channel = target.channel

        async def send_first(content: str, files: list[discord.File] | None = None) -> discord.Message:
            content = (content or "").strip() or ("​" if files else "...")
            if is_interaction:
                kwargs: dict = {"content": content}
                if files:
                    kwargs["attachments"] = files
                await target.edit_original_response(**kwargs)
                return await target.original_response()
            if is_self:
                return await channel.send(content, files=files or None, suppress_embeds=True)
            return await target.reply(content, files=files or None, suppress_embeds=True)

        async def send_next(content: str, files: list[discord.File] | None = None) -> discord.Message:
            content = (content or "").strip() or ("​" if files else "...")
            if is_interaction:
                kwargs = {"content": content, "wait": True, "suppress_embeds": True}
                if files:
                    kwargs["files"] = files
                return await target.followup.send(**kwargs)
            return await target.channel.send(content, files=files or None, suppress_embeds=True)

        known_users: list[Any] = []
        author = target.user if is_interaction else getattr(target, "author", None)
        if author:
            known_users.append(author)
        if getattr(target, "mentions", None):
            known_users.extend(getattr(target, "mentions"))

        return cls(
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

    @classmethod
    def from_callables(
        cls,
        send_first: RawSender,
        send_next: RawSender,
        guild: discord.Guild | None = None,
        extra_users: Iterable[Any] | None = None,
    ) -> "DiscordReplySink":
        """A sink around two bare send callables — what `LiveView` was built
        on before it took a sink, and still what a caller or test with just a
        channel's `send` has. No request behind it, so no threads or private
        notices; sends and edits behave exactly as they always did."""
        return cls(
            guild=guild,
            extra_users=extra_users or (),
            send_first=send_first,
            send_next=send_next,
        )

    @property
    def bot_name(self) -> str:  # type: ignore[override]
        user = getattr(self.bot, "user", None)
        return user.display_name if user else ""

    @property
    def shows_progress(self) -> bool:  # type: ignore[override]
        return self._is_interaction

    # ── Keys ──────────────────────────────────────────────────────────────

    @property
    def channel_key(self) -> int:
        if self._is_interaction:
            return self.target.channel_id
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
        from bananabot.helpers import resolve_discord_mentions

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
        from bananabot.helpers import split_message

        thread = await first.raw.create_thread(name=name, auto_archive_duration=60)
        # Send logs in chunks if needed
        for chunk in split_message(text, self.limits.max_message_len):
            await thread.send(content=chunk)

    async def notice_private(self, text: str) -> None:
        from bananabot.helpers import send_private_error

        if self._is_interaction:
            await self.target.followup.send(text, ephemeral=True)
        else:
            await send_private_error(
                self.bot, self._requester_id, text,
                fallback=self.channel if self._is_self else self.target,
            )

    async def notice_ephemeral(self, text: str) -> None:
        if self._is_interaction:
            await self.target.followup.send(text, ephemeral=True)

    async def notify_cancelled(self, op: Any) -> None:
        from bananabot.helpers import send_cancellation_dms

        await send_cancellation_dms(self.bot, op, self.channel)

    async def report_error(self, text: str, *, started: bool) -> None:
        from bananabot.helpers import send_private_error

        if self._is_interaction:
            if not started:
                await self.target.edit_original_response(content=text)
            else:
                await self.target.followup.send(text, ephemeral=True)
        else:
            await send_private_error(
                self.bot, self._requester_id, text,
                fallback=self.channel if self._is_self else self.target,
            )

    def environment_note(self) -> str:
        from bananabot.context import environment_tag

        # A ChannelTarget is not a thing environment_tag can read a channel
        # off, so it is handed the channel itself — the branch it already has
        # for a bare Messageable.
        return environment_tag(self.channel if self._is_self else self.target)

    @contextmanager
    def bind_request(self, anchor_message_id: int = 0) -> Iterator[Any]:
        from bananabot.platform.discord.request import bind_discord

        name = self.requester.name if self.requester is not None else ""
        with bind_discord(
            self.bot, self.channel, self._requester_id, name,
            anchor_message_id=anchor_message_id,
        ) as ctx:
            yield ctx
