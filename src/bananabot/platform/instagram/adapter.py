"""
BananaBot as an Instagram professional account's inbox.

What Meta's API allows shapes this adapter:

  - One-to-one DMs only; there are no group chats. Every message is therefore
    addressed to the bot, and `accounts.people` decides who is answered.
  - New messages are *polled* from the Conversations API. Webhooks would need a
    public HTTPS address, which a bot on a home network does not have.
  - A person can only be written to within 24 hours of their last message, so a
    later reminder cannot be delivered.
  - Text only, 1000 bytes a message, no edits. Files can only be sent from a
    public URL, so a reply's files are named in a line of text instead.

Messages sent while the bot was not running are kept as context but not
answered, like on Discord. A dropped connection is retried here for as long as
it takes; only what the operator has to fix (a rejected token) ends `start`.
"""
from __future__ import annotations

import asyncio
import time
from collections import deque
from datetime import datetime, timedelta
from typing import TYPE_CHECKING

from bananabot.log import get_logger
from bananabot.platform import accounts
from bananabot.interfaces.adapter import (
    AdapterNeedsSetup,
    AdapterStartError,
    ConnectionStatus,
    Content,
    Limits,
    Mentions,
    PlatformAdapter,
    UnpromptedReplies,
)
from bananabot.platform.instagram import PLATFORM
from bananabot.platform.instagram.api import ApiError, InstagramApi
from bananabot.platform.instagram.convert import MAX_TEXT_BYTES, conversation_for, split_text, to_message
from bananabot.interfaces.messages import Conversation, Message, MessageRef, User, make_id, split_id

if TYPE_CHECKING:
    from bananabot.interfaces.reply import ReplySink

log = get_logger(__name__)

POLL_SECONDS = 3.0
MAX_RETRY_SECONDS = 60.0

# Instagram's times are whole seconds, so a message can arrive in the same
# second as one already read; a conversation is read again until it has been
# quiet for this long.
SETTLE = timedelta(seconds=5)

# A token lives 60 days and can be extended once it is a day old.
RENEW_AFTER_SECONDS = 7 * 86400
RENEW_RETRY_SECONDS = 86400

MISSING_ACCOUNT = "No Instagram account is chosen; set one up on the admin page's Social page."
EMPTY_TEXTS = {"", "\u200b"}


class SendError(Exception):
    """A message Instagram refused, worded for the log and the requester."""


class InstagramAdapter(PlatformAdapter, Mentions, ConnectionStatus, UnpromptedReplies):
    name = PLATFORM
    limits = Limits(max_message_len=MAX_TEXT_BYTES, max_upload_bytes=0, markdown="plain")

    def __init__(self, api: InstagramApi | None = None) -> None:
        self._api = api
        self._me = User(make_id(PLATFORM, "unknown"), "instagram", True)
        self._own_ids: frozenset[str] = frozenset()
        self._account_id = ""
        self._connected = False
        self._stopped = asyncio.Event()
        self._answers: set[asyncio.Task] = set()
        # Per Instagram conversation: last activity read, and the ids seen then.
        self._updated: dict[str, datetime | None] = {}
        self._seen: dict[str, set[str]] = {}
        # What the bot itself sent lately, per person. It is recorded when sent,
        # so reading it back must not record it again (nothing says the id
        # `send` returned is the one the Conversations API uses).
        self._sent: dict[str, deque[str]] = {}
        self._since: datetime | None = None  # Instagram's clock at the first poll
        self._renew_at = 0.0
        account = accounts.active(PLATFORM)
        if account is not None:
            self._identify(account.id, account.name)

    def _identify(self, account_id: str, username: str, *others: str) -> None:
        self._account_id = account_id
        self._me = User(make_id(PLATFORM, account_id), username, True)
        self._own_ids = frozenset(i for i in (account_id, *others) if i)

    # ── identity ──────────────────────────────────────────────────────────────

    @property
    def self_user(self) -> User:
        return self._me

    @property
    def connected(self) -> bool:
        return self._connected

    def mention(self, user_id: str, name: str = "") -> str:
        return f"@{name}"

    # ── lifecycle ─────────────────────────────────────────────────────────────

    async def start(self) -> None:
        account, token = accounts.active(PLATFORM), accounts.active_secret(PLATFORM)
        if self._api is None:
            if account is None or not token:
                raise AdapterNeedsSetup(MISSING_ACCOUNT)
            self._api = InstagramApi(token)
        self._renew_at = (account.renewed_at if account else time.time()) + RENEW_AFTER_SECONDS
        delay = POLL_SECONDS
        try:
            while not self._stopped.is_set():
                try:
                    if not self._connected:
                        me = await self._api.me()
                        self._identify(str(me.get("user_id") or me["id"]), str(me["username"]), str(me.get("id") or ""))
                    await self._poll()
                    if not self._connected:
                        log.info(f"Instagram: connected as @{self._me.name}.")
                    self._connected, delay = True, POLL_SECONDS
                    await self._renew_token()
                except ApiError as exc:
                    self._connected = False
                    if exc.rejected_token:
                        raise AdapterStartError(
                            "Instagram rejected the access token (expired or revoked). "
                            "Connect the account again on the Social page."
                        ) from exc
                    if exc.forbidden:
                        raise AdapterStartError(f"Instagram refused access to the messages: {exc}") from exc
                    delay = MAX_RETRY_SECONDS if exc.throttled else min(delay * 2, MAX_RETRY_SECONDS)
                    log.warning(f"Instagram: {exc} Retrying in {delay:g} s.")
                await self._sleep(delay)
        finally:
            self._connected = False
            for task in list(self._answers):
                task.cancel()
            await asyncio.gather(*self._answers, return_exceptions=True)
            await self._api.close()

    async def stop(self) -> None:
        self._stopped.set()

    async def _sleep(self, seconds: float) -> None:
        try:
            await asyncio.wait_for(self._stopped.wait(), seconds)
        except asyncio.TimeoutError:
            pass

    async def _renew_token(self) -> None:
        if time.time() < self._renew_at:
            return
        self._renew_at = time.time() + RENEW_RETRY_SECONDS
        old = self._api.token
        try:
            new = await self._api.renew_token()
            if accounts.renew(PLATFORM, self._account_id, old, new):
                self._renew_at = time.time() + RENEW_AFTER_SECONDS
                log.info("Instagram: access token renewed for another 60 days.")
        except (ApiError, ValueError) as exc:  # ValueError: the save failed
            log.warning(f"Instagram: the access token could not be renewed ({exc}); trying again in a day.")

    # ── receiving ─────────────────────────────────────────────────────────────

    async def _poll(self) -> None:
        """Read what changed since the last poll and answer what is new."""
        listed = await self._api.conversations()
        now = self._api.server_time
        if self._since is None:
            # What is already there was written before the bot was listening.
            self._since = now.replace(microsecond=0)
            self._updated = {cid: updated for cid, updated in listed}
            return
        for cid, updated in listed:
            settled = updated is not None and updated < now - SETTLE
            if settled and cid in self._updated and self._updated[cid] == updated:
                continue
            if updated is not None and updated < self._since:
                self._updated[cid] = updated
                continue
            await self._read_conversation(cid)
            self._updated[cid] = updated

    async def _read_conversation(self, cid: str) -> None:
        from bananabot.platform import record

        rows = await self._api.messages(cid)
        seen = self._seen.get(cid, set())
        fresh, earlier = [], []
        for raw in reversed(rows):  # oldest first
            if str(raw["id"]) in seen:
                continue
            message = to_message(raw, me=self._me, own_ids=self._own_ids)
            if message is not None and not self._just_sent(message):
                (fresh if message.created_at >= self._since else earlier).append(message)
        self._seen[cid] = {str(raw["id"]) for raw in rows}
        # Only conversations with someone the bot answers are kept.
        if earlier and self._answers_to(earlier[0]):
            await record.record_many(earlier)
        for message in fresh:
            if self._answers_to(message):
                self._handle(message)
            elif message.author.id != self._me.id:
                log.info(f"Instagram: ignoring a message from @{message.author.name} (not on the list of people to answer).")

    def _just_sent(self, message: Message) -> bool:
        if message.author.id != self._me.id:
            return False
        sent = self._sent.get(message.conversation.id, ())
        return message.text.strip() in sent

    def _answers_to(self, message: Message) -> bool:
        return accounts.is_allowed(PLATFORM, message.conversation.name)

    def _handle(self, message: Message) -> None:
        """Run the shared gates in a task: an answer takes a while, and the
        "yes" that approves something has to be read meanwhile."""
        from bananabot.pipeline.core import handle_message

        async def run() -> None:
            try:
                await handle_message(self, message)
            except Exception as exc:
                log.error(f"Instagram: a message could not be handled: {exc}")

        task = asyncio.ensure_future(run())
        self._answers.add(task)
        task.add_done_callback(self._answers.discard)

    def is_addressed(self, message: Message) -> bool:
        """Every DM with something in it. Likes, shares and other things the
        API delivers as an empty message get no answer."""
        return message.conversation.kind == "dm" and bool(message.text.strip() or message.attachments)

    # ── sending ───────────────────────────────────────────────────────────────

    async def send(self, conversation: Conversation, content: Content, reply_to: MessageRef | None = None) -> MessageRef:
        """Send `content`, as several messages when it is too long for one;
        returns the first. `reply_to` has no equivalent in the API."""
        if self._api is None:
            raise SendError("Instagram is not connected.")
        text = "" if content.text.strip() in EMPTY_TEXTS else content.text
        if content.files:
            names = ", ".join(f.filename for f in content.files)
            text = f"{text}\n\n(I can't send files on Instagram: {names})".strip()
        person = split_id(conversation.id)[1]
        first = ""
        for piece in split_text(text) or ["…"]:
            self._sent.setdefault(conversation.id, deque(maxlen=50)).append(piece)
            try:
                sent = await self._api.send_text(person, piece)
            except ApiError as exc:
                if exc.code == 10:
                    raise SendError(
                        "Instagram only allows a message within 24 hours of the person's last one."
                    ) from exc
                raise SendError(f"Instagram did not take the message: {exc}") from exc
            first = first or sent
        return MessageRef(make_id(PLATFORM, first or f"sent-{time.time_ns()}"), conversation.id)

    async def show_typing(self, conversation: Conversation) -> None:
        if self._api is not None:
            await self._api.sender_action(split_id(conversation.id)[1], "typing_on")

    def reply_sink(self, message: Message) -> "ReplySink":
        from bananabot.platform.instagram.reply import InstagramReplySink

        return InstagramReplySink(self, message.conversation, message.author)

    def conversation_sink(self, conversation_id: str, requester_id: str) -> "ReplySink":
        """A due reminder answers in the DM it was set in."""
        from bananabot.platform.instagram.reply import InstagramReplySink

        person = split_id(conversation_id)[1]
        return InstagramReplySink(self, conversation_for(person), User(requester_id, "you"))
