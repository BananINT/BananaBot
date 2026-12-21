"""
api.py — the few Instagram Graph API calls the adapter makes.

Meta's documentation: developers.facebook.com/documentation/instagram-platform/
instagram-api-with-instagram-login. Reads carry the access token as a query
parameter (the documented form), so a request URL is itself a secret: nothing
here logs one or lets an exception carrying one out. Every failure is an
`ApiError` built from Meta's own error text or the kind of network problem.
"""
from __future__ import annotations

import asyncio
import time
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import Any

import aiohttp

BASE = "https://graph.instagram.com"
VERSION = "v27.0"
TIMEOUT_SECONDS = 20

# The Conversations API allows 2 calls per second per account; calls are spaced
# a little wider than that.
READ_SPACING_SECONDS = 0.6

# Only the newest 20 messages of a conversation can be read at all.
MESSAGES_PER_CONVERSATION = 20

_MESSAGE_FIELDS = "id,created_time,from,to,message"


class ApiError(Exception):
    """A call that did not succeed. `code` is Meta's error code (0 for a
    network problem)."""

    def __init__(self, message: str, *, code: int = 0, subcode: int = 0, status: int = 0) -> None:
        super().__init__(message)
        self.code, self.subcode, self.status = code, subcode, status

    @property
    def rejected_token(self) -> bool:
        """The token is expired, revoked or malformed."""
        return self.code == 190

    @property
    def forbidden(self) -> bool:
        """The token is valid but may not do this."""
        return self.code in (3, 10) or 200 <= self.code <= 299

    @property
    def throttled(self) -> bool:
        return self.status == 429 or self.code in (4, 17, 32, 613) or 80000 <= self.code <= 80014


def parse_time(value: Any) -> datetime | None:
    """Meta's timestamps: `2022-07-12T19:11:07+0000`, or Unix seconds."""
    if isinstance(value, bool) or value is None:
        return None
    text = str(value)
    try:
        if text.isdigit():
            seconds = int(text)
            return datetime.fromtimestamp(seconds / 1000 if seconds > 10**11 else seconds, timezone.utc)
        parsed = datetime.fromisoformat(text)
    except (ValueError, OverflowError, OSError):
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)


class InstagramApi:
    def __init__(self, token: str, *, base: str = BASE) -> None:
        self._token = token
        self._base = base
        self._session: aiohttp.ClientSession | None = None
        self._read_lock = asyncio.Lock()
        self._next_read = 0.0
        self._attachments = True  # until Meta refuses the field
        # Instagram's clock as of the last answer, so "new" never depends on ours.
        self.server_time = datetime.now(timezone.utc)

    @property
    def token(self) -> str:
        return self._token

    async def close(self) -> None:
        if self._session is not None:
            await self._session.close()
            self._session = None

    # ── Transport ─────────────────────────────────────────────────────────────

    async def _call(self, method: str, path: str, *, params: dict | None = None, body: dict | None = None) -> dict:
        if self._session is None or self._session.closed:
            self._session = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=TIMEOUT_SECONDS))
        headers = {}
        if method == "GET":
            params = {**(params or {}), "access_token": self._token}
        else:
            headers["Authorization"] = f"Bearer {self._token}"
        try:
            async with self._session.request(
                method, f"{self._base}/{path}", params=params, json=body, headers=headers,
                allow_redirects=False,
            ) as resp:
                status = resp.status
                self._note_time(resp.headers.get("Date"))
                try:
                    data = await resp.json(content_type=None)
                except ValueError:
                    data = None
        except (aiohttp.ClientError, asyncio.TimeoutError, OSError) as exc:
            # `from None`: aiohttp's exceptions can hold the URL, and so the token.
            raise ApiError(f"Instagram could not be reached ({type(exc).__name__}).") from None
        error = data.get("error") if isinstance(data, dict) else None
        if isinstance(error, dict):
            def number(key: str) -> int:
                value = error.get(key)
                return value if isinstance(value, int) else 0

            text = str(error.get("message") or "unknown error").replace(self._token, "…")
            raise ApiError(text[:300], code=number("code"), subcode=number("error_subcode"), status=status)
        if status >= 300 or not isinstance(data, dict):
            raise ApiError(f"Instagram answered with HTTP status {status}.", status=status)
        return data

    def _note_time(self, header: str | None) -> None:
        try:
            when = parsedate_to_datetime(header) if header else None
        except (TypeError, ValueError):
            when = None
        if when is not None:
            self.server_time = when if when.tzinfo else when.replace(tzinfo=timezone.utc)

    async def _read(self, path: str, params: dict) -> dict:
        """A Conversations API read, kept under its rate limit."""
        async with self._read_lock:
            wait = self._next_read - time.monotonic()
            if wait > 0:
                await asyncio.sleep(wait)
            self._next_read = time.monotonic() + READ_SPACING_SECONDS
        return await self._call("GET", path, params=params)

    # ── Account ───────────────────────────────────────────────────────────────

    async def me(self) -> dict:
        """`user_id`, `id` and `username` of the account the token belongs to."""
        data = await self._call("GET", f"{VERSION}/me", params={"fields": "user_id,username"})
        # Documented as wrapped in a `data` list, and also seen without it.
        rows = data.get("data")
        if isinstance(rows, list) and rows and isinstance(rows[0], dict):
            data = rows[0]
        if not data.get("username") or not (data.get("user_id") or data.get("id")):
            raise ApiError("Instagram did not say which account this token belongs to.")
        return data

    async def renew_token(self) -> str:
        """Extend the token by another 60 days (it must be at least a day old).
        The new token is used from here on; the caller stores it."""
        data = await self._call("GET", "refresh_access_token", params={"grant_type": "ig_refresh_token"})
        token = data.get("access_token")
        if not isinstance(token, str) or not token:
            raise ApiError("Instagram did not return a renewed token.")
        self._token = token
        return token

    # ── Conversations ─────────────────────────────────────────────────────────

    async def conversations(self) -> list[tuple[str, datetime | None]]:
        """The most recently active conversations: (id, last activity)."""
        data = await self._read(f"{VERSION}/me/conversations", {"platform": "instagram", "fields": "id,updated_time"})
        rows = data.get("data")
        return [
            (str(row["id"]), parse_time(row.get("updated_time")))
            for row in (rows if isinstance(rows, list) else []) if isinstance(row, dict) and row.get("id")
        ]

    async def messages(self, conversation: str) -> list[dict]:
        """The newest messages of a conversation, newest first."""
        async def fetch(fields: str) -> dict:
            return await self._read(
                f"{VERSION}/{conversation}",
                {"fields": f"messages.limit({MESSAGES_PER_CONVERSATION}){{{fields}}}"},
            )

        if self._attachments:
            try:
                data = await fetch(f"{_MESSAGE_FIELDS},attachments")
            except ApiError as exc:
                if exc.code != 100:  # 100: a parameter (here, a field) it does not know
                    raise
                data = await fetch(_MESSAGE_FIELDS)
                self._attachments = False
        else:
            data = await fetch(_MESSAGE_FIELDS)
        messages = data.get("messages")
        rows = messages.get("data") if isinstance(messages, dict) else None
        return [row for row in (rows if isinstance(rows, list) else []) if isinstance(row, dict) and row.get("id")]

    # ── Sending ───────────────────────────────────────────────────────────────

    async def send_text(self, recipient: str, text: str) -> str:
        """Send one message; returns its id."""
        data = await self._call(
            "POST", f"{VERSION}/me/messages", body={"recipient": {"id": recipient}, "message": {"text": text}},
        )
        return str(data.get("message_id") or "")

    async def sender_action(self, recipient: str, action: str) -> None:
        """`typing_on`, `typing_off` or `mark_seen`."""
        await self._call(
            "POST", f"{VERSION}/me/messages", body={"recipient": {"id": recipient}, "sender_action": action},
        )
