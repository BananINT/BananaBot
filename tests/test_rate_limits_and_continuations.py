"""
tests/test_rate_limits_and_continuations.py — Tests for rate-limit retries and quota continuation.
"""
from __future__ import annotations

import os
import time
from unittest.mock import AsyncMock, MagicMock, patch
import httpx

os.environ.setdefault("DISCORD_TOKEN", "x")
os.environ.setdefault("ADMIN_USER_ID", "1")

from bananabot.engines import (
    classify_provider_error,
    StreamAccumulator,
)
from bananabot.engines.openai_engine import strip_continuation_overlap
from bananabot.generation import (
    PendingContinuation,
    QuotaRetryView,
    store_pending_continuation,
    get_pending_continuation,
    remove_pending_continuation,
    _pending_continuations,
)
from bananabot.helpers import send_private_error


def test_classify_standard_rate_limit():
    req = httpx.Request("POST", "http://localhost/chat")
    resp = httpx.Response(429, request=req, headers={"retry-after": "5"}, text="Rate limit reached")
    exc = httpx.HTTPStatusError("Rate limited", request=req, response=resp)

    res = classify_provider_error(exc)
    assert res.is_rate_limit is True
    assert res.is_quota_exceeded is False
    assert res.retry_after == 5.0


def test_classify_rate_limit_with_ms_header():
    req = httpx.Request("POST", "http://localhost/chat")
    resp = httpx.Response(429, request=req, headers={"retry-after-ms": "2500"}, text="Too many requests")
    exc = httpx.HTTPStatusError("Rate limited", request=req, response=resp)

    res = classify_provider_error(exc)
    assert res.is_rate_limit is True
    assert res.is_quota_exceeded is False
    assert res.retry_after == 2.5


def test_classify_quota_exceeded_error():
    req = httpx.Request("POST", "http://localhost/chat")
    resp = httpx.Response(
        429,
        request=req,
        text='{"error": {"message": "You exceeded your current quota, please check your plan and billing details.", "type": "insufficient_quota"}}',
    )
    exc = httpx.HTTPStatusError("Quota exceeded", request=req, response=resp)

    res = classify_provider_error(exc)
    assert res.is_quota_exceeded is True
    assert res.is_rate_limit is False


def test_classify_gemini_daily_quota_error():
    exc = RuntimeError("ResourceExhausted: 429 Quota exceeded for quota metric 'GenerateContent requests per day'")
    res = classify_provider_error(exc)
    assert res.is_quota_exceeded is True
    assert res.is_rate_limit is False


def test_classify_key_limit_exceeded_as_quota():
    req = httpx.Request("POST", "http://localhost/chat")
    resp = httpx.Response(
        403,
        request=req,
        text='{"error": {"message": "openrouter/openrouter/auto: auth — [403]: Key limit exceeded (total limit). Manage it using https://openrouter.ai/workspaces/default/keys/conn:e92e4b36 $0.00 of $0.00 used; does not reset. (HTTP 403)", "type": "permission_error", "code": "permission_denied"}}',
    )
    exc = httpx.HTTPStatusError("Forbidden", request=req, response=resp)

    res = classify_provider_error(exc)
    assert res.is_quota_exceeded is True
    assert res.is_rate_limit is False


def test_classify_model_cooldown_with_reset_seconds():
    req = httpx.Request("POST", "http://localhost/chat")
    resp = httpx.Response(
        429,
        request=req,
        text='{"error": {"message": "All credentials for model openrouter/free are cooling down", "type": "rate_limit_error", "code": "model_cooldown", "reset_seconds": 80}}',
    )
    exc = httpx.HTTPStatusError("Rate limited", request=req, response=resp)

    res = classify_provider_error(exc)
    assert res.is_rate_limit is True
    assert res.is_quota_exceeded is False
    assert res.retry_after == 80.0


def test_classify_non_rate_limit_error():
    req = httpx.Request("POST", "http://localhost/chat")
    resp = httpx.Response(500, request=req, text="Internal Server Error")
    exc = httpx.HTTPStatusError("Server error", request=req, response=resp)

    res = classify_provider_error(exc)
    assert res.is_rate_limit is False
    assert res.is_quota_exceeded is False
    assert res.retry_after is None


def test_strip_continuation_overlap():
    tail = "The quick brown fox jumps over the lazy dog."
    # Model repeated last 14 characters:
    new_chunk = "the lazy dog. And then it fell asleep."
    stripped = strip_continuation_overlap(tail, new_chunk)
    assert stripped == " And then it fell asleep."

    # Model continued seamlessly without repeating:
    seamless_chunk = " And then it fell asleep."
    assert strip_continuation_overlap(tail, seamless_chunk) == seamless_chunk

    # Empty inputs
    assert strip_continuation_overlap("", "hello") == "hello"
    assert strip_continuation_overlap("hello", "") == ""


async def test_stream_accumulator_pause_state():
    acc = StreamAccumulator("test-model", None)
    assert acc.paused_until is None
    assert acc.pause_message is None

    await acc.notify_paused(wait_seconds=10.0, attempt=1, max_attempts=5)
    assert acc.paused_until is not None
    assert "Rate limit" in acc.pause_message
    assert "pausing for" in acc.pause_message

    acc.clear_pause()
    assert acc.paused_until is None
    assert acc.pause_message is None


def test_pending_continuation_registry():
    _pending_continuations.clear()

    pending = PendingContinuation(
        kind="token_limit",
        channel_id=123,
        requester_id=456,
        requester_name="test_user",
        target=None,
        system_prompt="sys",
        messages=[],
        continuation_from="previous text",
    )
    store_pending_continuation(999, pending)

    retrieved = get_pending_continuation(999)
    assert retrieved is not None
    assert retrieved.continuation_from == "previous text"
    assert retrieved.kind == "token_limit"

    removed = remove_pending_continuation(999)
    assert removed == pending
    assert get_pending_continuation(999) is None


def test_pending_continuation_ttl_expiration():
    _pending_continuations.clear()

    old_pending = PendingContinuation(
        kind="quota",
        channel_id=123,
        requester_id=456,
        requester_name="test_user",
        target=None,
        system_prompt="sys",
        messages=[],
        created_at=time.monotonic() - 8000,  # older than 7200s (2 hours)
    )
    store_pending_continuation(888, old_pending)

    # get_pending_continuation prunes expired items
    assert get_pending_continuation(888) is None
    assert 888 not in _pending_continuations


def test_pending_continuation_multiple_registered_ids():
    _pending_continuations.clear()

    pending = PendingContinuation(
        kind="quota",
        channel_id=123,
        requester_id=456,
        requester_name="test_user",
        target=None,
        system_prompt="sys",
        messages=[],
    )
    store_pending_continuation(1001, pending)
    store_pending_continuation(2002, pending)

    assert 1001 in pending.registered_ids
    assert 2002 in pending.registered_ids
    assert get_pending_continuation(1001) == pending
    assert get_pending_continuation(2002) == pending

    removed = remove_pending_continuation(1001)
    assert removed == pending
    assert get_pending_continuation(1001) is None
    assert get_pending_continuation(2002) is None


async def test_quota_retry_view_authorized():
    _pending_continuations.clear()
    bot = MagicMock()
    bot.get_channel.return_value = MagicMock()

    pending = PendingContinuation(
        kind="quota",
        channel_id=123,
        requester_id=456,
        requester_name="test_user",
        target=None,
        system_prompt="sys",
        messages=[],
    )
    store_pending_continuation(777, pending)

    view = QuotaRetryView(continuation_id=777, requester_id=456, bot=bot)
    interaction = MagicMock()
    interaction.user.id = 456
    interaction.channel = MagicMock()
    interaction.response.send_message = AsyncMock()
    interaction.response.edit_message = AsyncMock()

    button = view.children[0]
    with patch("bananabot.generation.run_managed_request", new_callable=AsyncMock) as mock_run:
        await button.callback(interaction)
        assert get_pending_continuation(777) is None
        interaction.response.edit_message.assert_called_once()
        mock_run.assert_called_once()
        assert button.disabled is True


async def test_quota_retry_view_unauthorized():
    _pending_continuations.clear()
    bot = MagicMock()

    pending = PendingContinuation(
        kind="quota",
        channel_id=123,
        requester_id=456,
        requester_name="test_user",
        target=None,
        system_prompt="sys",
        messages=[],
    )
    store_pending_continuation(777, pending)

    view = QuotaRetryView(continuation_id=777, requester_id=456, bot=bot)
    interaction = MagicMock()
    interaction.user.id = 999  # Unauthorized
    interaction.response.send_message = AsyncMock()

    button = view.children[0]
    with patch("bananabot.permissions.is_admin", return_value=False):
        await button.callback(interaction)
        interaction.response.send_message.assert_called_once()
        assert "Only the original requester or an admin" in interaction.response.send_message.call_args[0][0]
        assert interaction.response.send_message.call_args[1].get("ephemeral") is True
        assert get_pending_continuation(777) is not None


async def test_quota_retry_view_expired():
    _pending_continuations.clear()
    bot = MagicMock()

    view = QuotaRetryView(continuation_id=777, requester_id=456, bot=bot)
    interaction = MagicMock()
    interaction.user.id = 456
    interaction.response.send_message = AsyncMock()

    button = view.children[0]
    await button.callback(interaction)
    interaction.response.send_message.assert_called_once()
    assert "expired or was already continued" in interaction.response.send_message.call_args[0][0]
    assert interaction.response.send_message.call_args[1].get("ephemeral") is True


async def test_send_private_error_view_support():
    bot = MagicMock()
    mock_user = MagicMock()
    mock_user.send = AsyncMock(return_value=MagicMock(id=12345))
    bot.get_user.return_value = mock_user

    dummy_view = MagicMock()
    msg = await send_private_error(bot, 456, "Quota exceeded", view=dummy_view)
    mock_user.send.assert_called_once_with(content="Quota exceeded", view=dummy_view)
    assert msg is not None
    assert msg.id == 12345

