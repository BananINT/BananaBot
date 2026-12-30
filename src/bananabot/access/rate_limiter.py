"""
rate_limiter.py — Per-user sliding-window rate limiter.

Usage:
    from bananabot.access.rate_limiter import check_rate_limit

    allowed, retry_after = await check_rate_limit(user_id)
    if not allowed:
        await interaction.response.send_message(
            f"⏳ Slow down! Try again in {retry_after:.0f}s.", ephemeral=True
        )
        return
"""
from __future__ import annotations

import time
from collections import defaultdict, deque

from bananabot.settings.config import config
from bananabot.interfaces.messages import ensure_id

# namespaced user id ("discord:123") → deque of request timestamps (monotonic)
_buckets: dict[str, deque[float]] = defaultdict(deque)


async def check_rate_limit(user_id: int | str) -> tuple[bool, float]:
    """
    Check whether the user is within their rate limit.

    `user_id` is a namespaced id ("discord:123"); a bare int is a Discord id
    and shares its bucket with the namespaced form, so existing callers need
    no change while another platform's user 123 gets a bucket of their own.

    Returns:
        (allowed, retry_after_seconds)
        If allowed is False, retry_after is how many seconds to wait.
    """
    now = time.monotonic()
    window = config.rate_limit_window_seconds
    limit = config.rate_limit_requests

    bucket = _buckets[ensure_id(user_id)]

    # Prune timestamps outside the window
    while bucket and bucket[0] < now - window:
        bucket.popleft()

    if len(bucket) < limit:
        bucket.append(now)
        return True, 0.0

    # Throttled — tell the user how long to wait
    oldest = bucket[0]
    retry_after = window - (now - oldest)
    return False, max(0.0, retry_after)


def rate_limit_message(retry_after: float) -> str:
    return f"⏳ You're sending requests too fast. Try again in **{retry_after:.0f}s**."
