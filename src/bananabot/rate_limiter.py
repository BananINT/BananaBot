"""
rate_limiter.py — Per-user sliding-window rate limiter.

Usage:
    from bananabot.rate_limiter import check_rate_limit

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

from bananabot.config import config

# user_id → deque of request timestamps (monotonic)
_buckets: dict[int, deque[float]] = defaultdict(deque)


async def check_rate_limit(user_id: int) -> tuple[bool, float]:
    """
    Check whether the user is within their rate limit.

    Returns:
        (allowed, retry_after_seconds)
        If allowed is False, retry_after is how many seconds to wait.
    """
    now = time.monotonic()
    window = config.rate_limit_window_seconds
    limit = config.rate_limit_requests

    bucket = _buckets[user_id]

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
