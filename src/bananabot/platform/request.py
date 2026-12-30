"""
How large a file the current conversation takes.
"""
from __future__ import annotations


from bananabot.interfaces.adapter import UploadLimits
from bananabot.interfaces.request import RequestContext, current_request


# What the image tools assumed before there was a platform to ask.
_DEFAULT_UPLOAD_BYTES = 10 * 1024 * 1024


def upload_limit(ctx: RequestContext | None = None) -> int:
    """Largest file the current conversation will accept, in bytes.

    Asks the adapter for a per-conversation figure (`UploadLimits`, since e.g.
    a boosted Discord server allows more), then its flat
    `limits.max_upload_bytes`, then 10 MB when nothing is bound.
    """
    ctx = ctx or current_request()
    adapter = ctx.adapter
    if adapter is None:
        return _DEFAULT_UPLOAD_BYTES
    if isinstance(adapter, UploadLimits) and ctx.conversation is not None:
        return int(adapter.upload_limit_for(ctx.conversation))
    return int(adapter.limits.max_upload_bytes)
