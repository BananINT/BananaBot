"""Streaming a reply into an embed, for commands that don't use the live view."""
from __future__ import annotations

from typing import Awaitable, Callable

from bananabot.interfaces.reply import SentMessage
from bananabot.interfaces.request_hooks import UpdateCallback
from bananabot.rendering.markdown_text import ensure_closed_markdown
from bananabot.rendering.thinking_indicator import pick_thinking_act, thinking_status
from bananabot.settings.config import config


def _clipped(partial: str) -> str:
    return ensure_closed_markdown(partial[: config.max_discord_embed_length])


def embed_updates(
    publish: Callable[[str, SentMessage | None], Awaitable[SentMessage | None]],
    preview: Callable[[str], str] = _clipped,
) -> UpdateCallback:
    """An update callback that hands `publish` the text to put in the embed:
    the thinking indicator, then `preview` of the reply so far."""
    thinking_act = pick_thinking_act()

    async def on_update(
        partial: str, model: str, state: str, sent: SentMessage | None
    ) -> SentMessage | None:
        desc = thinking_status(thinking_act) if state == "animation" else preview(partial)
        return await publish(desc, sent)

    return on_update
