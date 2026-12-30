"""Discord messages a cog sent itself, as the request machinery knows them."""
from __future__ import annotations

from typing import Any

from bananabot.interfaces.messages import MessageRef, make_id
from bananabot.interfaces.reply import SentMessage
from bananabot.pipeline import reply_details


def message_pid(message: Any) -> str | None:
    """The namespaced id of a Discord message object, if it is one."""
    native = getattr(message, "id", None)
    return make_id("discord", native) if isinstance(native, int) else None


def as_sent(message: Any) -> SentMessage | None:
    pid = message_pid(message)
    if pid is None:
        return None
    channel_id = getattr(getattr(message, "channel", None), "id", 0)
    return SentMessage(MessageRef(pid, make_id("discord", channel_id)), message)


def note_sent_message(message: Any) -> None:
    """A finalize callback reporting the Discord message holding its reply."""
    reply_details.note_sent(message_pid(message))
