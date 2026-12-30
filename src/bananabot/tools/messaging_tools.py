"""
tools/messaging_tools.py — write to someone else, on this platform or another.

No approval is asked: a message to one person or channel is ordinary use. What
keeps it honest is done here and not left to the model: the message always says
who asked for it, and an adapter only finds contacts the person asking could
reach themselves (platform/contacts.py).
"""
from __future__ import annotations

from bananabot.log import get_logger
from bananabot.platform import contacts, registry
from bananabot.interfaces.adapter import Content
from bananabot.interfaces.messages import split_id
from bananabot.platform.reply_recording import record_sent
from bananabot.interfaces.request import current_request

log = get_logger(__name__)

_MAX_CHOICES = 10


async def send_message(to: str, text: str, platform: str = "") -> str:
    """Send a message to another person or channel, on any connected platform
    (Discord, Instagram…), when the user asks you to. It arrives headed with the
    user's name, so write only the message. To reply to someone who reached you
    that way, send to the name in the heading.

    Args:
        to: A person's name, a #channel, or an id from an earlier result.
        text: The message.
        platform: Only look on this platform, e.g. 'instagram'. Default: all.
    """
    request = current_request()
    requester = request.requester
    if requester is None or request.conversation is None or split_id(requester.id)[1] == "0":
        return "Error: nobody asked for this message, so it was not sent."
    text = (text or "").strip()
    if not text:
        return "Error: the message is empty."
    running = {a.name for a in registry.adapters() if registry.is_connected(a)}
    platform = (platform or "").strip().lower()
    if platform and platform not in running:
        return f"Error: {platform} is not connected. Connected: {', '.join(sorted(running)) or 'none'}."

    found = await contacts.find(to or "", requester.id, platform)
    if not found:
        return (
            f"Error: no contact called '{to}' on {platform or ', '.join(sorted(running))}. On some platforms "
            "only people who have already written to me can be reached."
        )
    if len(found) > 1:
        lines = [f"- {c.id}: {c.name} ({c.kind}, {c.where})" for c in found[:_MAX_CHOICES]]
        more = f"\n…and {len(found) - _MAX_CHOICES} more" if len(found) > _MAX_CHOICES else ""
        return "Not sent, several match. Ask which one, then send to its id:\n" + "\n".join(lines) + more

    contact = found[0]
    origin = contacts.platform_label(split_id(requester.id)[0])
    full = f"Message from {requester.name or 'someone'} on {origin}:\n{text}"
    try:
        adapter, conversation = await contacts.open_conversation(contact)
        if conversation.id == request.conversation.id:
            return "Error: that is this conversation. Just answer here."
        if len(full) > adapter.limits.max_message_len:
            room = adapter.limits.max_message_len - (len(full) - len(text))
            return f"Error: too long, it must fit in {room} characters. Not sent."
        ref = await adapter.send(conversation, Content(text=full))
    except Exception as exc:
        log.warning(f"Message to {contact.id} could not be sent: {exc}")
        return f"Error: not delivered to {contact.name}: {exc}"
    await record_sent(adapter, conversation, ref, full)
    log.info(f"Sent a message to {contact.id} for {requester.id}")
    return f"Sent to {contact.name} ({contact.kind}, {contact.where})."
