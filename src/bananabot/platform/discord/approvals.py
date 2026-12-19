"""
approvals.py — Discord's approval channel: a message the requester or admin
answers with a ✅ / ❌ reaction.

Moved verbatim from `authorization.py`; the calls, their order and the
log lines are unchanged. Reactions are *received* by `cogs/reactions.py`,
which calls `AuthorizationManager.handle_reaction`; this class only sends,
rewrites and deletes the prompt.
"""
from __future__ import annotations

from typing import Any

import discord

from bananabot.log import get_logger
from bananabot.platform.approvals import ApprovalChannel, Outcome

log = get_logger(__name__)

APPROVE_EMOJI = "✅"
DENY_EMOJI = "❌"

# Per outcome, the debug line used when rewriting / scheduling deletion fails.
_EDIT_FAILED = {
    "granted": "Failed to edit authorization approved message: {exc}",
    "denied": "Failed to edit authorization denied message: {exc}",
    "timeout": "Failed to edit authorization timeout message: {exc}",
}


class DiscordReactionApprovals(ApprovalChannel):
    def __init__(self, channel: discord.abc.Messageable) -> None:
        self.channel = channel

    def instructions(self, requester: str) -> str:
        return (
            f"React with {APPROVE_EMOJI} to **Authorize & Allow** or {DENY_EMOJI} to **Deny & Block**.\n"
            f"-# *Authorized by AI request initiator ({requester}) or Bot Admin.*"
        )

    def mention(self, user: int | str, name: str = "") -> str:
        if isinstance(user, str) and ":" in user:
            user = user.partition(":")[2]  # a namespaced id: "discord:123"
        if not user or str(user) == "0":  # nobody to ping (a voice session with no speaker)
            return name or "the requester"
        return f"<@{user}>"

    async def post(self, prompt_text: str) -> discord.Message:
        msg = await self.channel.send(prompt_text)
        await msg.add_reaction(APPROVE_EMOJI)
        await msg.add_reaction(DENY_EMOJI)
        return msg

    async def resolve(self, handle: Any, outcome: Outcome, text: str) -> None:
        try:
            await handle.edit(content=text)
        except Exception as exc:
            log.debug(_EDIT_FAILED[outcome].format(exc=exc))

        try:
            await handle.clear_reactions()
        except Exception:
            pass

        try:
            await handle.delete(delay=3.0)
        except Exception as exc:
            log.debug(f"Failed to schedule deletion of authorization message: {exc}")

    async def withdraw(self, handle: Any) -> None:
        try:
            await handle.delete()
        except Exception:
            pass
