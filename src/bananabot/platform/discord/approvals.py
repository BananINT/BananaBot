"""
Discord's approval channel: a message the requester or admin answers with a
✅ / ❌ reaction. `cogs/reactions.py` receives the reactions.
"""
from __future__ import annotations

import discord

from bananabot.log import get_logger
from bananabot.interfaces.approvals import Outcome, ReactionApprovals

log = get_logger(__name__)

APPROVE_EMOJI = "✅"
DENY_EMOJI = "❌"

# Per outcome, the debug line used when rewriting / scheduling deletion fails.
_EDIT_FAILED = {
    "granted": "Failed to edit authorization approved message: {exc}",
    "denied": "Failed to edit authorization denied message: {exc}",
    "timeout": "Failed to edit authorization timeout message: {exc}",
}


class DiscordReactionApprovals(ReactionApprovals[discord.Message]):
    def __init__(self, channel: discord.abc.Messageable) -> None:
        self.channel = channel

    def instructions(self, admin: str) -> str:
        return f"{admin}: react with {APPROVE_EMOJI} or {DENY_EMOJI} here, or use the dashboard."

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

    async def resolve(self, handle: discord.Message, outcome: Outcome, text: str) -> None:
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

    async def withdraw(self, handle: discord.Message) -> None:
        try:
            await handle.delete()
        except Exception:
            pass

    def reaction_answer(self, emoji: str) -> bool | None:
        return {APPROVE_EMOJI: True, DENY_EMOJI: False}.get(emoji)

    async def remove_reaction(
        self, handle: discord.Message, client: discord.Client, user_id: int, emoji: str
    ) -> None:
        try:
            user = client.get_user(user_id) or discord.Object(user_id)
            await handle.remove_reaction(emoji, user)
        except Exception:
            pass
