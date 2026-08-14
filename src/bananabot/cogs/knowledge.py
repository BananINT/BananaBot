"""
cogs/knowledge.py — /knowledge slash command group for the long-term RAG store.
"""
from __future__ import annotations

import discord
from discord import app_commands
from discord.ext import commands

from bananabot.rag import (
    ALL_RESULTS,
    add_knowledge,
    search_knowledge,
    forget_knowledge,
    embedding_status,
)
from bananabot.permissions import deny_non_admin
from bananabot.helpers import split_message
from bananabot.log import get_logger

log = get_logger(__name__)

# Preview length for a normal search. A full dump (limit = -1) prints entries
# whole instead — truncating there would defeat the point of asking for
# everything — and pays for it in messages rather than in lost content.
PREVIEW_CHARS = 200


class KnowledgeCog(commands.Cog):
    def __init__(self, bot: commands.Bot) -> None:
        self.bot = bot

    knowledge = app_commands.Group(name="knowledge", description="Manage BananaBot's long-term knowledge base")

    @knowledge.command(name="add", description="[Admin] Store an entry in the knowledge base")
    @app_commands.describe(content="The text to remember")
    async def add(self, interaction: discord.Interaction, content: str) -> None:
        if await deny_non_admin(interaction):
            return
        await interaction.response.defer(ephemeral=True)
        try:
            # No free-text source: an entry is credited to whoever put it
            # there, so that a recall can always answer "who told you that".
            chunk_id = await add_knowledge(
                content,
                source=interaction.user.display_name,
                actor=str(interaction.user),
            )
            await interaction.followup.send(f"✅ Remembered as entry `#{chunk_id}`.", ephemeral=True)
        except ValueError as exc:
            await interaction.followup.send(f"⚠️ {exc}", ephemeral=True)
        except Exception as exc:
            log.error(f"knowledge add failed: {exc}")
            await interaction.followup.send(f"⚠️ Failed to store entry: {exc}", ephemeral=True)

    @knowledge.command(name="search", description="[Admin] Search the knowledge base")
    @app_commands.describe(
        query="What to search for",
        limit="Max results (default 5, -1 for every entry)",
    )
    async def search(self, interaction: discord.Interaction, query: str, limit: int = 5) -> None:
        if await deny_non_admin(interaction):
            return
        await interaction.response.defer(ephemeral=True)
        dump_everything = limit < 0
        try:
            results = await search_knowledge(query, k=ALL_RESULTS if dump_everything else limit)
        except Exception as exc:
            log.error(f"knowledge search failed: {exc}")
            await interaction.followup.send(f"⚠️ Search failed: {exc}", ephemeral=True)
            return

        if not results:
            await interaction.followup.send("No matching entries found.", ephemeral=True)
            return

        lines = []
        for r in results:
            source_str = f" ({r.source})" if r.source else ""
            content = r.content if dump_everything else r.content[:PREVIEW_CHARS]
            lines.append(f"`#{r.id}`{source_str} — {content}")

        # Everything means everything: a dump runs to as many messages as it
        # takes rather than being cut at one. Ephemeral followups can be sent
        # repeatedly against the same interaction, so the whole run stays
        # private to the admin who asked.
        for page in split_message("\n\n".join(lines)):
            await interaction.followup.send(page, ephemeral=True)

    @knowledge.command(name="forget", description="[Admin] Delete an entry by id")
    @app_commands.describe(entry_id="The entry id shown by /knowledge search")
    async def forget(self, interaction: discord.Interaction, entry_id: int) -> None:
        if await deny_non_admin(interaction):
            return
        await interaction.response.defer(ephemeral=True)
        deleted = await forget_knowledge(entry_id, actor=str(interaction.user))
        if deleted is None:
            await interaction.followup.send(f"⚠️ No entry `#{entry_id}` found.", ephemeral=True)
        else:
            # Quoted back, because an id is not something anyone can check
            # against their memory of what they meant to delete.
            await interaction.followup.send(
                f"🗑️ Forgot entry `#{entry_id}` — {deleted[:PREVIEW_CHARS]}",
                ephemeral=True,
            )

    @knowledge.command(name="stats", description="[Admin] Show knowledge base status")
    async def stats(self, interaction: discord.Interaction) -> None:
        if await deny_non_admin(interaction):
            return
        await interaction.response.defer(ephemeral=True)
        status = embedding_status()
        if not status.get("exists"):
            await interaction.followup.send("Knowledge base is empty — nothing stored yet.", ephemeral=True)
            return

        lines = [
            f"**Total entries:** {status['total_chunks']}",
            f"**Embedding model:** `{status['stored_model']}`",
            f"**Endpoint:** `{status['endpoint']}`",
        ]
        if status["stale_chunks"]:
            lines.append(
                f"⚠️ **{status['stale_chunks']}** entries were embedded with a different model "
                f"than the current `{status['current_model']}` and won't match new queries well."
            )
        await interaction.followup.send("\n".join(lines), ephemeral=True)


async def setup(bot: commands.Bot) -> None:
    await bot.add_cog(KnowledgeCog(bot))
