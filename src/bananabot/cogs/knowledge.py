"""
cogs/knowledge.py — /knowledge slash command group for the long-term RAG store.
"""
from __future__ import annotations

import discord
from discord import app_commands
from discord.ext import commands

from bananabot.rag import add_knowledge, search_knowledge, forget_knowledge, embedding_status
from bananabot.permissions import deny_non_admin
from bananabot.log import get_logger

log = get_logger(__name__)


class KnowledgeCog(commands.Cog):
    def __init__(self, bot: commands.Bot) -> None:
        self.bot = bot

    knowledge = app_commands.Group(name="knowledge", description="Manage BananaBot's long-term knowledge base")

    @knowledge.command(name="add", description="[Admin] Store a fact/note in the knowledge base")
    @app_commands.describe(
        content="The text to remember",
        source="Optional label for where this came from (e.g. a link or note title)",
    )
    async def add(self, interaction: discord.Interaction, content: str, source: str | None = None) -> None:
        if await deny_non_admin(interaction):
            return
        await interaction.response.defer(ephemeral=True)
        try:
            chunk_id = await add_knowledge(content, source=source, actor=str(interaction.user))
            await interaction.followup.send(f"✅ Remembered as entry `#{chunk_id}`.", ephemeral=True)
        except ValueError as exc:
            await interaction.followup.send(f"⚠️ {exc}", ephemeral=True)
        except Exception as exc:
            log.error(f"knowledge add failed: {exc}")
            await interaction.followup.send(f"⚠️ Failed to store entry: {exc}", ephemeral=True)

    @knowledge.command(name="search", description="[Admin] Search the knowledge base")
    @app_commands.describe(query="What to search for", limit="Max results (default 5)")
    async def search(self, interaction: discord.Interaction, query: str, limit: int = 5) -> None:
        if await deny_non_admin(interaction):
            return
        await interaction.response.defer(ephemeral=True)
        try:
            results = await search_knowledge(query, k=limit)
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
            lines.append(f"`#{r.id}`{source_str} — {r.content[:200]}")
        await interaction.followup.send("\n\n".join(lines)[:1900], ephemeral=True)

    @knowledge.command(name="forget", description="[Admin] Delete an entry by id")
    @app_commands.describe(entry_id="The entry id shown by /knowledge search")
    async def forget(self, interaction: discord.Interaction, entry_id: int) -> None:
        if await deny_non_admin(interaction):
            return
        await interaction.response.defer(ephemeral=True)
        ok = await forget_knowledge(entry_id, actor=str(interaction.user))
        if ok:
            await interaction.followup.send(f"🗑️ Forgot entry `#{entry_id}`.", ephemeral=True)
        else:
            await interaction.followup.send(f"⚠️ No entry `#{entry_id}` found.", ephemeral=True)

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
