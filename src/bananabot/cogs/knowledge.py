"""
cogs/knowledge.py — /knowledge slash command group for the long-term RAG store.
"""
from __future__ import annotations

import discord
from discord import app_commands
from discord.ext import commands

from bananabot.attachments import download_attachment_bytes
from bananabot.rag import (
    ALL_RESULTS,
    add_knowledge,
    search_knowledge,
    forget_knowledge,
    embedding_status,
    create_collection,
    delete_collection,
    list_collections,
)
from bananabot.permissions import deny_non_admin
from bananabot.helpers import BOT_IDENTITY_COLOR, bot_identity_footer, split_message
from bananabot.log import get_logger

log = get_logger(__name__)

# Preview length for a normal search. A full dump (limit = -1) prints entries
# whole instead — truncating there would defeat the point of asking for
# everything — and pays for it in messages rather than in lost content.
PREVIEW_CHARS = 200

# Same title/color/footer shape as every other bot-identity embed (/help,
# /status, /admin panel — see helpers.py's "Embed conventions" section) —
# one gold "🍌 BananaBot — X" screen per surface, so a collection listing
# reads as part of the same bot rather than a one-off text dump.
KB_TITLE = "🍌 BananaBot — Knowledge Base"


def _kb_embed(description: str | None = None) -> discord.Embed:
    embed = discord.Embed(
        title=KB_TITLE, color=BOT_IDENTITY_COLOR, description=description,
        timestamp=discord.utils.utcnow(),
    )
    embed.set_footer(text=bot_identity_footer("knowledge"))
    return embed


class _ConfirmDeleteView(discord.ui.View):
    """Yes/no on deleting one collection. Admin-gated the same way
    /admin panel is — a confirmation only the person who asked for it can
    answer isn't much of a confirmation otherwise."""

    def __init__(self, admin_id: int):
        super().__init__(timeout=60.0)
        self.admin_id = admin_id
        self.confirmed: bool | None = None

    async def interaction_check(self, interaction: discord.Interaction) -> bool:
        if interaction.user.id != self.admin_id:
            await interaction.response.send_message(
                "🚫 Not your confirmation to give.", ephemeral=True
            )
            return False
        return True

    @discord.ui.button(label="Delete", style=discord.ButtonStyle.danger)
    async def confirm(self, interaction: discord.Interaction, button: discord.ui.Button) -> None:
        self.confirmed = True
        self.stop()
        await interaction.response.defer()

    @discord.ui.button(label="Cancel", style=discord.ButtonStyle.secondary)
    async def cancel(self, interaction: discord.Interaction, button: discord.ui.Button) -> None:
        self.confirmed = False
        self.stop()
        await interaction.response.defer()


class KnowledgeCog(commands.Cog):
    def __init__(self, bot: commands.Bot) -> None:
        self.bot = bot

    knowledge = app_commands.Group(name="knowledge", description="Manage BananaBot's long-term knowledge base")

    @knowledge.command(name="add", description="[Admin] Store an entry in the knowledge base")
    @app_commands.describe(
        content="The text to remember, or a caption when attaching a file",
        collection="Which knowledge database (default: general)",
        file="Optional image, audio clip, or other file to store alongside the caption",
    )
    async def add(
        self,
        interaction: discord.Interaction,
        content: str,
        collection: str = "general",
        file: discord.Attachment | None = None,
    ) -> None:
        if await deny_non_admin(interaction):
            return
        await interaction.response.defer(ephemeral=True)
        try:
            # No free-text source: an entry is credited to whoever put it
            # there, so that a recall can always answer "who told you that".
            kwargs: dict = dict(
                source=interaction.user.display_name,
                actor=str(interaction.user),
                collection=collection,
            )
            if file is not None:
                data = await download_attachment_bytes(file)
                if data is None:
                    await interaction.followup.send(
                        f"⚠️ Could not download `{file.filename}`.", ephemeral=True
                    )
                    return
                content_type = file.content_type or ""
                kind = (
                    "image" if content_type.startswith("image/")
                    else "audio" if content_type.startswith("audio/")
                    else "file"
                )
                kwargs.update(
                    kind=kind, media_data=data, media_filename=file.filename, media_mime=content_type or None
                )

            chunk_id = await add_knowledge(content, **kwargs)
            described = f"`{file.filename}`" if file is not None else "entry"
            await interaction.followup.send(
                f"✅ Remembered {described} as `#{chunk_id}` in `{collection}`.", ephemeral=True
            )
        except ValueError as exc:
            await interaction.followup.send(f"⚠️ {exc}", ephemeral=True)
        except Exception as exc:
            log.error(f"knowledge add failed: {exc}")
            await interaction.followup.send(f"⚠️ Failed to store entry: {exc}", ephemeral=True)

    @knowledge.command(name="search", description="[Admin] Search the knowledge base")
    @app_commands.describe(
        query="What to search for",
        limit="Max results (default 5, -1 for every entry)",
        collection="Which knowledge database (default: general)",
    )
    async def search(
        self, interaction: discord.Interaction, query: str, limit: int = 5, collection: str = "general"
    ) -> None:
        if await deny_non_admin(interaction):
            return
        await interaction.response.defer(ephemeral=True)
        dump_everything = limit < 0
        try:
            results = await search_knowledge(
                query, k=ALL_RESULTS if dump_everything else limit, collection=collection
            )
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
            kind_str = f" [{r.kind}: {r.media_filename}]" if r.kind != "text" else ""
            content = r.content if dump_everything else r.content[:PREVIEW_CHARS]
            lines.append(f"`#{r.id}`{source_str}{kind_str} — {content}")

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
            f"**Collections:** {status['total_collections']}",
            f"**Embedding model:** `{status['stored_model']}`",
            f"**Endpoint:** `{status['endpoint']}`",
        ]
        if status["stale_chunks"]:
            lines.append(
                f"⚠️ **{status['stale_chunks']}** entries were embedded with a different model "
                f"than the current `{status['current_model']}` and won't match new queries well."
            )
        await interaction.followup.send("\n".join(lines), ephemeral=True)

    # ── Collections ──────────────────────────────────────────────────────

    db = app_commands.Group(name="db", description="Manage knowledge collections", parent=knowledge)

    @db.command(name="create", description="[Admin] Create a new knowledge collection")
    @app_commands.describe(name="Collection name", description="What this collection is for")
    async def db_create(
        self, interaction: discord.Interaction, name: str, description: str | None = None
    ) -> None:
        if await deny_non_admin(interaction):
            return
        await interaction.response.defer(ephemeral=True)
        created = await create_collection(name, description=description, actor=str(interaction.user))
        if not created:
            embed = _kb_embed(f"⚠️ Collection `{name}` already exists.")
        else:
            embed = _kb_embed(f"✅ Created collection `{name}`.")
            if description:
                embed.add_field(name=name, value=description, inline=False)
        await interaction.followup.send(embed=embed, ephemeral=True)

    @db.command(name="delete", description="[Admin] Delete a knowledge collection and everything in it")
    @app_commands.describe(name="Collection name")
    async def db_delete(self, interaction: discord.Interaction, name: str) -> None:
        if await deny_non_admin(interaction):
            return

        if name == "general":
            await interaction.response.send_message(
                embed=_kb_embed("⚠️ The `general` collection can't be deleted."), ephemeral=True
            )
            return

        match = next((c for c in await list_collections() if c["name"] == name), None)
        if match is None:
            await interaction.response.send_message(
                embed=_kb_embed(f"⚠️ No collection `{name}` found."), ephemeral=True
            )
            return

        count = match["count"]
        view = _ConfirmDeleteView(interaction.user.id)
        await interaction.response.send_message(
            embed=_kb_embed(
                f"Delete collection `{name}` and its **{count}** "
                f"entr{'y' if count == 1 else 'ies'}? Every entry is snapshotted "
                "to the audit log first, but this can't be undone from here."
            ),
            view=view,
            ephemeral=True,
        )
        await view.wait()

        if view.confirmed is None:
            await interaction.edit_original_response(
                embed=_kb_embed(f"⌛ Confirmation timed out — `{name}` was not deleted."), view=None
            )
            return
        if not view.confirmed:
            await interaction.edit_original_response(
                embed=_kb_embed(f"❎ Cancelled — `{name}` was not deleted."), view=None
            )
            return

        removed = await delete_collection(name, actor=str(interaction.user))
        await interaction.edit_original_response(
            embed=_kb_embed(
                f"🗑️ Deleted collection `{name}` and "
                f"{removed} entr{'y' if removed == 1 else 'ies'}."
            ),
            view=None,
        )

    @db.command(name="list", description="[Admin] List knowledge collections")
    async def db_list(self, interaction: discord.Interaction) -> None:
        if await deny_non_admin(interaction):
            return
        await interaction.response.defer(ephemeral=True)
        collections = await list_collections()
        if not collections:
            embed = _kb_embed("No collections yet.")
        else:
            embed = _kb_embed()
            for c in collections:
                value = f"{c['count']} entr{'y' if c['count'] == 1 else 'ies'}"
                if c["description"]:
                    value += f"\n{c['description']}"
                embed.add_field(name=f"📚 {c['name']}", value=value, inline=True)
        await interaction.followup.send(embed=embed, ephemeral=True)

    async def _collection_autocomplete(
        self, interaction: discord.Interaction, current: str
    ) -> list[app_commands.Choice[str]]:
        collections = await list_collections()
        return [
            app_commands.Choice(name=c["name"], value=c["name"])
            for c in collections
            if current.lower() in c["name"].lower()
        ][:25]

    add.autocomplete("collection")(_collection_autocomplete)
    search.autocomplete("collection")(_collection_autocomplete)
    db_delete.autocomplete("name")(_collection_autocomplete)


async def setup(bot: commands.Bot) -> None:
    await bot.add_cog(KnowledgeCog(bot))
