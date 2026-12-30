"""
platform/discord/cogs/knowledge.py — /knowledge slash command group for the long-term RAG store.
"""
from __future__ import annotations

import discord
from discord import app_commands
from discord.ext import commands

from bananabot.pipeline.attachments import download_attachment_bytes
from bananabot.knowledge.rag import (
    ALL_RESULTS,
    add_knowledge,
    search_knowledge,
    forget_knowledge,
    embedding_status,
    create_collection,
    delete_collection,
    list_collections,
    reembed_stale_chunks,
)
from bananabot.platform.discord.permissions import deny_non_admin
from bananabot.rendering.helpers import BOT_IDENTITY_COLOR, bot_identity_footer, split_message
from bananabot.log import get_logger

log = get_logger(__name__)

# Preview length for a normal search. A full dump (limit = -1) prints entries
# whole instead — truncating there would defeat the point of asking for
# everything — and pays for it in messages rather than in lost content.
PREVIEW_CHARS = 200

# Same title/color/footer shape as every other bot-identity embed (/help,
# /admin panel — see helpers.py's "Embed conventions" section) —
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


def _build_collections_container(collections: list[dict], stale_warning: str | None) -> discord.ui.Container:
    container = discord.ui.Container(accent_colour=discord.Colour(BOT_IDENTITY_COLOR))
    container.add_item(discord.ui.TextDisplay(f"## {KB_TITLE}"))
    container.add_item(discord.ui.Separator())

    if not collections:
        container.add_item(discord.ui.TextDisplay("No collections yet."))
    else:
        lines = []
        for c in collections:
            line = f"📚 **{c['name']}** — {c['count']} entr{'y' if c['count'] == 1 else 'ies'}"
            if c["description"]:
                line += f"\n{c['description']}"
            lines.append(line)
        container.add_item(discord.ui.TextDisplay("\n\n".join(lines)))

    if stale_warning:
        container.add_item(discord.ui.Separator())
        container.add_item(discord.ui.TextDisplay(stale_warning))

    container.add_item(discord.ui.Separator())
    container.add_item(discord.ui.ActionRow(_CreateCollectionButton()))

    deletable = [c for c in collections if c["name"] != "general"]
    if deletable:
        container.add_item(discord.ui.ActionRow(_DeleteCollectionSelect(deletable)))

    container.add_item(
        discord.ui.TextDisplay(f"-# {bot_identity_footer('knowledge')} · times out after 5 idle minutes")
    )
    return container


class _CollectionsView(discord.ui.LayoutView):
    """The collections panel: listing, create button and delete-select all
    in one Container (Components V2 — see helpers.py's "Embed conventions"
    section) rather than an embed with the button/select rendered as a
    separate block below it. Rebuilt fresh after every action so it can't
    drift from what a second open panel changed underneath it — same idea
    as /admin panel's AdminPanelView."""

    def __init__(self, admin_id: int):
        super().__init__(timeout=300.0)
        self.admin_id = admin_id
        self.message: discord.Message | discord.InteractionMessage | None = None

    async def interaction_check(self, interaction: discord.Interaction) -> bool:
        if interaction.user.id != self.admin_id:
            await interaction.response.send_message("🚫 This panel isn't yours.", ephemeral=True)
            return False
        return True

    async def on_timeout(self) -> None:
        for item in self.walk_children():
            if hasattr(item, "disabled"):
                item.disabled = True
        if self.message is not None:
            try:
                await self.message.edit(view=self)
            except discord.HTTPException:
                pass

    async def build(self) -> None:
        collections = await list_collections()
        status = embedding_status()
        stale_warning = None
        if status.get("exists") and status.get("stale_chunks"):
            stale_warning = (
                f"⚠️ **{status['stale_chunks']}** entries were embedded with a different model "
                f"than the current `{status['current_model']}` and won't match new queries well."
            )

        self.clear_items()
        self.add_item(_build_collections_container(collections, stale_warning))

    async def refresh(self, interaction: discord.Interaction) -> None:
        await self.build()
        if interaction.response.is_done():
            await interaction.edit_original_response(view=self)
        else:
            await interaction.response.edit_message(view=self)

    async def refresh_message(self) -> None:
        """Redraw the panel from outside any of its own interactions — used
        after a delete's confirmation followup, which responds on a
        different interaction than the one the panel was sent on."""
        if self.message is None:
            return
        await self.build()
        try:
            await self.message.edit(view=self)
        except discord.HTTPException:
            pass


class _CreateCollectionButton(discord.ui.Button):
    def __init__(self):
        super().__init__(label="Create collection", style=discord.ButtonStyle.success)

    async def callback(self, interaction: discord.Interaction) -> None:
        await interaction.response.send_modal(_CreateCollectionModal(self.view))  # type: ignore[arg-type]


class _CreateCollectionModal(discord.ui.Modal, title="Create a collection"):
    name = discord.ui.TextInput(label="Name", max_length=64)
    description = discord.ui.TextInput(
        label="Description (optional)", required=False, max_length=200
    )

    def __init__(self, panel_view: _CollectionsView):
        super().__init__()
        self.panel_view = panel_view

    async def on_submit(self, interaction: discord.Interaction) -> None:
        created = await create_collection(
            self.name.value.strip(),
            description=self.description.value.strip() or None,
            actor=str(interaction.user),
        )
        if not created:
            await interaction.response.send_message(
                f"⚠️ Collection `{self.name.value}` already exists.", ephemeral=True
            )
            return
        await self.panel_view.refresh(interaction)


class _DeleteCollectionSelect(discord.ui.Select):
    def __init__(self, deletable: list[dict]):
        super().__init__(
            placeholder="Delete a collection…",
            min_values=1,
            max_values=1,
            options=[
                discord.SelectOption(
                    label=c["name"],
                    description=f"{c['count']} entr{'y' if c['count'] == 1 else 'ies'}",
                )
                for c in deletable
            ],
        )

    async def callback(self, interaction: discord.Interaction) -> None:
        name = self.values[0]
        panel_view: _CollectionsView = self.view  # type: ignore[assignment]

        match = next((c for c in await list_collections() if c["name"] == name), None)
        count = match["count"] if match else 0

        confirm_view = _ConfirmDeleteView(interaction.user.id)
        await interaction.response.send_message(
            embed=_kb_embed(
                f"Delete collection `{name}` and its **{count}** "
                f"entr{'y' if count == 1 else 'ies'}? Every entry is snapshotted "
                "to the audit log first, but this can't be undone from here."
            ),
            view=confirm_view,
            ephemeral=True,
        )
        await confirm_view.wait()

        if confirm_view.confirmed is None:
            result = _kb_embed(f"⌛ Confirmation timed out — `{name}` was not deleted.")
        elif not confirm_view.confirmed:
            result = _kb_embed(f"❎ Cancelled — `{name}` was not deleted.")
        else:
            removed = await delete_collection(name, actor=str(interaction.user))
            result = _kb_embed(
                f"🗑️ Deleted collection `{name}` and {removed} entr{'y' if removed == 1 else 'ies'}."
            )

        await interaction.edit_original_response(embed=result, view=None)
        await panel_view.refresh_message()


class KnowledgeCog(commands.Cog):
    def __init__(self, bot: commands.Bot) -> None:
        self.bot = bot

    knowledge = app_commands.Group(
        name="knowledge",
        description="Manage BananaBot's long-term knowledge base",
        default_permissions=discord.Permissions(administrator=True),
        allowed_contexts=app_commands.AppCommandContext(guild=True, dm_channel=True),
        allowed_installs=app_commands.AppInstallationType(guild=True),
    )

    @knowledge.command(name="add", description="[Admin] Store an entry in the knowledge base")
    @app_commands.describe(
        content="The text to remember, or a caption when attaching a file",
        collection="Which collection (default: general)",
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
        collection="Which collection (default: general)",
        mode="Search strategy: hybrid (default), keyword only, or vector only",
    )
    @app_commands.choices(
        mode=[
            app_commands.Choice(name="Hybrid (Semantic + Keyword)", value="hybrid"),
            app_commands.Choice(name="Keyword Only (FTS5)", value="keyword"),
            app_commands.Choice(name="Vector Only (Semantic)", value="vector"),
        ]
    )
    async def search(
        self,
        interaction: discord.Interaction,
        query: str,
        limit: int = 5,
        collection: str = "general",
        mode: str = "hybrid",
    ) -> None:
        if await deny_non_admin(interaction):
            return
        await interaction.response.defer(ephemeral=True)
        dump_everything = limit < 0
        try:
            results = await search_knowledge(
                query, k=ALL_RESULTS if dump_everything else limit, collection=collection, mode=mode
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

    @knowledge.command(name="reembed", description="[Admin] Re-embed stale or unembedded knowledge entries")
    @app_commands.describe(limit="Maximum entries to re-embed in this run (default: 50)")
    async def reembed(self, interaction: discord.Interaction, limit: int = 50) -> None:
        if await deny_non_admin(interaction):
            return
        await interaction.response.defer(ephemeral=True)
        try:
            stats = await reembed_stale_chunks(batch_size=limit)
            failed_str = f" ({stats['failed']} failed)" if stats["failed"] > 0 else ""
            await interaction.followup.send(
                f"🔄 Re-embedded **{stats['reembedded']}** entries{failed_str}.",
                ephemeral=True,
            )
        except Exception as exc:
            log.error(f"knowledge reembed failed: {exc}")
            await interaction.followup.send(f"⚠️ Re-embedding failed: {exc}", ephemeral=True)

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

    # ── Collections ──────────────────────────────────────────────────────
    #
    # One interactive panel instead of three separate create/delete/list
    # commands — the same reasoning as /admin panel: remembering exact
    # collection name strings to type into a command is worse than picking
    # one off a list, and a create/delete surface that isn't also showing
    # the current list drifts out of sync with what an admin actually sees.

    @knowledge.command(name="collections", description="[Admin] Manage knowledge collections")
    async def collections_panel(self, interaction: discord.Interaction) -> None:
        if await deny_non_admin(interaction):
            return
        view = _CollectionsView(interaction.user.id)
        await view.build()
        await interaction.response.send_message(view=view, ephemeral=True)
        view.message = await interaction.original_response()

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


async def setup(bot: commands.Bot) -> None:
    await bot.add_cog(KnowledgeCog(bot))
