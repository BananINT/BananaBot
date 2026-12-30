"""
platform/discord/cogs/workspace.py — Discord slash commands for managing persistent sandbox workspaces.

Commands:
  /workspace list: Show all persistent workspaces and file counts
  /workspace create: Create a new project workspace
  /workspace exec: Run a shell command in a workspace
  /workspace files: Browse files in a workspace
  /workspace export: Export the workspace as a zip file attachment
"""
from __future__ import annotations

import io
import discord
from discord import app_commands
from discord.ext import commands

from bananabot.rendering.helpers import BOT_IDENTITY_COLOR, bot_identity_footer
from bananabot.log import get_logger
from bananabot.platform.discord.permissions import deny_non_admin
from bananabot.workers.sandbox_client import sandbox_client

log = get_logger(__name__)


@app_commands.default_permissions(administrator=True)
@app_commands.allowed_installs(guilds=True, users=False)
@app_commands.allowed_contexts(guilds=True, dms=True, private_channels=False)
class WorkspaceCog(commands.GroupCog, name="workspace"):
    def __init__(self, bot: commands.Bot) -> None:
        self.bot = bot
        super().__init__()

    @app_commands.command(
        name="list",
        description="[Admin] List all persistent sandbox workspaces."
    )
    async def list_workspaces(self, interaction: discord.Interaction) -> None:
        if await deny_non_admin(interaction):
            return
        await interaction.response.defer(ephemeral=False)
        workspaces = await sandbox_client.list_workspaces()

        embed = discord.Embed(
            title="📁 Persistent Workspaces",
            color=BOT_IDENTITY_COLOR,
            timestamp=discord.utils.utcnow(),
        )

        if not workspaces:
            embed.description = "No workspaces found yet. Use `/workspace create` or `/workspace exec` to start one."
        else:
            lines = []
            for ws in workspaces:
                name = ws.get("name", "unknown")
                desc = ws.get("description", "")
                count = ws.get("file_count", 0)
                desc_str = f" — *{desc}*" if desc else ""
                lines.append(f"• **`{name}`** ({count} file{'s' if count != 1 else ''}){desc_str}")
            embed.description = "\n".join(lines)

        bot_identity_footer(embed)
        await interaction.followup.send(embed=embed)

    @app_commands.command(
        name="create",
        description="[Admin] Create a new persistent project workspace."
    )
    @app_commands.describe(
        name="Name for the project workspace (alphanumeric, dashes, underscores)",
        description="Brief note describing what this workspace is for"
    )
    async def create_workspace(
        self,
        interaction: discord.Interaction,
        name: str,
        description: str = "",
    ) -> None:
        if await deny_non_admin(interaction):
            return
        await interaction.response.defer(ephemeral=False)
        res = await sandbox_client.create_workspace(
            name=name,
            description=description,
            created_by=str(interaction.user.id),
        )

        if "error" in res:
            await interaction.followup.send(f"❌ Failed to create workspace: {res['error']}")
            return

        embed = discord.Embed(
            title=f"✅ Created Workspace: `{res.get('workspace', name)}`",
            description=description or "Workspace is ready for code execution and files.",
            color=BOT_IDENTITY_COLOR,
            timestamp=discord.utils.utcnow(),
        )
        bot_identity_footer(embed)
        await interaction.followup.send(embed=embed)

    @app_commands.command(
        name="exec",
        description="[Admin] Execute a shell command inside a persistent workspace."
    )
    @app_commands.describe(
        command="The shell command to run (e.g. 'python3 -c \"print(2+2)\"', 'ls -la')",
        workspace="The workspace to run in (defaults to 'default')",
        timeout="Maximum seconds to allow (default 30, max 120)"
    )
    async def execute_command(
        self,
        interaction: discord.Interaction,
        command: str,
        workspace: str = "default",
        timeout: int = 30,
    ) -> None:
        if await deny_non_admin(interaction):
            return
        await interaction.response.defer(ephemeral=False)
        res = await sandbox_client.execute(command=command, workspace=workspace, timeout=timeout)

        exit_code = res.get("exit_code", -1)
        stdout = res.get("stdout", "").strip()
        stderr = res.get("stderr", "").strip()
        duration = res.get("duration", 0.0)
        timed_out = res.get("timed_out", False)

        color = discord.Color.green() if exit_code == 0 else discord.Color.red()
        embed = discord.Embed(
            title=f"💻 Command in `{workspace}`",
            color=color,
            timestamp=discord.utils.utcnow(),
        )

        status_text = f"Exit code: `{exit_code}` | Duration: `{duration:.2f}s`"
        if timed_out:
            status_text += " ⚠️ **Timed out**"
        embed.description = f"**Command:** `{command[:200]}`\n{status_text}"

        # Truncate content to fit Discord embed field limits (1024 chars per field)
        if stdout:
            embed.add_field(
                name="Output (stdout)",
                value=f"```text\n{stdout[:1000]}\n```",
                inline=False,
            )
        if stderr:
            embed.add_field(
                name="Errors (stderr)",
                value=f"```text\n{stderr[:1000]}\n```",
                inline=False,
            )
        if not stdout and not stderr:
            embed.add_field(name="Output", value="*(No output)*", inline=False)

        bot_identity_footer(embed)
        await interaction.followup.send(embed=embed)

    @app_commands.command(
        name="files",
        description="[Admin] List files in a persistent workspace."
    )
    @app_commands.describe(
        workspace="Workspace folder name (defaults to 'default')",
        path="Subdirectory path to list (defaults to root '.')"
    )
    async def list_files(
        self,
        interaction: discord.Interaction,
        workspace: str = "default",
        path: str = ".",
    ) -> None:
        if await deny_non_admin(interaction):
            return
        await interaction.response.defer(ephemeral=False)
        res = await sandbox_client.list_files(path=path, workspace=workspace)

        if "error" in res:
            await interaction.followup.send(f"❌ Error: {res['error']}")
            return

        entries = res.get("entries", [])
        embed = discord.Embed(
            title=f"📂 Files in `{workspace}` / `{path}`",
            color=BOT_IDENTITY_COLOR,
            timestamp=discord.utils.utcnow(),
        )

        if not entries:
            embed.description = "*(Directory is empty)*"
        else:
            lines = []
            for e in entries[:25]:  # Show up to 25 items in embed
                icon = "📁" if e.get("type") == "directory" else "📄"
                size = f" ({e.get('size', 0)} B)" if e.get("type") != "directory" else ""
                lines.append(f"{icon} `{e.get('path', e.get('name'))}`{size}")
            if len(entries) > 25:
                lines.append(f"... and {len(entries) - 25} more items.")
            embed.description = "\n".join(lines)

        bot_identity_footer(embed)
        await interaction.followup.send(embed=embed)

    @app_commands.command(
        name="export",
        description="[Admin] Download a workspace as a zip archive."
    )
    @app_commands.describe(
        workspace="Workspace folder name to export (defaults to 'default')"
    )
    async def export_workspace(
        self,
        interaction: discord.Interaction,
        workspace: str = "default",
    ) -> None:
        if await deny_non_admin(interaction):
            return
        await interaction.response.defer(ephemeral=False)
        zip_bytes = await sandbox_client.archive_workspace(workspace=workspace)

        if not zip_bytes:
            await interaction.followup.send(f"❌ Failed to archive workspace `{workspace}` or workspace is empty.")
            return

        file = discord.File(io.BytesIO(zip_bytes), filename=f"{workspace}.zip")
        await interaction.followup.send(
            f"📦 Here is your workspace archive for **`{workspace}`**:",
            file=file,
        )

    @app_commands.command(
        name="upload",
        description="[Admin] Upload a file directly into a persistent sandbox workspace."
    )
    @app_commands.describe(
        file="File to upload into the workspace",
        destination="Optional destination path/filename inside workspace (defaults to original filename)",
        workspace="Workspace folder name (defaults to 'default')",
    )
    async def upload_file_cmd(
        self,
        interaction: discord.Interaction,
        file: discord.Attachment,
        destination: str = "",
        workspace: str = "default",
    ) -> None:
        if await deny_non_admin(interaction):
            return
        await interaction.response.defer(ephemeral=False)
        dest_path = destination.strip() or file.filename

        try:
            data = await file.read()
            res = await sandbox_client.upload_file(path=dest_path, data=data, workspace=workspace)
            if "error" in res:
                await interaction.followup.send(f"❌ Failed to upload `{file.filename}`: {res['error']}")
                return

            size_kb = len(data) / 1024
            embed = discord.Embed(
                title="📥 File Uploaded to Sandbox",
                color=BOT_IDENTITY_COLOR,
                timestamp=discord.utils.utcnow(),
            )
            embed.description = (
                f"File **`{file.filename}`** ({size_kb:.1f} KB) saved to workspace **`{workspace}`**\n"
                f"Path: `{dest_path}`"
            )
            bot_identity_footer(embed)
            await interaction.followup.send(embed=embed)
        except Exception as exc:
            log.error(f"Failed to upload file to workspace: {exc}", exc_info=True)
            await interaction.followup.send(f"❌ Error uploading file: {exc}")


async def setup(bot: commands.Bot) -> None:
    await bot.add_cog(WorkspaceCog(bot))
