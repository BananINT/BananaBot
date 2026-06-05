"""
cogs/status.py — Cog providing the /status slash command.
"""
from __future__ import annotations

import time
import discord
from discord import app_commands
from discord.ext import commands

from bananabot.config import config
from bananabot.lms import list_loaded_models, active_ops, vision_capable_models
from bananabot.lms_launcher import is_lms_reachable


class StatusCog(commands.Cog):
    def __init__(self, bot: commands.Bot) -> None:
        self.bot = bot
        # Track initialization start time if not already present on bot
        if not hasattr(bot, "start_time"):
            bot.start_time = time.time()

    @app_commands.command(
        name="status",
        description="Check the status of the bot, LM Studio connection, loaded models, and active tasks."
    )
    async def status(self, interaction: discord.Interaction) -> None:
        """Show the bot status and LM Studio information."""
        await interaction.response.defer(ephemeral=True)

        lms_ok = await is_lms_reachable()
        
        # Uptime calculation
        uptime_seconds = int(time.time() - getattr(self.bot, "start_time", time.time()))
        days, remainder = divmod(uptime_seconds, 86400)
        hours, remainder = divmod(remainder, 3600)
        minutes, seconds = divmod(remainder, 60)
        
        uptime_parts = []
        if days > 0:
            uptime_parts.append(f"{days}d")
        if hours > 0:
            uptime_parts.append(f"{hours}h")
        if minutes > 0:
            uptime_parts.append(f"{minutes}m")
        uptime_parts.append(f"{seconds}s")
        uptime_str = " ".join(uptime_parts)

        # Loaded models
        loaded_models = await list_loaded_models()
        
        # Build embed
        embed = discord.Embed(
            title="🍌 BananaBot Status",
            color=discord.Color.gold() if lms_ok else discord.Color.red(),
            timestamp=discord.utils.utcnow()
        )
        
        # Overall connectivity
        connection_status = "✅ Connected" if lms_ok else "❌ Disconnected"
        embed.add_field(name="LM Studio API", value=f"`{config.lms_host}`\n{connection_status}", inline=True)
        embed.add_field(name="Bot Uptime", value=uptime_str, inline=True)
        embed.add_field(name="Active Tasks", value=f"{len(active_ops)} stream(s)", inline=True)
        
        # Configured models status
        def get_model_status(model_id: str) -> str:
            if not model_id:
                return "Not set"
            status_icon = "✅" if model_id in loaded_models else "❌ Not Loaded"
            vision_icon = " 👁️" if model_id in vision_capable_models else ""
            return f"`{model_id}`\nStatus: {status_icon}{vision_icon}"
            
        embed.add_field(name="⚡ Fast Model", value=get_model_status(config.fast_model), inline=True)
        embed.add_field(name="🧠 Smart Model", value=get_model_status(config.smart_model), inline=True)
        embed.add_field(name="\u200b", value="\u200b", inline=True) # spacer
        
        # All loaded models list
        if loaded_models:
            models_list = []
            for m in loaded_models:
                is_fast = m == config.fast_model
                is_smart = m == config.smart_model
                is_vision = m in vision_capable_models
                
                labels = []
                if is_fast:
                    labels.append("⚡ fast")
                if is_smart:
                    labels.append("🧠 smart")
                if is_vision:
                    labels.append("👁️ vision")
                    
                label_str = f" ({', '.join(labels)})" if labels else ""
                models_list.append(f"• `{m}`{label_str}")
            
            embed.add_field(name="📦 Loaded Models in LM Studio", value="\n".join(models_list), inline=False)
        else:
            embed.add_field(
                name="📦 Loaded Models in LM Studio",
                value="*No models currently loaded or host unreachable.*",
                inline=False
            )
            
        embed.set_footer(text="BananaBot · /help")
        await interaction.followup.send(embed=embed, ephemeral=True)


async def setup(bot: commands.Bot) -> None:
    await bot.add_cog(StatusCog(bot))
