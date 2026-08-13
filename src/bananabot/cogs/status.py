"""
cogs/status.py — Cog providing the /status slash command.
"""
from __future__ import annotations

import time
import discord
from discord import app_commands
from discord.ext import commands

from bananabot.engines import engine
from bananabot.generation import list_available_models, list_loaded_models
from bananabot.log import get_logger
from bananabot.model_state import get_active_model, get_vision_capable_models

log = get_logger(__name__)


class StatusCog(commands.Cog):
    def __init__(self, bot: commands.Bot) -> None:
        self.bot = bot
        # Track initialization start time if not already present on bot
        if not hasattr(bot, "start_time"):
            bot.start_time = time.time()

    @app_commands.command(
        name="status",
        description="Check model availability."
    )
    async def status(self, interaction: discord.Interaction) -> None:
        """Show model availability."""
        await interaction.response.defer(ephemeral=True)

        lms_ok = await engine.is_reachable(self.bot.client)

        # Model lists
        available_models = await list_available_models()
        loaded_models = await list_loaded_models()
        vision_capable_models = get_vision_capable_models()
        
        # Build embed
        embed = discord.Embed(
            title="🍌 BananaBot Status",
            color=discord.Color.gold() if lms_ok else discord.Color.red(),
            timestamp=discord.utils.utcnow()
        )
        
        active_model = get_active_model()

        # Configured models status
        def get_model_status(model_id: str | None) -> str:
            if not model_id:
                return "Not loaded — admin: `/admin load`"

            is_loaded = model_id in loaded_models
            status = "✅ Loaded" if is_loaded else "❌ Not Found"
            vision_icon = " 👁️" if model_id in vision_capable_models else ""
            return f"`{model_id}`\nStatus: {status}{vision_icon}"

        embed.add_field(name="🤖 Model", value=get_model_status(active_model), inline=True)

        # All available models list (summary)
        if available_models:
            other_models = [
                m for m in available_models
                if m != active_model
            ]
            
            if other_models:
                models_list = []
                # Sort: loaded first, then others
                sorted_others = sorted(other_models, key=lambda x: (x not in loaded_models, x))
                
                for m in sorted_others:
                    is_loaded = m in loaded_models
                    is_vision = m in vision_capable_models
                    
                    labels = []
                    if is_loaded:
                        labels.append("✅")
                    if is_vision:
                        labels.append("👁️")
                        
                    label_str = f" {''.join(labels)}" if labels else ""
                    models_list.append(f"• `{m}`{label_str}")
                
                # Limit models list if too long
                if len(models_list) > 10:
                    display_list = models_list[:10]
                    display_list.append(f"*... and {len(models_list) - 10} more (see `/models`)*")
                else:
                    display_list = models_list
                    
                embed.add_field(name="📦 Other Available Models", value="\n".join(display_list), inline=False)
        else:
            embed.add_field(
                name="📦 Available Models",
                value="*No models found or host unreachable.*",
                inline=False
            )
            
        # The image slot, only where there is one. A line saying "no image
        # model" on a backend that could never have had one is noise.
        if engine.supports_image_generation():
            try:
                image_model = await engine.loaded_image_model(None)
            except Exception as exc:
                log.debug(f"Could not read the image slot: {exc}")
                image_model = None
            embed.add_field(
                name="🎨 Image Model",
                value=(
                    f"✅ `{image_model}`"
                    if image_model
                    else "Not loaded — loads on first use, or `/admin load-image`"
                ),
                inline=False,
            )

        embed.set_footer(text="BananaBot · /help")
        await interaction.followup.send(embed=embed, ephemeral=True)


async def setup(bot: commands.Bot) -> None:
    await bot.add_cog(StatusCog(bot))
