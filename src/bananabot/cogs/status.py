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
from bananabot.helpers import BOT_IDENTITY_COLOR, bot_identity_footer
from bananabot.log import get_logger
from bananabot.model_state import get_vision_capable_models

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
            color=BOT_IDENTITY_COLOR if lms_ok else discord.Color.red(),
            timestamp=discord.utils.utcnow()
        )
        
        active_model = engine.slots["chat"].active
        is_gateway = hasattr(engine, "dashboard_url")

        # Configured models status
        def get_model_status(model_id: str | None) -> str:
            if not model_id:
                return "Not set — admin: `/admin load`" if is_gateway else "Not loaded — admin: `/admin load`"

            is_loaded = model_id in loaded_models
            status_text = "✅ Active Route" if is_gateway else "✅ Loaded"
            status = status_text if is_loaded else "❌ Not Found"
            vision_icon = " 👁️" if model_id in vision_capable_models else ""
            return f"`{model_id}`\nStatus: {status}{vision_icon}"

        embed.add_field(name="🤖 Model", value=get_model_status(active_model), inline=True)

        if is_gateway:
            gateway_name = getattr(engine, "gateway_name", "Gateway")
            embed.add_field(
                name=f"🔀 {gateway_name} Dashboard",
                value=f"[Open Dashboard]({getattr(engine, 'dashboard_url')})",
                inline=True,
            )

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
            
        # Every slot past the chat one, which has its own field above. A
        # backend that can't draw has no image slot at all, so there is no
        # "not supported" line to render.
        for key, slot in engine.slots.items():
            if key == "chat":
                continue
            try:
                loaded = await slot.list_loaded(None)
            except Exception as exc:
                log.debug(f"Could not read the {key} slot: {exc}")
                loaded = []
            embed.add_field(
                name=f"🎨 {slot.label}",
                value=(
                    f"✅ `{loaded[0]}`"
                    if loaded
                    else f"Not loaded — loads on first use, or `/admin load slot:{key}`"
                ),
                inline=False,
            )

        embed.set_footer(text=bot_identity_footer("status"))
        await interaction.followup.send(embed=embed, ephemeral=True)


async def setup(bot: commands.Bot) -> None:
    await bot.add_cog(StatusCog(bot))
