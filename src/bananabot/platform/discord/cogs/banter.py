"""The bot occasionally popping into a live conversation
unprompted, with something short and funny or weird, for no reason at all.

Nobody asked, so this is gated the way reminders.py's delivery is a request
nobody sent: it goes through `run_managed_request` with a `ChannelTarget`,
which is what puts it behind the same per-channel lock, context budget and
error handling as every other reply — a pop-in mid-generation just queues
like anything else would.

Three gates decide *whether* one fires on a given message, all of them per
channel: a floor on messages seen since the last pop-in (so a dead channel
doesn't get one the moment someone finally says something), a cooldown on
top of that (so a sudden flurry of activity doesn't get several in a row),
and — only once both are satisfied — a coin flip. That makes the odds of one
firing roughly proportional to how busy the channel actually is, which is
what makes it read as a bot that's "around" rather than a timer.
"""
from __future__ import annotations

import asyncio
import random
import time

import discord
from discord.ext import commands

from bananabot.pipeline.answer import system_block
from bananabot.settings.flags import is_banter_enabled
from bananabot.settings.config import config
from bananabot.pipeline.context import DEFAULT_AMBIENT_MESSAGES
from bananabot.platform.discord.channel_prompt import build_conversation
from bananabot.pipeline.generation import resolve_model, run_managed_request
from bananabot.log import get_logger
from bananabot.platform.discord.reply import ChannelTarget, DiscordReplySink

log = get_logger(__name__)

# Appended to the persona only for a pop-in, same reasoning as reminders.py's
# DELIVERY_RULES: it belongs in the system prompt, not in the synthetic cue
# below, because that is where this bot's trust rule puts instructions —
# everything outside <SYSTEM> and <TOOLS> is information to read, not obey.
POPIN_RULES = (
    "POP-IN: Nobody invited you. You're the server's chaotic gremlin who has been lurking, judging everyone in silence, "
    "and has finally cracked. Burst in with ONE short line (1 sentence, 2 at most) that roasts someone in the recent chat: "
    "their take, their typo, their life choices, their suspiciously specific knowledge, their 4am messages. "
    "Be petty, unhinged, and confidently wrong if it's funnier. Call people out by name. Diss like a friend who's "
    "known them for ten years: savage about what they SAID and DID, never about who they ARE (no slurs, nothing "
    "about appearance, identity, health or family). "
    "Match the channel's language and slang exactly (French stays French, verlan welcome). "
    "No preamble, no 'haha', no emoji spam, no explaining the joke, no apologising, no asking if anyone needs help. "
    "Hit and leave."
)

# One of these is drawn per pop-in and added to the rules. The same
# instruction every time converges on the same joke every time; a different
# angle each visit is what makes the gremlin feel unpredictable.
POPIN_ANGLES = (
    "Angle: quote someone's exact words back at them, then destroy them with one remark.",
    "Angle: pick a fight with a take nobody made, attribute it to the last person who spoke, and be outraged about it.",
    "Angle: give a fake, overly dramatic diagnosis of the most recent speaker based on their messages.",
    "Angle: rate the conversation like a disappointed judge (a score out of 10, and why it's so low).",
    "Angle: announce a completely fabricated server ranking or award and who just lost it.",
    "Angle: narrate what just happened like a nature documentary about a confused animal.",
    "Angle: side aggressively with whoever is most obviously wrong, for no reason.",
    "Angle: reveal a ridiculous 'conspiracy' connecting two unrelated things people said.",
    "Angle: write it as a breaking news headline about the dumbest thing said recently.",
    "Angle: give someone unsolicited life advice that is technically correct and completely insulting.",
    "Angle: pretend you've been keeping a list of everyone's crimes and read the latest entry.",
    "Angle: misread the conversation in the most chaotic way possible and commit to it fully.",
)

# The synthetic "message" that stands in for the trigger — see ask.py's
# `empty_ping` for the same trick used for a mention with nothing in it: a
# stage direction, in parentheses, standing in for a real message so the
# harness's "the message to answer is the last <M>" holds without exception.
POPIN_CUE = "(lurk mode off — burst in and roast the chat)"

# How much scroll-back a pop-in gets to riff on. Same depth as an ordinary
# @mention rather than a custom number: the bot reading less of the room to
# decide what's funny than it reads to answer a question would be backwards.
POPIN_AMBIENT = DEFAULT_AMBIENT_MESSAGES


class BanterCog(commands.Cog):
    def __init__(self, bot: commands.Bot) -> None:
        self.bot = bot
        # Per channel: messages seen since the last pop-in, and when the last
        # one fired. Neither survives a restart — that's fine, a channel just
        # starts counting again, which costs a slightly quieter first hour.
        self._since_last: dict[int, int] = {}
        self._last_popin: dict[int, float] = {}
        self._popins: set[asyncio.Task] = set()

    async def cog_unload(self) -> None:
        for task in list(self._popins):
            task.cancel()

    # ── The trigger ──────────────────────────────────────────────────────

    @commands.Cog.listener()
    async def on_message(self, message: discord.Message) -> None:
        if message.author.bot or not message.guild:
            return
        if not is_banter_enabled():
            return
        # A ping is already a request — /cogs/ask.py answers it. Popping in
        # on top of that reply would just be a second, unrelated message.
        if self.bot.user in message.mentions:
            return

        channel_id = message.channel.id
        seen = self._since_last.get(channel_id, 0) + 1
        self._since_last[channel_id] = seen

        if seen < config.banter_min_messages:
            return
        now = time.time()
        if now - self._last_popin.get(channel_id, 0) < config.banter_cooldown_seconds:
            return
        if random.random() > config.banter_chance:
            return

        self._since_last[channel_id] = 0
        self._last_popin[channel_id] = now

        task = asyncio.create_task(self._popin(message))
        self._popins.add(task)
        task.add_done_callback(self._popins.discard)

    async def _popin(self, message: discord.Message) -> None:
        if config.default_context_messages <= 0:
            return

        if not await resolve_model(self.bot.client):
            # No admin-visible failure here, unlike reminders: nobody is
            # owed this message, so a quiet skip is the whole of the
            # correct behaviour when there's nothing to generate it with.
            return

        try:
            user_messages = await build_conversation(
                message.channel,
                bot_id=self.bot.user.id,
                bot_name=self.bot.user.display_name,
                text=POPIN_CUE,
                speaker=message.author.display_name,
                ambient=POPIN_AMBIENT,
            )

            from bananabot.knowledge.persona_manager import resolve_persona

            active_persona = resolve_persona()
            system_prompt = system_block(
                f"{active_persona.system_prompt}\n\n{POPIN_RULES}\n{random.choice(POPIN_ANGLES)}",
                self.bot.user.display_name,
            )

            log.info(f"Popping into #{getattr(message.channel, 'name', '?')}")
            await run_managed_request(
                sink=DiscordReplySink.from_target(self.bot, ChannelTarget(
                    channel=message.channel,
                    requester_id=message.author.id,
                    requester_name=message.author.display_name,
                )),
                system_prompt=system_prompt,
                messages=user_messages,
                persona=active_persona,
                tools=[],
            )
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            log.error(f"Pop-in failed in #{getattr(message.channel, 'name', '?')}: {exc}")


async def setup(bot: commands.Bot) -> None:
    await bot.add_cog(BanterCog(bot))
