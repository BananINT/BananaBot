from __future__ import annotations

# ── Embed conventions ─────────────────────────────────────────────────────────
#
# Two distinct embed styles live in this codebase. Reaching for the wrong one
# out of habit is how one screen ends up looking like it belongs to a
# different bot. The question that picks between them: is this screen
# showing what the bot *is* (its own state, its own config, its own
# commands), or what a model just *said*?
#
# Bot-identity / admin surfaces — /help (platform/discord/cogs/help.py),
# /knowledge add/search/forget (platform/discord/cogs/knowledge.py's
# _kb_embed): a title starting "🍌 BananaBot" ("🍌 BananaBot — Help" and
# "🍌 BananaBot — Knowledge Base" both occur; either is fine, the bot name always
# leads), and a static footer naming the bot and the command
# (bot_identity_footer below). Nothing on these screens comes from a model,
# so nothing needs attributing.
#
# The interactive ones in this group — /admin panel, /knowledge collections
# (admin_panel.py, platform/discord/cogs/knowledge.py's _CollectionsView) — use Components V2
# (a Container's accent_colour) instead of a classic Embed, because a
# button or select next to a classic embed always renders as a separate
# block below the whole thing; putting the listing and its controls in one
# Container keeps them visually one screen. Same BOT_IDENTITY_COLOR and the
# same title/footer idea either way — reach for Components V2 here only
# when the screen actually needs a button or select inline with content,
# not by default.
#
# AI-generated content results — /tldr, /translate (platform/discord/cogs/tldr.py,
# platform/discord/cogs/translate.py): title is just "<emoji> Feature → context", no
# "BananaBot" prefix, one color per feature rather than a shared one (tldr
# is blue, translate is green), and the footer is always get_footer_text()
# (rendering/reply_footer.py) — because unlike the surfaces above, these embeds *are* a model's
# output and have to say which model, how many tokens, and whether it
# reasoned to produce it.
BOT_IDENTITY_COLOR = 0xFFE135


def bot_identity_footer(command: str) -> str:
    """The static footer for a bot-identity embed, e.g. `"BananaBot · /help"`."""
    return f"BananaBot · /{command}"
