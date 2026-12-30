"""
flags.py — every plain on/off setting, persisted in data/config.json.

Each line makes a cached getter and a setter that saves. Settings with more to
them than a boolean keep their own module (audio_state, thinking_state).
"""
from __future__ import annotations

from bananabot.settings.persisted_state import config_unreadable, create_persisted_flag as _flag

# Model, speed and tools under each reply.
is_footer_enabled, set_footer_enabled = _flag("footer_enabled", label="Attribution footer")

# Random channel pop-ins.
is_banter_enabled, set_banter_enabled = _flag("banter_enabled", label="Random pop-ins")

# Whether another bot that @mentions or DMs us gets an answer. Its messages are
# visible as history either way.
is_bot_replies_enabled, set_bot_replies_enabled = _flag("bot_replies_enabled", label="Replies to other bots")

# Saved notes matching each message (knowledge_tools.auto_recall_note).
is_auto_memory_enabled, set_auto_memory_enabled = _flag("auto_memory", label="Automatic memory recall")

# Start the model with the everyday tools; it loads the others (tool_offer).
is_short_tool_list_enabled, set_short_tool_list_enabled = _flag("short_tool_list", default=False, label="Short tool list")

# Fallback services that receive user data: opt-in.
is_external_chart_fallback_enabled, set_external_chart_fallback_enabled = _flag(
    "external_chart_fallback", default=False, label="External chart fallback"
)
is_external_web_fallback_enabled, set_external_web_fallback_enabled = _flag(
    "external_web_fallback", default=False, label="External web fallback"
)

# Whether sandbox commands reach any public host, or ask the admin about each one
# that isn't common. Private addresses stay out of reach either way. Asks when
# config.json can't be read: it may have been switched off in there.
is_sandbox_open_enabled, set_sandbox_open_enabled = _flag(
    "sandbox_open_network", default=not config_unreadable(), label="Open sandbox network"
)

# The kill switch. Engage it through admin.registry.engage_lockdown, which also
# cancels what is in flight. Stays on when config.json can't be read: it may
# have been on in there.
is_locked, set_locked = _flag(
    "lockdown_engaged", default=config_unreadable(),
    on_log="Lockdown engaged by admin.", off_log="Lockdown lifted by admin.",
)

# Rendering as an image, and keeping the source text next to it.
is_mermaid_rendering_enabled, set_mermaid_rendering_enabled = _flag("mermaid_rendering_enabled", label="Mermaid rendering")
is_math_rendering_enabled, set_math_rendering_enabled = _flag("math_rendering_enabled", label="Math rendering")
is_table_rendering_enabled, set_table_rendering_enabled = _flag("table_rendering_enabled", label="Table rendering")
is_mermaid_text_enabled, set_mermaid_text_enabled = _flag("mermaid_text_enabled", label="Mermaid text")
is_math_text_enabled, set_math_text_enabled = _flag("math_text_enabled", label="Math text")
is_table_text_enabled, set_table_text_enabled = _flag("table_text_enabled", label="Table text")

# What a regular reply shows of its working: commentary before tool calls, tool
# calls and results, the reasoning trace. /ask can override each.
is_show_artifacts_enabled, set_show_artifacts_enabled = _flag("discussion_show_artifacts", label="Discussion thinking artifacts")
is_show_tools_enabled, set_show_tools_enabled = _flag("discussion_show_tools", default=False, label="Discussion tool traces")
is_show_thinking_enabled, set_show_thinking_enabled = _flag("discussion_show_thinking", default=False, label="Discussion thinking traces")
