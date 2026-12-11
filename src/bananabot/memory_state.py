"""Persisted switch for automatic memory recall (knowledge_tools.auto_recall_note)."""
from bananabot.persisted_state import create_persisted_flag

is_auto_memory_enabled, set_auto_memory_enabled = create_persisted_flag(
    "auto_memory", default=True, label="Automatic memory recall"
)
