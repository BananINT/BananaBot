"""
render_state.py — runtime enable/disable for diagram, math, and table rendering attachments and text blocks.
"""
from __future__ import annotations

from bananabot.persisted_state import create_persisted_flag

is_mermaid_rendering_enabled, set_mermaid_rendering_enabled = create_persisted_flag(
    "mermaid_rendering_enabled", default=True, label="Mermaid rendering"
)

is_math_rendering_enabled, set_math_rendering_enabled = create_persisted_flag(
    "math_rendering_enabled", default=True, label="Math rendering"
)

is_table_rendering_enabled, set_table_rendering_enabled = create_persisted_flag(
    "table_rendering_enabled", default=True, label="Table rendering"
)

is_mermaid_text_enabled, set_mermaid_text_enabled = create_persisted_flag(
    "mermaid_text_enabled", default=True, label="Mermaid text"
)

is_math_text_enabled, set_math_text_enabled = create_persisted_flag(
    "math_text_enabled", default=True, label="Math text"
)

is_table_text_enabled, set_table_text_enabled = create_persisted_flag(
    "table_text_enabled", default=True, label="Table text"
)
