"""Persisted opt-ins for fallback services which receive user data."""
from bananabot.persisted_state import create_persisted_flag

is_external_chart_fallback_enabled, set_external_chart_fallback_enabled = create_persisted_flag(
    "external_chart_fallback", default=False, label="External chart fallback"
)
is_external_web_fallback_enabled, set_external_web_fallback_enabled = create_persisted_flag(
    "external_web_fallback", default=False, label="External web fallback"
)
