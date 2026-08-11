"""
command_params.py — Shared parameter descriptions for the AI commands.

To add a shared param: add its description here, then in each cog command
add the param and pull its key out of SHARED_DESCRIBES.

(There was a `pre_flight()` hook here too, for shared pre-generation steps.
It never grew a body — every cog assembled its arguments and called a
function whose whole implementation was `pass` — so it's gone. Shared
pre-generation work belongs in `run_managed_request`, which is the one
thing every path already goes through.)
"""
from __future__ import annotations

# ── Shared parameter descriptions ─────────────────────────────────────────────
# Used as: @app_commands.describe(**{k: v for k, v in SHARED_DESCRIBES.items() if k in my_params})

SHARED_DESCRIBES: dict[str, str] = {
    "system_prompt": "Override the system prompt for this request only",
    "private": "Hide the response from others?",
}
