from __future__ import annotations

# ── Squeeze preview (long code-block anti-spam) ─────────────────────────────
#
# Only code blocks are ever touched — paragraphs always stream/display raw
# and unchanged. live_view.py decides, the moment a streaming code block
# crosses config.squeeze_code_chars, that it collapses to the one-line
# summary rendered here for the rest of its life, and streams the block
# itself into a snippet-N.<ext> attachment instead. Blocks that close under
# the threshold are shown exactly as generated.
LANG_TO_EXT = {
    "python": "py", "py": "py", "javascript": "js", "js": "js",
    "typescript": "ts", "ts": "ts", "bash": "sh", "sh": "sh", "shell": "sh",
    "json": "json", "yaml": "yaml", "yml": "yaml", "html": "html", "css": "css",
    "sql": "sql", "rust": "rs", "go": "go", "c": "c", "cpp": "cpp", "c++": "cpp",
    "java": "java", "ruby": "rb", "php": "php", "markdown": "md", "md": "md",
    "xml": "xml", "diff": "diff", "toml": "toml",
    # Also what tells a rendered diagram's or formula's source apart from a
    # code snippet when it is read back out of a message (context._SNIPPET).
    "mermaid": "mmd",
    "math": "tex",
    "table": "md",
}


def render_code_squeeze(lang: str, content: str) -> str:
    """One-line summary for a code block over the squeeze threshold.
    Backticks in the snippet are neutralized so they can't break out of the
    inline code span. Uses italics for metadata, never "-# " — that prefix
    is what context.clean_bot_message regex-strips when re-reading the bot's
    own past messages as context; reusing it here would silently truncate
    real content the next time this reply is read back as history."""
    chars = len(content)
    lines = content.count("\n") + 1
    first_line = next((ln.strip() for ln in content.splitlines() if ln.strip()), "")
    snippet = first_line[:60].replace("`", "'")
    if len(first_line) > 60:
        snippet += "…"
    lang_tag = lang or "code"
    return f"💻 `{lang_tag}` — {snippet}… *({chars} chars, {lines} lines)*"


def render_math_squeeze(content: str) -> str:
    """One-line summary for a `$$…$$` block on its way to becoming a picture.

    No char or line count, unlike render_code_squeeze: nothing here was
    withheld for being too long to read — a formula is short by nature, and it
    is the picture that stands in for it. The source itself stays visible
    because it is all a reader gets if the render fails.

    Same constraint as render_code_squeeze on the markers it may use: this line
    is regex-stripped when the bot reads its own message back as history
    (context._ARTIFACTS), so its shape is load-bearing.
    """
    formula = " ".join(content.split())
    if len(formula) > 120:
        formula = formula[:120] + "…"
    # Backticks neutralized so they can't break out of the inline code span.
    return f"🧮 `{formula.replace('`', chr(39))}`"


def render_table_squeeze(content: str) -> str:
    """One-line summary for a table block on its way to becoming a picture."""
    first_line = next((ln.strip() for ln in content.splitlines() if ln.strip()), "")
    header = first_line[:120].replace("`", "'")
    return f"📊 `{header}`"
