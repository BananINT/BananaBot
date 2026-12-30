from __future__ import annotations

import re


def split_message(text: str, max_length: int = 1950) -> list[str]:
    """
    Split a long string into chunks ≤ max_length, respecting Discord markdown
    code blocks so they are not broken mid-block.
    """
    chunks: list[str] = []
    in_code_block = False

    while text:
        if len(text) <= max_length:
            chunk = ("```\n" + text) if in_code_block else text
            chunks.append(chunk)
            break

        split_index = text.rfind("\n", 0, max_length)
        if split_index == -1 or split_index < max_length // 2:
            split_index = text.rfind(" ", 0, max_length)
        if split_index == -1:
            split_index = max_length

        chunk = text[:split_index]
        block_count = len(re.findall(r"```", chunk))
        started_this_chunk = block_count % 2 != 0

        if in_code_block:
            chunk = "```\n" + chunk
        if started_this_chunk:
            in_code_block = not in_code_block
        if in_code_block:
            chunk += "\n```"

        chunks.append(chunk)
        text = text[split_index:].lstrip()

    return chunks


def ensure_closed_markdown(text: str) -> str:
    """Close any unclosed ```, **, *, ||, __, ~~ markdown tags."""
    code_blocks = len(re.findall(r"```", text))
    if code_blocks % 2 != 0:
        text += "\n```"

    bold_tags = len(re.findall(r"\*\*", text))
    if bold_tags % 2 != 0:
        text += "**"

    italic_tags = len(re.findall(r"(?<!\*)\*(?!\*)", text))
    if italic_tags % 2 != 0:
        text += "*"

    spoiler_tags = len(re.findall(r"\|\|", text))
    if spoiler_tags % 2 != 0:
        text += "||"

    underline_tags = len(re.findall(r"__", text))
    if underline_tags % 2 != 0:
        text += "__"

    strike_tags = len(re.findall(r"~~", text))
    if strike_tags % 2 != 0:
        text += "~~"

    return text


_ANSI_BLOCK_RE = re.compile(r"```ansi\n([\s\S]*?)(?:```|$)", re.IGNORECASE)


def unescape_ansi_blocks(text: str) -> str:
    """
    In Discord, ```ansi code blocks require raw ESC bytes (\\x1b) to render colors.
    LLMs almost always output literal string escapes like \\u001b, \\033, or \\e.
    This replaces those escape representations with actual byte \\x1b inside ```ansi blocks.
    """
    def _repl(match: re.Match) -> str:
        content = match.group(1)
        is_closed = match.group(0).endswith("```")
        content = re.sub(r"\\(?:u001b|033|e|x1b)", "\x1b", content)
        closer = "```" if is_closed else ""
        return f"```ansi\n{content}{closer}"

    return _ANSI_BLOCK_RE.sub(_repl, text)


_HR_LINE_RE = re.compile(r"^[ \t]*[-*_]{3,}[ \t]*$", re.MULTILINE)
_CODE_BLOCK_RE = re.compile(r"(```[\s\S]*?(?:```|$))")


def strip_horizontal_rules(text: str) -> str:
    """
    Remove horizontal markdown rules (---, ***, ___) outside of code blocks.
    Discord does not render thematic breaks and displays them as literal dashes.
    """
    if not text or ("---" not in text and "***" not in text and "___" not in text):
        return text

    parts = _CODE_BLOCK_RE.split(text)
    for i in range(0, len(parts), 2):
        if not parts[i]:
            continue
        parts[i] = _HR_LINE_RE.sub("", parts[i])
        parts[i] = re.sub(r"\n{3,}", "\n\n", parts[i])

    return "".join(parts)
