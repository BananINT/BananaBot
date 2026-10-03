"""
Tests for tables rendered into pictures and attached to Discord messages.
"""
from __future__ import annotations

import os
import pytest

os.environ.setdefault("DISCORD_TOKEN", "x")
os.environ.setdefault("ADMIN_USER_ID", "1")

from bananabot.context import _SNIPPET, _language_for, clean_bot_message
from bananabot.diagrams import image_name
from bananabot.helpers import render_table_squeeze
from bananabot.live_view import LiveView, render_kind
from bananabot.tables import parse_markdown_table, render_table

TABLE_MD = """
| Fruit | Quantity | Price |
| :--- | :---: | ---: |
| Apple | 10 | $1.00 |
| Banana | 25 | $0.50 |
"""

TABLE_LATEX = r"""
\begin{tabular}{|l|c|r|}
\hline
Fruit & Quantity & Price \\
\hline
Apple & 10 & $1.00 \\
Banana & 25 & $0.50 \\
\hline
\end{tabular}
"""

PNG = b"\x89PNG\r\n\x1a\n" + b"pretend this is a table"


class _FakeMessage:
    def __init__(self, content: str, files) -> None:
        self.content = content
        self.files: list = list(files or [])

    async def edit(self, content: str | None = None, **kwargs) -> None:
        if content is not None:
            self.content = content
        if "attachments" in kwargs:
            self.files = list(kwargs["attachments"])


class _Channel:
    def __init__(self) -> None:
        self.messages: list[_FakeMessage] = []

    async def send(self, content: str, files=None) -> _FakeMessage:
        message = _FakeMessage(content, files)
        self.messages.append(message)
        return message

    def filenames(self, page: int = 0) -> set[str]:
        return {f.filename for f in self.messages[page].files}


def _live(channel: _Channel) -> LiveView:
    return LiveView(
        send_first=channel.send,
        send_next=channel.send,
        status_line=lambda: "…",
        squeeze_threshold=1500,
    )


async def _render_into(live: LiveView, reply: str) -> None:
    await live.feed(reply)
    await live.close()
    for block in live.take_renders():
        live.attach(image_name(block.source_name, PNG), PNG, near=block.source_name)


def _all_filenames(channel: _Channel) -> set[str]:
    return set().union(*(channel.filenames(i) for i in range(len(channel.messages))))


def _all_text(channel: _Channel) -> str:
    return "\n".join(m.content for m in channel.messages)


# ── Table Parsing & Rendering ──────────────────────────────────────────────────

def test_parse_markdown_table():
    data = parse_markdown_table(TABLE_MD)
    assert data is not None
    assert data.headers == ["Fruit", "Quantity", "Price"]
    assert len(data.rows) == 2
    assert data.rows[0] == ["Apple", "10", "$1.00"]
    assert data.alignments == ["left", "center", "right"]


def test_parse_empty_or_invalid_table():
    assert parse_markdown_table("Not a table") is None
    assert parse_markdown_table("") is None


@pytest.mark.asyncio
async def test_render_table_produces_png_with_discord_palette():
    data = await render_table(TABLE_MD)
    assert data is not None
    assert data.startswith(b"\x89PNG")


@pytest.mark.asyncio
async def test_render_latex_tabular_produces_png():
    data = await render_table(TABLE_LATEX)
    assert data is not None
    assert data.startswith(b"\x89PNG")


@pytest.mark.asyncio
async def test_empty_table_renders_none():
    assert await render_table("   \n  ") is None


# ── Detection ─────────────────────────────────────────────────────────────────

@pytest.mark.parametrize(
    "lang, expected",
    [
        ("table", "table"),
        ("Table", "table"),
        (" tables ", "table"),
        ("tabular", "table"),
        ("mermaid", "mermaid"),
        ("math", "math"),
        ("python", ""),
    ],
)
def test_table_tag_detection(lang, expected):
    assert render_kind(lang) == expected


# ── LiveView Ingestion ────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_fenced_table_becomes_a_picture():
    channel = _Channel()
    live = _live(channel)

    await _render_into(live, f"Here is the table:\n\n```table\n{TABLE_MD.strip()}\n```\n\nEnjoy!")
    await live.finalize()

    assert "```markdown" in channel.messages[0].content
    assert "Apple" in channel.messages[0].content
    assert channel.filenames(0) == {"table-1.png"}
    assert "Enjoy!" in channel.messages[1].content


@pytest.mark.asyncio
async def test_fenced_markdown_table_becomes_a_picture():
    channel = _Channel()
    live = _live(channel)

    await _render_into(live, f"Here is data:\n\n```markdown\n{TABLE_MD.strip()}\n```\n\nDone.")
    await live.finalize()

    assert "```markdown" in channel.messages[0].content
    assert "Apple" in channel.messages[0].content
    assert channel.filenames(0) == {"table-1.png"}
    assert "Done." in channel.messages[1].content


@pytest.mark.asyncio
async def test_raw_markdown_table_becomes_a_picture():
    channel = _Channel()
    live = _live(channel)

    await _render_into(live, f"Summary below:\n\n{TABLE_MD.strip()}\n\nNext section.")
    await live.finalize()

    assert "```markdown" in channel.messages[0].content
    assert "Apple" in channel.messages[0].content
    assert channel.filenames(0) == {"table-1.png"}
    assert "Next section." in channel.messages[1].content


@pytest.mark.asyncio
async def test_raw_markdown_table_streaming_across_chunks():
    channel = _Channel()
    live = _live(channel)

    chunks = [
        "Summary below:\n\n",
        "| Fruit | Quantity ",
        "| Price |\n",
        "| :--- | :---: ",
        "| ---: |\n",
        "| Apple | 10 ",
        "| $1.00 |\n",
        "| Banana | 25 | $0.50 |\n\n",
        "Next section."
    ]

    accumulated = ""
    for c in chunks:
        accumulated += c
        await live.feed(accumulated)

    await live.close()
    for block in live.take_renders():
        live.attach(image_name(block.source_name, PNG), PNG, near=block.source_name)
    await live.finalize()

    assert channel.filenames(0) == {"table-1.png"}
    assert "```markdown" in channel.messages[0].content
    assert "Apple" in channel.messages[0].content
    assert "Next section." in channel.messages[1].content


@pytest.mark.asyncio
async def test_table_rendering_disabled_keeps_raw_block():
    from bananabot.render_state import set_table_rendering_enabled

    set_table_rendering_enabled(False)
    try:
        channel = _Channel()
        live = _live(channel)
        await _render_into(live, f"Here is the table:\n\n```table\n{TABLE_MD.strip()}\n```\n\nDone.")
        await live.finalize()

        text = _all_text(channel)
        assert "Apple" in text
        assert not any(n.startswith("table") for n in _all_filenames(channel))
    finally:
        set_table_rendering_enabled(True)


@pytest.mark.asyncio
async def test_table_text_disabled_omits_code_block():
    from bananabot.render_state import set_table_text_enabled

    set_table_text_enabled(False)
    try:
        channel = _Channel()
        live = _live(channel)

        await _render_into(live, f"Table:\n\n```table\n{TABLE_MD.strip()}\n```\n\nDone.")
        await live.finalize()

        text = channel.messages[0].content
        assert "```markdown" not in text
        assert "```table" not in text
        assert "Apple" not in text
        assert channel.filenames(0) == {"table-1.png"}
    finally:
        set_table_text_enabled(True)


def test_admin_panel_table_toggle():
    from bananabot.admin_panel import _ToggleButton
    from bananabot.render_state import set_table_text_enabled

    btn = _ToggleButton("table")
    assert btn.label == "Table text: On"
    set_table_text_enabled(False)
    try:
        btn_off = _ToggleButton("table")
        assert btn_off.label == "Table text: Off"
    finally:
        set_table_text_enabled(True)


# ── History Recovery & Artifact Stripping ─────────────────────────────────────

def test_table_source_is_recovered_from_history():
    match = _SNIPPET.match("table-1.md")
    assert match is not None
    assert _language_for(match.group(1)) in ("table", "markdown", "md")


def test_table_image_is_not_recovered_as_snippet():
    assert _SNIPPET.match("table-1.png") is None


def test_the_table_summary_line_is_stripped_from_history():
    line = render_table_squeeze(TABLE_MD) + " — attached as `table-1.md`"
    cleaned = clean_bot_message(f"Look:\n{line}\nDone.")
    assert "📊" not in cleaned
    assert cleaned == "Look:\nDone."
