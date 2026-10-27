"""
Tests for the blocks that become pictures — a ```mermaid diagram, a `$$…$$`
formula — on their way into a Discord message.

The rendering itself is one HTTP call to somebody else's server and is stubbed
throughout — what needs pinning down is everything around it, because all of
it fails quietly:

  - the source block is *replaced*, so if the picture doesn't arrive the
    reader is left with a summary line and nothing to read;
  - the picture has to land on the page whose text mentions its source, which
    for a reply long enough to paginate is not the last page, and it has to be
    the *last* thing on that page or it hangs below the text that follows it;
  - the bot reads its own messages back as history, and a `.png` recovered as
    if it were source text puts an empty `<CODE>` where the diagram was.
"""
from __future__ import annotations

import os
from unittest.mock import AsyncMock

import pytest

# config.py exits the process on a missing variable, and it's imported
# transitively by nearly everything. Satisfy it before the first import.
os.environ.setdefault("DISCORD_TOKEN", "x")
os.environ.setdefault("ADMIN_USER_ID", "1")

from bananabot.context import _SNIPPET, _language_for, clean_bot_message  # noqa: E402
from bananabot.diagrams import image_name, render_mermaid, sanitize_mermaid_source  # noqa: E402
from bananabot.helpers import render_math_squeeze  # noqa: E402
from bananabot.latex import render_latex  # noqa: E402
from bananabot.live_view import CHUNK_LIMIT, LiveView, render_kind  # noqa: E402

DIAGRAM = "```mermaid\ngraph TD\n  A[User] --> B[Bot]\n```"
FORMULA = "$$E = mc^2$$"
PNG = b"\x89PNG\r\n\x1a\n" + b"pretend this is a diagram"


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
    """Stream a reply, then render its blocks the way generation.py does."""
    await live.feed(reply)
    await live.close()
    for block in live.take_renders():
        live.attach(image_name(block.source_name, PNG), PNG, near=block.source_name)


def _all_filenames(channel: _Channel) -> set[str]:
    return set().union(*(channel.filenames(i) for i in range(len(channel.messages))))


def _all_text(channel: _Channel) -> str:
    return "\n".join(m.content for m in channel.messages)


# ── Detection ─────────────────────────────────────────────────────────────────

@pytest.mark.parametrize(
    "lang, expected",
    [("mermaid", "mermaid"), ("Mermaid", "mermaid"), (" mermaid ", "mermaid"),
     ("math", "math"), ("python", ""), ("", ""), ("mermaidjs", "")],
)
def test_only_a_known_tag_counts(lang, expected):
    assert render_kind(lang) == expected


# ── What the message ends up holding ──────────────────────────────────────────

async def test_the_source_is_replaced_by_its_picture():
    channel = _Channel()
    live = _live(channel)

    await _render_into(live, f"Here's the flow:\n\n{DIAGRAM}\n\nThat's it.")
    await live.finalize()

    text = channel.messages[0].content
    # The code block is kept in the message before the picture; no .mmd file attached.
    assert "```mermaid" in text
    assert "A[User] --> B[Bot]" in text
    # The prose before it is untouched; what follows moved to the next message
    # so the picture isn't pushed below it — see _take_split.
    assert "Here's the flow:" in text
    assert "That's it." in channel.messages[1].content
    # Only the picture rides along — no text attachment (.mmd).
    assert channel.filenames() == {"diagram-1.png"}


async def test_a_short_diagram_is_squeezed_too():
    """When text is disabled, the code block is omitted so it just shows the image."""
    from bananabot.render_state import set_mermaid_text_enabled

    set_mermaid_text_enabled(False)
    try:
        channel = _Channel()
        live = _live(channel)

        await _render_into(live, DIAGRAM)
        await live.finalize()

        assert "```mermaid" not in channel.messages[0].content
        assert "A[User] --> B[Bot]" not in channel.messages[0].content
        assert channel.filenames() == {"diagram-1.png"}
    finally:
        set_mermaid_text_enabled(True)


async def test_the_source_survives_a_render_that_fails():
    """Nothing renders it, so nothing calls attach. The code block remains
    in the message text, with no file attached."""
    channel = _Channel()
    live = _live(channel)

    await live.feed(f"Diagram:\n\n{DIAGRAM}")
    live.take_renders()  # rendered nowhere, attached nothing
    await live.finalize()

    assert "```mermaid" in channel.messages[0].content
    assert "A[User] --> B[Bot]" in channel.messages[0].content
    assert channel.filenames() == set()


async def test_the_picture_lands_beside_its_summary_line():
    """The picture belongs on the page that holds its code block, not on whichever
    page the reply happened to end on."""
    channel = _Channel()
    live = _live(channel)

    # A diagram early, then enough prose to push the reply onto a second page.
    await _render_into(live, f"{DIAGRAM}\n\n" + "word " * (CHUNK_LIMIT // 4))
    await live.finalize()

    assert len(channel.messages) > 1, "expected the reply to paginate"
    assert channel.filenames(0) == {"diagram-1.png"}
    assert channel.filenames(-1) == set()


async def test_diagrams_are_numbered_apart_from_code_snippets():
    """Two files, two naming schemes, one reply. A `snippet-N` is text the
    reader may still want; a `diagram-N` is the source of a picture."""
    channel = _Channel()
    live = _live(channel)

    long_code = "```python\n" + "x = 1\n" * 400 + "```"
    await _render_into(live, f"{long_code}\n\n{DIAGRAM}")
    await live.finalize()

    assert channel.filenames(0) >= {"snippet-1.py"}
    assert "diagram-1.png" in _all_filenames(channel)


# ── Where the picture ends up ─────────────────────────────────────────────────

async def test_a_block_ends_its_message_so_the_picture_stays_put():
    """Discord hangs an attachment under the whole message. A diagram written
    halfway down a reply would otherwise show up below the paragraphs that came
    after it, which is the wrong place — so the message ends at the diagram."""
    channel = _Channel()
    live = _live(channel)

    await _render_into(live, f"Before.\n\n{DIAGRAM}\n\nAfter.")
    await live.finalize()

    assert len(channel.messages) == 2
    assert channel.messages[0].content.startswith("Before.")
    assert channel.filenames(0) == {"diagram-1.png"}
    # Nothing after the diagram is left sitting above its picture.
    assert "After." not in channel.messages[0].content
    assert channel.messages[1].content.strip() == "After."


async def test_a_reply_ending_on_its_diagram_gains_no_extra_message():
    """The split is lazy for this reason: taken eagerly when the block closed,
    a reply with nothing after it would trail a message holding only a
    footer."""
    channel = _Channel()
    live = _live(channel)

    await _render_into(live, f"Here:\n\n{DIAGRAM}")
    await live.finalize(footer="\n-# footer")

    assert len(channel.messages) == 1
    assert channel.filenames(0) == {"diagram-1.png"}


async def test_two_diagrams_get_a_message_each():
    channel = _Channel()
    live = _live(channel)

    await _render_into(live, f"{DIAGRAM}\n\n{DIAGRAM}")
    await live.finalize()

    assert channel.filenames(0) == {"diagram-1.png"}
    assert channel.filenames(1) == {"diagram-2.png"}


# ── $$…$$ ─────────────────────────────────────────────────────────────────────

async def test_a_formula_becomes_a_picture():
    """The formula becomes a code block before the picture, and the rendered
    PNG attaches without a .tex file."""
    channel = _Channel()
    live = _live(channel)

    await _render_into(live, f"The famous one:\n\n{FORMULA}\n\nNeat.")
    await live.finalize()

    text = channel.messages[0].content
    assert "```latex" in text
    assert "E = mc^2" in text
    assert channel.filenames(0) == {"formula-1.png"}


async def test_a_formula_is_handed_over_as_latex():
    """kind is what generation.py dispatches on — a formula sent to
    render_mermaid draws nothing."""
    channel = _Channel()
    live = _live(channel)

    await live.feed(f"{DIAGRAM}\n\n{FORMULA}")
    await live.close()
    kinds = [(b.kind, b.source.strip()) for b in live.take_renders()]

    assert kinds[1] == ("math", "E = mc^2")
    assert kinds[0][0] == "mermaid"


async def test_dollars_inside_a_code_block_are_just_text():
    """Only the delimiter that opened a block closes it, so a shell prompt
    doesn't open a formula that swallows the rest of the reply."""
    channel = _Channel()
    live = _live(channel)

    await _render_into(live, "```bash\necho $$ and $HOME\n```\n\nDone.")
    await live.finalize()

    assert live.take_renders() == []
    assert "Done." in _all_text(channel)
    assert not any(n.startswith("formula") for n in _all_filenames(channel))


async def test_a_formula_split_across_chunks_still_closes():
    """`$` is held back between chunks the way a backtick is — a delimiter
    arriving in two pieces must not read as one dollar of prose."""
    channel = _Channel()
    live = _live(channel)

    reply = "Math: $$a^2 + b^2$$ done."
    for i in range(1, len(reply) + 1):
        await live.feed(reply[:i])
    await live.close()

    assert [b.kind for b in live.take_renders()] == ["math"]


async def test_an_empty_formula_leaves_no_trace():
    channel = _Channel()
    live = _live(channel)

    await _render_into(live, "Nothing here: $$$$ see?")
    await live.finalize()

    assert live.take_renders() == []
    assert "$" not in _all_text(channel)
    assert _all_filenames(channel) == set()


async def test_taking_the_diagrams_twice_yields_them_once():
    """generation.py renders what it takes; a second caller must not be
    handed the same diagram to render and attach again."""
    channel = _Channel()
    live = _live(channel)

    await live.feed(DIAGRAM)
    assert len(live.take_renders()) == 1
    assert live.take_renders() == []


# ── Reading our own diagram back as history ───────────────────────────────────

def test_a_diagram_source_is_recovered_as_mermaid():
    match = _SNIPPET.match("diagram-1.mmd")
    assert match is not None
    assert _language_for(match.group(1)) == "mermaid"


@pytest.mark.parametrize("filename", ["diagram-1.png", "diagram-2.jpg"])
def test_the_rendered_picture_is_not_recovered_as_source(filename):
    """It matches the name shape, and recovering it would build a <CODE> blob
    out of an image — an empty one, since a picture has no text — leaving a
    hole exactly where the diagram's source used to be."""
    assert _SNIPPET.match(filename) is None


def test_a_formula_source_is_recovered_as_math():
    match = _SNIPPET.match("formula-1.tex")
    assert match is not None
    assert _language_for(match.group(1)) == "math"


def test_the_math_summary_line_is_stripped_from_history():
    """Left in, the model reads its own summary back as prose it wrote and
    writes another one next turn — instead of the formula."""
    line = render_math_squeeze("E = mc^2") + " — attached as `formula-1.tex`"
    assert clean_bot_message(f"Look:\n{line}\nNeat.") == "Look:\nNeat."


def test_a_code_snippet_still_recovers():
    """The rule this one was widened from, unbroken."""
    match = _SNIPPET.match("snippet-2.py")
    assert match is not None
    assert _language_for(match.group(1)) == "python"


# ── The renderer's own edges ──────────────────────────────────────────────────

@pytest.mark.parametrize(
    "data, expected",
    [(b"\x89PNG\r\n\x1a\n...", "diagram-1.png"), (b"\xff\xd8\xff\xe0...", "diagram-1.jpg")],
)
def test_the_picture_is_named_for_what_it_actually_is(data, expected):
    """mermaid.ink answers with a JPEG unless asked otherwise, and a picture
    named for a format it isn't is a picture Discord may decline to show."""
    assert image_name("diagram-1.mmd", data) == expected


async def test_an_empty_diagram_renders_nothing():
    """And never reaches the network to find that out."""
    assert await render_mermaid("   \n  ") is None


async def test_an_empty_formula_renders_nothing():
    assert await render_latex("   \n  ") is None


async def test_mermaid_rendering_disabled_keeps_raw_block():
    from bananabot.render_state import set_mermaid_rendering_enabled

    set_mermaid_rendering_enabled(False)
    try:
        channel = _Channel()
        live = _live(channel)
        await _render_into(live, f"Here is the diagram:\n\n{DIAGRAM}\n\nDone.")
        await live.finalize()

        text = _all_text(channel)
        assert "```mermaid" in text
        assert "A[User] --> B[Bot]" in text
        assert not any(n.startswith("diagram") for n in _all_filenames(channel))
    finally:
        set_mermaid_rendering_enabled(True)


async def test_math_rendering_disabled_keeps_raw_block():
    from bananabot.render_state import set_math_rendering_enabled

    set_math_rendering_enabled(False)
    try:
        channel = _Channel()
        live = _live(channel)
        await _render_into(live, f"Here is math:\n\n{FORMULA}\n\nDone.")
        await live.finalize()

        text = _all_text(channel)
        assert "E = mc^2" in text
        assert not any(n.startswith("formula") for n in _all_filenames(channel))
    finally:
        set_math_rendering_enabled(True)


async def test_formula_text_disabled_omits_code_block():
    from bananabot.render_state import set_math_text_enabled

    set_math_text_enabled(False)
    try:
        channel = _Channel()
        live = _live(channel)

        await _render_into(live, f"Here is math:\n\n{FORMULA}\n\nDone.")
        await live.finalize()

        text = channel.messages[0].content
        assert "```latex" not in text
        assert "E = mc^2" not in text
        assert channel.filenames(0) == {"formula-1.png"}
    finally:
        set_math_text_enabled(True)


def test_latex_dark_mode_preamble():
    from bananabot.latex import _PREAMBLE

    assert r"\bg{313338}" in _PREAMBLE
    assert r"\fg{white}" in _PREAMBLE


def test_mermaid_dark_mode_directive():
    from bananabot.diagrams import _DARK_DIRECTIVE

    assert "#313338" in _DARK_DIRECTIVE
    assert "'darkMode': true" in _DARK_DIRECTIVE


def test_admin_panel_mermaid_and_math_text_toggles():
    from bananabot.admin_panel import _ToggleButton
    from bananabot.render_state import (
        set_math_text_enabled,
        set_mermaid_text_enabled,
    )

    btn_m = _ToggleButton("mermaid")
    btn_l = _ToggleButton("math")
    assert btn_m.label == "Mermaid text: On"
    assert btn_l.label == "Math text: On"

    set_mermaid_text_enabled(False)
    set_math_text_enabled(False)
    try:
        btn_m_off = _ToggleButton("mermaid")
        btn_l_off = _ToggleButton("math")
        assert btn_m_off.label == "Mermaid text: Off"
        assert btn_l_off.label == "Math text: Off"
    finally:
        set_mermaid_text_enabled(True)
        set_math_text_enabled(True)


@pytest.mark.asyncio
async def test_render_mermaid_handles_empty_exception_safely(monkeypatch):
    import httpx

    def mock_err(*args, **kwargs):
        raise httpx.ConnectError("")

    monkeypatch.setattr("bananabot.diagrams._render_via_playwright", AsyncMock(return_value=None))
    monkeypatch.setattr(httpx.AsyncClient, "get", mock_err)
    result = await render_mermaid("graph TD\n  A --> B")
    assert result is None


def test_sanitize_mermaid_source():
    raw = (
        "graph TD\n"
        "  A[User (Input)] --> B([Database (SQL)])\n"
        "  C[(DB (Main))] --> D((Round (Node)))\n"
        "  E>Asym (Flag)] --> F{Decision (X: Y)}\n"
        "  G[\"Already (Quoted)\"] --> H[Plain Text]\n"
        "  %% A comment with (parentheses) should remain\n"
    )
    sanitized = sanitize_mermaid_source(raw)
    assert 'A["User (Input)"]' in sanitized
    assert 'B(["Database (SQL)"])' in sanitized
    assert 'C[("DB (Main)")]' in sanitized
    assert 'D(("Round (Node)"))' in sanitized
    assert 'E>"Asym (Flag)"]' in sanitized
    assert 'F{"Decision (X: Y)"}' in sanitized
    assert 'G["Already (Quoted)"]' in sanitized
    assert "H[Plain Text]" in sanitized
    assert "%% A comment with (parentheses) should remain" in sanitized


@pytest.mark.asyncio
async def test_render_mermaid_local_and_fallback(monkeypatch):
    import httpx

    # Create a tiny 1x1 valid PNG in bytes
    tiny_png = (
        b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01\x08\x06\x00\x00\x00\x1f\x15c4"
        b"\x00\x00\x00\rIDATx\x9cc\xf8\xff\xff?\x00\x05\xfe\x02\xfe\xdc\xccY\xe7\x00\x00\x00\x00IEND\xaeB`\x82"
    )

    # 1. When local Playwright succeeds
    async def mock_pw_success(source):
        return tiny_png

    monkeypatch.setattr("bananabot.diagrams._render_via_playwright", mock_pw_success)
    result = await render_mermaid("graph TD\n  A[🚀 Start] --> B[🎉 Done]")
    assert result is not None
    assert result.startswith(b"\x89PNG")
    # Verify local Playwright output is returned directly without post-processing
    assert result == tiny_png

    # 2. When local Playwright fails, fallback to mermaid.ink
    async def mock_pw_fail(source):
        return None

    import base64
    import json
    import zlib

    async def mock_get(self, url, *args, **kwargs):
        # mermaid.ink succeeds with pako URL
        url_str = str(url)
        assert "pako:" in url_str
        encoded_part = url_str.split("pako:")[1].split("?")[0]
        padded = encoded_part + "=" * (-len(encoded_part) % 4)
        raw = base64.urlsafe_b64decode(padded)
        decomp = zlib.decompress(raw)
        data = json.loads(decomp.decode("utf-8"))
        assert "code" in data
        assert "graph TD" in data["code"]
        assert data.get("mermaid", {}).get("theme") == "dark"
        return httpx.Response(status_code=200, content=tiny_png)

    monkeypatch.setattr("bananabot.diagrams._render_via_playwright", mock_pw_fail)
    monkeypatch.setattr(httpx.AsyncClient, "get", mock_get)

    result_fallback = await render_mermaid("graph TD\n  A --> B")
    assert result_fallback is not None
    assert result_fallback.startswith(b"\x89PNG")

    # 3. When pako returns 400, verify fallback to raw base64
    attempts = []

    async def mock_get_with_pako_fail(self, url, *args, **kwargs):
        url_str = str(url)
        attempts.append(url_str)
        if "pako:" in url_str:
            return httpx.Response(status_code=400, text="Bad Request")
        # raw b64 succeeds
        return httpx.Response(status_code=200, content=tiny_png)

    monkeypatch.setattr(httpx.AsyncClient, "get", mock_get_with_pako_fail)
    result_raw = await render_mermaid("graph TD\n  A --> B")
    assert result_raw is not None
    assert any("pako:" in a for a in attempts)
    assert any("pako:" not in a and "/img/" in a for a in attempts)


@pytest.mark.asyncio
async def test_render_latex_handles_empty_exception_safely(monkeypatch):
    import httpx

    def mock_get(*args, **kwargs):
        raise httpx.ConnectError("")

    monkeypatch.setattr("bananabot.latex._render_via_playwright", AsyncMock(return_value=None))
    monkeypatch.setattr(httpx.AsyncClient, "get", mock_get)
    result = await render_latex("x^2 + y^2 = z^2")
    assert result is None




