"""
live_view.py — the live Discord rendering of one streaming generation.

A LiveView owns the sequence of Discord messages ("pages") a single
generation writes into, and decides — once, at the moment a unit's final
shape becomes known — which page that unit lands in. Nothing is ever
re-split or re-rendered afterwards, so finalize only has to attach files
and append the footer.

The units are:

  - **plain text** — streams straight into the current page until it would
    pass CHUNK_LIMIT, then the overflow starts a new page. Never squeezed,
    never altered.
  - **a code block** — its fate is unknown while it's being written, so it
    is shown provisionally (raw, with a synthetic closing fence) but not
    committed. The moment its fate is known it is placed for good:
      * it crosses `squeeze_threshold` chars → it collapses to a one-line
        summary naming the `snippet-N.ext` it will be attached as, and the
        rest of the block streams progressively into that file's buffer.
      * it closes at or under the threshold → it stays raw.
    Either way, the thing being placed (summary line or whole raw block)
    goes at the end of the page that was open when the block started if it
    fits there, otherwise it starts a new page. A code block is never split
    across a page boundary.
  - **a block that becomes a picture** — a ```mermaid fence or a `$$…$$`
    formula. Squeezed like any other block, whatever its size, but it also
    ends its page: an attachment hangs under the whole message, so anything
    written after it in the same one would push the picture below itself.
    See _take_split.

Engine-agnostic: it only ever sees the model's own text plus the `animation`
signal. Nothing else is ever placed into a page — see the note on
generation.wrapped_on_update for why the harness no longer injects lines the
model didn't write.
"""
from __future__ import annotations

import io
import re
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Iterable, NamedTuple

from bananabot.helpers import (
    LANG_TO_EXT,
    strip_horizontal_rules,
    unescape_ansi_blocks,
)
from bananabot.log import get_logger
from bananabot.platform.adapter import Content, OutgoingFile
from bananabot.platform.reply import (
    EmptyMessageRejected,
    MessageGone,
    ReplySink,
    SentMessage,
)

log = get_logger(__name__)

# Discord's values, kept as module constants for the callers (and tests) that
# size things against them. LiveView itself sizes pages from its sink's
# limits (`ReplySink.chunk_limit` / `.hard_limit`), which for Discord come out
# to exactly these: a hard cap of 2000 characters, and a page allowed to
# *commit* 1900, leaving room for the trailing status line while streaming and
# for the footer at finalize.
CHUNK_LIMIT = 1900
HARD_LIMIT = 2000

# Discord's hard cap on attachments in one message. Past this the whole
# request is rejected — not just the extras — so _attach_files batches
# rather than trusting a page never accumulates more than this. (Most
# platforms allow at least as many; a stricter one would need this in Limits.)
MAX_ATTACHMENTS_PER_MESSAGE = 10

# A bare send callable `(text, files) -> message`; see LiveView's `send_first`.
Sender = Callable[..., Awaitable[Any]]


MERMAID = "mermaid"
MATH = "math"
TABLE = "table"


def _is_table_content(content: str) -> bool:
    """Check if content has markdown table syntax or latex tabular syntax."""
    stripped = content.strip()
    if r"\begin{tabular}" in stripped:
        return True
    lines = [ln.strip() for ln in stripped.splitlines() if ln.strip()]
    if len(lines) < 2:
        return False
    for line in lines[:3]:
        if re.match(r"^\|?(\s*:?-+:?\s*\|)+\s*:?-+:?\s*\|?$", line):
            return True
    return False


def render_kind(lang: str) -> str:
    """Which renderer turns this block into a picture, or "" for none.

    The tag and nothing else. A block that opens with `graph TD` under no tag
    at all is very likely mermaid too, and guessing at it was rejected on
    purpose: the cost of a false positive is a code block silently replaced by
    a broken-render summary line, which is worse than a diagram that stayed
    text. `$$…$$` is the exception, and only because its delimiters say so as
    plainly as a tag would — _ingest opens it as a `math` fence.
    """
    tag = lang.strip().lower()
    if tag == MERMAID:
        from bananabot.render_state import is_mermaid_rendering_enabled

        return MERMAID if is_mermaid_rendering_enabled() else ""
    if tag == MATH:
        from bananabot.render_state import is_math_rendering_enabled

        return MATH if is_math_rendering_enabled() else ""
    if tag in (TABLE, "tables", "tabular"):
        from bananabot.render_state import is_table_rendering_enabled

        return TABLE if is_table_rendering_enabled() else ""
    return ""


class Render(NamedTuple):
    """One block waiting to be drawn once the reply is written."""

    kind: str  # render_kind's answer: which renderer draws it
    source_name: str  # diagram-N.mmd / formula-N.tex
    source: str
    page_index: int = -1


class _Attachment(NamedTuple):
    filename: str
    data: bytes
    # The filename the message text mentions, when it isn't this one's —
    # a rendered PNG rides to the page that names its `.mmd` source, since
    # nothing in the text mentions the picture.
    near: str = ""
    page_index: int = -1


@dataclass
class _Page:
    """One message of the reply. `text` is content that has been placed for
    good; `displayed` is what the platform is currently showing (which may
    additionally carry the provisional tail and the status line).

    In buffered mode nothing is shown until the end, so `pending` / `files`
    hold what the page will be sent with instead."""

    text: str = ""
    sent: SentMessage | None = None
    displayed: str | None = None
    pending: str | None = None
    files: list[OutgoingFile] = field(default_factory=list)


class LiveView:
    """Paginates a streaming reply into messages and keeps them current.

    It talks to a `ReplySink` and nothing else. When the sink can edit, pages
    are sent as soon as they have something to show and edited as the reply
    grows. When it can't (`can_edit` False) the view is *buffered*: the same
    pagination, fence handling and squeezing run, but nothing is sent until
    `finalize()` (or `mark_cancelled()`), which then sends each page once, in
    order, with its files — so a platform without edits gets the finished
    reply and not a pile of half-written messages.
    """

    def __init__(
        self,
        *,
        sink: ReplySink | None = None,
        send_first: Sender | None = None,
        send_next: Sender | None = None,
        status_line: Callable[[], str],
        squeeze_threshold: int,
        header: str = "",
        opening_notice: str = "",
        guild: Any = None,
        extra_users: Iterable[Any] | None = None,
    ) -> None:
        if sink is None:
            # The original construction: two bare send callables (plus the
            # guild and users mentions resolve against). Wrapped in a Discord
            # sink so they get exactly the handling they always had.
            if send_first is None or send_next is None:
                raise TypeError("LiveView needs a sink, or send_first and send_next")
            from bananabot.platform.discord.reply import DiscordReplySink

            sink = DiscordReplySink.from_callables(send_first, send_next, guild, extra_users)
        self._sink = sink
        self._chunk_limit = sink.chunk_limit
        self._hard_limit = sink.hard_limit
        self._buffered = not sink.can_edit
        self._status_line = status_line
        self._threshold = squeeze_threshold
        # What the very first message says at the moment it is *created* —
        # see _render. Empty means "no different from any other draw", which
        # is the old behaviour and what a caller with nothing to announce
        # should pass.
        self._opening_notice = opening_notice

        self._pages: list[_Page] = []
        self._closed: bool = False
        self._cancelled: bool = False
        if header:
            # Seeded as ordinary committed content, so it counts against the
            # first page's budget like anything else would.
            self._pages.append(_Page(text=f"{header.rstrip()}\n\n"))
        self._consumed = 0  # chars of the accumulated reply already ingested
        self._buf = ""  # held-back trailing backticks (possible partial fence)
        self._tail = ""  # plain text not yet committed to a page
        self._in_code = False
        self._closer = "```"  # what ends the open block: ``` or $$
        self._code_body = ""  # everything after the opening fence
        self._squeezed = False
        self._code_file: io.StringIO | None = None
        self._code_filename = ""
        self._file_written = 0
        self._file_count = 0
        self._diagram_count = 0
        self._formula_count = 0
        self._table_count = 0
        # A picture is owed to the current page, so the next thing written
        # starts a new one — see _take_split.
        self._pending_split = False
        self._render_page_indices: dict[str, int] = {}

        # In order. Bytes rather than text because these are no longer only
        # code snippets — a generated image arrives here too, and it has no
        # encoding to speak of.
        self._files: list[_Attachment] = []

        # Diagram and formula sources found while streaming, for the caller to
        # render once the reply is finished. Not rendered here: this class
        # knows about Discord messages and nothing else, and a render is a
        # round trip to a server that has no business being reached from the
        # middle of a stream.
        self._renders: list[Render] = []

    # ── Public API ────────────────────────────────────────────────────────

    @property
    def messages(self) -> list[Any]:
        """The platform's own objects for the messages sent so far."""
        return [p.sent.raw for p in self._pages if p.sent is not None]

    @property
    def sent(self) -> list[SentMessage]:
        return [p.sent for p in self._pages if p.sent is not None]

    @property
    def _has_sent(self) -> bool:
        return any(p.sent is not None for p in self._pages)

    @property
    def started(self) -> bool:
        """Whether any of the reply is out — or, buffered, has been written
        (it is only out at the end, but a failure should still deliver it)."""
        if self._has_sent:
            return True
        if not self._buffered:
            return False
        # Written but not yet committed to a page still counts: it is what a
        # failure has to deliver.
        return bool(
            self._tail or self._buf or self._in_code
            or any(p.pending is not None or p.text.strip() for p in self._pages)
        )

    def attach(
        self, filename: str, data: bytes, *, near: str = "", page_index: int = -1
    ) -> None:
        """Queue a file to go out with the finished reply.

        For content the harness produced rather than the model — a generated
        image, a rendered diagram. Nothing is sent until `finalize()`:
        attaching mid-stream would mean editing the same message again for
        every later token, and the reply is still growing.

        `near` is the filename the text *does* mention, for a file the text
        can't name itself: a rendered diagram belongs beside the summary line
        that stands where its source was, not on whichever page the reply
        happened to end on. Without it, and for a generated image where no
        line refers to anything, the file lands on the last page — which is
        where the reply ends up talking about it.
        """
        if page_index < 0 and near:
            if near in self._render_page_indices:
                page_index = self._render_page_indices[near]
            else:
                page_index = next(
                    (a.page_index for a in self._files if a.filename == near and a.page_index >= 0),
                    -1,
                )
        self._files.append(_Attachment(filename, data, near, page_index=page_index))

    def attach_tool_file(
        self,
        filename: str,
        data: bytes,
        *,
        page_index: int | None = None,
    ) -> None:
        """Queue a tool-generated file (image, chart, audio, sandbox file) to be
        attached to the message page holding the preceding text, and mark that
        subsequent text must start on a new message."""
        self._commit_tail()
        if page_index is None or page_index < 0:
            target_page = len(self._pages) - 1 if self._pages else 0
            if target_page < 0:
                target_page = 0
        else:
            target_page = page_index

        self._files.append(_Attachment(filename, data, page_index=target_page))
        self._pending_split = True

    def take_renders(self) -> list[Render]:
        """Hand over the blocks this reply wrote that want drawing, and reset.

        Taken rather than read, so that a caller which renders them and calls
        `attach` can't be handed the same block twice.
        """
        renders, self._renders = self._renders, []
        return renders

    async def feed(self, full_reply: str) -> None:
        """Ingest the accumulated reply so far and refresh the live view."""
        if self._closed or self._cancelled:
            return
        new = full_reply[self._consumed:]
        self._consumed = len(full_reply)
        if new:
            await self._ingest(new)
        await self._render()

    async def animation(self) -> None:
        """Render the waiting animation — on its own if nothing has been
        written yet, otherwise trailing whatever is already on screen."""
        if self._closed or self._cancelled:
            return
        await self._render()

    async def mark_cancelled(self, marker: str = "🗑️ *Cancelled.*") -> None:
        """Mark the generation as cancelled at the end of what it managed to
        write. Everything already on screen is kept as-is — the marker is
        appended to the tail of the last message rather than replacing its
        content or costing a whole extra message."""
        if self._cancelled:
            return
        self._cancelled = True
        await self.close()
        # A block that had already squeezed is showing an "attached as
        # snippet-N" mention; make good on it with whatever was written
        # before the cancellation rather than leaving the mention dangling.
        await self._attach_files()

        page = self._last()
        suffix = f"\n\n{marker}" if page.text else marker
        if len(page.text) + len(suffix) > self._hard_limit:
            page = self._new_page()
            page.text = marker
        else:
            page.text += suffix
        await self._flush(page)
        await self._deliver()

    async def close(self) -> None:
        """Commit whatever is still in flight (an unterminated code block, or
        text that never overflowed) so every page holds its final content."""
        if self._closed:
            return
        self._closed = True
        if self._in_code and self._closer == "table_end":
            if self._buf:
                if "|" in self._buf:
                    buf, self._buf = self._buf, ""
                    await self._absorb(buf)
                    await self._close_fence()
                else:
                    await self._close_fence()
                    buf, self._buf = self._buf, ""
                    await self._absorb(buf)
            else:
                await self._close_fence()

        if self._buf:
            # A held-back partial delimiter that turned out to be the last
            # thing written: nothing follows it, so it was text after all.
            buf, self._buf = self._buf, ""
            await self._absorb(buf)
        if self._in_code:
            await self._close_fence()
        self._commit_tail()
        for page in self._pages:
            if page.text or page.sent is not None:
                await self._flush(page)

    async def finalize(
        self,
        *,
        footer: str = "",
        extra_blocks: list[str] | None = None,
    ) -> list[Any]:
        """Close out the generation: append any inline blocks and the footer,
        then attach each snippet file to the page that mentions it. No page
        content is re-rendered — everything was already placed for good while
        streaming."""
        await self.close()

        for block in extra_blocks or []:
            await self._append_block(block)

        # If nothing was generated across all pages and no files were attached,
        # provide a clear notice instead of leaving empty content.
        if not any(p.text.strip() for p in self._pages) and not self._files:
            self._last().text = "⚠️ The model returned an empty response."
            await self._flush(self._last())

        if footer:
            page = self._last()
            if page.text and len(page.text) + len(footer) > self._hard_limit - 20:
                page = self._new_page()
                page.text = footer.lstrip("\n")
            else:
                page.text += footer
            await self._flush(page)

        await self._attach_files()
        await self._deliver()
        return self.messages

    # ── Ingestion ─────────────────────────────────────────────────────────

    async def _ingest(self, data: str) -> None:
        self._buf += data
        # A delimiter may be split across two streamed chunks — hold back a
        # trailing run of backticks, or a lone `$`, until we know what it is.
        hold = 0
        if self._buf.endswith("```") or self._buf.endswith("$$"):
            hold = 0
        elif self._buf.endswith("``"):
            hold = 2
        elif self._buf.endswith("`") or self._buf.endswith("$"):
            hold = 1
        work = self._buf[: len(self._buf) - hold] if hold else self._buf
        self._buf = self._buf[len(work):]

        while work:
            if self._in_code:
                if self._closer == "table_end":
                    nl = work.find("\n")
                    if nl == -1:
                        self._buf = work + self._buf
                        break
                    line = work[:nl + 1]
                    stripped = line.strip()
                    if stripped == "":
                        # Empty line ends the table
                        await self._close_fence()
                        work = work[nl + 1:]
                        continue
                    elif "|" not in stripped:
                        # Non-table line ends the table; keep line in work so it's absorbed as regular text
                        await self._close_fence()
                        continue
                    else:
                        await self._absorb(line)
                        work = work[nl + 1:]
                        continue
                elif self._closer.startswith("</"):
                    tag_name = self._closer[2:-1]
                    m_close = re.search(rf"</{tag_name}>", work, re.IGNORECASE)
                    if not m_close:
                        await self._absorb(work)
                        break
                    idx = m_close.start()
                    closer_len = m_close.end() - m_close.start()
                    await self._absorb(work[:idx])
                    work = work[idx + closer_len:]
                    await self._close_fence()
                    continue
                else:
                    idx = work.find(self._closer)
                    closer_len = len(self._closer)

                    if idx == -1:
                        await self._absorb(work)
                        break
                    await self._absorb(work[:idx])
                    work = work[idx + closer_len:]
                    await self._close_fence()
                    continue

            fence = work.find("```")
            math = work.find("$$")
            code_tag_match = re.search(
                r"<(?:CODE|code)(?:\s+([a-zA-Z0-9_+-]+))?\s*>", work
            )
            from bananabot.render_state import is_table_rendering_enabled

            # Check for table start in self._tail + work
            table_match = None
            if is_table_rendering_enabled():
                combined = self._tail + work
                m_table = re.search(
                    r"(?:^|\n)([^\n]*\|[^\n]*\n\s*\|?(\s*:?-+:?\s*\|)+\s*:?-+:?\s*\|?\n)",
                    combined,
                )
                if m_table:
                    table_match = m_table

            candidates: list[tuple[int, str]] = []
            if fence != -1:
                candidates.append((fence, "fence"))
            if math != -1:
                candidates.append((math, "math"))
            if code_tag_match is not None:
                candidates.append((code_tag_match.start(), "code_tag"))

            if table_match is not None:
                table_start_in_combined = table_match.start(1)
                table_str = table_match.group(1)
                tail_len = len(self._tail)
                table_pos_in_work = max(0, table_start_in_combined - tail_len)

                earlier_candidates = [c for c in candidates if c[0] < table_pos_in_work]
                if not earlier_candidates:
                    # Table occurs first
                    if table_start_in_combined < tail_len:
                        self._tail = combined[:table_start_in_combined]
                    else:
                        pre = combined[tail_len:table_start_in_combined]
                        await self._absorb(pre)

                    self._open_fence(closer="table_end", lang=TABLE)
                    self._code_body = f"table\n{table_str.rstrip()}\n"
                    work = combined[table_start_in_combined + len(table_str):]
                    continue

            if not candidates:
                await self._absorb(work)
                break

            candidates.sort(key=lambda c: c[0])
            first_pos, first_kind = candidates[0]

            if first_kind == "code_tag":
                assert code_tag_match is not None
                await self._absorb(work[:code_tag_match.start()])
                lang = code_tag_match.group(1) or ""
                work = work[code_tag_match.end():]
                if work.startswith("\r\n"):
                    work = work[2:]
                elif work.startswith("\n"):
                    work = work[1:]
                self._open_fence(closer="</CODE>", lang=lang)
            elif first_kind == "math":
                await self._absorb(work[:first_pos])
                work = work[first_pos + 2:]
                self._open_fence(closer="$$", lang=MATH)
            else:
                await self._absorb(work[:first_pos])
                work = work[first_pos + 3:]
                self._open_fence()

    async def _absorb(self, text: str) -> None:
        if not text:
            return
        if self._in_code:
            self._code_body += text
            await self._on_code_grew()
        else:
            if self._pending_split:
                # The blank line that followed the block belongs to neither
                # page: dropping it keeps the next one from opening on
                # whitespace, and keeps whitespace alone from splitting.
                text = text.lstrip()
                if not text:
                    return
                page = self._commit_tail()
                if page.text.strip():
                    await self._take_split()
                else:
                    self._pending_split = False
            self._tail += text
            await self._paginate_text()

    async def _paginate_text(self) -> None:
        """Plain text streams into the current page until it would pass
        CHUNK_LIMIT; the rest starts a new page."""
        while True:
            page = self._last()
            room = self._chunk_limit - len(page.text)
            if len(self._tail) <= room:
                return
            if room <= 0:
                await self._flush(page)
                self._new_page()
                continue
            cut = self._tail.rfind("\n", 0, room)
            if cut <= 0:
                cut = room
            page.text += self._tail[:cut]
            self._tail = self._tail[cut:].lstrip("\n")
            await self._flush(page)
            self._new_page()

    # ── Code blocks ───────────────────────────────────────────────────────

    def _open_fence(self, *, closer: str = "```", lang: str = "") -> None:
        # Nothing can be placed between here and the block's resolution, so
        # the text before the fence is final for this page.
        self._commit_tail()
        self._in_code = True
        self._closer = closer
        # `$$` carries no language line of its own, so one is written for it.
        # Tag closers like `</CODE>` also write their language line immediately.
        # Everything downstream reads the tag off the body's first line
        # (_code_parts) and needs no idea which delimiter it came from.
        if closer.startswith("</"):
            self._code_body = f"{lang}\n"
        else:
            self._code_body = f"{lang}\n" if lang else ""
        self._squeezed = False
        self._code_file = None
        self._code_filename = ""
        self._file_written = 0

    async def _on_code_grew(self) -> None:
        lang, content = self._code_parts()
        kind = render_kind(lang)
        if not kind and lang.strip().lower() in ("markdown", "md") and _is_table_content(content):
            from bananabot.render_state import is_table_rendering_enabled

            if is_table_rendering_enabled():
                kind = TABLE

        if kind:
            # Diagrams, math blocks, and tables are not squeezed into snippet files.
            # Their content is kept in _code_body until the fence closes.
            return
        if not self._squeezed:
            if len(content) <= self._threshold:
                return
            await self._begin_squeeze(lang, content)
        elif self._code_file is not None and len(content) > self._file_written:
            # Written straight through to the snippet file as it streams, so
            # the attachment is complete the moment the block closes.
            self._code_file.write(content[self._file_written:])
            self._file_written = len(content)

    async def _begin_squeeze(self, lang: str, content: str) -> None:
        """The block just crossed the threshold: name its file, place its
        summary line for good, and start streaming the block into the file."""
        self._squeezed = True
        await self._take_split()
        self._file_count += 1
        ext = LANG_TO_EXT.get(lang.lower(), "txt")
        self._code_filename = f"snippet-{self._file_count}.{ext}"
        self._code_file = io.StringIO()
        self._code_file.write(content)
        self._file_written = len(content)

    async def _close_fence(self) -> None:
        lang, content = self._code_parts()
        # Already taken at squeeze time for a block that squeezed; this is for
        # a small raw block written straight after a picture.
        await self._take_split()
        page = self._last()
        kind = render_kind(lang)
        if not kind and lang.strip().lower() in ("markdown", "md") and _is_table_content(content):
            from bananabot.render_state import is_table_rendering_enabled

            if is_table_rendering_enabled():
                kind = TABLE

        if kind:
            stripped = content.strip()
            if stripped:
                if kind == MATH:
                    self._formula_count += 1
                    source_name = f"formula-{self._formula_count}.tex"
                    from bananabot.render_state import is_math_text_enabled

                    show_text = is_math_text_enabled()
                elif kind == TABLE:
                    self._table_count += 1
                    source_name = f"table-{self._table_count}.md"
                    from bananabot.render_state import is_table_text_enabled

                    show_text = is_table_text_enabled()
                else:
                    self._diagram_count += 1
                    source_name = f"diagram-{self._diagram_count}.mmd"
                    from bananabot.render_state import is_mermaid_text_enabled

                    show_text = is_mermaid_text_enabled()

                current_page = len(self._pages) - 1
                self._renders.append(
                    Render(kind, source_name, content, page_index=current_page)
                )
                self._render_page_indices[source_name] = current_page

                if show_text:
                    if kind == MATH:
                        fence_lang = "latex"
                    elif kind == TABLE:
                        fence_lang = "markdown"
                    else:
                        fence_lang = lang
                    body_content = content if content.endswith("\n") else f"{content}\n"
                    block = f"```{fence_lang}\n{body_content}```"
                    if page.text and not page.text.endswith("\n"):
                        page.text += "\n"
                    if page.text and len(page.text) + len(block) > self._chunk_limit:
                        await self._flush(page)
                        page = self._new_page()
                        page.text = block
                        current_page = len(self._pages) - 1
                        self._renders[-1] = self._renders[-1]._replace(
                            page_index=current_page
                        )
                        self._render_page_indices[source_name] = current_page
                    else:
                        page.text += block

                # Discord hangs an attachment under the whole message, so this
                # attachment only lands where it was written if nothing follows
                # it here. Whatever comes next starts a new page.
                self._pending_split = True
        elif self._squeezed and self._code_file is not None:
            if len(content) > self._file_written:
                self._code_file.write(content[self._file_written:])
            source = self._code_file.getvalue()
            current_page = len(self._pages) - 1
            self._files.append(
                _Attachment(
                    self._code_filename,
                    source.encode("utf-8"),
                    page_index=current_page,
                )
            )
            self._pending_split = True
        else:
            block = f"```{lang}\n{content}```"
            if page.text and not page.text.endswith("\n"):
                page.text += "\n"
            if page.text and len(page.text) + len(block) > self._chunk_limit:
                await self._flush(page)
                page = self._new_page()
                page.text = block
            else:
                page.text += block

        self._in_code = False
        self._closer = "```"
        self._code_body = ""
        self._squeezed = False
        self._code_file = None
        self._code_filename = ""
        self._file_written = 0

    def _code_parts(self) -> tuple[str, str]:
        body = self._code_body
        nl = body.find("\n")
        if nl == -1:
            return body.strip(), ""
        return body[:nl].strip(), body[nl + 1:]

    # ── Rendering ─────────────────────────────────────────────────────────

    def _tail_render(self) -> str:
        """The provisional rendering of whatever unit is still in flight."""
        if not self._in_code:
            return self._tail
        if self._squeezed:
            return ""
        lang, content = self._code_parts()
        kind = render_kind(lang)
        if not kind and lang.strip().lower() in ("markdown", "md") and _is_table_content(content):
            from bananabot.render_state import is_table_rendering_enabled

            if is_table_rendering_enabled():
                kind = TABLE

        if kind == MERMAID:
            from bananabot.render_state import is_mermaid_text_enabled

            if not is_mermaid_text_enabled():
                return ""
        elif kind == MATH:
            from bananabot.render_state import is_math_text_enabled

            if not is_math_text_enabled():
                return ""
        elif kind == TABLE:
            from bananabot.render_state import is_table_text_enabled

            if not is_table_text_enabled():
                return ""

        fence_lang = "latex" if kind == MATH else ("markdown" if kind == TABLE else lang)
        partial_content = content + self._buf if (self._closer == "table_end" and self._buf) else content
        body_content = partial_content if partial_content.endswith("\n") else f"{partial_content}\n"
        block = f"```{fence_lang}\n{body_content}```"
        if len(self._last().text) + len(block) > self._chunk_limit:
            # Too big for the page it started in; it'll get its own message
            # once it closes — showing a truncated half of it until then
            # would only be misleading.
            return ""
        return block

    async def _render(self) -> None:
        if self._buffered:
            # A draw is a status line over a reply still being written; with
            # nowhere to show it, the only thing worth sending is the finished
            # page (see `_deliver`).
            return
        page = self._last()
        body = page.text + self._tail_render()

        # A Discord notification quotes a message as it was *created*: later
        # edits change the channel and never the notification, so whatever
        # goes out on the first send is what a person reads on their phone
        # and, often, the only version of this reply they ever read there.
        # A frame of the thinking animation — "✢ Ponder_i_ng.. 🐒" — is a poor
        # thing to be woken up by, and it is the frame, not the reply, that
        # gets quoted. So the first send says what is happening in words. The
        # animation takes over on the next draw, a second later, in the
        # channel where it can actually animate.
        #
        # Only the status line is substituted. The committed text goes out as
        # it stands, because the header is where a ping lives (reminders) and
        # a mention added by a later edit notifies nobody.
        first_send = not self.started and self._opening_notice
        status = self._opening_notice if first_send else self._status_line()
        # rstrip, so the one blank line between the reply and the status line
        # is one blank line: a header page already ends in a newline of its
        # own, which used to put four of them above the notice this send is
        # being read for.
        display = f"{body.rstrip()}\n\n{status}" if body.strip() else status
        if len(display) > self._hard_limit:
            display = body[:self._hard_limit]
        await self._show(page, display)

    async def _flush(self, page: _Page) -> None:
        """Write a page's final content — no status line, no provisional tail."""
        text = (page.text or "").strip()
        await self._show(page, text or "...")

    async def _show(self, page: _Page, content: str, files: list[OutgoingFile] | None = None) -> None:
        prepared = unescape_ansi_blocks(content)
        prepared = strip_horizontal_rules(prepared)
        prepared = self._sink.format_outgoing(prepared)
        from bananabot.output_pipeline import transform_text

        prepared = transform_text(prepared)
        prepared = prepared[:self._hard_limit]

        # Guard against empty content (prevents Discord error 50006)
        if not prepared.strip():
            prepared = "\u200b" if files else "..."

        if prepared == page.displayed and not files:
            return

        if self._buffered:
            # Nothing goes out until the reply is finished: remember what this
            # page would say (and carry), and let `_deliver` send it.
            if page.sent is not None:
                return
            page.pending = prepared
            if files:
                page.files = list(files)
            page.displayed = prepared
            return

        if page.sent is None:
            # The first message of a reply has to go out through the
            # interaction's original response; everything after it is a
            # followup. An empty leading page (nothing was ever committed to
            # it) never gets sent, so "first" means "first one actually sent".
            page.sent = await self._send(prepared, files)
        else:
            try:
                page.sent = await self._sink.edit(page.sent, Content(prepared, tuple(files or ())))
            except MessageGone:
                # Target message was deleted during generation; recover by creating a new message
                log.debug("LiveView page message was deleted (10008); creating a new message.")
                page.sent = None
                page.sent = await self._send(prepared, files)
        page.displayed = prepared

    async def _send(self, text: str, files: list[OutgoingFile] | None) -> SentMessage:
        """Send one message — the first of the reply if none is out yet — and
        retry once with a placeholder if the platform rejects it as empty."""
        send = self._sink.send_next if self._has_sent else self._sink.send_first
        try:
            return await send(Content(text, tuple(files or ())))
        except EmptyMessageRejected:
            return await send(Content("\u200b", tuple(files or ())))

    async def _deliver(self) -> None:
        """Buffered mode: send every page that has something to say, once, in
        order. A no-op when the sink edits (pages are already out) and for
        pages already sent, so it is safe to call from every way a reply ends."""
        if not self._buffered:
            return
        for page in self._pages:
            if page.sent is not None or page.pending is None:
                continue
            page.sent = await self._send(page.pending, page.files)

    # ── Pages ─────────────────────────────────────────────────────────────

    def _last(self) -> _Page:
        if not self._pages:
            self._pages.append(_Page())
        return self._pages[-1]

    def _new_page(self) -> _Page:
        page = _Page()
        self._pages.append(page)
        return page

    async def _take_split(self) -> None:
        """Close the page a picture is owed to, if one is.

        An attachment hangs under the whole message it is on, never at the
        point in the text that talks about it — so a diagram written halfway
        down a reply would otherwise appear below the paragraphs that came
        after it. Ending the message at the summary line puts the picture
        where it was written, and the rest of the reply in the next one.

        Taken lazily — here, when something actually needs placing after the
        block — rather than at the moment the block closes, so a reply that
        ends on its diagram doesn't trail an empty extra message carrying
        nothing but the footer.
        """
        if not self._pending_split:
            return
        self._pending_split = False
        self._commit_tail()
        await self._flush(self._last())
        self._new_page()

    def _commit_tail(self) -> _Page:
        page = self._last()
        if self._tail:
            page.text += self._tail
            self._tail = ""
        return page

    async def _append_block(self, block: str) -> None:
        """Append a self-contained block (e.g. an inline tool-call trace) —
        at the end of the last page if it fits, otherwise on its own."""
        block = block.strip()
        if not block:
            return
        page = self._last()
        if page.text and len(page.text) + len(block) + 2 > self._chunk_limit:
            await self._flush(page)
            page = self._new_page()
            page.text = block
        else:
            page.text += (f"\n\n{block}" if page.text else block)
        await self._flush(page)

    # ── Attachments ───────────────────────────────────────────────────────

    async def _attach_files(self) -> None:
        """Attach each snippet to the page whose text mentions it. If that
        page can't be edited to carry an attachment any more, fall back to
        the last message. Whatever doesn't fit even one message — Discord
        rejects the whole request past MAX_ATTACHMENTS_PER_MESSAGE, so a
        round with several image tool calls in it can't all land on one
        page — spills into extra plain messages, batched the same way."""
        if not self._files:
            return

        by_page: dict[int, list[_Attachment]] = {}
        for attachment in self._files:
            if 0 <= attachment.page_index < len(self._pages):
                target = attachment.page_index
            elif attachment.near:
                target = next(
                    (
                        a.page_index
                        for a in self._files
                        if a.filename == attachment.near and 0 <= a.page_index < len(self._pages)
                    ),
                    len(self._pages) - 1,
                )
            else:
                marker = f"`{attachment.near or attachment.filename}`"
                target = next(
                    (
                        i for i, p in enumerate(self._pages)
                        if marker in p.text
                        or attachment.filename in p.text
                        or (attachment.near and attachment.near in p.text)
                    ),
                    len(self._pages) - 1,
                )
            by_page.setdefault(target, []).append(attachment)

        def _build(pairs: list[_Attachment]) -> list[OutgoingFile]:
            # Neutral files: the sink makes fresh platform objects for every
            # attempt (a Discord File's buffer is consumed by the call it is
            # sent with), so retrying here costs nothing.
            return [OutgoingFile(a.filename, a.data) for a in pairs]

        overflow: list[_Attachment] = []
        for idx, pairs in by_page.items():
            page = self._pages[idx]
            batch = pairs[:MAX_ATTACHMENTS_PER_MESSAGE]
            overflow += pairs[MAX_ATTACHMENTS_PER_MESSAGE:]
            try:
                await self._show(page, (page.text or "").strip() or ("\u200b" if batch else "..."), files=_build(batch))
                continue
            except Exception as exc:
                log.warning(
                    f"Could not attach {[a.filename for a in batch]} to its own "
                    f"message: {exc}"
                )

            last = self._last()
            try:
                await self._show(last, (last.text or "").strip() or ("\u200b" if batch else "..."), files=_build(batch))
            except Exception as exc:
                log.warning(f"Could not attach snippet files to the last message either: {exc}")

        # Nothing in the reply names these specifically — there's no page
        # left to edit them onto — so each remaining batch goes out as its
        # own attachment-only follow-up.
        for start in range(0, len(overflow), MAX_ATTACHMENTS_PER_MESSAGE):
            batch = overflow[start : start + MAX_ATTACHMENTS_PER_MESSAGE]
            try:
                page = self._new_page()
                if self._buffered:
                    page.pending = "\u200b"
                    page.files = _build(batch)
                else:
                    page.sent = await self._sink.send_next(Content("\u200b", tuple(_build(batch))))
                page.displayed = "\u200b"
            except Exception as exc:
                log.warning(
                    f"Could not send overflow attachments {[a.filename for a in batch]}: {exc}"
                )
