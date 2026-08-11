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
  - **a tool call summary** — one line, placed by the same rule.

Engine-agnostic: it only ever sees text plus the two out-of-band signals
(`animation`, `tool_call`).
"""
from __future__ import annotations

import io
from dataclasses import dataclass
from typing import Awaitable, Callable

import discord

from bananabot.helpers import LANG_TO_EXT, render_code_squeeze
from bananabot.log import get_logger

log = get_logger(__name__)

# Discord's hard cap is 2000 characters; CHUNK_LIMIT is what a page is
# allowed to *commit*, leaving room for the trailing status line while
# streaming and for the footer at finalize.
CHUNK_LIMIT = 1900
HARD_LIMIT = 2000

# A squeezed block's summary keeps growing while the block does (its char
# and line counts climb), so its placement is decided with a little room to
# spare rather than against its length at the exact moment it squeezed.
_SUMMARY_GROWTH_MARGIN = 48

Sender = Callable[..., Awaitable[discord.Message]]


@dataclass
class _Page:
    """One Discord message. `text` is content that has been placed for good;
    `displayed` is what Discord is currently showing (which may additionally
    carry the provisional tail and the status line)."""

    text: str = ""
    message: discord.Message | None = None
    displayed: str | None = None


class LiveView:
    def __init__(
        self,
        *,
        send_first: Sender,
        send_next: Sender,
        status_line: Callable[[], str],
        squeeze_threshold: int,
        header: str = "",
    ) -> None:
        self._send_first = send_first
        self._send_next = send_next
        self._status_line = status_line
        self._threshold = squeeze_threshold

        self._pages: list[_Page] = []
        if header:
            # Seeded as ordinary committed content, so it counts against the
            # first page's budget like anything else would.
            self._pages.append(_Page(text=f"{header.rstrip()}\n\n"))
        self._consumed = 0  # chars of the accumulated reply already ingested
        self._buf = ""  # held-back trailing backticks (possible partial fence)
        self._tail = ""  # plain text not yet committed to a page
        # A line was placed that the model's stream knows nothing about, so
        # the next thing it writes needs a break put in front of it. Held as
        # a flag and applied only once more content actually arrives — adding
        # the newlines eagerly would leave a page ending in blank lines when
        # the tool call turns out to be the last thing on it.
        self._pending_break = False

        self._in_code = False
        self._code_body = ""  # everything after the opening fence
        self._squeezed = False
        self._code_file: io.StringIO | None = None
        self._code_filename = ""
        self._file_written = 0
        self._file_count = 0

        self._files: list[tuple[str, str]] = []  # (filename, content), in order

    # ── Public API ────────────────────────────────────────────────────────

    @property
    def messages(self) -> list[discord.Message]:
        return [p.message for p in self._pages if p.message is not None]

    @property
    def started(self) -> bool:
        return any(p.message is not None for p in self._pages)

    async def feed(self, full_reply: str) -> None:
        """Ingest the accumulated reply so far and refresh the live view."""
        new = full_reply[self._consumed:]
        self._consumed = len(full_reply)
        if new:
            await self._ingest(new)
        await self._render()

    async def animation(self) -> None:
        """Render the waiting animation — on its own if nothing has been
        written yet, otherwise trailing whatever is already on screen."""
        await self._render()

    async def tool_call(self, summary: str) -> None:
        """Place a one-line tool call summary, by the same rule a squeezed
        code block is placed: at the end of the page that is open now if it
        fits, otherwise at the top of a new one."""
        page = self._commit_tail()
        line = summary.strip()
        if not line:
            return
        if page.text and len(page.text) + len(line) + 2 > CHUNK_LIMIT:
            await self._flush(page)
            page = self._new_page()
            page.text = line
        else:
            page.text += (f"\n\n{line}" if page.text else line)
        self._pending_break = True
        await self._render()

    async def mark_cancelled(self, marker: str = "🗑️ *Cancelled.*") -> None:
        """Mark the generation as cancelled at the end of what it managed to
        write. Everything already on screen is kept as-is — the marker is
        appended to the tail of the last message rather than replacing its
        content or costing a whole extra message."""
        await self.close()
        # A block that had already squeezed is showing an "attached as
        # snippet-N" mention; make good on it with whatever was written
        # before the cancellation rather than leaving the mention dangling.
        await self._attach_files()

        page = self._last()
        suffix = f"\n\n{marker}" if page.text else marker
        if len(page.text) + len(suffix) > HARD_LIMIT:
            page = self._new_page()
            page.text = marker
        else:
            page.text += suffix
        await self._flush(page)

    async def close(self) -> None:
        """Commit whatever is still in flight (an unterminated code block, or
        text that never overflowed) so every page holds its final content."""
        if self._in_code:
            await self._close_fence()
        self._commit_tail()
        for page in self._pages:
            if page.text or page.message is not None:
                await self._flush(page)

    async def finalize(
        self,
        *,
        footer: str = "",
        extra_blocks: list[str] | None = None,
    ) -> list[discord.Message]:
        """Close out the generation: append any inline blocks and the footer,
        then attach each snippet file to the page that mentions it. No page
        content is re-rendered — everything was already placed for good while
        streaming."""
        await self.close()

        for block in extra_blocks or []:
            await self._append_block(block)

        if footer:
            page = self._last()
            if page.text and len(page.text) + len(footer) > HARD_LIMIT - 20:
                page = self._new_page()
                page.text = footer.lstrip("\n")
            else:
                page.text += footer
            await self._flush(page)

        await self._attach_files()
        return self.messages

    # ── Ingestion ─────────────────────────────────────────────────────────

    async def _ingest(self, data: str) -> None:
        self._buf += data
        # A fence may be split across two streamed chunks — hold back a
        # trailing run of one or two backticks until we know what it is.
        hold = 0
        if self._buf.endswith("```"):
            hold = 0
        elif self._buf.endswith("``"):
            hold = 2
        elif self._buf.endswith("`"):
            hold = 1
        work = self._buf[: len(self._buf) - hold] if hold else self._buf
        self._buf = self._buf[len(work):]

        while work:
            idx = work.find("```")
            if idx == -1:
                await self._absorb(work)
                break
            await self._absorb(work[:idx])
            work = work[idx + 3:]
            if self._in_code:
                await self._close_fence()
            else:
                self._open_fence()

    async def _absorb(self, text: str) -> None:
        if not text:
            return
        self._apply_pending_break()
        if self._in_code:
            self._code_body += text
            await self._on_code_grew()
        else:
            self._tail += text
            await self._paginate_text()

    async def _paginate_text(self) -> None:
        """Plain text streams into the current page until it would pass
        CHUNK_LIMIT; the rest starts a new page."""
        while True:
            page = self._last()
            room = CHUNK_LIMIT - len(page.text)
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

    def _open_fence(self) -> None:
        # A fence can be the very next thing after a tool call, in which case
        # _absorb saw nothing to absorb and the break is still pending.
        self._apply_pending_break()
        # Nothing can be placed between here and the block's resolution, so
        # the text before the fence is final for this page.
        self._commit_tail()
        self._in_code = True
        self._code_body = ""
        self._squeezed = False
        self._code_file = None
        self._code_filename = ""
        self._file_written = 0

    async def _on_code_grew(self) -> None:
        lang, content = self._code_parts()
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
        self._file_count += 1
        ext = LANG_TO_EXT.get(lang.lower(), "txt")
        self._code_filename = f"snippet-{self._file_count}.{ext}"
        self._code_file = io.StringIO()
        self._code_file.write(content)
        self._file_written = len(content)

        page = self._last()
        line = self._squeeze_line()
        if page.text and len(page.text) + len(line) + _SUMMARY_GROWTH_MARGIN > CHUNK_LIMIT:
            # Doesn't fit where the block started — drop the provisional raw
            # rendering from that page and start the summary on a new one.
            await self._flush(page)
            self._new_page()

    async def _close_fence(self) -> None:
        lang, content = self._code_parts()
        page = self._last()

        if self._squeezed and self._code_file is not None:
            if len(content) > self._file_written:
                self._code_file.write(content[self._file_written:])
            self._files.append((self._code_filename, self._code_file.getvalue()))
            # Placement was decided at squeeze time; the summary belongs to
            # whichever page was current then, which is still the last one.
            page.text += self._squeeze_line()
        else:
            block = f"```{lang}\n{content}```"
            if page.text and len(page.text) + len(block) > CHUNK_LIMIT:
                await self._flush(page)
                page = self._new_page()
                page.text = block
            else:
                page.text += block

        self._in_code = False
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

    def _squeeze_line(self) -> str:
        lang, content = self._code_parts()
        line = render_code_squeeze(lang, content)
        if self._code_filename:
            line += f" — attached as `{self._code_filename}`"
        return line

    # ── Rendering ─────────────────────────────────────────────────────────

    def _tail_render(self) -> str:
        """The provisional rendering of whatever unit is still in flight."""
        if not self._in_code:
            return self._tail
        if self._squeezed:
            return self._squeeze_line()
        lang, content = self._code_parts()
        block = f"```{lang}\n{content}\n```"
        if len(self._last().text) + len(block) > CHUNK_LIMIT:
            # Too big for the page it started in; it'll get its own message
            # once it closes — showing a truncated half of it until then
            # would only be misleading.
            return ""
        return block

    async def _render(self) -> None:
        page = self._last()
        body = page.text + self._tail_render()
        status = self._status_line()
        display = f"{body}\n\n{status}" if body.strip() else status
        if len(display) > HARD_LIMIT:
            display = body[:HARD_LIMIT]
        await self._show(page, display)

    async def _flush(self, page: _Page) -> None:
        """Write a page's final content — no status line, no provisional tail."""
        await self._show(page, page.text or "...")

    async def _show(self, page: _Page, content: str, files: list[discord.File] | None = None) -> None:
        if content == page.displayed and not files:
            return
        content = content[:HARD_LIMIT]
        if page.message is None:
            # The first message of a reply has to go out through the
            # interaction's original response; everything after it is a
            # followup. An empty leading page (nothing was ever committed to
            # it) never gets sent, so "first" means "first one actually sent".
            sender = self._send_next if self.started else self._send_first
            page.message = await sender(content, files)
        else:
            kwargs: dict = {"content": content}
            if files:
                # `attachments` defaults to a sentinel meaning "leave alone";
                # passing None/[] would clear whatever is already there.
                kwargs["attachments"] = files
            await page.message.edit(**kwargs)
        page.displayed = content

    # ── Pages ─────────────────────────────────────────────────────────────

    def _last(self) -> _Page:
        if not self._pages:
            self._pages.append(_Page())
        return self._pages[-1]

    def _new_page(self) -> _Page:
        page = _Page()
        self._pages.append(page)
        return page

    def _apply_pending_break(self) -> None:
        """Separate an injected line from the model's next output.

        `page.text` and the uncommitted tail are concatenated with nothing
        between them — right for a stream, which resumes mid-sentence, but
        wrong after a tool-call line, which the stream doesn't know was
        placed. Without this the reply starts on the same line as the last
        `🔧 …` summary.
        """
        if not self._pending_break:
            return
        self._pending_break = False
        page = self._last()
        if page.text and not page.text.endswith("\n"):
            page.text += "\n\n"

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
        if page.text and len(page.text) + len(block) + 2 > CHUNK_LIMIT:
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
        the last message."""
        if not self._files:
            return

        by_page: dict[int, list[tuple[str, str]]] = {}
        for filename, content in self._files:
            marker = f"`{filename}`"
            target = next(
                (i for i, p in enumerate(self._pages) if marker in p.text),
                len(self._pages) - 1,
            )
            by_page.setdefault(target, []).append((filename, content))

        def _build(pairs: list[tuple[str, str]]) -> list[discord.File]:
            # A discord.File's buffer is consumed by the request it's sent
            # with, so each attempt needs freshly built objects.
            return [
                discord.File(io.BytesIO(content.encode("utf-8")), filename=filename)
                for filename, content in pairs
            ]

        for idx, pairs in by_page.items():
            page = self._pages[idx]
            try:
                await self._show(page, page.text or "...", files=_build(pairs))
                continue
            except Exception as exc:
                log.warning(f"Could not attach {[f for f, _ in pairs]} to its own message: {exc}")

            last = self._last()
            try:
                await self._show(last, last.text or "...", files=_build(pairs))
            except Exception as exc:
                log.warning(f"Could not attach snippet files to the last message either: {exc}")
