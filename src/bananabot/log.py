"""
log.py — Centralised logging factory for BananaBot.

All modules get a logger via:
    from bananabot.log import get_logger
    log = get_logger(__name__)

Level is controlled by LOG_LEVEL env var (default: INFO).
Output goes to stdout only — no file handlers ever.
"""
from __future__ import annotations

import logging
import os
import sys


# ── ANSI colour codes ─────────────────────────────────────────────────────────

_RESET = "\033[0m"
_BOLD = "\033[1m"
_DIM = "\033[2m"

_LEVEL_COLORS: dict[int, str] = {
    logging.DEBUG:    "\033[36m",   # cyan
    logging.INFO:     "\033[32m",   # green
    logging.WARNING:  "\033[33m",   # yellow
    logging.ERROR:    "\033[31m",   # red
    logging.CRITICAL: "\033[35m",   # magenta
}


class _ColorFormatter(logging.Formatter):
    """Pretty, colourised console formatter."""

    _FMT = "{time} {level} {name} {sep} {msg}"

    def format(self, record: logging.LogRecord) -> str:
        color = _LEVEL_COLORS.get(record.levelno, "")
        time = self.formatTime(record, "%H:%M:%S")
        level = f"{color}{record.levelname:<8}{_RESET}"
        # Strip the bananabot. prefix so logs stay short
        name = record.name.replace("bananabot.", "").replace("cogs.", "")
        name = f"{_DIM}{name}{_RESET}"
        sep = f"{_DIM}│{_RESET}"
        # Colour the message red on errors
        msg = record.getMessage()
        if record.levelno >= logging.ERROR:
            msg = f"{color}{msg}{_RESET}"
        if record.exc_info:
            msg += "\n" + self.formatException(record.exc_info)
        return f"{_DIM}{time}{_RESET} {level} {name} {sep} {msg}"


# ── Setup ─────────────────────────────────────────────────────────────────────

def _setup_root() -> None:
    """Configure root logger once at import time."""
    from dotenv import load_dotenv

    load_dotenv()
    level_name = os.getenv("LOG_LEVEL", "INFO").upper()
    level = getattr(logging, level_name, logging.INFO)

    root = logging.getLogger()
    if root.handlers:
        return  # Already configured (e.g., pytest, discord.py setup)

    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(_ColorFormatter())
    handler.setLevel(level)

    root.addHandler(handler)
    root.setLevel(level)

    # Silence noisy third-party loggers
    logging.getLogger("discord").setLevel(logging.WARNING)
    logging.getLogger("aiohttp").setLevel(logging.WARNING)
    logging.getLogger("lmstudio").setLevel(logging.WARNING)


_setup_root()


def get_logger(name: str) -> logging.Logger:
    """Return a module-level logger. Call once at module top level."""
    return logging.getLogger(name)
