from __future__ import annotations

import re
from datetime import datetime, timedelta, timezone as dt_timezone
from typing import Literal
from zoneinfo import ZoneInfo
from zoneinfo._common import ZoneInfoNotFoundError

import dateutil.parser


def get_current_time(timezone: str = "UTC") -> str:
    """
    The current date, time, and Discord timestamp tag.

    Args:
        timezone: IANA timezone, e.g. 'Europe/Paris'. Defaults to UTC.
    """
    try:
        tz = ZoneInfo(timezone)
        current_time = datetime.now(tz)
        unix = int(current_time.timestamp())
        human = current_time.strftime("%A, %B %d, %Y %I:%M %p %Z")
        return f"{human} (unix: {unix}, discord tag: <t:{unix}:F> or <t:{unix}:R>)"
    except ZoneInfoNotFoundError:
        return f"Error: Unknown timezone '{timezone}'. Please use a valid IANA timezone (e.g., 'America/New_York')."
    except Exception as e:
        return f"Error getting time: {e}"


TimestampStyle = Literal["t", "T", "d", "D", "f", "F", "R"]

# "in 2 hours 30 minutes", "1.5h", "2h30m", "3 days and 2 hours".
_DURATION_PART = re.compile(
    r"(\d+(?:\.\d+)?)\s*(s(?:ec(?:ond)?s?)?|m(?:in(?:ute)?s?)?|h(?:(?:ou)?rs?)?|d(?:ays?)?|w(?:eeks?)?)(?![a-z])",
    re.IGNORECASE,
)
_DURATION = re.compile(rf"^(?:in\s+)?(?:{_DURATION_PART.pattern}(?:\s*,?\s*(?:and\s+)?))+$", re.IGNORECASE)
_UNIT_SECONDS = {"s": 1, "m": 60, "h": 3600, "d": 86400, "w": 604800}

# Abbreviations people actually type, which dateutil recognises but drops
# (it warns and returns a naive time). Fixed offsets, as the abbreviation is.
_TZ_ABBREVIATIONS = {
    name: dt_timezone(timedelta(hours=hours))
    for name, hours in {
        "UTC": 0, "GMT": 0, "BST": 1, "CET": 1, "CEST": 2, "EET": 2, "EEST": 3,
        "EST": -5, "EDT": -4, "CST": -6, "CDT": -5, "MST": -7, "MDT": -6,
        "PST": -8, "PDT": -7, "IST": 5.5, "JST": 9, "AEST": 10, "AEDT": 11,
    }.items()
}

_DAY_WORD = re.compile(r"^(today|tonight|tomorrow|next|this)\b\s*", re.IGNORECASE)


def _now(tz: dt_timezone | ZoneInfo) -> datetime:
    return datetime.now(tz)


def _resolve(when: str, tz: dt_timezone | ZoneInfo) -> datetime:
    """`when` as an aware datetime; a time without a zone is read in `tz`."""
    now = _now(tz)
    if _DURATION.match(when):
        seconds = sum(
            float(qty) * _UNIT_SECONDS[unit[0].lower()] for qty, unit in _DURATION_PART.findall(when)
        )
        return now + timedelta(seconds=seconds)

    base = now.replace(hour=0, minute=0, second=0, microsecond=0)
    rest, next_week = when, False
    if m := _DAY_WORD.match(rest):
        word = m.group(1).lower()
        rest = rest[m.end():]
        if word == "tomorrow":
            base += timedelta(days=1)
        elif word == "tonight" and not rest:
            rest = "20:00"
        next_week = word == "next"
    rest = rest.removeprefix("at ").strip()
    if not rest:
        return base
    # dateutil moves a bare weekday to its next occurrence on or after `base`.
    dt = dateutil.parser.parse(rest, default=base.replace(tzinfo=None), tzinfos=_TZ_ABBREVIATIONS)
    if next_week and dt.date() == base.date():
        dt += timedelta(days=7)
    return dt if dt.tzinfo else dt.replace(tzinfo=tz)


def get_timestamp(when: str = "now", style: TimestampStyle = "f", timezone: str = "UTC") -> str:
    """
    Generate a dynamic Discord timestamp tag (<t:UNIX:STYLE>) from a relative
    or absolute date/time expression. In Discord, dynamic timestamps automatically
    adapt to each user's local timezone and locale.

    Supported styles:
      - 't': Short Time (e.g. 16:20)
      - 'T': Long Time with seconds (e.g. 16:20:30)
      - 'd': Short Date (e.g. 20/04/2026)
      - 'D': Long Date (e.g. 20 April 2026)
      - 'f': Short Date and Time (e.g. 20 April 2026 16:20) [default]
      - 'F': Full Date and Time with day of week (e.g. Monday, 20 April 2026 16:20)
      - 'R': Relative dynamic time (e.g. 'in 2 hours', '5 minutes ago')

    Args:
        when: Time specification — e.g. 'now', 'in 2 hours 30 minutes', '1.5h',
            'tomorrow 15:00', 'next friday 8pm', 'friday 20:00 EST',
            '2026-10-15 14:30', or a raw integer Unix timestamp.
        style: Discord timestamp style code ('t', 'T', 'd', 'D', 'f', 'F', 'R').
            Defaults to 'f'.
        timezone: IANA timezone the time is meant in, e.g. 'Europe/Paris', when
            the person gave a clock time ("8pm") without a zone. Defaults to UTC.
    """
    when_str = (when or "").strip()
    style_code = (style or "f").strip()
    if style_code not in ("t", "T", "d", "D", "f", "F", "R"):
        style_code = "f"

    try:
        tz = ZoneInfo((timezone or "UTC").strip())
    except (ZoneInfoNotFoundError, ValueError):
        return f"Error: Unknown timezone '{timezone}'. Use an IANA timezone (e.g., 'America/New_York')."

    try:
        if not when_str or when_str.lower() == "now":
            unix = int(_now(tz).timestamp())
        elif when_str.isdigit():
            unix = int(when_str)
        else:
            unix = int(_resolve(when_str, tz).timestamp())
        return f"<t:{unix}:{style_code}>"
    except Exception as exc:
        return f"Error parsing time '{when}': {exc}"
