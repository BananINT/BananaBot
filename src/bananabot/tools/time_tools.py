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


def get_timestamp(when: str = "now", style: TimestampStyle = "f") -> str:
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
        when: Time specification — e.g. 'now', 'in 2 hours', '30m', '3 days',
            'tomorrow 15:00', '2026-10-15 14:30', or a raw integer Unix timestamp.
        style: Discord timestamp style code ('t', 'T', 'd', 'D', 'f', 'F', 'R').
            Defaults to 'f'.
    """
    when_str = (when or "").strip()
    style_code = (style or "f").strip()
    if style_code not in ("t", "T", "d", "D", "f", "F", "R"):
        style_code = "f"

    try:
        if not when_str or when_str.lower() == "now":
            unix = int(datetime.now(dt_timezone.utc).timestamp())
        elif when_str.isdigit():
            unix = int(when_str)
        else:
            rel = re.match(
                r"^(?:in\s+)?(\d+)\s*(s(?:ec(?:ond)?s?)?|m(?:in(?:ute)?s?)?|h(?:(?:ou)?rs?)?|d(?:ays?)?|w(?:eeks?)?)$",
                when_str,
                re.IGNORECASE,
            )
            if rel:
                qty, unit = int(rel.group(1)), rel.group(2).lower()[0]
                now = datetime.now(dt_timezone.utc)
                if unit == "s":
                    delta = timedelta(seconds=qty)
                elif unit == "m":
                    delta = timedelta(minutes=qty)
                elif unit == "h":
                    delta = timedelta(hours=qty)
                elif unit == "d":
                    delta = timedelta(days=qty)
                elif unit == "w":
                    delta = timedelta(weeks=qty)
                unix = int((now + delta).timestamp())
            else:
                dt = dateutil.parser.parse(when_str)
                if dt.tzinfo is None:
                    dt = dt.replace(tzinfo=dt_timezone.utc)
                unix = int(dt.timestamp())

        return f"<t:{unix}:{style_code}>"
    except Exception as exc:
        return f"Error parsing time '{when}': {exc}"
