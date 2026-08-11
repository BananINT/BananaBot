from datetime import datetime
from zoneinfo import ZoneInfo
from zoneinfo._common import ZoneInfoNotFoundError

def get_current_time(timezone: str = "UTC") -> str:
    """
    The current date and time.

    Args:
        timezone: IANA timezone, e.g. 'Europe/Paris'. Defaults to UTC.
    """
    try:
        tz = ZoneInfo(timezone)
        current_time = datetime.now(tz)
        return current_time.strftime("%A, %B %d, %Y %I:%M %p %Z")
    except ZoneInfoNotFoundError:
        return f"Error: Unknown timezone '{timezone}'. Please use a valid IANA timezone (e.g., 'America/New_York')."
    except Exception as e:
        return f"Error getting time: {e}"
