from datetime import datetime
from zoneinfo import ZoneInfo
from zoneinfo._common import ZoneInfoNotFoundError

def get_current_time(timezone: str = "UTC") -> str:
    """
    Get the current time and date in a specific timezone.
    
    Args:
        timezone: The timezone to get the time for (e.g., 'UTC', 'America/New_York', 'Europe/Paris'). Defaults to 'UTC'.
        
    Returns:
        A string containing the current time and date in the specified timezone.
    """
    try:
        tz = ZoneInfo(timezone)
        current_time = datetime.now(tz)
        return current_time.strftime("%A, %B %d, %Y %I:%M %p %Z")
    except ZoneInfoNotFoundError:
        return f"Error: Unknown timezone '{timezone}'. Please use a valid IANA timezone (e.g., 'America/New_York')."
    except Exception as e:
        return f"Error getting time: {e}"
