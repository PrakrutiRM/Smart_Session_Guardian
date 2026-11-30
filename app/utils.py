"""
Smart Session Guardian - Utilities & Time Helpers (utils.py)
"""
from datetime import datetime, timezone

def utc_now() -> datetime:
    """Returns timezone-naive UTC datetime for clean SQLite timestamp storage."""
    return datetime.now(timezone.utc).replace(tzinfo=None)

def utc_now_str() -> str:
    """Returns formatted UTC string: YYYY-MM-DD HH:MM:SS."""
    return utc_now().strftime("%Y-%m-%d %H:%M:%S")

