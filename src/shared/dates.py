"""
Shared date math used across metadata sources and the chart engine.

Charts use KST (UTC+09:00) calendar days for release dates and for "today",
whatever the host timezone is. Korea has no daylight saving time, so a
fixed offset needs no timezone database.
"""

import time
from datetime import date, datetime, timedelta, timezone

KST = timezone(timedelta(hours=9), "KST")

# SQLite expression for a video's KST release date (YYYY-MM-DD) from its
# UTC published_at. SQLite's datetime() parses a trailing Z or offset itself.
KST_RELEASE_DATE_SQL = "date(datetime(published_at, '+9 hours'))"


def today_kst() -> date:
    """The current KST calendar date."""
    return datetime.fromtimestamp(time.time(), KST).date()


def to_kst_date(iso_timestamp: str) -> date:
    """The KST calendar date of an ISO-8601 timestamp; one without an offset is UTC."""
    moment = datetime.fromisoformat(iso_timestamp.strip().replace("Z", "+00:00"))
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)
    return moment.astimezone(KST).date()


def months_since(release_date: date) -> int:
    """Whole months elapsed since `release_date` (minimum 1)."""
    today = today_kst()
    months = (today.year - release_date.year) * 12 + (today.month - release_date.month)
    if today.day < release_date.day:
        months -= 1
    return max(1, months)
