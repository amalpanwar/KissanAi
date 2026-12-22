"""Shared, non-overridable cutoff for KisaanAI Azure requests."""
from datetime import datetime, timezone

# 00:00 IST on 3 January 2027.
CUTOFF = datetime(2027, 1, 2, 18, 30, tzinfo=timezone.utc)


def before_cutoff(now: datetime | None = None) -> bool:
    """Return whether a new Azure request may be started."""
    return (now if now is not None else datetime.now(timezone.utc)) < CUTOFF
