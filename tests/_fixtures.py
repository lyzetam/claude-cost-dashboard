"""Shared test helper: a minimal-but-valid AdminClient.gather() cache dict,
so tests can poke dashboard state without going through the network. Not a
test module itself (no test_ prefix)."""
import datetime as dt

CACHE_END = dt.date(2026, 7, 6)
CACHE_START = CACHE_END - dt.timedelta(days=90)


def make_cache(**overrides) -> dict:
    base = dict(
        cache_start=CACHE_START,
        cache_end=CACHE_END,
        cache_days=90,
        default_days=35,
        org="Test Org",
        tz="America/Chicago",
        keymap={},
        workspace_names={},
        usage_buckets=[],
        cost_desc_buckets=[],
        cost_ws_buckets=[],
        hour_of_day=[dict(hour=h, usd=0.0) for h in range(24)],
        day_of_week=[
            dict(dow=d, name=n, usd=0.0)
            for d, n in enumerate(["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"])
        ],
        active_hours=0,
        total_hours=0,
        hod_window=dict(
            start=(CACHE_END - dt.timedelta(days=7)).isoformat(),
            end=(CACHE_END - dt.timedelta(days=1)).isoformat(),
        ),
        generated_at="2026-07-06 09:00 CDT",
    )
    base.update(overrides)
    return base
