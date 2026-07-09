"""Offline tests for the renderer — no network, synthetic data."""
from importlib import resources

from dashboard.render import _cache_health, _cadence, render_html

CSS = resources.files("dashboard").joinpath("style.css").read_text()

DATA = {
    "org": "Test Org",
    "window": {"start": "2026-06-01", "end": "2026-07-06", "days": 35, "tz": "America/Chicago"},
    "generated_at": "2026-07-06 09:00 CDT",
    "total_usd": 100.0,
    "avg_daily_usd": 2.86,
    "peak_day": ["2026-06-22", 12.5],
    "active_hours": 400,
    "total_hours": 840,
    "by_model": [
        {"model": "claude-haiku-4-5-20251001", "usd": 70.0, "pct": 70.0},
        {"model": "claude-sonnet-4-6", "usd": 30.0, "pct": 30.0},
    ],
    "by_day": [{"day": f"2026-06-{d:02d}", "usd": (d % 5) * 2.5} for d in range(1, 31)],
    "keys": [
        {"id": "k1", "name": "alpha", "status": "active", "workspace_id": "wrkspc_x",
         "usd": 60.0, "tokens": 40_000_000, "top_model": "claude-haiku-4-5-20251001",
         "ttype": {"input": 5.0, "output": 20.0, "cache_write": 30.0, "cache_read": 5.0}},
        {"id": "k2", "name": "beta", "status": "active", "workspace_id": None,
         "usd": 40.0, "tokens": 10_000_000, "top_model": "claude-sonnet-4-6",
         "ttype": {"input": 20.0, "output": 20.0, "cache_write": 0.0, "cache_read": 0.0}},
    ],
    "key_day_series": {
        "k1": {f"2026-06-{d:02d}": (d % 5) * 1.5 for d in range(1, 31)},
        "k2": {f"2026-06-{d:02d}": (12.0 if d == 22 else 0.0) for d in range(1, 31)},
    },
    "hour_of_day": [{"hour": h, "usd": float(h % 12)} for h in range(24)],
    "day_of_week": [{"dow": d, "name": n, "usd": float(7 - d)}
                    for d, n in enumerate(["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"])],
}


def test_render_contains_core_sections():
    html = render_html(DATA, CSS)
    assert "<title>" in html
    assert "Test Org" in html
    assert "alpha" in html and "beta" in html
    assert "Spend by API key" in html
    assert "When the spend happens" in html
    assert 'class="keyname"' in html
    assert 'class="hod"' in html
    assert 'class="dwrow"' in html or 'class="dwrow' in html
    # money formatting present
    assert "$100.00" in html


def test_cache_health_classifies_churn():
    cls, txt = _cache_health({"input": 5, "output": 20, "cache_write": 30, "cache_read": 5})
    assert cls == "crit" and "churn" in txt
    cls2, txt2 = _cache_health({"input": 20, "output": 20, "cache_write": 0, "cache_read": 0})
    assert txt2 == "no cache"


def test_cadence_detects_bursty():
    series = {f"2026-06-{d:02d}": (12.0 if d == 22 else 0.0) for d in range(1, 31)}
    tag, cls, desc, wk, peak = _cadence(series, 35)
    assert tag == "bursty"
    assert peak[0] == "2026-06-22"


def test_render_escapes_key_names():
    data = dict(DATA)
    data["keys"] = [dict(DATA["keys"][0], name="<script>x</script>")]
    html = render_html(data, CSS)
    assert "<script>x</script>" not in html
    assert "&lt;script&gt;" in html
