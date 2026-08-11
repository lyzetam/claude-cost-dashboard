"""End-to-end: GET / and GET /api/data accept ?days=/?start=&end=, render per
request from the cached wide window, and never 4xx on bad input — no network,
no background refresh loop (state is poked directly, same pattern as
test_readyz.py)."""
import datetime as dt

from fastapi.testclient import TestClient

from _fixtures import make_cache
from dashboard import app as appmod

client = TestClient(appmod.app)


def _ready(**cache_overrides):
    appmod.state.cache = make_cache(**cache_overrides)
    appmod.state.generated_at = dt.datetime.now(dt.timezone.utc)
    appmod.state.last_error = None


def test_index_days_param_selects_window():
    _ready()
    r = client.get("/", params={"days": "7"})
    assert r.status_code == 200
    assert "7 days" in r.text


def test_index_start_end_param():
    _ready()
    end = make_cache()["cache_end"]
    start = end - dt.timedelta(days=6)
    r = client.get("/", params={"start": start.isoformat(), "end": end.isoformat()})
    assert r.status_code == 200
    assert "7 days" in r.text  # inclusive 6-day span -> 7 calendar days


def test_index_empty_start_end_falls_back_no_4xx():
    _ready()
    r = client.get("/?start=&end=")
    assert r.status_code == 200


def test_index_invalid_days_falls_back_no_4xx():
    _ready()
    r = client.get("/", params={"days": "not-a-number"})
    assert r.status_code == 200
    assert "Window adjusted" in r.text


def test_index_over_max_window_is_clamped_and_noted():
    _ready()  # default cache: cache_days=90 -> max 45
    r = client.get("/", params={"days": "9000"})
    assert r.status_code == 200
    assert "Window adjusted" in r.text
    assert "45" in r.text


def test_api_data_accepts_same_params():
    _ready()
    r = client.get("/api/data", params={"days": "7"})
    assert r.status_code == 200
    body = r.json()
    assert body["window"]["days"] <= 7
    assert "comparison" in body
    assert "notes" in body


def test_api_data_invalid_param_falls_back_no_4xx():
    _ready()
    r = client.get("/api/data", params={"days": "garbage"})
    assert r.status_code == 200
    assert r.json()["notes"]  # fallback is recorded, not silently swallowed


def test_index_503_while_warming_ignores_query_params():
    appmod.state.cache = None
    appmod.state.generated_at = None
    appmod.state.last_error = None
    r = client.get("/", params={"days": "7"})
    assert r.status_code == 503


# --- window picker -----------------------------------------------------------

def _picker_html(days_param=None, start=None, end=None):
    from dashboard.render import build_view, render_html
    from importlib import resources
    css = resources.files("dashboard").joinpath("style.css").read_text()
    return render_html(build_view(make_cache(), days_param, start, end), css)


def test_picker_offers_windows_and_marks_the_active_one():
    html = _picker_html("7")
    # the active window is a plain span, not a link the user would click again
    assert '<span class="chip good"><span class="dot"></span>7d</span>' in html
    assert 'href="?days=30"' in html


def test_picker_never_offers_a_window_without_a_comparison_period():
    """Anything past cache_days//2 has no complete previous period, so it must
    not be offered — offering it would hand the user a clamped window."""
    import re
    html = _picker_html()
    offered = {int(n) for n in re.findall(r'href="\?days=(\d+)"', html)}
    max_days = make_cache()["cache_days"] // 2
    assert offered, "picker rendered no links"
    assert max(offered) <= max_days


def test_custom_range_is_shown_as_active_instead_of_a_day_count():
    # Fully inside the fixture cache (2026-04-07 .. 2026-07-06) so the window
    # isn't clamped — a clamped range would legitimately render different dates.
    html = _picker_html(None, "2026-06-01", "2026-06-15")
    assert "2026-06-01 → 2026-06-15" in html
    # ...and no day-count chip is marked active alongside it
    assert '<span class="chip good"><span class="dot"></span>7d</span>' not in html
