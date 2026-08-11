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
