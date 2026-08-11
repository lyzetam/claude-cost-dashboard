"""Readiness staleness — /readyz must 503 once the last good refresh is too old,
while /healthz stays a pure liveness check. No network, no background refresh loop
(state is poked directly; TestClient is used without the lifespan context manager
so the real _refresh_loop never starts)."""
import datetime as dt

from fastapi.testclient import TestClient

from _fixtures import make_cache
from dashboard import app as appmod

client = TestClient(appmod.app)


def _reset_state():
    appmod.state.cache = None
    appmod.state.generated_at = None
    appmod.state.last_error = None


def test_readyz_503_while_warming():
    _reset_state()
    r = client.get("/readyz")
    assert r.status_code == 503
    assert "warming" in r.text


def test_readyz_200_when_fresh():
    _reset_state()
    appmod.state.cache = make_cache()
    appmod.state.generated_at = dt.datetime.now(dt.timezone.utc)
    r = client.get("/readyz")
    assert r.status_code == 200
    assert r.text == "ready"


def test_readyz_503_when_stale(monkeypatch):
    _reset_state()
    monkeypatch.setattr(appmod, "STALE_AFTER_SECONDS", 100)
    appmod.state.cache = make_cache()
    appmod.state.generated_at = dt.datetime.now(dt.timezone.utc) - dt.timedelta(seconds=500)
    appmod.state.last_error = "boom: connection reset"
    r = client.get("/readyz")
    assert r.status_code == 503
    assert "500" in r.text  # age in seconds
    assert "boom: connection reset" in r.text  # last error string


def test_readyz_200_just_under_threshold(monkeypatch):
    _reset_state()
    monkeypatch.setattr(appmod, "STALE_AFTER_SECONDS", 100)
    appmod.state.cache = make_cache()
    appmod.state.generated_at = dt.datetime.now(dt.timezone.utc) - dt.timedelta(seconds=10)
    r = client.get("/readyz")
    assert r.status_code == 200


def test_healthz_always_200_even_when_stale(monkeypatch):
    _reset_state()
    monkeypatch.setattr(appmod, "STALE_AFTER_SECONDS", 100)
    appmod.state.cache = make_cache()
    appmod.state.generated_at = dt.datetime.now(dt.timezone.utc) - dt.timedelta(seconds=999)
    appmod.state.last_error = "still broken"
    r = client.get("/healthz")
    assert r.status_code == 200
    assert r.text == "ok"


def test_index_serves_last_good_page_when_stale():
    # Rendering moved from "background loop pre-renders one HTML string" to
    # "render per request from the cached raw records" (see render.build_view),
    # so there's no literal HTML string to plant in state anymore — instead we
    # plant a minimal real cache and check the real render came back, not a 503.
    _reset_state()
    appmod.state.cache = make_cache(org="Stale Org")
    appmod.state.generated_at = dt.datetime.now(dt.timezone.utc) - dt.timedelta(seconds=999999)
    r = client.get("/")
    assert r.status_code == 200
    assert "Stale Org" in r.text  # still serving the real page, not a 503


def test_index_shows_staleness_banner_when_stale(monkeypatch):
    _reset_state()
    monkeypatch.setattr(appmod, "STALE_AFTER_SECONDS", 100)
    appmod.state.cache = make_cache()
    appmod.state.generated_at = dt.datetime.now(dt.timezone.utc) - dt.timedelta(seconds=500)
    r = client.get("/")
    assert r.status_code == 200
    assert "stale" in r.text.lower()


def test_index_no_banner_when_fresh():
    _reset_state()
    appmod.state.cache = make_cache()
    appmod.state.generated_at = dt.datetime.now(dt.timezone.utc)
    r = client.get("/")
    assert r.status_code == 200
    assert "stale" not in r.text.lower()
