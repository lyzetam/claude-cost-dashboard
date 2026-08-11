"""Retry/backoff behavior of AdminClient._get — no network, no real sleeps."""
import httpx
import pytest

from dashboard.render import AdminClient, Config, IncompleteData


def _client(handler, monkeypatch):
    """AdminClient wired to a MockTransport, with time.sleep patched to a no-op
    that records delays instead of actually waiting."""
    cfg = Config(admin_key="test-key")
    client = AdminClient(cfg)
    client._c = httpx.Client(
        transport=httpx.MockTransport(handler),
        headers={"x-api-key": cfg.admin_key},
    )
    sleeps = []
    monkeypatch.setattr("dashboard.render.time.sleep", lambda s: sleeps.append(s))
    monkeypatch.setattr("dashboard.render.random.random", lambda: 0.5)  # deterministic jitter
    return client, sleeps


def test_retries_on_429_and_honors_retry_after(monkeypatch):
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        if len(calls) < 3:
            return httpx.Response(429, headers={"Retry-After": "2"}, json={})
        return httpx.Response(200, json={"data": [], "has_more": False})

    client, sleeps = _client(handler, monkeypatch)
    data = client._get("usage_report/messages", [])

    assert data == {"data": [], "has_more": False}
    assert len(calls) == 3
    assert sleeps == [2.0, 2.0]  # Retry-After honored verbatim (under the 60s cap)


def test_retry_after_is_capped_at_60_seconds(monkeypatch):
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        if len(calls) < 2:
            return httpx.Response(429, headers={"Retry-After": "9999"}, json={})
        return httpx.Response(200, json={"data": [], "has_more": False})

    client, sleeps = _client(handler, monkeypatch)
    client._get("usage_report/messages", [])

    assert sleeps == [60.0]


def test_retries_on_5xx(monkeypatch):
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        if len(calls) < 2:
            return httpx.Response(503, json={})
        return httpx.Response(200, json={"data": [], "has_more": False})

    client, sleeps = _client(handler, monkeypatch)
    data = client._get("cost_report", [])

    assert data == {"data": [], "has_more": False}
    assert len(calls) == 2
    assert len(sleeps) == 1


def test_retries_on_transport_error(monkeypatch):
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        if len(calls) < 2:
            raise httpx.ConnectTimeout("boom", request=request)
        return httpx.Response(200, json={"data": [], "has_more": False})

    client, sleeps = _client(handler, monkeypatch)
    data = client._get("api_keys", [])

    assert data == {"data": [], "has_more": False}
    assert len(calls) == 2
    assert len(sleeps) == 1


def test_no_retry_on_404(monkeypatch):
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return httpx.Response(404, json={"error": "not found"})

    client, sleeps = _client(handler, monkeypatch)
    with pytest.raises(httpx.HTTPStatusError):
        client._get("workspaces", [])

    assert len(calls) == 1
    assert sleeps == []


def test_no_retry_on_401(monkeypatch):
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return httpx.Response(401, json={"error": "unauthorized"})

    client, sleeps = _client(handler, monkeypatch)
    with pytest.raises(httpx.HTTPStatusError):
        client._get("workspaces", [])

    assert len(calls) == 1


def test_exhausting_attempts_reraises(monkeypatch):
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return httpx.Response(500, json={})

    client, sleeps = _client(handler, monkeypatch)
    with pytest.raises(httpx.HTTPStatusError):
        client._get("usage_report/messages", [])

    # bounded attempts (4 total), 3 sleeps between them
    assert len(calls) == 4
    assert len(sleeps) == 3


def test_exhausting_attempts_on_transport_error_reraises(monkeypatch):
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        raise httpx.ReadTimeout("boom", request=request)

    client, sleeps = _client(handler, monkeypatch)
    with pytest.raises(httpx.ReadTimeout):
        client._get("usage_report/messages", [])

    assert len(calls) == 4
    assert len(sleeps) == 3


def test_incomplete_data_raised_and_not_retried(monkeypatch):
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return httpx.Response(200, json={"data": [1], "has_more": True})

    client, sleeps = _client(handler, monkeypatch)
    with pytest.raises(IncompleteData):
        client._get("usage_report/messages", [])

    assert len(calls) == 1  # not retried
    assert sleeps == []
