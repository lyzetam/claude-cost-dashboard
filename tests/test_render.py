"""Offline tests for the renderer — no network, synthetic data."""
from importlib import resources

import pytest

from dashboard.render import (
    PRICES,
    IncompleteData,
    _cache_health,
    _cadence,
    dollars,
    price_for,
    render_html,
)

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


# --- pricing correctness -----------------------------------------------------
# The bug these guard against: claude-opus-5 shipped without a price entry, fell
# back to Sonnet rates, and understated 30 days of real spend by 14.8% with no
# error, no log line, and a headline naming the wrong dominant model.

def test_unknown_model_is_recorded_not_silently_priced():
    seen: set[str] = set()
    price_for("claude-not-a-real-model", seen)
    assert seen == {"claude-not-a-real-model"}


def test_known_model_is_not_recorded_as_unpriced():
    seen: set[str] = set()
    price_for("claude-opus-5", seen)
    assert seen == set()


def test_unknown_model_prices_at_or_above_every_known_tier():
    """An unpriced model must never come in cheaper than a real one — that is
    what turns a missing entry into a silent undercount."""
    rec = {"model": "claude-brand-new", "uncached_input_tokens": 1_000_000,
           "output_tokens": 1_000_000}
    unknown_cost = dollars(rec)
    for model in PRICES:
        assert unknown_cost >= dollars(dict(rec, model=model)) - 1e-9, model


def test_every_price_entry_has_correct_cache_multipliers():
    for model, p in PRICES.items():
        assert p["cw5"] == pytest.approx(p["i"] * 1.25), model
        assert p["cw1"] == pytest.approx(p["i"] * 2), model
        assert p["cr"] == pytest.approx(p["i"] * 0.1), model
        assert p["o"] > p["i"], model


def test_current_models_are_priced():
    """Fails the build when a model in active use has no list price."""
    for model in ("claude-opus-5", "claude-opus-4-8", "claude-sonnet-5",
                  "claude-haiku-4-5", "claude-fable-5"):
        assert model in PRICES, f"{model} has no list price"


def test_page_names_unpriced_models():
    data = dict(DATA, unpriced_models=["claude-brand-new"])
    html = render_html(data, CSS)
    assert "claude-brand-new" in html
    assert "Unpriced models" in html


def test_no_warning_when_every_model_is_priced():
    assert "Unpriced models" not in render_html(DATA, CSS)


# --- dominant model ----------------------------------------------------------

def test_dominant_model_follows_the_data():
    """The KPI card and headline previously hardcoded 'Haiku 4.5' and would keep
    saying it even when another model led on spend."""
    data = dict(DATA, by_model=[
        {"model": "claude-opus-5", "usd": 82.0, "pct": 82.0},
        {"model": "claude-haiku-4-5-20251001", "usd": 18.0, "pct": 18.0},
    ])
    html = render_html(data, CSS)
    assert "opus 5" in html
    assert "Haiku 4.5" not in html


# --- pagination --------------------------------------------------------------

def test_incomplete_data_is_an_error_type():
    """has_more must raise rather than publish a truncated total."""
    assert issubclass(IncompleteData, RuntimeError)
