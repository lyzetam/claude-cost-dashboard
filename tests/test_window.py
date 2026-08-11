"""Selectable-window + comparison-period tests — no network, synthetic data.

The core risk of this refactor: the old gather() aggregated inline while
fetching exactly one window. The new gather() fetches a wide CACHE_DAYS cache
of raw daily buckets and build_view() slices + aggregates a sub-window at
request time. The golden parity test below proves slicing-then-aggregating a
narrow window out of a wide cache produces exactly the numbers the old
single-window aggregation would have — not a rounding-adjacent approximation.
"""
import datetime as dt

import httpx
import pytest

from _fixtures import make_cache
from dashboard import cost
from dashboard.render import (
    AdminClient,
    Config,
    IncompleteData,
    build_view,
    dollars,
    resolve_window,
    tokens,
)

CACHE_END = dt.date(2026, 7, 6)  # matches _fixtures.CACHE_END
WIDE_DAYS = 40
WINDOW_DAYS = 10  # small, well under a 40-day cache's 20-day max, for fast tests

KEYMAP = {
    "k1": {"id": "k1", "name": "Alpha", "status": "active", "workspace_id": "ws1"},
    "k2": {"id": "k2", "name": "Beta", "status": "active", "workspace_id": None},
}
WORKSPACE_NAMES = {"ws1": "AeonHQ"}


def _day(day_index: int) -> str:
    return (CACHE_END - dt.timedelta(days=WIDE_DAYS - day_index)).isoformat()


def _usage_bucket(day_index: int) -> dict:
    # amounts vary by day so a slicing off-by-one is visible in the totals
    return {
        "starting_at": f"{_day(day_index)}T00:00:00Z",
        "results": [
            {"api_key_id": "k1", "model": "claude-opus-5",
             "uncached_input_tokens": 1_000_000 + day_index * 1000, "output_tokens": 500_000},
            {"api_key_id": "k2", "model": "claude-haiku-4-5-20251001",
             "uncached_input_tokens": 2_000_000, "output_tokens": 100_000 + day_index * 500},
        ],
    }


def _cost_desc_bucket(day_index: int) -> dict:
    return {
        "starting_at": f"{_day(day_index)}T00:00:00Z",
        "results": [
            {"amount": str(1000 + day_index * 7), "description": "Claude Opus 5 Usage - Output Tokens",
             "workspace_id": "ws1"},
            {"amount": "500", "description": "Claude Haiku 4.5 Usage - Input Tokens", "workspace_id": None},
        ],
    }


def _cost_ws_bucket(day_index: int) -> dict:
    return {
        "starting_at": f"{_day(day_index)}T00:00:00Z",
        "results": [{"amount": str(1500 + day_index * 7), "workspace_id": "ws1"}],
    }


WIDE_USAGE_BUCKETS = [_usage_bucket(i) for i in range(WIDE_DAYS)]
WIDE_COST_DESC_BUCKETS = [_cost_desc_bucket(i) for i in range(WIDE_DAYS)]
WIDE_COST_WS_BUCKETS = [_cost_ws_bucket(i) for i in range(WIDE_DAYS)]


def _reference_old_aggregate(buckets: list[dict]) -> dict:
    """Frozen copy of the pre-refactor gather() inline loop — this is exactly
    what production code computed before this refactor, over a bucket list
    that already covers only the target window (the old fetch never saw more
    than that). It is the ground truth the new slice-and-aggregate path must
    reproduce for the same window."""
    by_key: dict[str, dict] = {}
    by_model: dict[str, float] = {}
    by_day: dict[str, float] = {}
    days_seen: set[str] = set()
    for bucket in buckets:
        day = bucket["starting_at"][:10]
        days_seen.add(day)
        by_day.setdefault(day, 0.0)
        for rec in bucket["results"]:
            kid = rec.get("api_key_id") or "(unattributed)"
            model = rec.get("model") or "(unknown)"
            d = dollars(rec)
            t = tokens(rec)
            k = by_key.setdefault(kid, dict(usd=0.0, tokens=0, models={}))
            k["usd"] += d
            k["tokens"] += t
            k["models"][model] = k["models"].get(model, 0.0) + d
            by_model[model] = by_model.get(model, 0.0) + d
            by_day[day] += d
    total = sum(v["usd"] for v in by_key.values())
    return dict(total_usd=round(total, 2), by_key=by_key, by_model=by_model,
                by_day=by_day, days_sorted=sorted(days_seen))


def _wide_cache(**overrides) -> dict:
    base = dict(
        cache_start=CACHE_END - dt.timedelta(days=WIDE_DAYS),
        cache_end=CACHE_END,
        cache_days=WIDE_DAYS,
        default_days=WINDOW_DAYS,
        keymap=KEYMAP,
        workspace_names=WORKSPACE_NAMES,
        usage_buckets=WIDE_USAGE_BUCKETS,
        cost_desc_buckets=WIDE_COST_DESC_BUCKETS,
        cost_ws_buckets=WIDE_COST_WS_BUCKETS,
    )
    base.update(overrides)
    return make_cache(**base)


# --- golden parity ------------------------------------------------------------

def test_slice_and_aggregate_matches_old_single_window_aggregation():
    cache = _wide_cache()
    view = build_view(cache)  # no params -> default WINDOW_DAYS-day window

    expected = _reference_old_aggregate(WIDE_USAGE_BUCKETS[-WINDOW_DAYS:])
    expected_billed = cost.aggregate(WIDE_COST_DESC_BUCKETS[-WINDOW_DAYS:], WORKSPACE_NAMES)
    expected_billed["by_workspace"] = cost.aggregate(
        WIDE_COST_WS_BUCKETS[-WINDOW_DAYS:], WORKSPACE_NAMES
    )["by_workspace"]
    expected_recon = cost.reconcile(expected_billed, expected["by_model"])

    assert view["window"]["days"] == WINDOW_DAYS
    assert view["total_usd"] == expected["total_usd"]
    assert {d["day"]: d["usd"] for d in view["by_day"]} == {
        d: round(v, 2) for d, v in expected["by_day"].items()
    }
    assert {m["model"]: m["usd"] for m in view["by_model"]} == {
        m: round(v, 2) for m, v in expected["by_model"].items()
    }
    for kid, exp in expected["by_key"].items():
        row = next(r for r in view["keys"] if r["id"] == kid)
        assert row["usd"] == round(exp["usd"], 2)
        assert row["tokens"] == exp["tokens"]
    assert view["keys"][0]["name"] in ("Alpha", "Beta")  # keymap names came through

    assert view["billed"]["total_usd"] == expected_billed["total_usd"]
    assert view["reconciliation"]["total_billed"] == expected_recon["total_billed"]
    assert view["reconciliation"]["total_computed"] == expected_recon["total_computed"]
    assert view["reconciliation"]["diff"] == expected_recon["diff"]

    # proves slicing actually narrowed the data, not that both sides happen to
    # aggregate the full 40-day cache
    full = _reference_old_aggregate(WIDE_USAGE_BUCKETS)
    assert view["total_usd"] != full["total_usd"]


def test_slice_and_aggregate_matches_for_a_different_explicit_window():
    """Same parity check for an explicit ?days= window, not just the default,
    so the golden coverage isn't tied to one magic window size."""
    cache = _wide_cache()
    view = build_view(cache, days_param="15")

    expected = _reference_old_aggregate(WIDE_USAGE_BUCKETS[-15:])
    assert view["window"]["days"] == 15
    assert view["total_usd"] == expected["total_usd"]
    assert {d["day"]: d["usd"] for d in view["by_day"]} == {
        d: round(v, 2) for d, v in expected["by_day"].items()
    }


# --- resolve_window: the query validator ---------------------------------------

CS, CE = dt.date(2026, 1, 1), dt.date(2026, 4, 1)  # 90-day cache span, 45-day max


def test_days_param_selects_exact_window():
    r = resolve_window(CS, CE, default_days=35, max_days=45,
                        days_param="7", start_param=None, end_param=None)
    assert r["end"] == CE
    assert r["start"] == CE - dt.timedelta(days=7)
    assert r["notes"] == []


def test_over_max_days_param_is_clamped_and_noted():
    r = resolve_window(CS, CE, default_days=35, max_days=45,
                        days_param="200", start_param=None, end_param=None)
    assert (r["end"] - r["start"]).days == 45
    assert r["notes"], "a clamped window must say so on the page"
    assert "45" in r["notes"][0]


def test_invalid_days_param_falls_back_to_default_without_raising():
    r = resolve_window(CS, CE, default_days=35, max_days=45,
                        days_param="not-a-number", start_param=None, end_param=None)
    assert (r["end"] - r["start"]).days == 35
    assert r["notes"]


def test_start_end_range_is_inclusive_of_end_date():
    r = resolve_window(CS, CE, default_days=35, max_days=45,
                        days_param=None, start_param="2026-02-01", end_param="2026-02-10")
    assert r["start"] == dt.date(2026, 2, 1)
    assert r["end"] == dt.date(2026, 2, 11)  # end date is inclusive -> exclusive+1
    assert r["notes"] == []


def test_start_end_range_over_max_is_clamped_and_noted():
    r = resolve_window(CS, CE, default_days=35, max_days=45,
                        days_param=None, start_param="2026-01-01", end_param="2026-03-01")
    assert (r["end"] - r["start"]).days == 45
    assert r["notes"]


def test_empty_start_end_falls_back_to_default_without_raising():
    r = resolve_window(CS, CE, default_days=35, max_days=45,
                        days_param=None, start_param="", end_param="")
    assert (r["end"] - r["start"]).days == 35


def test_unparseable_start_end_falls_back_to_default_without_raising():
    r = resolve_window(CS, CE, default_days=35, max_days=45,
                        days_param=None, start_param="not-a-date", end_param="also-not-a-date")
    assert (r["end"] - r["start"]).days == 35
    assert r["notes"]


def test_start_after_end_falls_back_to_default():
    r = resolve_window(CS, CE, default_days=35, max_days=45,
                        days_param=None, start_param="2026-02-10", end_param="2026-02-01")
    assert (r["end"] - r["start"]).days == 35
    assert r["notes"]


def test_range_outside_cache_span_is_clamped_to_cache():
    # requested range is a full year, entirely before the cache starts —
    # clamped into the cache span (shifted, not independently truncated,
    # so it doesn't invert into an empty/nonsensical range) and capped at
    # the 45-day max.
    r = resolve_window(CS, CE, default_days=35, max_days=45,
                        days_param=None, start_param="2025-01-01", end_param="2025-12-31")
    assert r["start"] == CS
    assert (r["end"] - r["start"]).days == 45
    assert r["end"] <= CE
    assert r["notes"]


def test_no_params_uses_default_window():
    r = resolve_window(CS, CE, default_days=35, max_days=45,
                        days_param=None, start_param=None, end_param=None)
    assert (r["end"] - r["start"]).days == 35
    assert r["notes"] == []


# --- comparison period -----------------------------------------------------

def test_comparison_is_equal_length_and_immediately_preceding():
    cache = _wide_cache()
    view = build_view(cache)
    cmp = view["comparison"]
    assert cmp["available"] is True

    cur_start = dt.date.fromisoformat(view["window"]["start"])
    prev_start = dt.date.fromisoformat(cmp["previous_window"]["start"])
    prev_end = dt.date.fromisoformat(cmp["previous_window"]["end"])
    assert (cur_start - prev_start).days == WINDOW_DAYS  # equal length
    assert prev_end == cur_start - dt.timedelta(days=1)  # immediately preceding, no gap


def test_comparison_totals_match_independent_cost_aggregate():
    cache = _wide_cache()
    view = build_view(cache)
    cmp = view["comparison"]

    cur_billed = cost.aggregate(WIDE_COST_DESC_BUCKETS[-WINDOW_DAYS:], WORKSPACE_NAMES)
    prev_billed = cost.aggregate(WIDE_COST_DESC_BUCKETS[-2 * WINDOW_DAYS:-WINDOW_DAYS], WORKSPACE_NAMES)
    assert cmp["current_total"] == cur_billed["total_usd"]
    assert cmp["previous_total"] == prev_billed["total_usd"]
    assert cmp["abs_delta"] == round(cur_billed["total_usd"] - prev_billed["total_usd"], 2)
    assert cmp["direction"] in ("up", "down", "flat")


def test_comparison_unavailable_when_previous_period_not_fully_cached():
    # cache_days == the selected window itself -> no room for an equal-length
    # previous period; must say so instead of comparing a partial period.
    cache = _wide_cache(
        cache_start=CACHE_END - dt.timedelta(days=WINDOW_DAYS),
        cache_days=WINDOW_DAYS * 2,  # max_days = WINDOW_DAYS, so default window == cache span
        usage_buckets=WIDE_USAGE_BUCKETS[-WINDOW_DAYS:],
        cost_desc_buckets=WIDE_COST_DESC_BUCKETS[-WINDOW_DAYS:],
        cost_ws_buckets=WIDE_COST_WS_BUCKETS[-WINDOW_DAYS:],
    )
    view = build_view(cache)
    cmp = view["comparison"]
    assert cmp["available"] is False
    assert cmp["reason"]


# --- has_more / IncompleteData still guards the wide fetch --------------------

def test_has_more_still_raises_incomplete_data_on_wide_fetch(monkeypatch):
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"data": [{"x": 1}], "has_more": True})

    cfg = Config(admin_key="test-key", days=10, cache_days=40)
    client = AdminClient(cfg)
    client._c = httpx.Client(transport=httpx.MockTransport(handler),
                              headers={"x-api-key": cfg.admin_key})
    with pytest.raises(IncompleteData):
        client.gather()


# --- unpriced_models tracking survives the slice-per-request path -------------

def test_unpriced_model_is_recorded_per_selected_window():
    buckets = [{
        "starting_at": f"{_day(WIDE_DAYS - 1)}T00:00:00Z",  # yesterday — inside a 1-day window
        "results": [{"api_key_id": "k1", "model": "claude-not-a-real-model",
                     "uncached_input_tokens": 1000, "output_tokens": 100}],
    }]
    cache = _wide_cache(usage_buckets=buckets, cost_desc_buckets=[], cost_ws_buckets=[])
    view = build_view(cache, days_param="1")
    assert view["unpriced_models"] == ["claude-not-a-real-model"]
