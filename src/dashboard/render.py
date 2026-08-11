"""Fetch Anthropic Admin usage, compute real-dollar spend, render the dashboard HTML.

Single source of truth: the usage_report/messages token meter. Dollars are computed
as tokens x list price (the cost_report `amount` field is denominated in cents).
Rolling window ending "now"; all times shown in the configured local zone.
"""
from __future__ import annotations

import datetime as dt
import html
import logging
import math
import os
import random
import time
from dataclasses import dataclass, field
from zoneinfo import ZoneInfo

import httpx

from . import cost

log = logging.getLogger("dashboard")

BASE = "https://api.anthropic.com/v1/organizations"
ANTHROPIC_VERSION = "2023-06-01"

# _get retry policy: a refresh makes ~9 sequential calls, so one transient
# blip shouldn't abort the whole cycle. 429/5xx/transport errors retry;
# other 4xx (401/403/404) are permanent and fail fast.
RETRY_ATTEMPTS = 4
RETRY_BASE_SECONDS = 1.0
RETRY_MAX_SECONDS = 30.0
RETRY_AFTER_CAP_SECONDS = 60.0  # don't let a hostile Retry-After wedge the refresh

# List prices, USD per token. cache-write 5m = 1.25x input, 1h = 2x input;
# cache-read = 0.1x input. One line per model — add new ones here.
def _tier(inp: float, out: float) -> dict[str, float]:
    return dict(i=inp, o=out, cw5=inp * 1.25, cw1=inp * 2, cr=inp * 0.1)


FABLE = _tier(10e-6, 50e-6)
OPUS = _tier(5e-6, 25e-6)
SONNET = _tier(3e-6, 15e-6)
HAIKU = _tier(1e-6, 5e-6)

PRICES: dict[str, dict[str, float]] = {
    "claude-fable-5":             FABLE,
    "claude-mythos-5":            FABLE,
    "claude-opus-5":              OPUS,
    "claude-opus-4-8":            OPUS,
    "claude-opus-4-7":            OPUS,
    "claude-opus-4-6":            OPUS,
    "claude-sonnet-5":            SONNET,
    "claude-sonnet-4-6":          SONNET,
    "claude-sonnet-4-5-20250929": SONNET,
    "claude-sonnet-4-20250514":   SONNET,
    "claude-haiku-4-5":           HAIKU,
    "claude-haiku-4-5-20251001":  HAIKU,
}
# Unknown models price at the most expensive tier, so a model we haven't added
# yet overstates rather than understates spend. Understating is the dangerous
# direction: it hides money. Every unpriced model is named on the page and logged.
FALLBACK_PRICE = FABLE


class ConfigError(RuntimeError):
    pass


class IncompleteData(RuntimeError):
    """The API paginated a response we don't follow — totals would be understated."""


@dataclass
class Config:
    admin_key: str
    days: int = 35        # default selectable window (?days= with no query param)
    cache_days: int = 90  # how much history the background refresh keeps disaggregated
    tz: str = "America/Chicago"
    org: str = ""  # optional label shown in the header; set via ORG_NAME

    @classmethod
    def from_env(cls) -> "Config":
        key = os.environ.get("ANTHROPIC_ADMIN_KEY", "").strip()
        if not key:
            raise ConfigError("ANTHROPIC_ADMIN_KEY is not set")
        return cls(
            admin_key=key,
            days=int(os.environ.get("WINDOW_DAYS", "35")),
            cache_days=int(os.environ.get("CACHE_DAYS", "90")),
            tz=os.environ.get("LOCAL_TZ", "America/Chicago"),
            org=os.environ.get("ORG_NAME", ""),
        )


# ---------------------------------------------------------------------------
# token helpers
# ---------------------------------------------------------------------------
def _cc(rec: dict) -> dict:
    return rec.get("cache_creation") or {}


def price_for(model: str, unpriced: set[str] | None = None) -> dict[str, float]:
    """Look up list price. Records the model name when we have no price for it."""
    p = PRICES.get(model)
    if p is None:
        if unpriced is not None:
            unpriced.add(model or "(unknown)")
        return FALLBACK_PRICE
    return p


def dollars(rec: dict, unpriced: set[str] | None = None) -> float:
    p = price_for(rec.get("model") or "", unpriced)
    cc = _cc(rec)
    return (
        (rec.get("uncached_input_tokens") or 0) * p["i"]
        + (rec.get("output_tokens") or 0) * p["o"]
        + (cc.get("ephemeral_5m_input_tokens") or 0) * p["cw5"]
        + (cc.get("ephemeral_1h_input_tokens") or 0) * p["cw1"]
        + (rec.get("cache_read_input_tokens") or 0) * p["cr"]
    )


def tokens(rec: dict) -> int:
    cc = _cc(rec)
    return (
        (rec.get("uncached_input_tokens") or 0)
        + (rec.get("output_tokens") or 0)
        + (cc.get("ephemeral_5m_input_tokens") or 0)
        + (cc.get("ephemeral_1h_input_tokens") or 0)
        + (rec.get("cache_read_input_tokens") or 0)
    )


def _ttype_dollars(rec: dict) -> dict[str, float]:
    p = price_for(rec.get("model") or "")
    cc = _cc(rec)
    return dict(
        input=(rec.get("uncached_input_tokens") or 0) * p["i"],
        output=(rec.get("output_tokens") or 0) * p["o"],
        cache_write=(cc.get("ephemeral_5m_input_tokens") or 0) * p["cw5"]
        + (cc.get("ephemeral_1h_input_tokens") or 0) * p["cw1"],
        cache_read=(rec.get("cache_read_input_tokens") or 0) * p["cr"],
    )


def _iso(d: dt.datetime) -> str:
    return d.astimezone(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _chunks(start: dt.datetime, end: dt.datetime, span_days: int):
    cur = start
    while cur < end:
        nxt = min(cur + dt.timedelta(days=span_days), end)
        yield cur, nxt
        cur = nxt


def _retry_delay(attempt: int, retry_after: str | None) -> float:
    """Seconds to wait before the next attempt (1-indexed attempt just made)."""
    if retry_after:
        try:
            return min(max(float(retry_after), 0.0), RETRY_AFTER_CAP_SECONDS)
        except ValueError:
            pass  # non-numeric Retry-After (e.g. HTTP-date) — fall back to backoff
    delay = min(RETRY_BASE_SECONDS * (2 ** (attempt - 1)), RETRY_MAX_SECONDS)
    return min(delay * (0.5 + random.random()), RETRY_MAX_SECONDS)


# ---------------------------------------------------------------------------
# fetch + aggregate
# ---------------------------------------------------------------------------
class AdminClient:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self._c = httpx.Client(
            timeout=httpx.Timeout(60.0),
            headers={"x-api-key": cfg.admin_key, "anthropic-version": ANTHROPIC_VERSION},
        )

    def close(self):
        self._c.close()

    def _get(self, path: str, params: list[tuple[str, str]]) -> dict:
        for attempt in range(1, RETRY_ATTEMPTS + 1):
            last = attempt == RETRY_ATTEMPTS
            try:
                r = self._c.get(f"{BASE}/{path}", params=params)
            except httpx.TransportError as e:
                if last:
                    raise
                delay = _retry_delay(attempt, None)
                log.warning("transport error on %s (attempt %d/%d): %s — retrying in %.1fs",
                            path, attempt, RETRY_ATTEMPTS, e, delay)
                time.sleep(delay)
                continue

            # 429 and 5xx are transient; other 4xx (401/403/404) are permanent.
            if r.status_code == 429 or r.status_code >= 500:
                if last:
                    r.raise_for_status()
                delay = _retry_delay(attempt, r.headers.get("retry-after"))
                log.warning("status %d on %s (attempt %d/%d) — retrying in %.1fs",
                            r.status_code, path, attempt, RETRY_ATTEMPTS, delay)
                time.sleep(delay)
                continue

            r.raise_for_status()
            data = r.json()
            # We request one page sized to the window. If the API says there's more,
            # every bucket past the limit is missing and the total is silently low —
            # fail loudly instead of publishing an undercount. This is a correctness
            # error, not a transient one, so it is not retried.
            if data.get("has_more"):
                raise IncompleteData(
                    f"{path} returned has_more=true: results are truncated and the "
                    f"totals would be understated. Shrink the chunk span or raise limit."
                )
            return data

    def gather(self) -> dict:
        """Wide fetch for the background refresh loop: CACHE_DAYS of daily,
        disaggregated records. No aggregation happens here beyond hour-of-day/
        day-of-week (pinned to the last 7 days — see module docstring on why
        hourly data can't scale to the full cache span). Everything else is
        sliced and aggregated per request by `build_view`, from the raw
        buckets kept below.
        """
        cfg = self.cfg
        tz = ZoneInfo(cfg.tz)
        now = dt.datetime.now(dt.timezone.utc)
        # align window to whole UTC days for stable buckets
        cache_end = now.replace(hour=0, minute=0, second=0, microsecond=0)
        cache_start = cache_end - dt.timedelta(days=cfg.cache_days)

        keymap = {
            k["id"]: k
            for k in self._get("api_keys", [("limit", "100")]).get("data", [])
        }

        # --- daily usage grouped by key + model (<=31d buckets/request) ---
        usage_buckets: list[dict] = []
        for a, b in _chunks(cache_start, cache_end, 30):
            data = self._get(
                "usage_report/messages",
                [
                    ("starting_at", _iso(a)),
                    ("ending_at", _iso(b)),
                    ("bucket_width", "1d"),
                    ("limit", "31"),
                    ("group_by[]", "api_key_id"),
                    ("group_by[]", "model"),
                ],
            )
            usage_buckets += data.get("data", [])

        # --- Anthropic's invoice, from cost_report. Chunked at 30 days because
        # the endpoint caps `limit` at 31 buckets. Fetched twice — once grouped
        # by description (model / token type / context tier), once by
        # workspace — because it accepts only one grouping dimension per call.
        workspace_names = {
            w["id"]: w.get("name") or w["id"]
            for w in self._get("workspaces", [("limit", "100")]).get("data", [])
        }
        cost_desc_buckets: list[dict] = []
        cost_ws_buckets: list[dict] = []
        for a, b in _chunks(cache_start, cache_end, 30):
            base = [("starting_at", _iso(a)), ("ending_at", _iso(b)), ("limit", "31")]
            cost_desc_buckets += self._get(
                "cost_report", base + [("group_by[]", "description")]
            ).get("data", [])
            cost_ws_buckets += self._get(
                "cost_report", base + [("group_by[]", "workspace_id")]
            ).get("data", [])

        # --- hourly patterns, pinned to the last 7 days regardless of the
        # selected window: hourly buckets don't scale to CACHE_DAYS of caching. ---
        hod_start = max(cache_end - dt.timedelta(days=7), cache_start)
        hod = {h: 0.0 for h in range(24)}
        dow = {d: 0.0 for d in range(7)}
        active_hours = 0
        total_hours = 0
        for a, b in _chunks(hod_start, cache_end, 7):
            data = self._get(
                "usage_report/messages",
                [
                    ("starting_at", _iso(a)),
                    ("ending_at", _iso(b)),
                    ("bucket_width", "1h"),
                    ("limit", "168"),
                    ("group_by[]", "api_key_id"),
                    ("group_by[]", "model"),
                ],
            )
            for bucket in data.get("data", []):
                total_hours += 1
                ts = dt.datetime.fromisoformat(bucket["starting_at"].replace("Z", "+00:00"))
                loc = ts.astimezone(tz)
                busd = 0.0
                for rec in bucket["results"]:
                    d = dollars(rec)  # unpriced models are tracked per-window in build_view
                    hod[loc.hour] += d
                    dow[loc.weekday()] += d
                    busd += d
                if busd > 0:
                    active_hours += 1

        dow_names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
        return dict(
            cache_start=cache_start.date(),
            cache_end=cache_end.date(),
            cache_days=cfg.cache_days,
            default_days=cfg.days,
            org=cfg.org,
            tz=cfg.tz,
            keymap=keymap,
            workspace_names=workspace_names,
            usage_buckets=usage_buckets,
            cost_desc_buckets=cost_desc_buckets,
            cost_ws_buckets=cost_ws_buckets,
            hour_of_day=[dict(hour=h, usd=round(hod[h], 2)) for h in range(24)],
            day_of_week=[dict(dow=d, name=dow_names[d], usd=round(dow[d], 2)) for d in range(7)],
            active_hours=active_hours,
            total_hours=total_hours,
            hod_window=dict(
                start=hod_start.date().isoformat(),
                end=(cache_end - dt.timedelta(days=1)).date().isoformat(),
            ),
            generated_at=now.astimezone(tz).strftime("%Y-%m-%d %H:%M %Z"),
        )


# ---------------------------------------------------------------------------
# windowing — slice the cached raw records per request, no network involved
# ---------------------------------------------------------------------------
def _slice_by_day(buckets: list[dict], start: dt.date, end: dt.date) -> list[dict]:
    """Half-open [start, end) filter on each bucket's day — the in-memory
    equivalent of asking the API for a narrower starting_at/ending_at."""
    return [b for b in buckets if start <= dt.date.fromisoformat(b["starting_at"][:10]) < end]


def _aggregate_usage(buckets: list[dict]) -> dict:
    """Same per-record pricing/aggregation the original fetch-loop did inline,
    now reusable over any bucket subset so a request-time window slice can
    call it directly instead of the fetch always doing the summing."""
    by_key: dict[str, dict] = {}
    by_model: dict[str, float] = {}
    by_day: dict[str, float] = {}
    by_key_day: dict[str, dict[str, float]] = {}
    by_key_ttype: dict[str, dict[str, float]] = {}
    days_seen: set[str] = set()
    unpriced: set[str] = set()

    for bucket in buckets:
        day = bucket["starting_at"][:10]
        days_seen.add(day)
        by_day.setdefault(day, 0.0)
        for rec in bucket.get("results", []):
            kid = rec.get("api_key_id") or "(unattributed)"
            model = rec.get("model") or "(unknown)"
            d = dollars(rec, unpriced)
            t = tokens(rec)
            k = by_key.setdefault(kid, dict(usd=0.0, tokens=0, models={}))
            k["usd"] += d
            k["tokens"] += t
            k["models"][model] = k["models"].get(model, 0.0) + d
            by_model[model] = by_model.get(model, 0.0) + d
            by_day[day] += d
            by_key_day.setdefault(kid, {}).setdefault(day, 0.0)
            by_key_day[kid][day] += d
            tt = by_key_ttype.setdefault(
                kid, dict(input=0.0, output=0.0, cache_write=0.0, cache_read=0.0)
            )
            for kk, vv in _ttype_dollars(rec).items():
                tt[kk] += vv

    return dict(
        by_key=by_key, by_model=by_model, by_day=by_day, by_key_day=by_key_day,
        by_key_ttype=by_key_ttype, days_seen=sorted(days_seen), unpriced=unpriced,
    )


def _slice_billed(desc_buckets: list[dict], ws_buckets: list[dict],
                   workspace_names: dict[str, str], start: dt.date, end: dt.date) -> dict:
    """Anthropic's invoice for a window, from cached cost_report buckets — the
    request-time equivalent of the old AdminClient._billed, minus the fetch."""
    billed = cost.aggregate(_slice_by_day(desc_buckets, start, end), workspace_names)
    # The description grouping carries no workspace_id, so take that cut from
    # the workspace-grouped slice and graft it on.
    billed["by_workspace"] = cost.aggregate(
        _slice_by_day(ws_buckets, start, end), workspace_names
    )["by_workspace"]
    return billed


def resolve_window(cache_start: dt.date, cache_end: dt.date, default_days: int, max_days: int,
                    days_param: str | None, start_param: str | None,
                    end_param: str | None) -> dict:
    """Turn ?days=N or ?start&end into a concrete [start, end) window inside
    the cached span. Clamped to max_days so an equal-length comparison period
    always fits inside the cache, and clamped to the cache span itself.

    Never raises and never 4xxs — this is a dashboard, not an API. Bad input
    falls back to the default window; every clamp/fallback is recorded in
    `notes` so a truncated window is never silently displayed as complete.
    """
    notes: list[str] = []

    def default_window() -> tuple[dt.date, dt.date]:
        # Also respects max_days: if WINDOW_DAYS is misconfigured above
        # CACHE_DAYS//2, the default window must still leave room for a full
        # comparison period rather than silently exceeding the same limit a
        # user-requested window would be clamped to.
        e = cache_end
        s = max(e - dt.timedelta(days=min(default_days, max_days)), cache_start)
        return s, e

    if start_param or end_param:
        try:
            s = dt.date.fromisoformat(start_param)
            e_incl = dt.date.fromisoformat(end_param)
        except (TypeError, ValueError):
            notes.append(f"couldn't parse start/end — showing the default {default_days}-day window")
            s, e = default_window()
        else:
            if s > e_incl:
                notes.append(f"start is after end — showing the default {default_days}-day window")
                s, e = default_window()
            else:
                e = e_incl + dt.timedelta(days=1)  # requested end is inclusive; window end is not
                span = (e - s).days
                if span > max_days:
                    notes.append(
                        f"requested {span}-day range exceeds the {max_days}-day max "
                        f"(a full comparison period needs the rest of the cache) — clamped to {max_days} days"
                    )
                    e = s + dt.timedelta(days=max_days)

                # Shift the whole window into the cache span rather than
                # clamping each end independently — clamping s and e
                # separately can invert the range (s > e, or an empty/
                # unrelated slice) when the request doesn't overlap the
                # cache at all, e.g. a range entirely before cache_start.
                if e > cache_end:
                    s -= e - cache_end
                    e = cache_end
                    notes.append(f"end clamped to {cache_end.isoformat()} — nothing cached after that")
                if s < cache_start:
                    e = min(e + (cache_start - s), cache_end)
                    s = cache_start
                    notes.append(f"start clamped to {cache_start.isoformat()} — nothing cached before that")
                if s >= e:
                    notes.append(f"requested range isn't cached — showing the default {default_days}-day window")
                    s, e = default_window()
    elif days_param is not None:
        try:
            n = int(days_param)
            if n <= 0:
                raise ValueError
        except (TypeError, ValueError):
            notes.append(f"invalid days value — showing the default {default_days}-day window")
            s, e = default_window()
        else:
            if n > max_days:
                notes.append(
                    f"{n}-day window exceeds the {max_days}-day max "
                    f"(a full comparison period needs the rest of the cache) — clamped to {max_days} days"
                )
                n = max_days
            e = cache_end
            s = e - dt.timedelta(days=n)
            if s < cache_start:
                notes.append(f"only {(e - cache_start).days} days are cached — showing what's available")
                s = cache_start
    else:
        s, e = default_window()

    return dict(start=s, end=e, notes=notes)


def _comparison_window(start: dt.date, end: dt.date,
                        cache_start: dt.date) -> tuple[dt.date, dt.date] | None:
    """The immediately preceding period of equal length, or None if the cache
    doesn't reach back far enough to cover it completely."""
    length = (end - start).days
    prev_start = start - dt.timedelta(days=length)
    if prev_start < cache_start:
        return None
    return prev_start, start


def _build_comparison(current: dict, previous: dict) -> dict:
    """Billed-dollar delta between two periods, total and per model. Billed
    (not the token-meter estimate) because that's what the rest of the page
    calls "the money" whenever cost_report is available."""
    cur_total, prev_total = current["total_usd"], previous["total_usd"]
    abs_delta = round(cur_total - prev_total, 2)
    pct_delta = round(100 * abs_delta / prev_total, 1) if prev_total else None
    direction = "up" if abs_delta > 0 else ("down" if abs_delta < 0 else "flat")

    cur_by_key = {m["key"]: m for m in current["by_model"]}
    prev_by_key = {m["key"]: m for m in previous["by_model"]}
    by_model = []
    for k in sorted(set(cur_by_key) | set(prev_by_key),
                     key=lambda k: -cur_by_key.get(k, {}).get("usd", 0.0)):
        c = cur_by_key.get(k, {}).get("usd", 0.0)
        p = prev_by_key.get(k, {}).get("usd", 0.0)
        name = cur_by_key.get(k, prev_by_key.get(k, {})).get("name", k)
        d = round(c - p, 2)
        by_model.append(dict(name=name, current=round(c, 2), previous=round(p, 2),
                              abs_delta=d, pct_delta=round(100 * d / p, 1) if p else None))

    return dict(available=True, current_total=round(cur_total, 2), previous_total=round(prev_total, 2),
                abs_delta=abs_delta, pct_delta=pct_delta, direction=direction, by_model=by_model)


def build_view(cache: dict, days_param: str | None = None,
                start_param: str | None = None, end_param: str | None = None) -> dict:
    """The per-request view: slice the cached raw records into a window,
    aggregate them, and compute the previous-period comparison. Pure CPU over
    already-fetched data — no network calls happen here."""
    max_days = cache["cache_days"] // 2
    w = resolve_window(cache["cache_start"], cache["cache_end"], cache["default_days"],
                        max_days, days_param, start_param, end_param)
    start, end, notes = w["start"], w["end"], list(w["notes"])

    usage = _aggregate_usage(_slice_by_day(cache["usage_buckets"], start, end))
    billed = _slice_billed(cache["cost_desc_buckets"], cache["cost_ws_buckets"],
                            cache["workspace_names"], start, end)
    recon = cost.reconcile(billed, usage["by_model"])

    prev_range = _comparison_window(start, end, cache["cache_start"])
    if prev_range is None:
        comparison = dict(
            available=False,
            reason="the previous period isn't fully cached yet — no comparison shown",
        )
    else:
        p_start, p_end = prev_range
        billed_prev = _slice_billed(cache["cost_desc_buckets"], cache["cost_ws_buckets"],
                                     cache["workspace_names"], p_start, p_end)
        comparison = _build_comparison(billed, billed_prev)
        comparison["previous_window"] = dict(
            start=p_start.isoformat(), end=(p_end - dt.timedelta(days=1)).isoformat()
        )

    by_key = usage["by_key"]
    by_day = usage["by_day"]
    days_sorted = usage["days_seen"]
    total = sum(v["usd"] for v in by_key.values())

    key_rows = []
    for kid, v in by_key.items():
        meta = cache["keymap"].get(kid, {})
        top_model = max(v["models"].items(), key=lambda x: x[1])[0] if v["models"] else "-"
        key_rows.append(dict(
            id=kid,
            name=meta.get("name", "(unattributed)"),
            status=meta.get("status", "-"),
            workspace_id=meta.get("workspace_id"),
            usd=round(v["usd"], 2),
            tokens=v["tokens"],
            top_model=top_model,
            ttype={k2: round(x, 2) for k2, x in usage["by_key_ttype"].get(kid, {}).items()},
        ))
    key_rows.sort(key=lambda r: -r["usd"])

    peak_day = max(by_day.items(), key=lambda x: x[1]) if by_day else ("-", 0.0)
    window_days = (end - start).days

    return dict(
        org=cache["org"],
        billed=billed,
        reconciliation=recon,
        unpriced_models=sorted(usage["unpriced"]),
        # Window length is CALENDAR days, not days-that-had-spend. They are equal
        # only while every day has traffic; an idle day would otherwise shrink the
        # label ("vs. previous 30 days" over a 35-day window) and inflate the
        # daily average by dividing by a smaller denominator.
        # max_days/default_days ride along so the renderer can build a window
        # picker without re-deriving the cache geometry.
        window=dict(start=start.isoformat(), end=(end - dt.timedelta(days=1)).isoformat(),
                    days=window_days, tz=cache["tz"],
                    max_days=max_days, default_days=cache["default_days"],
                    custom=bool(start_param or end_param)),
        notes=notes,
        comparison=comparison,
        generated_at=cache["generated_at"],
        total_usd=round(total, 2),
        avg_daily_usd=round(total / max(window_days, 1), 2),
        peak_day=[peak_day[0], round(peak_day[1], 2)],
        active_hours=cache["active_hours"],
        total_hours=cache["total_hours"],
        by_model=[
            dict(model=m, usd=round(u, 2), pct=round(100 * u / total, 1) if total else 0)
            for m, u in sorted(usage["by_model"].items(), key=lambda x: -x[1])
        ],
        by_day=[dict(day=d, usd=round(by_day[d], 2)) for d in days_sorted],
        keys=key_rows,
        key_day_series={
            kid: {d: round(usage["by_key_day"][kid].get(d, 0.0), 2) for d in days_sorted}
            for kid in by_key
        },
        hour_of_day=cache["hour_of_day"],
        day_of_week=cache["day_of_week"],
        hod_window=cache["hod_window"],
    )


# ---------------------------------------------------------------------------
# render (static HTML — no client JS needed for content)
# ---------------------------------------------------------------------------
def _usd(n: float, dp: int = 2) -> str:
    return "$" + f"{n:,.{dp}f}"


def _tok(n: float) -> str:
    n = float(n)
    if n >= 1e9:
        return f"{n/1e9:.2f}B"
    if n >= 1e6:
        return f"{n/1e6:.1f}M"
    if n >= 1e3:
        return f"{n/1e3:.0f}K"
    return str(int(n))


def _sm(m: str) -> str:
    import re
    return re.sub(r"-", " ", re.sub(r"-\d{8}$", "", m.replace("claude-", "")))


def _esc(s: str) -> str:
    return html.escape(str(s), quote=True)


def _cache_health(t: dict) -> tuple[str, str]:
    cw, cr = t.get("cache_write", 0), t.get("cache_read", 0)
    if cw < 1 and cr < 1:
        return "", "no cache"
    if cw > cr * 1.5 and cw >= 2:
        return "crit", (f"churn {cw/cr:.1f}×" if cr > 0 else "churn ∞×")
    if cw > cr * 1.2:
        return "warn", "watch"
    return "good", "healthy"


def _cadence(series: dict[str, float], total_days: int) -> tuple[str, str, str, str, tuple]:
    active = [(d, v) for d, v in series.items() if v > 0.05]
    vals = [v for _, v in active]
    tot = sum(vals) or 1
    peak = max(active, key=lambda x: x[1]) if active else ("-", 0.0)
    pshare = peak[1] / tot
    mean = tot / max(len(vals), 1)
    cv = (math.sqrt(sum((v - mean) ** 2 for v in vals) / max(len(vals), 1)) / mean) if mean else 0
    weekend = sum(
        v for d, v in series.items() if dt.date.fromisoformat(d).weekday() >= 5
    )
    wkshare = weekend / tot
    if pshare > 0.4:
        tag, cls, desc = "bursty", "bursty", "batch runs — quiet, then big spikes"
    elif len(active) >= max(int(total_days * 0.8), 1) and cv < 0.5:
        tag, cls, desc = "scheduled", "sched", "flat drip — looks like a fixed cron"
    elif len(active) >= max(int(total_days * 0.55), 1):
        tag, cls, desc = "steady", "steady", "near-daily activity"
    else:
        tag, cls, desc = "intermittent", "", "sporadic activity"
    wk = " · weekday-only" if wkshare < 0.05 else ""
    return tag, cls, desc, wk, peak


def render_html(d: dict, css: str) -> str:
    total = d["total_usd"] or 1
    days = d["window"]["days"]

    # Money comes from the invoice (cost_report) when we have it; the token
    # meter is only ever an estimate and is kept for per-key attribution.
    b = d.get("billed")
    recon = d.get("reconciliation")
    money = b["total_usd"] if b else d["total_usd"]
    money_src = "Anthropic invoice · cost_report" if b else "token meter × list price"
    dd = (b["by_day"] if b else d["by_day"]) or [dict(day="-", usd=0)]
    pk = max(dd, key=lambda x: x["usd"])
    peak = [pk["day"], pk["usd"]]
    avg = money / max(days, 1)

    # Dominant model follows billed dollars when available, else the estimate.
    if b and b["by_model"]:
        top_name = b["by_model"][0]["name"]
        top_pct = round(100 * b["by_model"][0]["usd"] / money, 1) if money else 0
    else:
        t = d["by_model"][0] if d["by_model"] else {"model": "-", "pct": 0}
        top_name, top_pct = _sm(t["model"]), t["pct"]

    kpi = [
        (f"Billed · {days}d", _usd(money), money_src),
        ("Average / day", _usd(avg), "≈ " + _usd(avg * 30, 0) + " / month"),
        ("Peak day", _usd(peak[1]), _esc(peak[0])),
        ("Dominant model", f"<small>{_esc(top_name)}</small>", f"{top_pct}% of all spend"),
        ("Active keys", str(len([k for k in d["keys"] if k["usd"] >= 0.05])), "attributed"),
    ]
    kpis = "".join(
        f'<div class="kpi"><div class="k">{_esc(k)}</div><div class="v">{v}</div><div class="c">{_esc(c)}</div></div>'
        for k, v, c in kpi
    )

    # daily chart — dd was picked above (billed when available, else estimate)
    W, H, pL, pR, pT, pB = 1020, 240, 44, 14, 16, 28
    iw, ih = W - pL - pR, H - pT - pB
    mx = max(x["usd"] for x in dd) or 1
    yTop = max(math.ceil(mx / 10) * 10, 10)
    X = lambda i: pL + (0 if len(dd) <= 1 else i / (len(dd) - 1) * iw)
    Y = lambda v: pT + ih - (v / yTop) * ih
    grid = ylab = ""
    g = 0
    while g <= yTop:
        yy = Y(g)
        grid += f'<line x1="{pL}" y1="{yy:.1f}" x2="{W-pR}" y2="{yy:.1f}" stroke="var(--grid)" stroke-width="1"/>'
        ylab += f'<text x="{pL-8}" y="{yy+3.5:.1f}" text-anchor="end" font-family="var(--mono)" font-size="10" fill="var(--ink-3)">${g}</text>'
        g += 10
    line = " ".join(f"{X(i):.1f},{Y(p['usd']):.1f}" for i, p in enumerate(dd))
    area = f"{pL},{Y(0):.1f} {line} {X(len(dd)-1):.1f},{Y(0):.1f}"
    spike = max(20, yTop * 0.6)
    dots = "".join(
        f'<circle cx="{X(i):.1f}" cy="{Y(p["usd"]):.1f}" r="3.6" fill="var(--crit)" stroke="var(--panel)" stroke-width="1.5"/>'
        for i, p in enumerate(dd) if p["usd"] >= spike
    )
    n = len(dd)
    ti = sorted(set([0, int(n * .28), int(n * .56), int(n * .83), n - 1]))
    xlab = "".join(
        f'<text x="{X(i):.1f}" y="{H-8}" text-anchor="middle" font-family="var(--mono)" font-size="10" fill="var(--ink-3)">{_esc(dd[i]["day"][5:])}</text>'
        for i in ti if 0 <= i < n
    )
    pidx = [i for i, p in enumerate(dd) if p["day"] == peak[0]]
    pk = (
        f'<text x="{X(pidx[0]):.1f}" y="{Y(dd[pidx[0]]["usd"])-9:.1f}" text-anchor="middle" font-family="var(--mono)" font-size="10.5" font-weight="600" fill="var(--crit)">{_usd(peak[1])}</text>'
        if pidx else ""
    )
    chart = (
        f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="Daily API spend">'
        f'<defs><linearGradient id="ag" x1="0" y1="0" x2="0" y2="1">'
        f'<stop offset="0" stop-color="var(--accent)" stop-opacity="0.28"/>'
        f'<stop offset="1" stop-color="var(--accent)" stop-opacity="0.02"/></linearGradient></defs>'
        f'{grid}{ylab}<polygon points="{area}" fill="url(#ag)"/>'
        f'<polyline points="{line}" fill="none" stroke="var(--accent)" stroke-width="2" stroke-linejoin="round" stroke-linecap="round"/>'
        f'{dots}{pk}{xlab}</svg>'
    )

    # key table
    rows = [k for k in d["keys"] if k["usd"] >= 0.05]
    kmax = max((k["usd"] for k in rows), default=1)
    keyrows = ""
    for i, r in enumerate(rows):
        cls, txt = _cache_health(r.get("ttype", {}))
        share = 100 * r["usd"] / total
        chip = (
            '<span class="chip"><span class="dot" style="color:var(--ink-3)"></span>no cache</span>'
            if txt == "no cache"
            else f'<span class="chip {cls}"><span class="dot"></span>{txt}</span>'
        )
        ws = (r["workspace_id"][:20] if r["workspace_id"] else "default workspace") + (
            " · archived" if r["status"] == "archived" else ""
        )
        keyrows += (
            f'<tr><td><div class="keyname"><span class="rank">{i+1}</span>{_esc(r["name"])}</div>'
            f'<div class="muted num" style="font-size:11px;padding-left:25px">{_esc(ws)}</div></td>'
            f'<td><span class="model-pill">{_esc(_sm(r["top_model"]))}</span></td>'
            f'<td class="r money">{_usd(r["usd"])}</td>'
            f'<td><div style="display:flex;align-items:center;gap:9px"><div class="bar" style="flex:1"><i style="width:{100*r["usd"]/kmax:.1f}%"></i></div>'
            f'<span class="num muted" style="font-size:11px;width:34px">{share:.1f}%</span></div></td>'
            f'<td class="r num muted">{_tok(r["tokens"])}</td><td>{chip}</td></tr>'
        )

    # model split — billed dollars when we have them, so this can't contradict
    # the reconciliation table above it.
    colors = ["var(--accent)", "#5b8def", "#48b0a0", "#b98cd6", "#d68c5b", "#8a909c"]
    if b and b["by_model"]:
        msrc = [dict(label=m["name"], usd=m["usd"],
                     pct=round(100 * m["usd"] / (b["total_usd"] or 1), 1))
                for m in b["by_model"]]
    else:
        msrc = [dict(label=_sm(m["model"]), usd=m["usd"], pct=m["pct"]) for m in d["by_model"]]
    mmax = max((m["usd"] for m in msrc), default=1) or 1
    models = "".join(
        f'<div class="mrow"><div class="mn">{_esc(m["label"])}</div>'
        f'<div class="mbar"><i style="width:{100*m["usd"]/mmax:.1f}%;background:{colors[i%len(colors)]}"></i></div>'
        f'<div class="mv">{_usd(m["usd"])} <small>{m["pct"]}%</small></div></div>'
        for i, m in enumerate(msrc)
    )

    # hour of day
    hmax = max((x["usd"] for x in d["hour_of_day"]), default=1) or 1
    peakH = max(d["hour_of_day"], key=lambda x: x["usd"])["hour"] if d["hour_of_day"] else -1
    hod = ""
    for x in d["hour_of_day"]:
        hp = 100 * x["usd"] / hmax
        lbl = f'{x["hour"]:02d}' if x["hour"] % 3 == 0 else ""
        cls = " peak" if x["hour"] == peakH else ""
        hod += (
            f'<div class="col{cls}" title="{x["hour"]:02d}:00 — {_usd(x["usd"])}">'
            f'<div class="stack"><i style="height:{hp:.1f}%"></i></div><b>{lbl}</b></div>'
        )
    # day of week
    dmax = max((x["usd"] for x in d["day_of_week"]), default=1) or 1
    dow = "".join(
        f'<div class="dwrow{" we" if x["dow"]>=5 else ""}"><span>{x["name"]}</span>'
        f'<div class="dbar"><i style="width:{100*x["usd"]/dmax:.1f}%"></i></div>'
        f'<span class="dv">{_usd(x["usd"])}</span></div>'
        for x in d["day_of_week"]
    )
    act_pct = round(100 * d["active_hours"] / d["total_hours"]) if d["total_hours"] else 0
    pat_note = (
        f'busiest {peakH:02d}:00 {d["window"]["tz"].split("/")[-1]} · '
        f'{d["active_hours"]} of {d["total_hours"]} hours had spend ({act_pct}%)'
    )

    # cadence
    cad = ""
    for k in [k for k in d["keys"] if k["usd"] >= 1]:
        tag, cls, desc, wk, peak_c = _cadence(d["key_day_series"].get(k["id"], {}), days)
        active_days = len([v for v in d["key_day_series"].get(k["id"], {}).values() if v > 0.05])
        cad += (
            f'<div class="cad"><div class="cn">{_esc(k["name"])}<span class="tag {cls}">{tag}</span></div>'
            f'<div class="cm">{_usd(k["usd"])} · {active_days}/{days} active days{wk}<br>{desc}<br>'
            f'peak {_usd(peak_c[1])} on {_esc(peak_c[0][5:])}</div></div>'
        )

    churn_keys = [k["name"] for k in d["keys"] if _cache_health(k.get("ttype", {}))[0] == "crit"]
    churn_txt = ", ".join(f'<span class="num">{_esc(n)}</span>' for n in churn_keys[:5]) or "none"

    # --- billed vs estimated -------------------------------------------------
    recon_section = ""
    if recon and recon["rows"]:
        rr = ""
        for r in recon["rows"]:
            cls = "crit" if abs(r["diff"]) >= 5 else ("warn" if abs(r["diff"]) >= 1 else "good")
            sign = "over" if r["diff"] > 0 else ("under" if r["diff"] < 0 else "match")
            rr += (
                f'<tr><td><span class="model-pill">{_esc(r["name"])}</span></td>'
                f'<td class="r money">{_usd(r["billed"])}</td>'
                f'<td class="r num muted">{_usd(r["computed"])}</td>'
                f'<td class="r num">{_usd(r["diff"])}</td>'
                f'<td><span class="chip {cls}"><span class="dot"></span>{sign}</span></td></tr>'
            )
        pct = recon["pct"]
        direction = "above" if recon["diff"] > 0 else "below"
        recon_section = f'''
  <section><div class="sec-head"><h3>Billed vs. estimated</h3>
      <div class="note">invoice is the money · token meter is the attribution</div></div>
    <div class="card panel-pad" style="margin-bottom:14px">
      <p style="margin:0">You were billed <span class="hit">{_usd(recon["total_billed"])}</span>.
      Tokens × list price estimates <span class="num">{_usd(recon["total_computed"])}</span> —
      <span class="num">{_usd(abs(recon["diff"]))}</span> ({abs(pct)}%) {direction}.
      A model that reconciles to the cent is priced correctly here. A model that does not
      is being billed at something other than list — a promotion, or a price the table has
      wrong. Per-key figures below are estimates; the invoice cannot attribute per key.</p>
    </div>
    <div class="card tbl-wrap"><table>
      <thead><tr><th>Model</th><th class="r">Billed</th><th class="r">Estimated</th>
        <th class="r">Difference</th><th>&nbsp;</th></tr></thead>
      <tbody>{rr}</tbody></table></div>
  </section>'''

    # --- where the money went, by workspace ---------------------------------
    ws_section = ""
    if b and b.get("by_workspace"):
        wmax = max((w["usd"] for w in b["by_workspace"]), default=1) or 1
        rows_ws = "".join(
            f'<div class="mrow"><div class="mn">{_esc(w["name"])}</div>'
            f'<div class="mbar"><i style="width:{100*w["usd"]/wmax:.1f}%"></i></div>'
            f'<div class="mv">{_usd(w["usd"])} <small>{100*w["usd"]/(b["total_usd"] or 1):.1f}%</small></div></div>'
            for w in b["by_workspace"]
        )
        extras = []
        if b.get("long_context_usd"):
            extras.append(f'{_usd(b["long_context_usd"])} of this ran on 1M context, billed '
                          f'as its own line items but at the same rate as standard context')
        for nt in b.get("non_token", []):
            extras.append(f'{_usd(nt["usd"])} is <span class="num">{_esc(nt["desc"])}</span>, '
                          f'a charge with no tokens behind it')
        note = ("<p style='margin:14px 0 0'>" + " · ".join(extras) + ".</p>") if extras else ""
        ws_section = f'''
  <section><div class="sec-head"><h3>Billed by workspace</h3>
      <div class="note">real dollars, not estimates</div></div>
    <div class="card msplit">{rows_ws}</div>{note}
  </section>'''

    # Window picker. Plain links, no JS: each one is just ?days=N, which is the
    # same contract /api/data takes. Offered windows are capped at max_days
    # because anything longer has no complete period to compare against.
    win = d["window"]
    wmax, wdefault = win.get("max_days", 45), win.get("default_days", 35)
    offered = sorted({7, 14, 30, wdefault, wmax})
    picker = "".join(
        (f'<span class="chip good"><span class="dot"></span>{n}d</span>'
         if (not win.get("custom") and n == win["days"])
         else f'<a class="chip" href="?days={n}">{n}d</a>')
        for n in offered if n <= wmax
    )
    if win.get("custom"):
        picker += (f'<span class="chip good"><span class="dot"></span>'
                   f'{_esc(win["start"])} → {_esc(win["end"])}</span>')
    window_picker = f'<div class="picker">{picker}</div>'

    org = _esc(d["org"]) if d.get("org") else ""
    title_org = f" — {org}" if org else ""
    subtitle_org = f"{org} · " if org else ""

    # A model with no list price falls back to the top tier — say so on the page,
    # because every number below it is an estimate until the price table is updated.
    unpriced = d.get("unpriced_models") or []
    unpriced_note = (
        '<div class="card panel-pad" style="border-color:var(--crit);margin-bottom:18px">'
        '<div class="eyebrow" style="color:var(--crit)">Unpriced models — totals are estimates</div>'
        f'<p style="margin:6px 0 0">No list price for '
        f'{", ".join(f"<span class=num>{_esc(m)}</span>" for m in unpriced)}. '
        'Their spend is charged at the highest tier as a placeholder, so the '
        'total is an over-estimate rather than an under-estimate. '
        'Add them to <span class="num">PRICES</span> in <span class="num">render.py</span> '
        'to make these numbers exact.</p></div>'
        if unpriced else ""
    )

    # A requested window that got clamped or fell back must say so — a silently
    # truncated window renders a confidently wrong number, worse than no number.
    notes = d.get("notes") or []
    notes_section = (
        '<div class="card panel-pad" style="border-color:var(--warn);margin-bottom:18px">'
        '<div class="eyebrow" style="color:var(--warn)">Window adjusted</div>'
        f'<p style="margin:6px 0 0">{" · ".join(_esc(n) for n in notes)}</p></div>'
        if notes else ""
    )

    # vs. previous period — placed right under the KPIs so a reader sees the
    # delta before anything else. Never printed if the prior period isn't
    # fully cached: a partial-vs-full comparison is worse than none.
    cmp = d.get("comparison")
    comparison_section = ""
    if cmp and cmp.get("available"):
        arrow = "▲" if cmp["direction"] == "up" else ("▼" if cmp["direction"] == "down" else "→")
        cls = "warn" if cmp["direction"] == "up" else ("good" if cmp["direction"] == "down" else "")
        pct_txt = f'{abs(cmp["pct_delta"])}%' if cmp["pct_delta"] is not None else "n/a"
        pw = cmp.get("previous_window", {})
        cmp_rows = "".join(
            f'<div class="mrow"><div class="mn">{_esc(m["name"])}</div>'
            f'<div class="mv">{_usd(m["current"])} <small>vs {_usd(m["previous"])} '
            f'({"+" if m["abs_delta"] >= 0 else "−"}{_usd(abs(m["abs_delta"]))})</small></div></div>'
            for m in cmp["by_model"]
        )
        comparison_section = f'''
  <section><div class="sec-head"><h3>vs. previous {days} days</h3>
      <div class="note">{_esc(pw.get("start", ""))} → {_esc(pw.get("end", ""))}</div></div>
    <div class="card panel-pad" style="margin-bottom:14px">
      <p style="margin:0">Billed <span class="hit">{_usd(cmp["current_total"])}</span> vs
      <span class="num">{_usd(cmp["previous_total"])}</span> the period before —
      <span class="chip {cls}"><span class="dot"></span>{arrow} {_usd(abs(cmp["abs_delta"]))} ({pct_txt})</span></p>
    </div>
    <div class="card msplit">{cmp_rows}</div>
  </section>'''
    elif cmp and not cmp.get("available"):
        comparison_section = f'''
  <section><div class="sec-head"><h3>vs. previous {days} days</h3></div>
    <div class="card panel-pad"><p class="muted" style="margin:0">{_esc(cmp.get("reason", ""))}</p></div>
  </section>'''

    hod_window = d.get("hod_window")
    hod_label = (
        f'Hour of day · {_esc(d["window"]["tz"])} · pinned to the last 7 days '
        f'({_esc(hod_window["start"])} → {_esc(hod_window["end"])}), not the {days}-day window above'
        if hod_window else f'Hour of day · {_esc(d["window"]["tz"])}'
    )
    dow_label = "Day of week · last 7 days" if hod_window else "Day of week"

    return f'''<title>Claude API — Cost &amp; Usage{title_org}</title>
<style>
{css}
</style>
<div class="wrap">
  <header>
    <div class="brand"><div class="mark">◆</div>
      <div><h1>Claude API — Cost &amp; Usage</h1>
        <div class="sub num">{subtitle_org}{_esc(d["window"]["start"])} → {_esc(d["window"]["end"])} · updated {_esc(d["generated_at"])}</div></div></div>
    {window_picker}
  </header>

  {notes_section}
  {unpriced_note}
  <div class="verdict">
    <div class="eyebrow">Summary</div>
    <h2>Anthropic billed you <span class="hit">{_usd(money)}</span> over {days} days — <span class="hit">{_usd(avg)}/day</span>, led by <span class="hit">{_esc(top_name)}&nbsp;({top_pct}%)</span>.</h2>
    <p>{"Dollars come from the Admin cost report — this is the invoice, not an estimate." if b else "Dollars are computed from the Admin token meter × published list price."} Prepaid-credit exhaustion (the “API access turned off” emails) is driven by total fleet burn, not any single key — keep a credit buffer above ~{_usd(avg*30,0)}/month.</p>
    <div class="tags">
      <span class="chip warn"><span class="dot"></span>{len(churn_keys)} keys show prompt-cache churn</span>
      <span class="chip good"><span class="dot"></span>{len([k for k in d["keys"] if k["usd"]>=0.05])} active keys · no single key dominates</span>
    </div>
  </div>

  <div class="kpis">{kpis}</div>

{comparison_section}

  <section><div class="sec-head"><h3>Daily spend</h3><div class="note">peak {_usd(peak[1])} on {_esc(peak[0])}</div></div>
    <div class="card chart-card"><div class="chart-wrap">{chart}</div>
      <div class="legend"><span><span class="swatch" style="background:var(--accent)"></span>{"Billed daily USD" if b else "Estimated daily USD"}</span>
        <span><span class="swatch" style="background:var(--crit)"></span>Spike → likely credit exhaustion</span></div></div>
  </section>

{recon_section}
{ws_section}

  <section><div class="sec-head"><h3>Spend by API key</h3><div class="note">estimated — cost_report cannot attribute per key</div></div>
    <div class="card tbl-wrap"><table>
      <thead><tr><th>Key</th><th>Primary model</th><th class="r">Real USD</th><th>Share</th><th class="r">Tokens</th><th>Cache health</th></tr></thead>
      <tbody>{keyrows}</tbody></table></div>
  </section>

  <section><div class="sec-head"><h3>Spend by model</h3><div class="note">{_esc(top_name)} is the cost center</div></div>
    <div class="card msplit">{models}</div>
  </section>

  <section><div class="sec-head"><h3>When the spend happens</h3><div class="note">{_esc(pat_note)}</div></div>
    <div class="grid2">
      <div class="card panel-pad"><div class="eyebrow">{hod_label}</div><div class="hod">{hod}</div></div>
      <div class="card panel-pad"><div class="eyebrow">{dow_label}</div><div class="dow">{dow}</div></div>
    </div>
    <div class="card panel-pad" style="margin-top:18px">
      <div class="eyebrow">Cadence by key — steady drip vs. bursty batch</div>
      <div class="cadence">{cad}</div></div>
  </section>

  <footer>
    <span>Source: Anthropic Admin API · {"cost_report for dollars, usage_report/messages for per-key attribution" if b else "usage_report/messages token meter · dollars = tokens × list price"}</span>
    <span>{_usd(money)} · {days} days · updated {_esc(d["generated_at"])}</span>
  </footer>
</div>'''
