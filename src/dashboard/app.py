"""FastAPI service: serves the Claude API cost dashboard, refreshed in the background.

Health model:
  GET /healthz  -> 200 always (liveness)
  GET /readyz   -> 200 once a dashboard has been rendered, else 503 (readiness)
  GET /         -> the dashboard HTML (or a warming page before first render)
  GET /api/data -> the computed JSON (for scripting)
"""
from __future__ import annotations

import asyncio
import datetime as dt
import logging
import os
from importlib import resources

from fastapi import FastAPI, Response
from fastapi.responses import HTMLResponse, JSONResponse, PlainTextResponse

from .render import AdminClient, Config, ConfigError, render_html

log = logging.getLogger("dashboard")
logging.basicConfig(level=os.environ.get("LOG_LEVEL", "INFO"),
                    format="%(asctime)s %(levelname)s %(name)s %(message)s")

REFRESH_SECONDS = int(os.environ.get("REFRESH_SECONDS", str(6 * 3600)))
RETRY_SECONDS = int(os.environ.get("RETRY_SECONDS", "300"))
# How long a stale last-good page is tolerated before /readyz fails and lets
# Kubernetes restart a wedged pod. Independent of /healthz, which stays a pure
# liveness check — we don't want an Anthropic outage to restart-loop the pod.
STALE_AFTER_SECONDS = int(os.environ.get("STALE_AFTER_SECONDS", str(3 * REFRESH_SECONDS)))

CSS = resources.files("dashboard").joinpath("style.css").read_text(encoding="utf-8")


class State:
    html: str | None = None
    data: dict | None = None
    generated_at: dt.datetime | None = None
    last_error: str | None = None


state = State()
app = FastAPI(title="Claude API Cost Dashboard", docs_url=None, redoc_url=None)


def _refresh_once() -> None:
    """Blocking: fetch + compute + render. Runs in a worker thread."""
    cfg = Config.from_env()
    client = AdminClient(cfg)
    try:
        data = client.gather()
        html = render_html(data, CSS)
    finally:
        client.close()
    state.data = data
    state.html = html
    state.generated_at = dt.datetime.now(dt.timezone.utc)
    state.last_error = None
    log.info("refreshed: total=$%.2f over %d days across %d keys",
             data["total_usd"], data["window"]["days"], len(data["keys"]))
    if data.get("unpriced_models"):
        log.warning("no list price for %s — their spend is a placeholder estimate; "
                    "add them to PRICES in render.py",
                    ", ".join(data["unpriced_models"]))


async def _refresh_loop() -> None:
    while True:
        try:
            await asyncio.to_thread(_refresh_once)
            await asyncio.sleep(REFRESH_SECONDS)
        except ConfigError as e:
            state.last_error = str(e)
            log.error("config error: %s", e)
            await asyncio.sleep(RETRY_SECONDS)
        except Exception as e:  # keep serving last-good; retry sooner
            state.last_error = f"{type(e).__name__}: {e}"
            log.exception("refresh failed")
            await asyncio.sleep(RETRY_SECONDS)


@app.on_event("startup")
async def _startup() -> None:
    asyncio.create_task(_refresh_loop())


@app.get("/healthz", response_class=PlainTextResponse)
async def healthz() -> str:
    return "ok"


def _staleness_seconds() -> float | None:
    """Age of the last successful refresh, or None before the first one."""
    if state.generated_at is None:
        return None
    return (dt.datetime.now(dt.timezone.utc) - state.generated_at).total_seconds()


@app.get("/readyz")
async def readyz() -> Response:
    age = _staleness_seconds()
    if age is None:
        body = state.last_error or "warming up"
        return PlainTextResponse(body, status_code=503)
    if age > STALE_AFTER_SECONDS:
        body = (f"stale: last successful refresh was {age:.0f}s ago "
                 f"(limit {STALE_AFTER_SECONDS}s); last error: {state.last_error or 'none'}")
        return PlainTextResponse(body, status_code=503)
    return PlainTextResponse("ready")


@app.get("/api/data")
async def api_data() -> Response:
    if state.data is None:
        return JSONResponse({"error": state.last_error or "warming up"}, status_code=503)
    return JSONResponse(state.data)


_WARMING = (
    "<title>Warming up</title>"
    "<meta http-equiv=refresh content=5>"
    "<body style='font:15px ui-sans-serif,system-ui;max-width:40ch;margin:15vh auto;"
    "color:#5a616e;text-align:center'>"
    "<h2 style='color:#191c22'>Building the dashboard…</h2>"
    "<p>Fetching usage from the Anthropic Admin API. This page refreshes automatically.</p>"
    "{err}</body>"
)


_STALE_BANNER = (
    "<div style='background:#d23f3f;color:#fff;padding:10px 16px;text-align:center;"
    "font:14px ui-sans-serif,system-ui'>Data is stale — last successful refresh was "
    "{age:.0f}s ago (limit {limit}s). Showing the last-good page.</div>"
)


@app.get("/", response_class=HTMLResponse)
async def index() -> HTMLResponse:
    if state.html is not None:
        age = _staleness_seconds()
        banner = (
            _STALE_BANNER.format(age=age, limit=STALE_AFTER_SECONDS)
            if age is not None and age > STALE_AFTER_SECONDS
            else ""
        )
        return HTMLResponse(banner + state.html)
    err = f"<p style='color:#d23f3f'>{state.last_error}</p>" if state.last_error else ""
    return HTMLResponse(_WARMING.format(err=err), status_code=503)
