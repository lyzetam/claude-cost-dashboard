# Claude API Cost Dashboard

A small, self-hostable dashboard for your **Anthropic (Claude) API** spend — broken down by
API key, model, day, hour-of-day, and per-key cadence. It reads the Anthropic **Admin API** and
renders a single static HTML page, auto-refreshed in the background.

![status](https://img.shields.io/badge/status-stable-brightgreen) ![license](https://img.shields.io/badge/license-MIT-blue)

## Why

The Anthropic Admin **Cost Report** API returns its `amount` field in **cents**, which is easy to
misread as dollars (a 100× overstatement). This tool sidesteps that entirely: it computes real
dollars from the **`usage_report/messages` token meter × published list price**, which is the
authoritative source. You get an accurate, at-a-glance view of where your Claude spend actually goes.

## Features

- **Real dollar spend** per API key, with prompt-cache-churn flags (keys that pay cache-write
  premiums but rarely read the cache back).
- Spend **by model**, a **daily trend** chart, **hour-of-day** and **day-of-week** patterns.
- A **cadence** tag per key (steady / bursty / scheduled / intermittent).
- Rolling window (default last 35 days), background refresh (default every 6h).
- Fully **static HTML** output — no client-side JS needed to render the data. Light/dark aware.
- The admin key never reaches the browser; it stays in the server process.

## Endpoints

| Route | Purpose |
|---|---|
| `GET /` | the dashboard (HTML) |
| `GET /api/data` | the computed data (JSON) |
| `GET /healthz` | liveness (always 200) |
| `GET /readyz` | readiness (200 once the first fetch completes, else 503) |

## Requirements

An **Anthropic Admin API key** (`sk-ant-admin…`) — created by an org admin in the
[Anthropic Console](https://console.anthropic.com/) under **Organization → Admin keys**. This is
distinct from a normal API key; it can read org-wide usage but cannot send model requests.

## Quick start

### Docker

```bash
docker run --rm -p 8080:8080 \
  -e ANTHROPIC_ADMIN_KEY=sk-ant-admin-... \
  ghcr-or-dockerhub/claude-cost-dashboard:latest   # see image name below
# open http://localhost:8080
```

Image: **`lzetam/claude-cost-dashboard:latest`** on Docker Hub.

### docker-compose

```bash
cp .env.example .env      # put your ANTHROPIC_ADMIN_KEY in it
docker compose up
```

### Kubernetes

Generic manifests are in [`deploy/`](deploy/). Provide the admin key however you manage secrets
(a plain `Secret`, External Secrets, Sealed Secrets, SOPS, …) — see `deploy/secret.example.yaml`.

```bash
# edit deploy/ingress.yaml host + provide the secret, then:
kubectl apply -k deploy/
```

## Configuration (env)

| Variable | Default | Meaning |
|---|---|---|
| `ANTHROPIC_ADMIN_KEY` | — (required) | Anthropic org **admin** key (`sk-ant-admin…`) |
| `WINDOW_DAYS` | `35` | rolling window length in days |
| `LOCAL_TZ` | `America/Chicago` | timezone for hour-of-day / day-of-week |
| `REFRESH_SECONDS` | `21600` | background refresh interval (6h) |
| `ORG_NAME` | _(empty)_ | optional label shown in the header |
| `LOG_LEVEL` | `INFO` | Python log level |

## How it works

```
Admin API (usage_report/messages, grouped by api_key_id + model, daily & hourly)
        │  tokens × list price  →  real USD
        ▼
render.py  →  static HTML  ──cached──►  FastAPI (app.py)  ──►  GET /
        ▲                                    │
        └──────── background refresh loop ◄──┘  (every REFRESH_SECONDS)
```

- `src/dashboard/render.py` — fetch + compute + render (no web framework; unit-tested).
- `src/dashboard/app.py` — FastAPI service: background refresh + in-memory cache + health probes.

Prices are hard-coded from Anthropic's public list prices (see `PRICES` in `render.py`); update
them there if Anthropic changes pricing or you add models.

## Local development

```bash
python3 -m venv .venv && ./.venv/bin/pip install -r requirements.txt
export ANTHROPIC_ADMIN_KEY=sk-ant-admin-...
PYTHONPATH=src ./.venv/bin/uvicorn dashboard.app:app --port 8080
PYTHONPATH=src ./.venv/bin/python -m pytest tests/ -q     # offline tests (no network)
```

## Security notes

- The admin key is read from the environment and used only server-side; it is **never** embedded
  in the rendered HTML or the JSON endpoint.
- The dashboard exposes spend figures and API key **names** (not the keys themselves). Put it
  behind auth or on a trusted network if that's sensitive to you.
- The pod/container only needs outbound HTTPS to `api.anthropic.com`.

## License

MIT — see [LICENSE](LICENSE).
