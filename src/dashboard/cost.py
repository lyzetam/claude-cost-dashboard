"""Anthropic's *billed* dollars, from the Admin `cost_report` endpoint.

The token meter (`usage_report/messages`) can only ever produce an estimate:
it knows tokens, not what you were charged. Two things live in the invoice and
nowhere else —

  * promotional pricing (Claude Sonnet 5 introductory rates run through
    2026-08-31, billing at roughly two thirds of list),
  * non-token line items (e.g. "Session Usage").

Measured 2026-08-11 over 35 days: every model reconciles to the cent except
Sonnet 5, where the introductory discount opens a $30.92 gap. 1M-context usage
is broken out as its own line items but bills at the same rate as standard
context on current models — the exact per-model match is what proves it.

So `cost_report` is the money and `usage_report` is the attribution. Showing
both, side by side, is what makes a divergence visible instead of silent.

Two facts about the endpoint that are easy to get wrong:
  * `amount` is denominated in **cents**, not dollars.
  * It groups only by `description` and `workspace_id` — there is no
    `group_by=model` and no per-API-key breakdown. Model, token type, and
    context tier are all encoded inside the `description` string.
"""
from __future__ import annotations

import re

# "Claude Opus 5 Usage - Input Tokens, Cache Write - 1M Context"
#          ^model              ^token type            ^context tier
_DESC = re.compile(r"^Claude (?P<model>.+?) Usage - (?P<ttype>.+?)(?: - (?P<ctx>1M Context))?$")

# cost_report's token-type wording -> the vocabulary the rest of the app uses.
_TTYPE = {
    "Input Tokens": "input",
    "Output Tokens": "output",
    "Input Tokens, Cache Write": "cache_write",
    "Input Tokens, Cache Hit": "cache_read",
}

CENTS = 100.0


def norm_model(name: str) -> str:
    """Canonical key that matches an API model id to a billing display name.

    `claude-haiku-4-5-20251001` and `Haiku 4.5` both collapse to `haiku45`,
    which is what lets billed and computed figures line up per model.
    """
    s = re.sub(r"-\d{8}$", "", (name or "").strip().lower())
    s = s.replace("claude", "")
    return re.sub(r"[^a-z0-9]", "", s)


def parse_description(desc: str) -> dict | None:
    """Split a cost_report description into model / token type / context tier.

    Returns None for lines that aren't per-model token usage — "Session Usage"
    is real spend but has no model, and must not be dropped on the floor.
    """
    m = _DESC.match(desc or "")
    if not m:
        return None
    return dict(
        model=m.group("model"),
        key=norm_model(m.group("model")),
        ttype=_TTYPE.get(m.group("ttype"), m.group("ttype")),
        long_context=m.group("ctx") is not None,
    )


def aggregate(buckets: list[dict], workspace_names: dict[str, str]) -> dict:
    """Fold cost_report buckets into the shape the renderer wants.

    `buckets` is the concatenated `data` array across however many chunked
    requests it took to cover the window. Amounts arrive in cents.
    """
    by_day: dict[str, float] = {}
    by_model: dict[str, dict] = {}
    by_ttype: dict[str, float] = {}
    by_workspace: dict[str, float] = {}
    non_token: dict[str, float] = {}
    long_context = 0.0
    total = 0.0

    for b in buckets:
        day = b["starting_at"][:10]
        by_day.setdefault(day, 0.0)
        for r in b.get("results", []):
            usd = float(r["amount"]) / CENTS
            total += usd
            by_day[day] += usd

            ws = r.get("workspace_id")
            if ws is not None or "workspace_id" in r:
                label = workspace_names.get(ws, "default workspace") if ws else "default workspace"
                by_workspace[label] = by_workspace.get(label, 0.0) + usd

            parsed = parse_description(r.get("description") or "")
            if parsed is None:
                desc = (r.get("description") or "").strip()
                if desc:
                    non_token[desc] = non_token.get(desc, 0.0) + usd
                continue

            m = by_model.setdefault(
                parsed["key"], dict(name=parsed["model"], usd=0.0, long_context_usd=0.0)
            )
            m["usd"] += usd
            by_ttype[parsed["ttype"]] = by_ttype.get(parsed["ttype"], 0.0) + usd
            if parsed["long_context"]:
                long_context += usd
                m["long_context_usd"] += usd

    return dict(
        total_usd=round(total, 2),
        by_day=[dict(day=d, usd=round(by_day[d], 2)) for d in sorted(by_day)],
        by_model=[
            dict(key=k, name=v["name"], usd=round(v["usd"], 2),
                 long_context_usd=round(v["long_context_usd"], 2))
            for k, v in sorted(by_model.items(), key=lambda x: -x[1]["usd"])
        ],
        by_token_type={k: round(v, 2) for k, v in by_ttype.items()},
        by_workspace=[
            dict(name=k, usd=round(v, 2))
            for k, v in sorted(by_workspace.items(), key=lambda x: -x[1])
        ],
        long_context_usd=round(long_context, 2),
        non_token=[dict(desc=k, usd=round(v, 2))
                   for k, v in sorted(non_token.items(), key=lambda x: -x[1])],
    )


def reconcile(billed: dict, computed_by_model: dict[str, float]) -> dict:
    """Line up billed dollars against the token-meter estimate, per model.

    `computed_by_model` is keyed by raw API model id; both sides are collapsed
    with norm_model so `claude-opus-5` meets `Opus 5`.
    """
    comp: dict[str, float] = {}
    names: dict[str, str] = {}
    for model_id, usd in computed_by_model.items():
        k = norm_model(model_id)
        comp[k] = comp.get(k, 0.0) + usd
        names.setdefault(k, model_id)

    def _d(x: float) -> float:
        # Keep a rounding artifact from rendering as "-0.00".
        r = round(x, 2)
        return 0.0 if abs(r) < 0.005 else r

    rows = []
    for m in billed["by_model"]:
        k = m["key"]
        c = comp.pop(k, 0.0)
        rows.append(dict(name=m["name"], billed=m["usd"], computed=round(c, 2),
                         diff=_d(c - m["usd"])))
    # Models the meter saw but the invoice didn't (and vice versa) must still show.
    for k, c in comp.items():
        rows.append(dict(name=names[k], billed=0.0, computed=round(c, 2),
                         diff=round(c, 2)))

    rows.sort(key=lambda r: -max(r["billed"], r["computed"]))
    tb = round(sum(r["billed"] for r in rows), 2)
    tc = round(sum(r["computed"] for r in rows), 2)
    return dict(
        rows=rows,
        total_billed=tb,
        total_computed=tc,
        diff=round(tc - tb, 2),
        pct=round(100 * (tc - tb) / tb, 1) if tb else 0.0,
    )
