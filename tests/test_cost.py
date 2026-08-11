"""Offline tests for cost_report parsing and reconciliation — no network."""
from dashboard.cost import aggregate, norm_model, parse_description, reconcile


# --- description parsing -----------------------------------------------------
# cost_report has no group_by=model. Model, token type, and context tier are all
# encoded in the description string, so this parser is load-bearing.

def test_parses_plain_token_line():
    p = parse_description("Claude Opus 5 Usage - Output Tokens")
    assert p == dict(model="Opus 5", key="opus5", ttype="output", long_context=False)


def test_parses_cache_write_and_hit():
    assert parse_description("Claude Haiku 4.5 Usage - Input Tokens, Cache Write")["ttype"] == "cache_write"
    assert parse_description("Claude Haiku 4.5 Usage - Input Tokens, Cache Hit")["ttype"] == "cache_read"


def test_parses_long_context_tier():
    p = parse_description("Claude Opus 5 Usage - Input Tokens, Cache Write - 1M Context")
    assert p["long_context"] is True
    assert p["model"] == "Opus 5"
    assert p["ttype"] == "cache_write"


def test_non_model_line_returns_none():
    """'Session Usage' is real spend with no model — it must not parse into a
    bogus model, and callers must keep it rather than drop it."""
    assert parse_description("Session Usage") is None


# --- model name matching -----------------------------------------------------

def test_api_ids_and_billing_names_collapse_to_the_same_key():
    assert norm_model("claude-opus-5") == norm_model("Opus 5")
    assert norm_model("claude-haiku-4-5-20251001") == norm_model("Haiku 4.5")
    assert norm_model("claude-sonnet-4-6") == norm_model("Sonnet 4.6")
    assert norm_model("claude-fable-5") == norm_model("Fable 5")


def test_distinct_models_do_not_collide():
    keys = {norm_model(m) for m in
            ("claude-opus-5", "claude-opus-4-8", "claude-sonnet-5", "claude-haiku-4-5")}
    assert len(keys) == 4


# --- aggregation -------------------------------------------------------------

BUCKETS = [{
    "starting_at": "2026-08-01T00:00:00Z",
    "results": [
        # amounts are CENTS
        {"amount": "10000", "description": "Claude Opus 5 Usage - Output Tokens", "workspace_id": "ws1"},
        {"amount": "5000", "description": "Claude Opus 5 Usage - Input Tokens - 1M Context", "workspace_id": "ws1"},
        {"amount": "2500", "description": "Claude Haiku 4.5 Usage - Input Tokens", "workspace_id": None},
        {"amount": "62", "description": "Session Usage", "workspace_id": None},
    ],
}]


def test_amounts_are_converted_from_cents():
    a = aggregate(BUCKETS, {"ws1": "AeonHQ"})
    assert a["total_usd"] == 175.62  # 17562 cents


def test_long_context_is_tracked_separately():
    a = aggregate(BUCKETS, {})
    assert a["long_context_usd"] == 50.0
    opus = next(m for m in a["by_model"] if m["key"] == "opus5")
    assert opus["usd"] == 150.0 and opus["long_context_usd"] == 50.0


def test_non_token_lines_are_kept_not_dropped():
    a = aggregate(BUCKETS, {})
    assert a["non_token"] == [{"desc": "Session Usage", "usd": 0.62}]
    # and they still count toward the total
    assert a["total_usd"] == sum(m["usd"] for m in a["by_model"]) + 0.62


def test_workspace_ids_resolve_to_names():
    a = aggregate(BUCKETS, {"ws1": "AeonHQ"})
    names = {w["name"] for w in a["by_workspace"]}
    assert names == {"AeonHQ", "default workspace"}


# --- reconciliation ----------------------------------------------------------

def test_reconcile_matches_billing_names_to_api_ids():
    billed = aggregate(BUCKETS, {})
    r = reconcile(billed, {"claude-opus-5": 160.0, "claude-haiku-4-5-20251001": 25.0})
    by_name = {row["name"]: row for row in r["rows"]}
    assert by_name["Opus 5"]["billed"] == 150.0
    assert by_name["Opus 5"]["computed"] == 160.0
    assert by_name["Opus 5"]["diff"] == 10.0     # estimate over-counts
    assert by_name["Haiku 4.5"]["diff"] == 0.0   # exact match


def test_reconcile_surfaces_a_model_the_invoice_never_billed():
    """A model in the token meter with no billing line must still appear —
    silently dropping it would hide an unbilled or mis-mapped model."""
    billed = aggregate(BUCKETS, {})
    r = reconcile(billed, {"claude-sonnet-5": 12.0})
    row = next(x for x in r["rows"] if "sonnet" in x["name"].lower())
    assert row["billed"] == 0.0 and row["computed"] == 12.0


def test_reconcile_totals_and_percentage():
    billed = aggregate(BUCKETS, {})
    r = reconcile(billed, {"claude-opus-5": 165.0, "claude-haiku-4-5-20251001": 25.0})
    assert r["total_billed"] == 175.0    # model lines only; Session Usage has no model
    assert r["total_computed"] == 190.0
    assert r["diff"] == 15.0
    assert r["pct"] == 8.6


def test_diff_never_renders_as_negative_zero():
    billed = aggregate(BUCKETS, {})
    r = reconcile(billed, {"claude-opus-5": 150.0})
    row = next(x for x in r["rows"] if x["name"] == "Opus 5")
    assert row["diff"] == 0.0
    assert not str(row["diff"]).startswith("-")
