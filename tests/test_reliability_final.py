"""Regression tests for LCL-FINAL: the stabilization pass after 001/002.

Covers the defects reproduced in the final audit: ledger entries whose
values contradict the published prices passing verification, stale prices
rendered without a stale mark on the badges, the calculator and the home
price table, a source feed emptying against an established baseline, a
source's models disappearing from the catalog without any signal, a
committed snapshot whose Pages deploy never happened and was never
reconciled, the sync status record missing from the published site and
API, and a dead legacy-schema fallback in the LiteLLM normalizer.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from llmcostledger import cli, sdk, site_builder
from llmcostledger.errors import SyncError
from llmcostledger.models import DailySnapshot, ModelSpec, QuarantineEntry
from llmcostledger.normalizer import normalize_litellm_entry
from llmcostledger.quarantine import SOURCE_SUPPLY_METRIC, evaluate_quarantine
from llmcostledger.sources import build_sync_status, snapshot_to_dict, sync_sources
from llmcostledger.svg_badges import UNKNOWN_COLOR, render_price_badge

FILLER_COUNT = 30


def _spec(
    slug: str,
    input_cost: float | None = 3.0,
    output_cost: float | None = 15.0,
    source: str = "openrouter",
) -> ModelSpec:
    return ModelSpec(
        canonical_slug=slug,
        display_name=slug,
        provider="test",
        source=source,
        input_cost_per_million_usd=input_cost,
        output_cost_per_million_usd=output_cost,
        cache_read_cost_per_million_usd=None,
        max_input_tokens=128000,
        max_output_tokens=4096,
        aliases=(slug,),
    )


def _previous(prices: dict[str, tuple[float, float]], snapshot_id: str = "snap-0") -> DailySnapshot:
    return DailySnapshot(
        as_of_date="2026-12-05",
        snapshot_id=snapshot_id,
        models=tuple(
            _spec(slug, input_cost=pair[0], output_cost=pair[1])
            for slug, pair in sorted(prices.items())
        ),
    )


def _openrouter_payload(prices: dict[str, tuple[float, float]]) -> dict:
    return {
        "data": [
            {
                "id": slug,
                "name": slug,
                "pricing": {
                    "prompt": pair[0] / 1_000_000,
                    "completion": pair[1] / 1_000_000,
                },
                "context_length": 128000,
            }
            for slug, pair in prices.items()
        ]
    }


def _litellm_payload(prices: dict[str, tuple[float, float]]) -> dict:
    return {
        slug: {
            "input_cost_per_token": pair[0] / 1_000_000,
            "output_cost_per_token": pair[1] / 1_000_000,
            "mode": "chat",
            "litellm_provider": "test",
            "max_input_tokens": 128000,
            "max_output_tokens": 4096,
        }
        for slug, pair in prices.items()
    }


def _fillers(count: int = FILLER_COUNT) -> dict[str, tuple[float, float]]:
    return {f"filler-{index:02d}": (3.0, 15.0) for index in range(count)}


def _held_snapshot() -> DailySnapshot:
    """A snapshot where gpt-oss-20b input is held at 0.17 against a 0.03 feed."""
    prices = _fillers()
    prices["openai/gpt-oss-20b"] = (0.17, 0.68)
    previous = _previous(
        {("gpt-oss-20b" if slug == "openai/gpt-oss-20b" else slug): pair for slug, pair in prices.items()}
    )
    candidate_prices = _fillers()
    candidate_prices["openai/gpt-oss-20b"] = (0.03, 0.68)
    result = sync_sources(
        previous,
        _openrouter_payload(candidate_prices),
        _litellm_payload(_fillers()),
        as_of_date="2026-12-06",
        snapshot_id="live-20261206T154131Z",
    )
    assert len(result.snapshot.quarantine) == 1
    return result.snapshot


def _entry(slug: str, field: str, previous_value, candidate_value, status: str) -> QuarantineEntry:
    return QuarantineEntry(
        canonical_slug=slug,
        field=field,
        previous_value=previous_value,
        candidate_value=candidate_value,
        change_ratio=-0.5,
        source="openrouter",
        reason="test entry",
        status=status,
        first_snapshot_id="snap-1",
        last_snapshot_id="snap-1",
    )


# ---------------------------------------------------------------------------
# Ledger truth: verification compares ledger values with published values
# ---------------------------------------------------------------------------


def test_verify_fails_when_quarantine_value_contradicts_published_price():
    snapshot = DailySnapshot(
        as_of_date="2026-12-06",
        snapshot_id="snap-1",
        models=(_spec("model-a", input_cost=9.99),),
        quarantine=(
            _entry("model-a", "input_cost_per_million_usd", 0.17, 0.03, "quarantined"),
        ),
    )
    report = sdk.verify_snapshot(snapshot)
    check = next(c for c in report.checks if c.name == "ledger_values_match")
    assert not check.ok
    assert not report.ok


def test_verify_fails_when_acceptance_value_contradicts_published_price():
    snapshot = DailySnapshot(
        as_of_date="2026-12-06",
        snapshot_id="snap-1",
        models=(_spec("model-a", input_cost=5.0),),
        acceptance=(
            _entry("model-a", "input_cost_per_million_usd", 10.0, 2.0, "corroborated"),
        ),
    )
    report = sdk.verify_snapshot(snapshot)
    check = next(c for c in report.checks if c.name == "ledger_values_match")
    assert not check.ok
    assert not report.ok


def test_verify_passes_when_ledger_values_match_published_prices():
    snapshot = DailySnapshot(
        as_of_date="2026-12-06",
        snapshot_id="snap-1",
        models=(
            _spec("model-a", input_cost=0.17),
            _spec("model-b", input_cost=2.0),
        ),
        quarantine=(
            _entry("model-a", "input_cost_per_million_usd", 0.17, 0.03, "quarantined"),
        ),
        acceptance=(
            _entry("model-b", "input_cost_per_million_usd", 10.0, 2.0, "corroborated"),
        ),
    )
    report = sdk.verify_snapshot(snapshot)
    check = next(c for c in report.checks if c.name == "ledger_values_match")
    assert check.ok
    assert report.ok


def test_verify_accepts_the_held_snapshot_end_to_end():
    report = sdk.verify_snapshot(_held_snapshot())
    assert report.ok


# ---------------------------------------------------------------------------
# Empty-feed guard: a source that supplied the baseline cannot vanish quietly
# ---------------------------------------------------------------------------


def test_empty_openrouter_feed_against_baseline_fails_closed():
    previous = _previous({**_fillers(), "openai/gpt-oss-20b": (0.17, 0.68)})
    with pytest.raises(SyncError, match="openrouter feed produced no model records"):
        sync_sources(
            previous,
            {"data": []},
            _litellm_payload(_fillers()),
            as_of_date="2026-12-06",
            snapshot_id="snap-1",
        )


def test_empty_litellm_feed_against_baseline_fails_closed():
    previous = DailySnapshot(
        as_of_date="2026-12-05",
        snapshot_id="snap-0",
        models=tuple(
            _spec(slug, input_cost=pair[0], output_cost=pair[1], source="litellm")
            for slug, pair in sorted(_fillers().items())
        ),
    )
    with pytest.raises(SyncError, match="litellm feed produced no model records"):
        sync_sources(
            previous,
            _openrouter_payload(_fillers()),
            {},
            as_of_date="2026-12-06",
            snapshot_id="snap-1",
        )


def test_source_absent_from_baseline_is_not_guarded():
    previous = _previous(_fillers())  # every model is openrouter-sourced
    result = sync_sources(
        previous,
        _openrouter_payload(_fillers()),
        {},
        as_of_date="2026-12-06",
        snapshot_id="snap-1",
    )
    assert len(result.snapshot.models) == FILLER_COUNT


def test_first_run_single_feed_still_bootstraps():
    result = sync_sources(
        None,
        _openrouter_payload(_fillers()),
        {},
        as_of_date="2026-12-06",
        snapshot_id="snap-1",
    )
    assert len(result.snapshot.models) == FILLER_COUNT


# ---------------------------------------------------------------------------
# Source supply signal: a source's models disappearing trips the quarantine
# ---------------------------------------------------------------------------


def _mixed_snapshot(litellm_count: int, openrouter_count: int, *, relabelled: bool = False) -> DailySnapshot:
    models = [
        _spec(f"ll-{index:03d}", source="litellm") for index in range(litellm_count)
    ]
    models += [
        _spec(f"or-{index:03d}", source="litellm" if relabelled else "openrouter")
        for index in range(openrouter_count)
    ]
    return DailySnapshot(as_of_date="2026-12-06", snapshot_id="snap-x", models=tuple(models))


def test_source_supply_collapse_trips_the_quarantine():
    previous = _mixed_snapshot(90, 10)
    candidate = _mixed_snapshot(95, 0)  # all ten openrouter models gone
    decision = evaluate_quarantine(previous, candidate)
    signal = next(s for s in decision.signals if s.metric == SOURCE_SUPPLY_METRIC)
    assert signal.tripped
    assert signal.observed == pytest.approx(1.0)
    assert not decision.allowed


def test_source_relabelling_is_not_a_supply_loss():
    previous = _mixed_snapshot(90, 10)
    candidate = _mixed_snapshot(90, 10, relabelled=True)
    decision = evaluate_quarantine(previous, candidate)
    signal = next(s for s in decision.signals if s.metric == SOURCE_SUPPLY_METRIC)
    assert not signal.tripped
    assert decision.allowed


def test_small_source_disappearance_is_churn_not_an_outage():
    previous = _mixed_snapshot(199, 1)  # openrouter supplies 0.5 percent
    candidate = _mixed_snapshot(199, 0)
    decision = evaluate_quarantine(previous, candidate)
    signal = next(s for s in decision.signals if s.metric == SOURCE_SUPPLY_METRIC)
    assert not signal.tripped
    assert decision.allowed


def test_partial_source_loss_under_the_ceiling_is_allowed():
    previous = _mixed_snapshot(90, 10)
    candidate_models = [_spec(f"ll-{index:03d}", source="litellm") for index in range(90)]
    candidate_models += [_spec(f"or-{index:03d}", source="openrouter") for index in range(7)]
    candidate = DailySnapshot(
        as_of_date="2026-12-06", snapshot_id="snap-x", models=tuple(candidate_models)
    )
    decision = evaluate_quarantine(previous, candidate)
    signal = next(s for s in decision.signals if s.metric == SOURCE_SUPPLY_METRIC)
    assert signal.observed == pytest.approx(0.3)
    assert not signal.tripped
    assert decision.allowed


# ---------------------------------------------------------------------------
# Stale marks on every price-consuming surface
# ---------------------------------------------------------------------------


def test_price_badge_marks_a_stale_price():
    spec = _spec("model-a", input_cost=0.17)
    normal = render_price_badge(spec)
    stale = render_price_badge(spec, price_status="stale_quarantined")
    assert "(stale)" not in normal
    assert "(stale)" in stale
    assert UNKNOWN_COLOR in stale


def test_rendered_badges_mark_the_held_model():
    snapshot = _held_snapshot()
    config = sdk.default_site_config()
    segments = site_builder.model_segments(snapshot)
    badges = site_builder.render_badges(snapshot, config)
    held_badge = badges[f"/badges/{segments['gpt-oss-20b']}.svg"]
    filler_badge = badges[f"/badges/{segments['filler-00']}.svg"]
    assert "(stale)" in held_badge
    assert "(stale)" not in filler_badge


def test_simulator_payload_carries_price_status():
    snapshot = _held_snapshot()
    payload = site_builder.simulator_payload(snapshot, sdk.default_site_config())
    rows = {row["slug"]: row for row in payload["models"]}
    assert rows["gpt-oss-20b"]["price_status"] == "stale_quarantined"
    assert rows["filler-00"]["price_status"] == "accepted"


def test_calculator_page_marks_a_stale_selection():
    snapshot = _held_snapshot()
    config = sdk.default_site_config()
    page = site_builder.render_calculator_page(snapshot, config, query="model=gpt-oss-20b")
    assert "(stale price)" in page
    assert "prices are stale" in page
    clean = site_builder.render_calculator_page(snapshot, config, query="model=filler-00")
    assert "prices are stale" not in clean


def test_index_page_tags_stale_rows():
    snapshot = _held_snapshot()
    page = site_builder.render_index_page(snapshot, sdk.default_site_config())
    assert '<span class="tag">stale</span>' in page
    clean = _previous(_fillers())
    clean_page = site_builder.render_index_page(clean, sdk.default_site_config())
    assert '<span class="tag">stale</span>' not in clean_page


# ---------------------------------------------------------------------------
# Sync status record published with the site and the API
# ---------------------------------------------------------------------------


def _status_record(snapshot: DailySnapshot) -> dict:
    return build_sync_status(
        as_of_date="2026-12-08",
        live_snapshot_id=snapshot.snapshot_id,
        outcome="changed",
        quarantine=snapshot.quarantine,
    )


def test_site_and_api_carry_the_sync_status_when_provided():
    snapshot = _held_snapshot()
    files = site_builder.render_site_files(
        snapshot, sdk.default_site_config(), sync_status=_status_record(snapshot)
    )
    latest = json.loads(files["api/v1/latest.json"])
    assert latest["sync_status"]["last_success_date"] == "2026-12-08"
    assert latest["sync_status"]["live_snapshot_id"] == snapshot.snapshot_id
    index = files["index.html"].decode("utf-8")
    assert "Last successful sync" in index
    assert "2026-12-08" in index


def test_site_and_api_omit_the_sync_status_when_not_provided():
    snapshot = _held_snapshot()
    files = site_builder.render_site_files(snapshot, sdk.default_site_config())
    latest = json.loads(files["api/v1/latest.json"])
    assert "sync_status" not in latest
    index = files["index.html"].decode("utf-8")
    assert "Last successful sync" not in index


def test_cli_build_site_accepts_a_sync_status_file(tmp_path, capsys):
    snapshot = _held_snapshot()
    snapshot_path = tmp_path / "snapshot.json"
    snapshot_path.write_bytes(json.dumps(snapshot_to_dict(snapshot)).encode())
    status_path = tmp_path / "sync_status.json"
    status_path.write_text(json.dumps(_status_record(snapshot)), encoding="utf-8")
    output = tmp_path / "site"
    assert (
        cli.main(
            [
                "build-site",
                "--snapshot",
                str(snapshot_path),
                "--sync-status",
                str(status_path),
                "--output",
                str(output),
            ]
        )
        == 0
    )
    latest = json.loads((output / "api" / "v1" / "latest.json").read_text())
    assert latest["sync_status"]["outcome"] == "changed"


def test_cli_build_site_rejects_a_broken_sync_status_file(tmp_path):
    snapshot = _held_snapshot()
    snapshot_path = tmp_path / "snapshot.json"
    snapshot_path.write_bytes(json.dumps(snapshot_to_dict(snapshot)).encode())
    status_path = tmp_path / "sync_status.json"
    status_path.write_text("{}", encoding="utf-8")
    assert (
        cli.main(
            [
                "build-site",
                "--snapshot",
                str(snapshot_path),
                "--sync-status",
                str(status_path),
                "--output",
                str(tmp_path / "site"),
            ]
        )
        == 1
    )


# ---------------------------------------------------------------------------
# Deployment reconciliation: committed snapshot vs the site that serves it
# ---------------------------------------------------------------------------


def test_deployed_snapshot_id_reads_envelope_and_bare_shapes():
    assert sdk.deployed_snapshot_id({"snapshot": {"snapshot_id": "snap-9"}}) == "snap-9"
    assert sdk.deployed_snapshot_id({"snapshot_id": "snap-8"}) == "snap-8"
    assert sdk.deployed_snapshot_id({}) is None
    assert sdk.deployed_snapshot_id({"snapshot": {"snapshot_id": 5}}) is None
    assert sdk.deployed_snapshot_id("not an object") is None


def test_deploy_reconciliation_states():
    assert sdk.deploy_reconciliation("snap-1", "snap-1") == "current"
    assert sdk.deploy_reconciliation("snap-1", "snap-0") == "stale"
    assert sdk.deploy_reconciliation("snap-1", None) == "unknown"


def test_fetch_deployed_snapshot_id_survives_fetch_failures():
    def good_transport(url, *, max_bytes, timeout_s):
        return json.dumps({"snapshot": {"snapshot_id": "snap-7"}}).encode()

    def broken_transport(url, *, max_bytes, timeout_s):
        raise OSError("network down")

    assert sdk.fetch_deployed_snapshot_id("https://example.test/latest.json", transport=good_transport) == "snap-7"
    assert sdk.fetch_deployed_snapshot_id("https://example.test/latest.json", transport=broken_transport) is None


def test_cli_deploy_check_reports_stale_and_current(tmp_path, capsys, monkeypatch):
    seed = sdk.load_seed_snapshot()
    path = tmp_path / "snapshot.json"
    path.write_bytes(json.dumps(snapshot_to_dict(seed)).encode())

    monkeypatch.setattr(sdk, "fetch_deployed_snapshot_id", lambda url: "an-older-snapshot")
    assert cli.main(["deploy-check", "--snapshot", str(path), "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["state"] == "stale"
    assert payload["committed_snapshot_id"] == seed.snapshot_id
    assert payload["deployed_snapshot_id"] == "an-older-snapshot"

    monkeypatch.setattr(sdk, "fetch_deployed_snapshot_id", lambda url: seed.snapshot_id)
    assert cli.main(["deploy-check", "--snapshot", str(path), "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["state"] == "current"

    monkeypatch.setattr(sdk, "fetch_deployed_snapshot_id", lambda url: None)
    assert cli.main(["deploy-check", "--snapshot", str(path), "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["state"] == "unknown"


def test_daily_sync_workflow_reconciles_and_retries_the_dispatch():
    workflow = (
        Path(__file__).resolve().parent.parent / ".github" / "workflows" / "daily_sync.yml"
    ).read_text(encoding="utf-8")
    # Since the freshness hotfix the workflow reconciles through one
    # post-commit decision backed by scripts/deploy_reconcile.py; the
    # pre-sync reconcile step and its deploy-check call are gone. The
    # detailed structure is pinned in test_sync_freshness_hotfix.py.
    # The bounded retry moved into the helper with the correction, so
    # the workflow now hands it the deployment command instead of
    # looping over the state in shell.
    assert "Ensure the deployed site matches the committed state" in workflow
    assert "deploy_reconcile.py" in workflow
    assert "--dispatch-command gh workflow run deploy_pages.yml" in workflow


def test_deploy_workflow_passes_the_sync_status_record():
    workflow = (
        Path(__file__).resolve().parent.parent / ".github" / "workflows" / "deploy_pages.yml"
    ).read_text(encoding="utf-8")
    assert "--sync-status sync_status.json" in workflow


# ---------------------------------------------------------------------------
# LiteLLM legacy schema: max_tokens fills the input window only
# ---------------------------------------------------------------------------


def test_legacy_max_tokens_never_fills_the_output_window():
    spec = normalize_litellm_entry(
        "openai/gpt-4o",
        {
            "max_tokens": 8192,
            "input_cost_per_token": 1e-6,
            "output_cost_per_token": 2e-6,
        },
    )
    assert spec.max_input_tokens == 8192
    assert spec.max_output_tokens is None


def test_modern_token_fields_win_over_the_legacy_one():
    spec = normalize_litellm_entry(
        "openai/gpt-4o",
        {
            "max_tokens": 8192,
            "max_input_tokens": 1000,
            "max_output_tokens": 500,
            "input_cost_per_token": 1e-6,
            "output_cost_per_token": 2e-6,
        },
    )
    assert spec.max_input_tokens == 1000
    assert spec.max_output_tokens == 500
