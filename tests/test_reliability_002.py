"""Regression tests for LCL-RELIABILITY-002.

Covers the seven review findings on top of the 001 quarantine work:
quarantine-only changes must publish (the changed flag), stale status
must survive the SDK and CLI end to end, widespread moderate price
increases must trip the systemic guard, price labels must say only what
is true (accepted / corroborated / overridden / stale_quarantined),
overrides must stay auditable, and a successful no-change run must be
distinguishable from a run that never happened.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime

import pytest

from llmcostledger import cli, sdk, site_builder
from llmcostledger.errors import QuarantineTrippedError, SyncError
from llmcostledger.hf_export import export_snapshot, snapshot_rows
from llmcostledger.models import DailySnapshot, ModelSpec, QuarantineEntry
from llmcostledger.quarantine import (
    JUMP_SHARE_METRIC,
    MEDIAN_CACHE_JUMP_METRIC,
    MEDIAN_OUTPUT_JUMP_METRIC,
    QuarantinePolicy,
    evaluate_quarantine,
)
from llmcostledger.sources import (
    build_sync_status,
    snapshot_from_dict,
    snapshot_to_dict,
    sync_outcome,
    sync_sources,
)

NOW = datetime(2026, 12, 8, 1, 2, 3, tzinfo=UTC)


def _spec(
    slug: str,
    input_cost: float | None = 3.0,
    output_cost: float | None = 15.0,
    cache_cost: float | None = None,
    source: str = "openrouter",
) -> ModelSpec:
    return ModelSpec(
        canonical_slug=slug,
        display_name=slug,
        provider="test",
        source=source,
        input_cost_per_million_usd=input_cost,
        output_cost_per_million_usd=output_cost,
        cache_read_cost_per_million_usd=cache_cost,
        max_input_tokens=128000,
        max_output_tokens=4096,
        aliases=(slug,),
    )


def _snapshot(specs: list[ModelSpec], snapshot_id: str = "snap-1") -> DailySnapshot:
    return DailySnapshot(
        as_of_date="2026-12-05",
        snapshot_id=snapshot_id,
        models=tuple(sorted(specs, key=lambda spec: spec.canonical_slug)),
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


def _prices(count: int, pair: tuple[float, float] = (3.0, 15.0)) -> dict:
    return {f"model-{index:02d}": pair for index in range(count)}


def _sync(previous, or_prices, ll_prices=None, snapshot_id="snap-2", **kwargs):
    return sync_sources(
        previous,
        _openrouter_payload(or_prices),
        _litellm_payload(or_prices if ll_prices is None else ll_prices),
        as_of_date="2026-12-06",
        snapshot_id=snapshot_id,
        **kwargs,
    )


def _baseline(count: int = 30):
    # model-x is carried by the OpenRouter feed only, so a later
    # OpenRouter-side move is the merged candidate (merge precedence
    # prefers litellm where both feeds carry a model) and the second
    # feed cannot corroborate it.
    or_prices = _prices(count)
    or_prices["model-x"] = (10.0, 20.0)
    return sync_sources(
        None,
        _openrouter_payload(or_prices),
        _litellm_payload(_prices(count)),
        as_of_date="2026-12-06",
        snapshot_id="snap-1",
    ).snapshot


def _held_snapshot():
    """The baseline after one run where openrouter drops model-x 10x."""
    baseline = _baseline()
    or_prices = _prices(30)
    or_prices["model-x"] = (1.0, 20.0)
    held = sync_sources(
        baseline,
        _openrouter_payload(or_prices),
        _litellm_payload(_prices(30)),
        as_of_date="2026-12-06",
        snapshot_id="snap-2",
    ).snapshot
    assert len(held.quarantine) == 1
    return baseline, held


def _by_slug(snapshot: DailySnapshot) -> dict[str, ModelSpec]:
    return {spec.canonical_slug: spec for spec in snapshot.models}


# ---------------------------------------------------------------------------
# Finding 1: quarantine-only changes must be published (the changed flag)
# ---------------------------------------------------------------------------


def _run(previous, or_prices, ll_prices=None, snapshot_id="snap-2", **kwargs):
    """Sync with explicit per-feed prices; litellm defaults to fillers only."""
    return sync_sources(
        previous,
        _openrouter_payload(or_prices),
        _litellm_payload(_prices(30) if ll_prices is None else ll_prices),
        as_of_date="2026-12-06",
        snapshot_id=snapshot_id,
        **kwargs,
    )


def _baseline_feed() -> dict:
    or_prices = _prices(30)
    or_prices["model-x"] = (10.0, 20.0)
    return or_prices


def test_hold_only_run_reports_changed():
    baseline = _baseline()
    or_prices = _prices(30)
    or_prices["model-x"] = (1.0, 20.0)  # openrouter drops it 10x
    result = _run(baseline, or_prices)
    # Accepted prices are identical to the baseline, so the model diff is
    # empty; the run's only effect is the new quarantine entry, and that
    # must still count as a change worth committing and publishing.
    assert result.diff.is_empty
    assert len(result.snapshot.quarantine) == 1
    assert _by_slug(result.snapshot)["model-x"].input_cost_per_million_usd == 10.0
    assert sync_outcome(baseline, result) == "quarantine_changed"
    assert result.changed is True


def test_resolution_run_reports_changed():
    _, held = _held_snapshot()
    resolved = _run(held, _baseline_feed(), snapshot_id="snap-3")
    assert resolved.snapshot.quarantine == ()
    assert resolved.diff.is_empty
    assert resolved.changed is True


def test_identical_run_reports_unchanged():
    baseline = _baseline()
    result = _run(baseline, _baseline_feed())
    assert result.diff.is_empty
    assert sync_outcome(baseline, result) == "unchanged"
    assert result.changed is False


def test_steady_held_run_reports_unchanged():
    _, held = _held_snapshot()
    or_prices = _prices(30)
    or_prices["model-x"] = (1.0, 20.0)
    again = _run(held, or_prices, snapshot_id="snap-3")
    # The model is still held with the same candidate value; only the
    # informational last-seen snapshot id moved. That must not churn a
    # commit every day.
    assert len(again.snapshot.quarantine) == 1
    assert again.changed is False


def test_held_candidate_move_reports_changed():
    _, held = _held_snapshot()
    or_prices = _prices(30)
    or_prices["model-x"] = (0.5, 20.0)
    moved = _run(held, or_prices, snapshot_id="snap-3")
    assert len(moved.snapshot.quarantine) == 1
    assert moved.snapshot.quarantine[0].candidate_value == 0.5
    assert moved.changed is True


# ---------------------------------------------------------------------------
# Finding 2: stale status must survive snapshot -> API -> SDK -> CLI
# ---------------------------------------------------------------------------


def _mixed_snapshot() -> DailySnapshot:
    """One held model, one corroborated model, one ordinary model."""
    held = QuarantineEntry(
        canonical_slug="model-held",
        field="input_cost_per_million_usd",
        previous_value=10.0,
        candidate_value=1.0,
        change_ratio=-0.9,
        source="openrouter",
        reason="input price fell 90.0% from 10.0 to 1.0 per million",
        status="quarantined",
        first_snapshot_id="snap-1",
        last_snapshot_id="snap-1",
    )
    corroborated = QuarantineEntry(
        canonical_slug="model-confirmed",
        field="input_cost_per_million_usd",
        previous_value=10.0,
        candidate_value=2.0,
        change_ratio=-0.8,
        source="openrouter",
        reason="input price fell 80.0% from 10.0 to 2.0 per million",
        status="corroborated",
        first_snapshot_id="snap-1",
        last_snapshot_id="snap-1",
    )
    return DailySnapshot(
        as_of_date="2026-12-06",
        snapshot_id="snap-1",
        models=(
            _spec("model-confirmed", input_cost=2.0),
            _spec("model-held", input_cost=10.0),
            _spec("model-plain"),
        ),
        quarantine=(held,),
        acceptance=(corroborated,),
    )


def test_latest_api_publishes_ledger_acceptance_and_statuses():
    payload = json.loads(
        site_builder.render_latest_api(
            _mixed_snapshot(), sdk.default_site_config()
        )
    )
    block = payload["snapshot"]
    assert block["quarantine"][0]["canonical_slug"] == "model-held"
    assert block["quarantine"][0]["candidate_value"] == 1.0
    assert block["acceptance"][0]["status"] == "corroborated"
    by_slug = {model["canonical_slug"]: model for model in payload["models"]}
    assert by_slug["model-held"]["price_status"] == "stale_quarantined"
    assert by_slug["model-held"]["held_fields"] == ["input_cost_per_million_usd"]
    assert by_slug["model-confirmed"]["price_status"] == "corroborated"
    assert by_slug["model-plain"]["price_status"] == "accepted"
    assert "held_fields" not in by_slug["model-plain"]


def _transport_returning(payload: object):
    raw = json.dumps(payload).encode("utf-8")

    def transport(url: str, **kwargs: object) -> bytes:
        return raw

    return transport


def test_sync_latest_preserves_status_end_to_end(tmp_path):
    envelope = json.loads(
        site_builder.render_latest_api(
            _mixed_snapshot(), sdk.default_site_config()
        )
    )
    cache = tmp_path / "cache" / "latest.json"
    result = sdk.sync_latest(
        now=NOW,
        cache_path=cache,
        transport=_transport_returning(envelope),
    )
    assert result.source == "network"
    snapshot = result.snapshot
    assert len(snapshot.quarantine) == 1
    assert snapshot.quarantine[0].candidate_value == 1.0
    assert sdk.price_status(snapshot, "model-held") == "stale_quarantined"
    assert sdk.price_status(snapshot, "model-confirmed") == "corroborated"
    assert sdk.price_status(snapshot, "model-plain") == "accepted"
    report = sdk.cost_report(
        sdk.find_model(snapshot, "model-held"),
        input_tokens=1000,
        output_tokens=1000,
        snapshot=snapshot,
    )
    assert report["price_status"] == "stale_quarantined"

    def failing_transport(url: str, **kwargs: object) -> bytes:
        raise OSError("network down")

    cached = sdk.sync_latest(
        now=NOW, cache_path=cache, transport=failing_transport
    )
    assert cached.source == "cache"
    assert sdk.price_status(cached.snapshot, "model-held") == "stale_quarantined"
    assert len(cached.snapshot.quarantine) == 1


def test_reports_carry_price_status_only_with_a_snapshot():
    snapshot = _mixed_snapshot()
    spec = sdk.find_model(snapshot, "model-held")
    with_status = sdk.cost_report(
        spec, input_tokens=1000, output_tokens=1000, snapshot=snapshot
    )
    assert with_status["price_status"] == "stale_quarantined"
    without = sdk.cost_report(spec, input_tokens=1000, output_tokens=1000)
    assert "price_status" not in without
    breakeven = sdk.breakeven_report(
        spec,
        sdk.default_gpu_options()[0],
        daily_token_volume=1_000_000.0,
        snapshot=snapshot,
    )
    assert breakeven["price_status"] == "stale_quarantined"


def test_cli_outputs_show_price_status(tmp_path, capsys):
    path = tmp_path / "snapshot.json"
    path.write_text(
        json.dumps(snapshot_to_dict(_mixed_snapshot())), encoding="utf-8"
    )
    assert cli.main(["list", "--snapshot", str(path), "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    by_slug = {row["canonical_slug"]: row for row in payload["models"]}
    assert by_slug["model-held"]["price_status"] == "stale_quarantined"
    assert by_slug["model-confirmed"]["price_status"] == "corroborated"
    assert by_slug["model-plain"]["price_status"] == "accepted"

    assert cli.main(["list", "--snapshot", str(path)]) == 0
    out = capsys.readouterr().out
    assert "price status stale_quarantined: model-held" in out
    assert "price status corroborated: model-confirmed" in out

    assert (
        cli.main(
            ["calc", "--model", "model-held", "--snapshot", str(path)]
        )
        == 0
    )
    out = capsys.readouterr().out
    assert "price status: stale_quarantined" in out


def test_legacy_latest_payload_without_ledger_still_surfaces_stale():
    # A latest.json rendered before the ledger was published in the
    # envelope: records carry price_status and held_fields only. The SDK
    # rebuilds a minimal ledger from those marks instead of silently
    # dropping the stale status.
    payload = json.loads(
        site_builder.render_latest_api(
            _mixed_snapshot(), sdk.default_site_config()
        )
    )
    del payload["snapshot"]["quarantine"]
    del payload["snapshot"]["acceptance"]
    snapshot = sdk._snapshot_from_latest_payload(
        payload, "https://example.invalid/latest.json"
    )
    assert sdk.price_status(snapshot, "model-held") == "stale_quarantined"
    assert len(snapshot.quarantine) == 1
    assert snapshot.quarantine[0].previous_value == 10.0
    assert snapshot.quarantine[0].candidate_value is None


# ---------------------------------------------------------------------------
# Finding 3: systemic protection for increases, partial feeds, corruption
# ---------------------------------------------------------------------------


def test_widespread_moderate_jumps_trip_on_breadth():
    previous = _snapshot([_spec(f"model-{i:02d}", input_cost=10.0) for i in range(100)])
    jumped = [
        _spec(f"model-{i:02d}", input_cost=30.0 if i < 40 else 10.0)
        for i in range(100)
    ]
    decision = evaluate_quarantine(previous, _snapshot(jumped, "snap-2"))
    # A 3x jump is below the 10x per-model jump ceiling and below the 10x
    # median, so 001 accepted this silently. On 40 percent of the catalog
    # it is a systemic event, not isolated repricing.
    assert decision.allowed is False
    assert decision.report is not None
    assert decision.report.metric == JUMP_SHARE_METRIC
    assert decision.report.observed == pytest.approx(0.4)


def test_widespread_moderate_drops_trip_on_breadth_when_share_allows():
    # Drops beyond 2x are also per-model anomalies, so with the default
    # 5 percent anomalous-share ceiling that signal trips first. Raise
    # the share ceiling and the breadth signal must still catch a
    # catalog-wide move: the breadth measure is symmetric by design.
    previous = _snapshot([_spec(f"model-{i:02d}", input_cost=30.0) for i in range(100)])
    dropped = [
        _spec(f"model-{i:02d}", input_cost=10.0 if i < 40 else 30.0)
        for i in range(100)
    ]
    decision = evaluate_quarantine(
        previous,
        _snapshot(dropped, "snap-2"),
        policy=QuarantinePolicy(max_anomalous_model_ratio=0.9),
    )
    assert decision.allowed is False
    assert decision.report is not None
    assert decision.report.metric == JUMP_SHARE_METRIC
    assert decision.report.observed == pytest.approx(0.4)


def test_median_output_jump_trips():
    previous = _snapshot(
        [_spec(f"model-{i}", output_cost=20.0) for i in range(5)]
    )
    candidate = _snapshot(
        [_spec(f"model-{i}", output_cost=400.0) for i in range(5)], "snap-2"
    )
    decision = evaluate_quarantine(previous, candidate)
    assert decision.allowed is False
    assert decision.report is not None
    assert decision.report.metric == MEDIAN_OUTPUT_JUMP_METRIC


def test_median_cache_jump_trips():
    previous = _snapshot(
        [_spec(f"model-{i}", cache_cost=1.0) for i in range(5)]
    )
    candidate = _snapshot(
        [_spec(f"model-{i}", cache_cost=25.0) for i in range(5)], "snap-2"
    )
    decision = evaluate_quarantine(previous, candidate)
    assert decision.allowed is False
    assert decision.report is not None
    assert decision.report.metric == MEDIAN_CACHE_JUMP_METRIC


def test_both_feeds_moving_together_still_trips_via_sync():
    baseline = _sync(None, _prices(60, (10.0, 20.0)), snapshot_id="snap-1").snapshot
    moved = _prices(60, (10.0, 20.0))
    for index in range(30):
        moved[f"model-{index:02d}"] = (30.0, 20.0)
    # Both feeds report the same new prices and a 3x jump is below the
    # per-model jump ceiling, so no anomaly, median or drop signal fires;
    # the run must still fail closed on breadth.
    with pytest.raises(QuarantineTrippedError):
        _sync(baseline, moved)


def test_isolated_large_jump_is_held_not_blocked():
    baseline = _baseline()
    or_prices = _prices(30)
    or_prices["model-x"] = (10.0, 400.0)  # output jumps 20x, one model only
    result = _run(baseline, or_prices)
    assert len(result.snapshot.quarantine) == 1
    entry = result.snapshot.quarantine[0]
    assert entry.field == "output_cost_per_million_usd"
    assert _by_slug(result.snapshot)["model-x"].output_cost_per_million_usd == 20.0
    assert result.changed is True


def test_empty_feed_payload_is_rejected_and_writes_nothing(tmp_path):
    baseline = _baseline()
    output_path = tmp_path / "candidate.json"
    with pytest.raises(SyncError):
        sync_sources(
            baseline,
            {},
            _litellm_payload(_prices(30)),
            as_of_date="2026-12-06",
            snapshot_id="snap-2",
            output_path=output_path,
        )
    assert not output_path.exists()
    with pytest.raises(SyncError):
        sync_sources(
            baseline,
            "not-a-payload",
            _litellm_payload(_prices(30)),
            as_of_date="2026-12-06",
            snapshot_id="snap-2",
        )


def test_malformed_record_fails_the_sync(tmp_path):
    # A record that cannot be normalized at all (no pricing object) is a
    # broken feed, not a partial one: the sync fails closed and writes
    # nothing, rather than publishing a silently partial catalog.
    baseline = _baseline()
    payload = _openrouter_payload(_baseline_feed())
    payload["data"].append({"id": "broken-record"})
    output_path = tmp_path / "candidate.json"
    with pytest.raises(SyncError):
        sync_sources(
            baseline,
            payload,
            _litellm_payload(_prices(30)),
            as_of_date="2026-12-06",
            snapshot_id="snap-2",
            output_path=output_path,
        )
    assert not output_path.exists()


def test_routing_sentinel_records_are_skipped_not_fatal():
    baseline = _baseline()
    payload = _openrouter_payload(_baseline_feed())
    payload["data"].append(
        {
            "id": "auto-router",
            "name": "auto-router",
            "pricing": {"prompt": -1, "completion": -1},
            "context_length": 128000,
        }
    )
    result = sync_sources(
        baseline,
        payload,
        _litellm_payload(_prices(30)),
        as_of_date="2026-12-06",
        snapshot_id="snap-2",
    )
    assert any(
        entry.identifier == "auto-router" for entry in result.skipped
    )
    assert result.changed is False


def test_one_feed_going_dark_trips_the_model_count_signal():
    baseline = _sync(None, _prices(40, (10.0, 20.0)), snapshot_id="snap-1").snapshot
    survivors = {f"model-{i:02d}": (10.0, 20.0) for i in range(10)}
    with pytest.raises(QuarantineTrippedError):
        sync_sources(
            baseline,
            {"data": []},
            _litellm_payload(survivors),
            as_of_date="2026-12-06",
            snapshot_id="snap-2",
        )


# ---------------------------------------------------------------------------
# Finding 4: truthful labels and an auditable override record
# ---------------------------------------------------------------------------


def test_uncorroborated_price_is_labelled_accepted_not_verified():
    prices = _prices(5)
    result = _sync(None, prices, snapshot_id="snap-1")
    payload = json.loads(
        site_builder.render_latest_api(
            result.snapshot, sdk.default_site_config()
        )
    )
    statuses = {model["price_status"] for model in payload["models"]}
    assert statuses == {"accepted"}
    assert "acceptance" not in payload["snapshot"]
    rows = snapshot_rows(result.snapshot)
    assert {row["price_status"] for row in rows} == {"accepted"}


def _override_run():
    baseline = _baseline()
    or_prices = _prices(30)
    or_prices["model-x"] = (1.0, 20.0)
    return _run(
        baseline,
        or_prices,
        override_models=("model-x",),
        override_reason="provider confirmed the cut on 2026-12-06",
    )


def test_override_reason_is_recorded_and_auditable():
    result = _override_run()
    snapshot = result.snapshot
    assert len(snapshot.acceptance) == 1
    entry = snapshot.acceptance[0]
    assert entry.status == "overridden"
    assert entry.override_reason == "provider confirmed the cut on 2026-12-06"
    assert sdk.price_status(snapshot, "model-x") == "overridden"

    payload = snapshot_to_dict(snapshot)
    assert payload["acceptance"][0]["override_reason"] == (
        "provider confirmed the cut on 2026-12-06"
    )
    restored = snapshot_from_dict(payload)
    assert restored.acceptance == snapshot.acceptance

    latest = json.loads(
        site_builder.render_latest_api(snapshot, sdk.default_site_config())
    )
    assert latest["snapshot"]["acceptance"][0]["override_reason"] == (
        "provider confirmed the cut on 2026-12-06"
    )
    by_slug = {model["canonical_slug"]: model for model in latest["models"]}
    assert by_slug["model-x"]["price_status"] == "overridden"

    report = sdk.verify_snapshot(snapshot)
    assert report.ok, report.failed()


def test_clean_snapshot_gains_no_acceptance_key():
    result = _sync(None, _prices(5), snapshot_id="snap-1")
    assert "acceptance" not in snapshot_to_dict(result.snapshot)
    assert "quarantine" not in snapshot_to_dict(result.snapshot)


def test_legacy_verified_acceptance_status_is_normalized():
    baseline = _baseline()
    or_prices = _prices(30)
    or_prices["model-x"] = (2.0, 20.0)
    ll_prices = _prices(30)
    ll_prices["model-x"] = (2.0, 20.0)  # both feeds agree: corroborated
    corroborated = _run(baseline, or_prices, ll_prices)
    payload = snapshot_to_dict(corroborated.snapshot)
    assert payload["acceptance"][0]["status"] == "corroborated"
    payload["acceptance"][0]["status"] = "verified"  # the 001-era label
    restored = snapshot_from_dict(payload)
    assert restored.acceptance[0].status == "corroborated"


def test_overridden_entry_without_reason_is_rejected():
    result = _override_run()
    payload = snapshot_to_dict(result.snapshot)
    del payload["acceptance"][0]["override_reason"]
    with pytest.raises(SyncError):
        snapshot_from_dict(payload)


def test_verify_flags_an_inconsistent_acceptance_record():
    entry = QuarantineEntry(
        canonical_slug="model-ghost",
        field="input_cost_per_million_usd",
        previous_value=10.0,
        candidate_value=2.0,
        change_ratio=-0.8,
        source="openrouter",
        reason="recorded against a model that is not in the snapshot",
        status="corroborated",
        first_snapshot_id="snap-1",
        last_snapshot_id="snap-1",
    )
    snapshot = DailySnapshot(
        as_of_date="2026-12-06",
        snapshot_id="snap-1",
        models=(_spec("model-plain"),),
        acceptance=(entry,),
    )
    report = sdk.verify_snapshot(snapshot)
    assert not report.ok
    assert "acceptance_consistent" in [check.name for check in report.failed()]


# ---------------------------------------------------------------------------
# Finding 5b: parquet export keeps the stale marks
# ---------------------------------------------------------------------------


def test_parquet_round_trip_preserves_stale_marks(tmp_path):
    pyarrow = pytest.importorskip("pyarrow")
    from pyarrow import parquet

    snapshot = _mixed_snapshot()
    result = export_snapshot(snapshot, tmp_path / "hf", parquet=True)
    table = parquet.read_table(result.parquet_path)
    rows = {row["canonical_slug"]: row for row in table.to_pylist()}
    assert rows["model-held"]["price_status"] == "stale_quarantined"
    assert rows["model-held"]["input_cost_per_million_usd"] == 10.0
    assert rows["model-confirmed"]["price_status"] == "corroborated"
    assert rows["model-plain"]["price_status"] == "accepted"
    assert pyarrow.__version__


# ---------------------------------------------------------------------------
# Finding 6: a successful unchanged run is distinguishable from no run
# ---------------------------------------------------------------------------


def _status_record(previous, result) -> dict:
    """Mirror of the workflow's record construction."""
    outcome = sync_outcome(previous, result)
    live_snapshot_id = (
        previous.snapshot_id
        if outcome == "unchanged"
        else result.snapshot.snapshot_id
    )
    return build_sync_status(
        as_of_date=result.snapshot.as_of_date,
        live_snapshot_id=live_snapshot_id,
        outcome=outcome,
        quarantine=result.snapshot.quarantine,
    )


def test_sync_status_record_outcomes():
    first = _sync(None, _prices(5), snapshot_id="snap-1")
    record = _status_record(None, first)
    assert record["outcome"] == "changed"
    assert record["live_snapshot_id"] == "snap-1"
    assert record["last_success_date"] == "2026-12-06"

    baseline = _baseline()
    or_prices = _prices(30)
    or_prices["model-x"] = (1.0, 20.0)
    held = _run(baseline, or_prices, snapshot_id="snap-2")
    record = _status_record(baseline, held)
    assert record["outcome"] == "quarantine_changed"
    assert record["live_snapshot_id"] == held.snapshot.snapshot_id
    assert record["quarantined_models"] == ["model-x"]
    assert record["quarantined_field_count"] == 1

    identical = _run(baseline, _baseline_feed())
    record = _status_record(baseline, identical)
    assert record["outcome"] == "unchanged"
    # The live snapshot stays the baseline; the candidate was not rotated.
    assert record["live_snapshot_id"] == baseline.snapshot_id
    assert record["last_success_date"] == "2026-12-06"


def test_sync_status_record_is_deterministic():
    baseline = _baseline()
    identical = _run(baseline, _baseline_feed())
    first = json.dumps(_status_record(baseline, identical), sort_keys=True)
    second = json.dumps(_status_record(baseline, identical), sort_keys=True)
    assert first == second
