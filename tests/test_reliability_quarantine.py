"""Regression tests for LCL-RELIABILITY-001: model-level quarantine.

Covers the 2026-12-06/07 incident (one model with an 82.3529 percent input
price drop blocked the whole daily snapshot), isolated quarantine with
provenance, cross-source verification, scoped overrides, systemic trips,
persistence across runs, and the freshness surfaces that mark held-back
prices as stale.
"""

from __future__ import annotations

import json
import socket
import threading

import pytest

from llmcostledger import cli, sdk, site_builder
from llmcostledger.errors import (
    BoundedIOError,
    QuarantineConfigError,
    QuarantineTrippedError,
    SyncError,
)
from llmcostledger.hf_export import export_snapshot, snapshot_rows
from llmcostledger.io_guard import atomic_write_bytes, fetch_bounded_bytes
from llmcostledger.models import DailySnapshot, ModelSpec, QuarantineEntry
from llmcostledger.quarantine import QuarantinePolicy, evaluate_quarantine
from llmcostledger.sources import (
    snapshot_from_dict,
    snapshot_to_dict,
    sync_sources,
)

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


def _by_slug(snapshot: DailySnapshot) -> dict[str, ModelSpec]:
    return {spec.canonical_slug: spec for spec in snapshot.models}


# ---------------------------------------------------------------------------
# The incident: one model, an 82.3529 percent drop, a frozen snapshot
# ---------------------------------------------------------------------------


def test_incident_drop_is_isolated_not_blocked(tmp_path):
    prices = _fillers()
    prices["openai/gpt-oss-20b"] = (0.17, 0.68)
    previous = _previous(
        {("gpt-oss-20b" if slug == "openai/gpt-oss-20b" else slug): pair for slug, pair in prices.items()}
    )
    candidate_prices = _fillers()
    candidate_prices["openai/gpt-oss-20b"] = (0.03, 0.68)
    output = tmp_path / "snapshot.json"
    result = sync_sources(
        previous,
        _openrouter_payload(candidate_prices),
        _litellm_payload(_fillers()),
        as_of_date="2026-12-06",
        snapshot_id="live-20261206T154131Z",
        output_path=output,
    )
    accepted = _by_slug(result.snapshot)
    # The held-back model keeps its last accepted price; everyone else syncs.
    assert accepted["gpt-oss-20b"].input_cost_per_million_usd == pytest.approx(0.17)
    assert len(result.snapshot.models) == FILLER_COUNT + 1
    assert len(result.quarantine) == 1
    entry = result.quarantine[0]
    assert entry.canonical_slug == "gpt-oss-20b"
    assert entry.field == "input_cost_per_million_usd"
    assert entry.previous_value == pytest.approx(0.17)
    assert entry.candidate_value == pytest.approx(0.03)
    assert entry.change_ratio == pytest.approx(-0.823529, abs=1e-6)
    assert entry.source == "openrouter"
    assert entry.status == "quarantined"
    assert entry.first_snapshot_id == "live-20261206T154131Z"
    # The persisted snapshot carries the ledger and round-trips exactly.
    assert result.snapshot.quarantine == (entry,)
    written = json.loads(output.read_bytes())
    assert written["quarantine"][0]["canonical_slug"] == "gpt-oss-20b"
    assert snapshot_from_dict(written) == result.snapshot
    # The published diff must not show the held-back price as a change.
    assert all(
        change.canonical_slug != "gpt-oss-20b" for change in result.diff.price_changes
    )


def test_one_quarantined_model_among_thousands():
    count = 3000
    prices = {f"model-{index:04d}": (3.0, 15.0) for index in range(count)}
    previous = _previous(prices)
    candidate = dict(prices)
    candidate["model-2999"] = (0.5, 15.0)
    result = sync_sources(
        previous,
        _openrouter_payload(candidate),
        {},
        as_of_date="2026-12-06",
        snapshot_id="snap-big",
    )
    assert len(result.snapshot.models) == count
    assert [entry.canonical_slug for entry in result.quarantine] == ["model-2999"]
    assert _by_slug(result.snapshot)["model-2999"].input_cost_per_million_usd == 3.0


def test_systemic_collapse_still_trips_and_writes_nothing(tmp_path):
    prices = {f"model-{index:02d}": (10.0, 20.0) for index in range(100)}
    previous = _previous(prices)
    candidate = dict(prices)
    for index in range(20):
        candidate[f"model-{index:02d}"] = (5.0, 20.0)
    output = tmp_path / "snapshot.json"
    with pytest.raises(QuarantineTrippedError, match="too widespread|cover"):
        sync_sources(
            previous,
            _openrouter_payload(candidate),
            {},
            as_of_date="2026-12-06",
            snapshot_id="snap-2",
            output_path=output,
        )
    assert not output.exists()


def test_systemic_trip_cannot_be_overridden(tmp_path):
    prices = {f"model-{index:02d}": (10.0, 20.0) for index in range(100)}
    previous = _previous(prices)
    candidate = dict(prices)
    dropped = [f"model-{index:02d}" for index in range(20)]
    for slug in dropped:
        candidate[slug] = (5.0, 20.0)
    output = tmp_path / "snapshot.json"
    with pytest.raises(QuarantineTrippedError):
        sync_sources(
            previous,
            _openrouter_payload(candidate),
            {},
            as_of_date="2026-12-06",
            snapshot_id="snap-2",
            output_path=output,
            override_models=set(dropped),
            override_reason="operator insists",
        )
    assert not output.exists()


# ---------------------------------------------------------------------------
# Cross-source verification
# ---------------------------------------------------------------------------


def test_verified_legitimate_price_cut_is_accepted():
    prices = _fillers()
    prices["model-x"] = (10.0, 20.0)
    previous = _previous(prices)
    candidate = _fillers()
    candidate["model-x"] = (2.0, 20.0)
    result = sync_sources(
        previous,
        _openrouter_payload(candidate),
        _litellm_payload(candidate),
        as_of_date="2026-12-06",
        snapshot_id="snap-2",
    )
    assert _by_slug(result.snapshot)["model-x"].input_cost_per_million_usd == 2.0
    assert result.snapshot.quarantine == ()
    assert len(result.quarantine) == 1
    assert result.quarantine[0].status == "corroborated"
    assert result.quarantine[0].canonical_slug == "model-x"
    changes = [
        change
        for change in result.diff.price_changes
        if change.canonical_slug == "model-x"
    ]
    assert len(changes) == 1
    assert changes[0].change_ratio == pytest.approx(-0.8)


def test_unverified_when_sources_disagree():
    prices = _fillers()
    prices["model-x"] = (10.0, 20.0)
    previous = _previous(prices)
    openrouter_candidate = _fillers()
    openrouter_candidate["model-x"] = (10.0, 20.0)
    litellm_candidate = _fillers()
    litellm_candidate["model-x"] = (2.0, 20.0)
    result = sync_sources(
        previous,
        _openrouter_payload(openrouter_candidate),
        _litellm_payload(litellm_candidate),
        as_of_date="2026-12-06",
        snapshot_id="snap-2",
    )
    # LiteLLM wins the merge, so the candidate says 2.0; OpenRouter still
    # says 10.0, so the drop is not corroborated and stays quarantined.
    assert _by_slug(result.snapshot)["model-x"].input_cost_per_million_usd == 10.0
    assert [entry.status for entry in result.quarantine] == ["quarantined"]


def test_single_source_drop_is_not_verified():
    prices = _fillers()
    prices["model-x"] = (10.0, 20.0)
    previous = _previous(prices)
    candidate = _fillers()
    candidate["model-x"] = (2.0, 20.0)
    result = sync_sources(
        previous,
        _openrouter_payload(candidate),
        _litellm_payload(_fillers()),
        as_of_date="2026-12-06",
        snapshot_id="snap-2",
    )
    assert _by_slug(result.snapshot)["model-x"].input_cost_per_million_usd == 10.0
    assert [entry.status for entry in result.quarantine] == ["quarantined"]


# ---------------------------------------------------------------------------
# Anomaly shapes: jumps, removals, zero and missing values
# ---------------------------------------------------------------------------


def test_price_jump_is_isolated():
    prices = _fillers()
    prices["model-x"] = (1.0, 20.0)
    previous = _previous(prices)
    candidate = _fillers()
    candidate["model-x"] = (25.0, 20.0)
    decision = evaluate_quarantine(
        previous,
        DailySnapshot(
            as_of_date="2026-12-06",
            snapshot_id="snap-2",
            models=tuple(
                _spec(slug, input_cost=pair[0], output_cost=pair[1])
                for slug, pair in sorted(candidate.items())
            ),
        ),
    )
    assert decision.allowed is True
    assert len(decision.isolated) == 1
    assert decision.isolated[0].metric == "input_price_jump"


def test_moderate_hike_is_accepted_without_entry():
    prices = _fillers()
    prices["model-x"] = (10.0, 20.0)
    previous = _previous(prices)
    candidate = _fillers()
    candidate["model-x"] = (12.0, 20.0)
    result = sync_sources(
        previous,
        _openrouter_payload(candidate),
        {},
        as_of_date="2026-12-06",
        snapshot_id="snap-2",
    )
    assert _by_slug(result.snapshot)["model-x"].input_cost_per_million_usd == 12.0
    assert result.quarantine == ()


def test_price_removal_is_quarantined():
    prices = _fillers()
    prices["model-x"] = (10.0, 20.0)
    previous = _previous(prices)
    payload = _openrouter_payload({**_fillers(), "model-x": (10.0, 20.0)})
    for entry in payload["data"]:
        if entry["id"] == "model-x":
            del entry["pricing"]["prompt"]
    result = sync_sources(
        previous,
        payload,
        {},
        as_of_date="2026-12-06",
        snapshot_id="snap-2",
    )
    assert _by_slug(result.snapshot)["model-x"].input_cost_per_million_usd == 10.0
    assert len(result.quarantine) == 1
    assert result.quarantine[0].candidate_value is None
    assert "removed" in result.quarantine[0].reason


def test_drop_to_zero_is_quarantined():
    prices = _fillers()
    prices["model-x"] = (10.0, 20.0)
    previous = _previous(prices)
    candidate = _fillers()
    candidate["model-x"] = (0.0, 20.0)
    result = sync_sources(
        previous,
        _openrouter_payload(candidate),
        {},
        as_of_date="2026-12-06",
        snapshot_id="snap-2",
    )
    assert _by_slug(result.snapshot)["model-x"].input_cost_per_million_usd == 10.0
    assert len(result.quarantine) == 1
    assert result.quarantine[0].change_ratio == pytest.approx(-1.0)


def test_free_tier_baseline_and_new_model_are_not_anomalies():
    prices = _fillers()
    prices["model-free"] = (0.0, 0.0)
    previous = _previous(prices)
    candidate = _fillers()
    candidate["model-free"] = (5.0, 1.0)
    candidate["model-brand-new"] = (0.01, 0.02)
    result = sync_sources(
        previous,
        _openrouter_payload(candidate),
        {},
        as_of_date="2026-12-06",
        snapshot_id="snap-2",
    )
    accepted = _by_slug(result.snapshot)
    assert accepted["model-free"].input_cost_per_million_usd == 5.0
    assert accepted["model-brand-new"].input_cost_per_million_usd == pytest.approx(0.01)
    assert result.quarantine == ()


def test_output_and_cache_fields_are_evaluated():
    prices = _fillers()
    prices["model-x"] = (10.0, 20.0)
    previous = _previous(prices)
    candidate = _fillers()
    candidate["model-x"] = (10.0, 4.0)
    result = sync_sources(
        previous,
        _openrouter_payload(candidate),
        {},
        as_of_date="2026-12-06",
        snapshot_id="snap-2",
    )
    assert _by_slug(result.snapshot)["model-x"].output_cost_per_million_usd == 20.0
    assert len(result.quarantine) == 1
    assert result.quarantine[0].field == "output_cost_per_million_usd"


# ---------------------------------------------------------------------------
# Alias collisions stay deterministic
# ---------------------------------------------------------------------------


def test_alias_collision_resolves_deterministically():
    payload = {
        "data": [
            {
                "id": "gpt-4o-2024-05-13",
                "name": "dated",
                "pricing": {"prompt": 5 / 1_000_000, "completion": 15 / 1_000_000},
                "context_length": 128000,
            },
            {
                "id": "gpt-4o",
                "name": "plain",
                "pricing": {"prompt": 2.5 / 1_000_000, "completion": 10 / 1_000_000},
                "context_length": 128000,
            },
        ]
    }
    reversed_payload = {"data": list(reversed(payload["data"]))}
    first = sync_sources(None, payload, {}, as_of_date="2026-12-06", snapshot_id="s1")
    second = sync_sources(
        None, reversed_payload, {}, as_of_date="2026-12-06", snapshot_id="s1"
    )
    assert [spec.canonical_slug for spec in first.snapshot.models] == ["gpt-4o"]
    assert snapshot_to_dict(first.snapshot) == snapshot_to_dict(second.snapshot)


# ---------------------------------------------------------------------------
# Persistence across runs
# ---------------------------------------------------------------------------


def test_quarantine_persists_and_resolves_across_runs():
    prices = _fillers()
    prices["model-x"] = (10.0, 20.0)
    previous = _previous(prices)
    dropped = _fillers()
    dropped["model-x"] = (2.0, 20.0)

    first = sync_sources(
        previous,
        _openrouter_payload(dropped),
        {},
        as_of_date="2026-12-06",
        snapshot_id="snap-a",
    )
    assert first.snapshot.quarantine[0].first_snapshot_id == "snap-a"

    second = sync_sources(
        first.snapshot,
        _openrouter_payload(dropped),
        {},
        as_of_date="2026-12-07",
        snapshot_id="snap-b",
    )
    assert len(second.snapshot.quarantine) == 1
    entry = second.snapshot.quarantine[0]
    assert entry.first_snapshot_id == "snap-a"
    assert entry.last_snapshot_id == "snap-b"
    assert _by_slug(second.snapshot)["model-x"].input_cost_per_million_usd == 10.0

    reverted = _fillers()
    reverted["model-x"] = (10.0, 20.0)
    third = sync_sources(
        second.snapshot,
        _openrouter_payload(reverted),
        {},
        as_of_date="2026-12-08",
        snapshot_id="snap-c",
    )
    assert third.snapshot.quarantine == ()
    assert third.quarantine == ()


# ---------------------------------------------------------------------------
# Upstream failures
# ---------------------------------------------------------------------------


def test_malformed_feeds_raise_sync_error():
    previous = _previous(_fillers())
    with pytest.raises(SyncError):
        sync_sources(
            previous,
            {"unexpected": []},
            {},
            as_of_date="2026-12-06",
            snapshot_id="snap-2",
        )
    with pytest.raises(SyncError):
        sync_sources(
            previous,
            {"data": [{"id": "model-x", "pricing": {"prompt": "not-a-price"}}]},
            {},
            as_of_date="2026-12-06",
            snapshot_id="snap-2",
        )


def test_fetch_connection_failure_is_bounded_error():
    with pytest.raises(BoundedIOError):
        fetch_bounded_bytes("http://127.0.0.1:1/feed", 1024, timeout_s=2.0)


def test_fetch_timeout_is_bounded_error():
    server = socket.socket()
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server.bind(("127.0.0.1", 0))
    server.listen(1)
    port = server.getsockname()[1]
    stop = threading.Event()

    def hold():
        stop.wait(10)
        server.close()

    thread = threading.Thread(target=hold, daemon=True)
    thread.start()
    try:
        with pytest.raises(BoundedIOError):
            fetch_bounded_bytes(
                f"http://127.0.0.1:{port}/feed", 1024, timeout_s=0.3
            )
    finally:
        stop.set()
        thread.join(timeout=2)


# ---------------------------------------------------------------------------
# Unchanged data, duplicate execution, determinism
# ---------------------------------------------------------------------------


def test_unchanged_snapshot_is_an_empty_diff_success(tmp_path):
    prices = _fillers()
    previous = _previous(prices)
    output = tmp_path / "snapshot.json"
    result = sync_sources(
        previous,
        _openrouter_payload(prices),
        _litellm_payload(prices),
        as_of_date="2026-12-06",
        snapshot_id="snap-2",
        output_path=output,
    )
    assert result.decision.allowed is True
    assert result.diff.is_empty
    assert result.quarantine == ()
    assert result.snapshot.quarantine == ()


def test_duplicate_execution_is_byte_identical(tmp_path):
    prices = _fillers()
    prices["model-x"] = (10.0, 20.0)
    previous = _previous(prices)
    candidate = _fillers()
    candidate["model-x"] = (2.0, 20.0)
    first_path = tmp_path / "first.json"
    second_path = tmp_path / "second.json"
    for path in (first_path, second_path):
        sync_sources(
            previous,
            _openrouter_payload(candidate),
            {},
            as_of_date="2026-12-06",
            snapshot_id="snap-2",
            output_path=path,
        )
    assert first_path.read_bytes() == second_path.read_bytes()


# ---------------------------------------------------------------------------
# Scoped overrides at the sync level
# ---------------------------------------------------------------------------


def test_override_requires_reason_and_known_slugs():
    prices = _fillers()
    prices["model-x"] = (10.0, 20.0)
    previous = _previous(prices)
    candidate = _fillers()
    candidate["model-x"] = (2.0, 20.0)
    with pytest.raises(QuarantineConfigError, match="override_reason"):
        sync_sources(
            previous,
            _openrouter_payload(candidate),
            {},
            as_of_date="2026-12-06",
            snapshot_id="snap-2",
            override_models={"model-x"},
        )
    with pytest.raises(QuarantineConfigError, match="absent from the candidate"):
        sync_sources(
            previous,
            _openrouter_payload(candidate),
            {},
            as_of_date="2026-12-06",
            snapshot_id="snap-2",
            override_models={"model-nope"},
            override_reason="typo check",
        )


def test_scoped_override_accepts_and_records():
    prices = _fillers()
    prices["model-x"] = (10.0, 20.0)
    previous = _previous(prices)
    candidate = _fillers()
    candidate["model-x"] = (2.0, 20.0)
    result = sync_sources(
        previous,
        _openrouter_payload(candidate),
        {},
        as_of_date="2026-12-06",
        snapshot_id="snap-2",
        override_models={"model-x"},
        override_reason="provider announced the cut",
    )
    assert _by_slug(result.snapshot)["model-x"].input_cost_per_million_usd == 2.0
    assert result.snapshot.quarantine == ()
    assert [entry.status for entry in result.quarantine] == ["overridden"]


# ---------------------------------------------------------------------------
# Atomic writes
# ---------------------------------------------------------------------------


def test_interrupted_write_leaves_previous_file_intact(tmp_path, monkeypatch):
    target = tmp_path / "snapshot.json"
    target.write_bytes(b"previous-bytes")

    def fail_replace(src, dst):
        raise OSError("simulated interruption")

    monkeypatch.setattr("llmcostledger.io_guard.os.replace", fail_replace)
    with pytest.raises(OSError, match="simulated interruption"):
        atomic_write_bytes(target, b"new-bytes")
    assert target.read_bytes() == b"previous-bytes"


def test_sync_write_failure_keeps_existing_snapshot(tmp_path, monkeypatch):
    prices = _fillers()
    previous = _previous(prices)
    output = tmp_path / "snapshot.json"
    output.write_bytes(b"accepted-bytes")

    def fail_write(path, data):
        raise OSError("disk gone")

    monkeypatch.setattr("llmcostledger.sources.atomic_write_bytes", fail_write)
    with pytest.raises(OSError, match="disk gone"):
        sync_sources(
            previous,
            _openrouter_payload(prices),
            {},
            as_of_date="2026-12-06",
            snapshot_id="snap-2",
            output_path=output,
        )
    assert output.read_bytes() == b"accepted-bytes"


# ---------------------------------------------------------------------------
# Freshness surfaces: API, site, SDK, CLI, HF export
# ---------------------------------------------------------------------------


def _quarantined_snapshot() -> DailySnapshot:
    prices = _fillers(24)
    prices["model-x"] = (10.0, 20.0)
    previous = _previous(prices)
    candidate = _fillers(24)
    candidate["model-x"] = (2.0, 20.0)
    result = sync_sources(
        previous,
        _openrouter_payload(candidate),
        {},
        as_of_date="2026-12-06",
        snapshot_id="snap-2",
    )
    return result.snapshot


def test_latest_api_marks_stale_models():
    snapshot = _quarantined_snapshot()
    payload = json.loads(
        site_builder.render_latest_api(snapshot, sdk.default_site_config())
    )
    assert payload["snapshot"]["quarantined_models"] == ["model-x"]
    assert payload["snapshot"]["quarantined_model_count"] == 1
    by_slug = {model["canonical_slug"]: model for model in payload["models"]}
    assert by_slug["model-x"]["price_status"] == "stale_quarantined"
    assert by_slug["model-x"]["pricing"]["input_per_million_usd"] == 10.0
    assert by_slug["filler-00"]["price_status"] == "accepted"


def test_model_page_marks_stale_price():
    snapshot = _quarantined_snapshot()
    page = site_builder.render_model_page(
        snapshot, "model-x", sdk.default_site_config()
    )
    assert "Price status: stale" in page
    clean_page = site_builder.render_model_page(
        snapshot, "filler-00", sdk.default_site_config()
    )
    assert "Price status: stale" not in clean_page


def test_sdk_loads_latest_envelope_with_stale_marks():
    snapshot = _quarantined_snapshot()
    payload = json.loads(
        site_builder.render_latest_api(snapshot, sdk.default_site_config())
    )
    loaded = sdk._snapshot_from_latest_payload(payload, "test://latest")
    assert _by_slug(loaded)["model-x"].input_cost_per_million_usd == 10.0


def test_verify_reports_quarantine_consistency():
    snapshot = _quarantined_snapshot()
    report = sdk.verify_snapshot(snapshot)
    assert report.ok
    check = next(c for c in report.checks if c.name == "quarantine_consistent")
    assert check.ok

    bogus = DailySnapshot(
        as_of_date=snapshot.as_of_date,
        snapshot_id=snapshot.snapshot_id,
        models=snapshot.models,
        quarantine=(
            QuarantineEntry(
                canonical_slug="model-absent",
                field="input_cost_per_million_usd",
                previous_value=1.0,
                candidate_value=0.5,
                change_ratio=-0.5,
                source="openrouter",
                reason="test",
                status="quarantined",
                first_snapshot_id="snap-2",
                last_snapshot_id="snap-2",
            ),
        ),
    )
    bad_report = sdk.verify_snapshot(bogus)
    bad_check = next(
        c for c in bad_report.checks if c.name == "quarantine_consistent"
    )
    assert not bad_check.ok
    assert not bad_report.ok


def test_cli_verify_accepts_quarantined_snapshot(tmp_path, capsys):
    snapshot = _quarantined_snapshot()
    path = tmp_path / "snapshot.json"
    path.write_bytes(json.dumps(snapshot_to_dict(snapshot)).encode())
    assert cli.main(["verify", "--snapshot", str(path), "--json"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["ok"] is True


def test_hf_export_marks_stale_rows(tmp_path):
    snapshot = _quarantined_snapshot()
    rows = {row["canonical_slug"]: row for row in snapshot_rows(snapshot)}
    assert rows["model-x"]["price_status"] == "stale_quarantined"
    assert rows["filler-00"]["price_status"] == "accepted"
    result = export_snapshot(snapshot, tmp_path / "hf", parquet=False)
    manifest = json.loads(
        (tmp_path / "hf" / "dataset_manifest.json").read_text()
    )
    assert manifest["quarantined_model_count"] == 1
    assert result.row_count == len(snapshot.models)
    jsonl = (tmp_path / "hf" / "snapshot.jsonl").read_text().splitlines()
    parsed = [json.loads(line) for line in jsonl]
    assert {row["canonical_slug"] for row in parsed} == set(rows)


def test_snapshot_dict_omits_quarantine_when_empty():
    snapshot = _previous(_fillers(2))
    payload = snapshot_to_dict(snapshot)
    assert "quarantine" not in payload
    assert snapshot_from_dict(payload) == snapshot


def test_policy_rejects_invalid_new_thresholds():
    with pytest.raises(QuarantineConfigError):
        QuarantinePolicy(max_anomalous_model_ratio=0.0)
    with pytest.raises(QuarantineConfigError):
        QuarantinePolicy(max_price_jump_ratio=1.0)
    with pytest.raises(QuarantineConfigError):
        QuarantinePolicy(verify_tolerance_ratio=1.0)
