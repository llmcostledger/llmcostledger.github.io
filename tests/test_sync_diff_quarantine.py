"""Offline tests for M3: dual-source sync, diffing, quarantine and drift bridge."""

from __future__ import annotations

import json
import urllib.error

import pytest

from llmcostledger import drift_bridge
from llmcostledger.canonical import canonical_dumpb, sha256_canonical
from llmcostledger.diff_engine import (
    ChangeEntry,
    diff_snapshots,
    render_changelog,
)
from llmcostledger.drift_bridge import (
    DEFAULT_DRIFT_FEED_URL,
    DriftBridgeConfig,
    UrllibTransport,
    fetch_drift_feed,
    parse_drift_feed,
    public_headers,
)
from llmcostledger.errors import (
    BoundedIOError,
    DiffError,
    DriftBridgeError,
    QuarantineConfigError,
    QuarantineTrippedError,
    SyncError,
)
from llmcostledger.models import DailySnapshot, ModelSpec, QuarantineReport
from llmcostledger.quarantine import (
    ANOMALOUS_SHARE_METRIC,
    JUMP_SHARE_METRIC,
    MEDIAN_CACHE_JUMP_METRIC,
    MEDIAN_JUMP_METRIC,
    MEDIAN_OUTPUT_JUMP_METRIC,
    MODEL_COUNT_METRIC,
    PRICE_DROP_METRIC,
    SOURCE_SUPPLY_METRIC,
    QuarantineDecision,
    QuarantinePolicy,
    describe_report,
    enforce_quarantine,
    evaluate_quarantine,
)
from llmcostledger.sources import (
    build_snapshot,
    merge_sources,
    parse_litellm_feed,
    parse_openrouter_feed,
    snapshot_from_dict,
    snapshot_to_dict,
    sync_sources,
)


def _spec(
    slug: str,
    input_cost: float | None = 3.0,
    output_cost: float | None = 15.0,
    cache_cost: float | None = None,
    max_input: int | None = 128000,
    max_output: int | None = 4096,
    source: str = "litellm",
) -> ModelSpec:
    return ModelSpec(
        canonical_slug=slug,
        display_name=slug,
        provider="test",
        source=source,
        input_cost_per_million_usd=input_cost,
        output_cost_per_million_usd=output_cost,
        cache_read_cost_per_million_usd=cache_cost,
        max_input_tokens=max_input,
        max_output_tokens=max_output,
        aliases=(slug,),
    )


def _snapshot(
    specs: list[ModelSpec],
    snapshot_id: str = "snap-1",
    as_of_date: str = "2026-12-03",
) -> DailySnapshot:
    return DailySnapshot(
        as_of_date=as_of_date,
        snapshot_id=snapshot_id,
        models=tuple(specs),
    )


def _openrouter_payload(
    slug: str,
    prompt_per_million: float = 3.0,
    completion_per_million: float = 15.0,
    context_length: int = 128000,
) -> dict:
    return {
        "data": [
            {
                "id": slug,
                "name": slug,
                "pricing": {
                    "prompt": prompt_per_million / 1_000_000,
                    "completion": completion_per_million / 1_000_000,
                },
                "context_length": context_length,
            }
        ]
    }


def _litellm_payload(
    slug: str,
    prompt_per_million: float = 3.0,
    completion_per_million: float = 15.0,
    max_input: int = 128000,
) -> dict:
    return {
        slug: {
            "input_cost_per_token": prompt_per_million / 1_000_000,
            "output_cost_per_token": completion_per_million / 1_000_000,
            "max_input_tokens": max_input,
            "max_output_tokens": 4096,
        }
    }


class _FakeTransport:
    def __init__(self, payload: object) -> None:
        self.payload = payload
        self.calls: list[dict] = []

    def get_json(self, url, *, headers, max_bytes, timeout_s):
        self.calls.append(
            {
                "url": url,
                "headers": dict(headers),
                "max_bytes": max_bytes,
                "timeout_s": timeout_s,
            }
        )
        return self.payload


# --------------------------------------------------------------------------
# sources.py
# --------------------------------------------------------------------------


def test_openrouter_feed_parses_wrapped_payload():
    specs = parse_openrouter_feed(_openrouter_payload("model-a"))
    assert len(specs) == 1
    spec = specs[0]
    assert spec.canonical_slug == "model-a"
    assert spec.source == "openrouter"
    assert spec.input_cost_per_million_usd == pytest.approx(3.0)
    assert spec.output_cost_per_million_usd == pytest.approx(15.0)
    assert spec.max_input_tokens == 128000


def test_openrouter_feed_rejects_payload_without_data():
    with pytest.raises(SyncError, match="no 'data'"):
        parse_openrouter_feed({"models": []})


def test_openrouter_feed_rejects_invalid_entry():
    with pytest.raises(SyncError, match="openrouter entry 0"):
        parse_openrouter_feed({"data": [{"id": "model-a"}]})


def test_litellm_feed_parses_modern_and_legacy_schema():
    payload = {
        "model-modern": {
            "input_cost_per_token": 0.000003,
            "output_cost_per_token": 0.000015,
            "max_input_tokens": 200000,
            "max_output_tokens": 8192,
        },
        "model-legacy": {
            "input_cost_per_token": 0.000001,
            "output_cost_per_token": 0.000002,
            "max_tokens": 4096,
        },
    }
    specs = {spec.canonical_slug: spec for spec in parse_litellm_feed(payload)}
    assert specs["model-modern"].max_input_tokens == 200000
    assert specs["model-modern"].max_output_tokens == 8192
    assert specs["model-legacy"].max_input_tokens == 4096


def test_litellm_feed_rejects_non_object_entry():
    with pytest.raises(SyncError, match="litellm entry 'broken'"):
        parse_litellm_feed({"broken": "not-an-object"})


def test_merge_prefers_litellm_price_and_unions_aliases():
    openrouter = parse_openrouter_feed(
        _openrouter_payload("model-a", prompt_per_million=3.0)
    )
    litellm = parse_litellm_feed(_litellm_payload("model-a", prompt_per_million=2.0))
    merged = merge_sources(openrouter, litellm)
    assert len(merged) == 1
    spec = merged[0]
    assert spec.source == "litellm"
    assert spec.input_cost_per_million_usd == pytest.approx(2.0)
    assert "model-a" in spec.aliases


def test_merge_fills_missing_field_from_openrouter():
    openrouter = parse_openrouter_feed(
        _openrouter_payload("model-a", completion_per_million=15.0)
    )
    litellm_payload = _litellm_payload("model-a")
    del litellm_payload["model-a"]["output_cost_per_token"]
    merged = merge_sources(openrouter, parse_litellm_feed(litellm_payload))
    assert merged[0].output_cost_per_million_usd == pytest.approx(15.0)


def test_merge_keeps_the_larger_context_bound():
    openrouter = parse_openrouter_feed(
        _openrouter_payload("model-a", context_length=200000)
    )
    litellm = parse_litellm_feed(_litellm_payload("model-a", max_input=128000))
    merged = merge_sources(openrouter, litellm)
    assert merged[0].max_input_tokens == 200000


def test_merge_is_order_independent():
    openrouter = parse_openrouter_feed(_openrouter_payload("model-a"))
    litellm = parse_litellm_feed(_litellm_payload("model-b"))
    forward = merge_sources(openrouter, litellm)
    reverse = merge_sources(openrouter, litellm)
    assert [spec.canonical_slug for spec in forward] == ["model-a", "model-b"]
    assert forward == reverse


def test_build_snapshot_rejects_empty_merge():
    with pytest.raises(SyncError, match="merged feed is empty"):
        build_snapshot(
            {"data": []},
            {},
            as_of_date="2026-12-03",
            snapshot_id="snap-empty",
        )


@pytest.mark.parametrize("bad_date", ["2026-13-40", "03-12-2026", "2026-12-3"])
def test_build_snapshot_rejects_bad_date(bad_date):
    with pytest.raises(SyncError, match="as_of_date"):
        build_snapshot(
            _openrouter_payload("model-a"),
            _litellm_payload("model-a"),
            as_of_date=bad_date,
            snapshot_id="snap-1",
        )


def test_build_snapshot_requires_snapshot_id():
    with pytest.raises(SyncError, match="snapshot_id"):
        build_snapshot(
            _openrouter_payload("model-a"),
            _litellm_payload("model-a"),
            as_of_date="2026-12-03",
            snapshot_id="",
        )


def test_snapshot_dict_roundtrip():
    snapshot = build_snapshot(
        _openrouter_payload("model-a"),
        _litellm_payload("model-b"),
        as_of_date="2026-12-03",
        snapshot_id="snap-1",
    )
    restored = snapshot_from_dict(json.loads(canonical_dumpb(snapshot_to_dict(snapshot))))
    assert restored == snapshot


def test_snapshot_from_dict_rejects_unknown_source():
    snapshot = _snapshot([_spec("model-a")])
    payload = snapshot_to_dict(snapshot)
    payload["models"][0]["source"] = "vendor"
    with pytest.raises(SyncError, match="unknown source"):
        snapshot_from_dict(payload)


def test_snapshot_from_dict_rejects_repeated_slug():
    snapshot = _snapshot([_spec("model-a")])
    payload = snapshot_to_dict(snapshot)
    payload["models"].append(dict(payload["models"][0]))
    with pytest.raises(SyncError, match="repeats a canonical slug"):
        snapshot_from_dict(payload)


def test_sync_writes_snapshot_and_empty_first_diff(tmp_path):
    output = tmp_path / "snapshot.json"
    result = sync_sources(
        None,
        _openrouter_payload("model-a"),
        _litellm_payload("model-b"),
        as_of_date="2026-12-03",
        snapshot_id="snap-1",
        output_path=output,
    )
    assert result.written_path == str(output)
    assert result.diff.is_empty
    assert result.diff.previous_snapshot_id is None
    written = output.read_bytes()
    assert written == canonical_dumpb(snapshot_to_dict(result.snapshot))
    assert snapshot_from_dict(json.loads(written)) == result.snapshot


def test_sync_blocks_model_drop_and_leaves_no_file(tmp_path):
    previous = _snapshot([_spec(f"model-{index:02d}") for index in range(10)])
    output = tmp_path / "snapshot.json"
    with pytest.raises(QuarantineTrippedError, match="model count"):
        sync_sources(
            previous,
            _openrouter_payload("model-00"),
            _litellm_payload("model-01"),
            as_of_date="2026-12-03",
            snapshot_id="snap-2",
            output_path=output,
        )
    assert not output.exists()


def test_sync_blanket_force_override_is_rejected(tmp_path):
    # The blanket override was removed: it used to let even a systemic
    # model-count collapse through. Passing it now is a config error, and
    # a scoped override cannot bypass a systemic trip either.
    previous = _snapshot([_spec(f"model-{index:02d}") for index in range(10)])
    output = tmp_path / "snapshot.json"
    with pytest.raises(QuarantineConfigError, match="blanket force_override"):
        sync_sources(
            previous,
            _openrouter_payload("model-00"),
            _litellm_payload("model-01"),
            as_of_date="2026-12-03",
            snapshot_id="snap-2",
            output_path=output,
            force_override=True,
        )
    assert not output.exists()
    with pytest.raises(QuarantineTrippedError, match="model count"):
        sync_sources(
            previous,
            _openrouter_payload("model-00"),
            _litellm_payload("model-01"),
            as_of_date="2026-12-03",
            snapshot_id="snap-2",
            output_path=output,
            override_models={"model-00"},
            override_reason="operator accepted the smaller catalog",
        )
    assert not output.exists()


def test_sync_reports_price_drop_in_diff():
    previous = _snapshot([_spec("model-a", input_cost=10.0)])
    result = sync_sources(
        previous,
        _openrouter_payload("model-a", prompt_per_million=10.0),
        _litellm_payload("model-a", prompt_per_million=8.0),
        as_of_date="2026-12-03",
        snapshot_id="snap-2",
    )
    assert len(result.diff.price_changes) == 1
    change = result.diff.price_changes[0]
    assert change.field == "input_cost_per_million_usd"
    assert change.change_ratio == pytest.approx(-0.2)


# --------------------------------------------------------------------------
# diff_engine.py
# --------------------------------------------------------------------------


def test_diff_detects_price_drop_and_hike():
    previous = _snapshot(
        [_spec("model-a", input_cost=10.0), _spec("model-b", output_cost=15.0)]
    )
    current = _snapshot(
        [_spec("model-a", input_cost=8.0), _spec("model-b", output_cost=18.0)],
        snapshot_id="snap-2",
    )
    diff = diff_snapshots(previous, current)
    assert [(c.canonical_slug, c.field) for c in diff.price_changes] == [
        ("model-a", "input_cost_per_million_usd"),
        ("model-b", "output_cost_per_million_usd"),
    ]
    assert diff.price_changes[0].change_ratio == pytest.approx(-0.2)
    assert diff.price_changes[1].change_ratio == pytest.approx(0.2)


def test_diff_detects_context_change():
    previous = _snapshot([_spec("model-a", max_input=128000)])
    current = _snapshot([_spec("model-a", max_input=200000)], snapshot_id="snap-2")
    diff = diff_snapshots(previous, current)
    assert diff.price_changes == ()
    assert diff.structural_changes == (
        ChangeEntry(
            change_type="context_change",
            canonical_slug="model-a",
            field="max_input_tokens",
            old_value=128000,
            new_value=200000,
        ),
    )


def test_diff_detects_deprecation_and_addition():
    previous = _snapshot([_spec("model-old")])
    current = _snapshot([_spec("model-new")], snapshot_id="snap-2")
    diff = diff_snapshots(previous, current)
    assert [c.change_type for c in diff.structural_changes] == [
        "addition",
        "deprecation",
    ]


def test_diff_records_price_gain_from_none():
    previous = _snapshot([_spec("model-a", input_cost=None)])
    current = _snapshot([_spec("model-a", input_cost=5.0)], snapshot_id="snap-2")
    diff = diff_snapshots(previous, current)
    assert not diff.is_empty
    assert len(diff.price_changes) == 1
    change = diff.price_changes[0]
    assert change.field == "input_cost_per_million_usd"
    assert change.old_value is None
    assert change.new_value == 5.0
    assert change.change_ratio is None


def test_diff_records_cache_price_gain_from_none():
    # The GPT-4o shape: a cache-read price appears where none was declared.
    previous = _snapshot([_spec("model-a", cache_cost=None)])
    current = _snapshot([_spec("model-a", cache_cost=1.25)], snapshot_id="snap-2")
    diff = diff_snapshots(previous, current)
    assert not diff.is_empty
    assert len(diff.price_changes) == 1
    change = diff.price_changes[0]
    assert change.field == "cache_read_cost_per_million_usd"
    assert change.old_value is None
    assert change.new_value == 1.25
    assert change.change_ratio is None


def test_diff_records_price_loss_to_none():
    previous = _snapshot([_spec("model-a", output_cost=1.25)])
    current = _snapshot([_spec("model-a", output_cost=None)], snapshot_id="snap-2")
    diff = diff_snapshots(previous, current)
    assert not diff.is_empty
    assert len(diff.price_changes) == 1
    change = diff.price_changes[0]
    assert change.field == "output_cost_per_million_usd"
    assert change.old_value == 1.25
    assert change.new_value is None
    assert change.change_ratio is None


def test_diff_records_none_transitions_on_every_price_field():
    previous = _snapshot(
        [_spec("model-a", input_cost=None, output_cost=2.0, cache_cost=0.5)]
    )
    current = _snapshot(
        [_spec("model-a", input_cost=1.0, output_cost=None, cache_cost=None)],
        snapshot_id="snap-2",
    )
    diff = diff_snapshots(previous, current)
    by_field = {c.field: c for c in diff.price_changes}
    assert set(by_field) == {
        "input_cost_per_million_usd",
        "output_cost_per_million_usd",
        "cache_read_cost_per_million_usd",
    }
    assert all(c.change_ratio is None for c in diff.price_changes)
    assert by_field["input_cost_per_million_usd"].old_value is None
    assert by_field["output_cost_per_million_usd"].new_value is None
    assert by_field["cache_read_cost_per_million_usd"].new_value is None


def test_render_changelog_labels_none_transitions():
    previous = _snapshot([_spec("model-a", input_cost=None, cache_cost=1.25)])
    current = _snapshot(
        [_spec("model-a", input_cost=5.0, cache_cost=None)], snapshot_id="snap-2"
    )
    text = render_changelog(diff_snapshots(previous, current))
    assert "price_set model-a input_cost_per_million_usd: none -> 5 (n/a)" in text
    assert (
        "price_removed model-a cache_read_cost_per_million_usd: 1.25 -> none (n/a)"
        in text
    )


def test_quarantine_ignores_none_prices_in_median_pairing():
    # model-a gains an input price; only model-b is paired for the median,
    # so the median ratio stays 1.0 and nothing trips or crashes.
    previous = _snapshot(
        [_spec("model-a", input_cost=None), _spec("model-b", input_cost=10.0)]
    )
    current = _snapshot(
        [_spec("model-a", input_cost=1.25), _spec("model-b", input_cost=10.0)],
        snapshot_id="snap-2",
    )
    decision = evaluate_quarantine(previous, current)
    assert decision.allowed
    median_signal = next(
        s for s in decision.signals if s.metric == MEDIAN_JUMP_METRIC
    )
    assert median_signal.observed == 1.0


def test_diff_of_first_snapshot_is_empty():
    diff = diff_snapshots(None, _snapshot([_spec("model-a")]))
    assert diff.is_empty
    assert diff.previous_snapshot_id is None


def test_diff_is_order_independent():
    first = _snapshot([_spec("model-b"), _spec("model-a")])
    second = _snapshot([_spec("model-a"), _spec("model-b")], snapshot_id="snap-2")
    assert diff_snapshots(first, second).is_empty


def test_diff_rejects_duplicate_model():
    snapshot = _snapshot([_spec("model-a"), _spec("model-a")])
    with pytest.raises(DiffError, match="repeats model"):
        diff_snapshots(snapshot, snapshot)


def test_changelog_renders_user_facing_lines():
    previous = _snapshot([_spec("model-a", input_cost=10.0), _spec("model-old")])
    current = _snapshot(
        [_spec("model-a", input_cost=8.0), _spec("model-new")], snapshot_id="snap-2"
    )
    text = render_changelog(diff_snapshots(previous, current))
    assert text.startswith("## snap-1 -> snap-2\n")
    assert (
        "- price_drop model-a input_cost_per_million_usd: 10 -> 8 (-20.0%)"
        in text
    )
    assert "- addition model-new" in text
    assert "- deprecation model-old" in text


def test_changelog_for_empty_diff():
    text = render_changelog(
        diff_snapshots(_snapshot([_spec("model-a")]), _snapshot([_spec("model-a")]))
    )
    assert text == "## snap-1 -> snap-1\n- no changes\n"


# --------------------------------------------------------------------------
# quarantine.py
# --------------------------------------------------------------------------


def test_model_drop_above_threshold_trips():
    previous = _snapshot([_spec(f"model-{index:02d}") for index in range(20)])
    candidate = _snapshot(
        [_spec(f"model-{index:02d}") for index in range(12)], snapshot_id="snap-2"
    )
    decision = evaluate_quarantine(previous, candidate)
    assert decision.allowed is False
    assert decision.report is not None
    assert decision.report.metric == MODEL_COUNT_METRIC
    assert decision.report.observed == pytest.approx(0.4)


def test_model_drop_exactly_at_threshold_passes():
    previous = _snapshot([_spec(f"model-{index:02d}") for index in range(20)])
    candidate = _snapshot(
        [_spec(f"model-{index:02d}") for index in range(13)], snapshot_id="snap-2"
    )
    decision = evaluate_quarantine(previous, candidate)
    assert decision.allowed is True
    assert decision.report is None


def test_price_drop_above_threshold_trips():
    previous = _snapshot([_spec("model-a", input_cost=10.0)])
    candidate = _snapshot([_spec("model-a", input_cost=6.4)], snapshot_id="snap-2")
    decision = evaluate_quarantine(previous, candidate)
    assert decision.allowed is False
    assert decision.report is not None
    assert decision.report.metric == PRICE_DROP_METRIC
    assert decision.report.observed == pytest.approx(0.36)


def test_price_drop_exactly_at_threshold_passes():
    previous = _snapshot([_spec("model-a", input_cost=10.0)])
    candidate = _snapshot([_spec("model-a", input_cost=6.5)], snapshot_id="snap-2")
    decision = evaluate_quarantine(previous, candidate)
    assert decision.allowed is True


def test_median_jump_above_ten_x_trips():
    previous = _snapshot(
        [
            _spec("model-a", input_cost=1.0),
            _spec("model-b", input_cost=2.0),
            _spec("model-c", input_cost=3.0),
        ]
    )
    candidate = _snapshot(
        [
            _spec("model-a", input_cost=21.0),
            _spec("model-b", input_cost=21.0),
            _spec("model-c", input_cost=21.0),
        ],
        snapshot_id="snap-2",
    )
    decision = evaluate_quarantine(previous, candidate)
    assert decision.allowed is False
    assert decision.report is not None
    assert decision.report.metric == MEDIAN_JUMP_METRIC
    assert decision.report.observed == pytest.approx(10.5)


def test_catalog_wide_ten_x_jump_trips_on_breadth():
    # Every model repriced to the same 20.0: the median input ratio is
    # exactly 10 (the median signal alone would not trip), but a jump of
    # more than 2x on every model in the catalog is the breadth signal's
    # case: no genuine overnight event reprices the whole catalog at
    # once, so the run fails closed.
    previous = _snapshot(
        [
            _spec("model-a", input_cost=1.0),
            _spec("model-b", input_cost=2.0),
            _spec("model-c", input_cost=3.0),
        ]
    )
    candidate = _snapshot(
        [
            _spec("model-a", input_cost=20.0),
            _spec("model-b", input_cost=20.0),
            _spec("model-c", input_cost=20.0),
        ],
        snapshot_id="snap-2",
    )
    decision = evaluate_quarantine(previous, candidate)
    assert decision.allowed is False
    assert decision.report is not None
    assert decision.report.metric == JUMP_SHARE_METRIC
    assert decision.report.observed == pytest.approx(1.0)


def test_blanket_force_override_is_rejected():
    previous = _snapshot([_spec("model-a", input_cost=10.0)])
    candidate = _snapshot([_spec("model-a", input_cost=1.0)], snapshot_id="snap-2")
    with pytest.raises(QuarantineConfigError, match="blanket force_override"):
        evaluate_quarantine(previous, candidate, force_override=True)


def test_scoped_override_accepts_named_model_and_records_it():
    specs = [_spec(f"model-{index:02d}", input_cost=10.0) for index in range(30)]
    previous = _snapshot(specs)
    candidate_specs = [_spec(f"model-{index:02d}", input_cost=10.0) for index in range(30)]
    candidate_specs[0] = _spec("model-00", input_cost=1.0)
    candidate = _snapshot(candidate_specs, snapshot_id="snap-2")
    decision = evaluate_quarantine(
        previous,
        candidate,
        override_models={"model-00"},
        override_reason="provider confirmed the new price",
    )
    assert decision.allowed is True
    assert decision.report is None
    assert decision.isolated == ()
    assert len(decision.overridden) == 1
    assert decision.overridden[0].canonical_slug == "model-00"
    assert decision.overridden[0].field == "input_cost_per_million_usd"


def test_first_snapshot_is_never_quarantined():
    decision = evaluate_quarantine(None, _snapshot([_spec("model-a")]))
    assert decision.allowed is True
    assert decision.report is None
    assert [signal.metric for signal in decision.signals] == [
        MODEL_COUNT_METRIC,
        SOURCE_SUPPLY_METRIC,
        MEDIAN_JUMP_METRIC,
        MEDIAN_OUTPUT_JUMP_METRIC,
        MEDIAN_CACHE_JUMP_METRIC,
        PRICE_DROP_METRIC,
        ANOMALOUS_SHARE_METRIC,
        JUMP_SHARE_METRIC,
    ]


def test_enforce_raises_on_blocked_decision():
    previous = _snapshot([_spec("model-a", input_cost=10.0)])
    candidate = _snapshot([_spec("model-a", input_cost=1.0)], snapshot_id="snap-2")
    decision = evaluate_quarantine(previous, candidate)
    with pytest.raises(QuarantineTrippedError, match="snap-2"):
        enforce_quarantine(decision)


def test_enforce_passes_on_allowed_decision():
    enforce_quarantine(
        QuarantineDecision(
            allowed=True,
            force_override=False,
            report=None,
            signals=(),
        )
    )


def test_describe_report_is_plain_text():
    report = QuarantineReport(
        reason="model count fell",
        metric=MODEL_COUNT_METRIC,
        observed=0.4,
        threshold=0.35,
        snapshot_id="snap-9",
    )
    text = describe_report(report)
    assert text == (
        "snapshot snap-9 quarantined on model_count_drop: "
        "observed 0.4, threshold 0.35; model count fell"
    )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"max_model_drop_ratio": 0.0},
        {"max_model_drop_ratio": 1.0},
        {"max_price_drop_ratio": float("nan")},
        {"max_median_price_jump_ratio": 1.0},
        {"max_median_price_jump_ratio": True},
    ],
)
def test_policy_rejects_invalid_thresholds(kwargs):
    with pytest.raises(QuarantineConfigError):
        QuarantinePolicy(**kwargs)


# --------------------------------------------------------------------------
# drift_bridge.py
# --------------------------------------------------------------------------


def _drift_payload() -> dict:
    return {
        "generated_at_utc": "2026-12-03T00:00:00Z",
        "models": [
            {"canonical_slug": "model-b", "open_weights": True},
            {
                "canonical_slug": "openai/model-a",
                "open_weights": False,
                "last_updated_utc": "2026-11-30T00:00:00Z",
                "notes": "weights published",
            },
        ],
    }


def test_fetch_uses_zero_token_bounded_get():
    transport = _FakeTransport(_drift_payload())
    feed = fetch_drift_feed(transport)
    assert feed.model_count == 2
    assert len(transport.calls) == 1
    call = transport.calls[0]
    assert call["url"] == DEFAULT_DRIFT_FEED_URL
    assert call["headers"] == {
        "Accept": "application/json",
        "User-Agent": "llmcostledger-drift-bridge/0.1",
    }
    assert "Authorization" not in call["headers"]
    assert call["max_bytes"] == 2_000_000
    assert call["timeout_s"] == 15.0


def test_fetch_parses_entries_and_hashes_payload():
    payload = _drift_payload()
    feed = fetch_drift_feed(_FakeTransport(payload))
    assert feed.generated_at_utc == "2026-12-03T00:00:00Z"
    assert feed.slugs == ("model-a", "model-b")
    assert feed.entries[0].last_updated_utc == "2026-11-30T00:00:00Z"
    assert feed.entries[0].notes == "weights published"
    assert feed.feed_hash == sha256_canonical(payload)


def test_fetch_respects_custom_bounds():
    transport = _FakeTransport(_drift_payload())
    config = DriftBridgeConfig(
        url="https://example-space.hf.space/drift_feed.json",
        max_bytes=4096,
        timeout_s=2.5,
    )
    feed = fetch_drift_feed(transport, config)
    assert feed.source_url == "https://example-space.hf.space/drift_feed.json"
    assert transport.calls[0]["max_bytes"] == 4096
    assert transport.calls[0]["timeout_s"] == 2.5


def test_fetch_rejects_non_object_payload():
    with pytest.raises(DriftBridgeError, match="JSON object"):
        parse_drift_feed([], source_url=DEFAULT_DRIFT_FEED_URL)


def test_fetch_rejects_missing_models_list():
    with pytest.raises(DriftBridgeError, match="'models' must be a list"):
        parse_drift_feed({}, source_url=DEFAULT_DRIFT_FEED_URL)


def test_parse_rejects_duplicate_slug_after_canonicalization():
    payload = {
        "models": [
            {"canonical_slug": "model-a"},
            {"canonical_slug": "openai/model-a"},
        ]
    }
    with pytest.raises(DriftBridgeError, match="repeats model"):
        parse_drift_feed(payload, source_url=DEFAULT_DRIFT_FEED_URL)


@pytest.mark.parametrize(
    "payload",
    [
        {"models": ["model-a"]},
        {"models": [{}]},
        {"models": [{"canonical_slug": ""}]},
        {"models": [{"canonical_slug": "model-a", "open_weights": "yes"}]},
        {"models": [{"canonical_slug": "model-a", "notes": 5}]},
        {"models": [{"canonical_slug": "model-a", "last_updated_utc": ""}]},
        {"models": [], "generated_at_utc": ""},
    ],
)
def test_parse_rejects_malformed_entries(payload):
    with pytest.raises(DriftBridgeError):
        parse_drift_feed(payload, source_url=DEFAULT_DRIFT_FEED_URL)


@pytest.mark.parametrize(
    "url",
    [
        "http://llmcostledger-drift.hf.space/drift_feed.json",
        "https://example.com/drift_feed.json",
        "https://token@llmcostledger-drift.hf.space/drift_feed.json",
    ],
)
def test_config_rejects_unsafe_urls(url):
    with pytest.raises(DriftBridgeError):
        DriftBridgeConfig(url=url)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"max_bytes": 0},
        {"max_bytes": -5},
        {"timeout_s": 0},
        {"timeout_s": float("inf")},
    ],
)
def test_config_rejects_bad_bounds(kwargs):
    with pytest.raises(DriftBridgeError):
        DriftBridgeConfig(**kwargs)


def test_public_headers_never_carry_a_token():
    headers = public_headers()
    assert set(headers) == {"Accept", "User-Agent"}


def test_urllib_transport_wraps_http_error(monkeypatch):
    def _raise_http(*args, **kwargs):
        raise urllib.error.HTTPError(
            url=DEFAULT_DRIFT_FEED_URL,
            code=404,
            msg="Not Found",
            hdrs=None,
            fp=None,
        )

    monkeypatch.setattr(drift_bridge, "fetch_bounded_bytes", _raise_http)
    with pytest.raises(DriftBridgeError, match="HTTP 404"):
        UrllibTransport().get_json(
            DEFAULT_DRIFT_FEED_URL,
            headers=public_headers(),
            max_bytes=1024,
            timeout_s=1.0,
        )


def test_urllib_transport_rejects_invalid_json(monkeypatch):
    monkeypatch.setattr(
        drift_bridge,
        "fetch_bounded_bytes",
        lambda url, max_bytes, timeout_s, headers: b"not json",
    )
    with pytest.raises(DriftBridgeError, match="not valid JSON"):
        UrllibTransport().get_json(
            DEFAULT_DRIFT_FEED_URL,
            headers=public_headers(),
            max_bytes=1024,
            timeout_s=1.0,
        )


def test_urllib_transport_propagates_byte_cap(monkeypatch):
    def _raise_cap(*args, **kwargs):
        raise BoundedIOError("response exceeded max_bytes=1024")

    monkeypatch.setattr(drift_bridge, "fetch_bounded_bytes", _raise_cap)
    with pytest.raises(BoundedIOError, match="max_bytes"):
        UrllibTransport().get_json(
            DEFAULT_DRIFT_FEED_URL,
            headers=public_headers(),
            max_bytes=1024,
            timeout_s=1.0,
        )


# ---------------------------------------------------------------------------
# Live-feed regressions: string prices, routing sentinels, sample_spec
# ---------------------------------------------------------------------------


def test_openrouter_string_prices_parse() -> None:
    payload = {
        "data": [
            {
                "id": "vendor/string-priced",
                "name": "String Priced",
                "pricing": {
                    "prompt": "0.000003",
                    "completion": "0.000015",
                    "input_cache_read": "0.0000015",
                },
                "context_length": 128000,
            }
        ]
    }
    specs = parse_openrouter_feed(payload)
    assert len(specs) == 1
    assert specs[0].input_cost_per_million_usd == pytest.approx(3.0)
    assert specs[0].output_cost_per_million_usd == pytest.approx(15.0)
    assert specs[0].cache_read_cost_per_million_usd == pytest.approx(1.5)


def test_openrouter_negative_price_sentinel_is_skipped() -> None:
    payload = {
        "data": [
            {
                "id": "openrouter/auto",
                "name": "Auto Router",
                "pricing": {"prompt": "-1", "completion": "-1"},
                "context_length": 128000,
            },
            {
                "id": "vendor/real-model",
                "name": "Real Model",
                "pricing": {"prompt": "0.000003", "completion": "0.000015"},
                "context_length": 64000,
            },
        ]
    }
    skipped: list = []
    specs = parse_openrouter_feed(payload, skipped)
    assert [spec.canonical_slug for spec in specs] == ["vendor/real-model"]
    assert len(skipped) == 1
    assert skipped[0].source == "openrouter"
    assert skipped[0].identifier == "openrouter/auto"
    assert "sentinel" in skipped[0].reason


def test_litellm_sample_spec_is_skipped() -> None:
    payload = {
        "sample_spec": {
            "max_input_tokens": "max input tokens, if the provider specifies it",
            "max_output_tokens": "max output tokens, if the provider specifies it",
            "input_cost_per_token": 0.0,
            "output_cost_per_token": 0.0,
        },
        "gpt-4o": {
            "max_input_tokens": 128000,
            "max_output_tokens": 16384,
            "input_cost_per_token": 2.5e-6,
            "output_cost_per_token": 10e-6,
        },
    }
    skipped: list = []
    specs = parse_litellm_feed(payload, skipped)
    assert [spec.canonical_slug for spec in specs] == ["gpt-4o"]
    assert len(skipped) == 1
    assert skipped[0].source == "litellm"
    assert skipped[0].identifier == "sample_spec"


def test_sync_result_records_skipped_entries() -> None:
    openrouter_payload = {
        "data": [
            {
                "id": "openrouter/auto",
                "name": "Auto Router",
                "pricing": {"prompt": "-1", "completion": "-1"},
                "context_length": 128000,
            },
            {
                "id": "vendor/real-model",
                "name": "Real Model",
                "pricing": {"prompt": "0.000003", "completion": "0.000015"},
                "context_length": 64000,
            },
        ]
    }
    litellm_payload = {
        "sample_spec": {
            "max_input_tokens": "max input tokens, if the provider specifies it",
        },
        "vendor/real-model": {
            "max_input_tokens": 64000,
            "input_cost_per_token": 3e-6,
            "output_cost_per_token": 15e-6,
        },
    }
    result = sync_sources(
        None,
        openrouter_payload,
        litellm_payload,
        as_of_date="2026-12-04",
        snapshot_id="skip-check",
    )
    assert len(result.snapshot.models) == 1
    assert {(entry.source, entry.identifier) for entry in result.skipped} == {
        ("openrouter", "openrouter/auto"),
        ("litellm", "sample_spec"),
    }
