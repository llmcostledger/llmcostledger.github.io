"""Tests for the M5 CLI, bundled seed snapshot and live-sync SDK."""

from __future__ import annotations

import json
import sys
from datetime import UTC, datetime
from pathlib import Path

import pytest

from llmcostledger import (
    __version__,
    breakeven,
    cli,
    hf_export,
    pricing,
    sdk,
    site_builder,
    vram,
)
from llmcostledger.errors import (
    BreakEvenError,
    ExportError,
    PricingError,
    SdkError,
    VramError,
)
from llmcostledger.models import DailySnapshot, ModelSpec

NOW = datetime(2025, 6, 2, 1, 2, 3, tzinfo=UTC)
SEED_PATH = Path(__file__).resolve().parents[1] / "src" / "llmcostledger" / "data" / "snapshot_seed.json"


def _spec(
    slug: str = "openai/gpt-4o",
    *,
    input_cost: float | None = 2.5,
    output_cost: float | None = 10.0,
    cache_cost: float | None = 1.25,
    max_input: int | None = 128000,
    max_output: int | None = 16384,
) -> ModelSpec:
    return ModelSpec(
        canonical_slug=slug,
        display_name=slug,
        provider="Test",
        source="litellm",
        input_cost_per_million_usd=input_cost,
        output_cost_per_million_usd=output_cost,
        cache_read_cost_per_million_usd=cache_cost,
        max_input_tokens=max_input,
        max_output_tokens=max_output,
        aliases=(),
    )


def _seed_dict() -> dict:
    return json.loads(SEED_PATH.read_text(encoding="utf-8"))


def _latest_envelope() -> dict:
    return {
        "snapshot": {"snapshot_id": "2025-06-02", "as_of_date": "2025-06-02"},
        "models": [
            {
                "canonical_slug": "openai/gpt-4o",
                "display_name": "GPT-4o",
                "provider": "OpenAI",
                "source": "litellm",
                "aliases": ["gpt-4o"],
                "pricing": {
                    "input_per_million_usd": 2.6,
                    "output_per_million_usd": 10.0,
                    "cache_read_per_million_usd": 1.3,
                },
                "context": {"max_input_tokens": 128000, "max_output_tokens": 16384},
            }
        ],
    }


def _write_json(path: Path, payload: object) -> Path:
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


# ---------------------------------------------------------------- seed content


def test_seed_snapshot_file_ships_inside_the_package() -> None:
    path = sdk.seed_snapshot_path()
    assert path.is_file()
    assert path.parent.name == "data"
    assert path.name == "snapshot_seed.json"
    assert path.stat().st_size < sdk.MAX_SEED_BYTES


def test_seed_snapshot_has_expected_identity_and_models() -> None:
    snapshot = sdk.load_seed_snapshot()
    assert snapshot.snapshot_id == "seed-2025-06-01"
    assert snapshot.as_of_date == "2025-06-01"
    assert len(snapshot.models) == 13
    slugs = {spec.canonical_slug for spec in snapshot.models}
    assert "openai/gpt-4o" in slugs
    assert "meta/llama-3.3-70b-instruct" in slugs


def test_every_seed_model_carries_input_and_output_prices() -> None:
    snapshot = sdk.load_seed_snapshot()
    for spec in snapshot.models:
        assert spec.input_cost_per_million_usd is not None
        assert spec.output_cost_per_million_usd is not None
        assert spec.input_cost_per_million_usd >= 0.0
        assert spec.max_input_tokens is not None


def test_seed_is_ascii_only() -> None:
    seed_path = sdk.seed_snapshot_path()
    seed_path.read_bytes().decode("ascii")


def test_verify_accepts_the_seed_snapshot() -> None:
    report = sdk.verify_snapshot(sdk.load_seed_snapshot())
    assert report.ok
    assert report.model_count == 13
    assert report.failed() == ()
    assert len(report.digest) == 64
    names = [check.name for check in report.checks]
    assert names == [
        "identity",
        "models_present",
        "unique_slugs",
        "priced_models",
        "prices_finite_non_negative",
        "cache_read_not_above_input",
        "context_windows",
        "quarantine_consistent",
        "acceptance_consistent",
        "ledger_values_match",
    ]


def test_snapshot_digest_is_stable_across_loads() -> None:
    first = sdk.snapshot_digest(sdk.load_seed_snapshot())
    second = sdk.snapshot_digest(sdk.load_seed_snapshot())
    assert first == second


def test_verify_rejects_cache_read_above_input() -> None:
    snapshot = DailySnapshot(
        as_of_date="2025-06-02",
        snapshot_id="bad-cache",
        models=(_spec(cache_cost=3.0),),
    )
    report = sdk.verify_snapshot(snapshot)
    assert not report.ok
    failed = {check.name: check for check in report.failed()}
    assert "cache_read_not_above_input" in failed
    assert "openai/gpt-4o" in failed["cache_read_not_above_input"].detail


def test_verify_accepts_output_window_reported_as_total_context() -> None:
    # Providers such as Databricks publish max_output_tokens as the total
    # context window (1,048,576) just above the input limit (1,000,000);
    # the two fields are independent limits, not a containment pair.
    snapshot = DailySnapshot(
        as_of_date="2025-06-02",
        snapshot_id="total-window",
        models=(_spec(max_input=1_000_000, max_output=1_048_576),),
    )
    report = sdk.verify_snapshot(snapshot)
    assert "context_windows" not in {check.name for check in report.failed()}


def test_verify_rejects_negative_window() -> None:
    snapshot = DailySnapshot(
        as_of_date="2025-06-02",
        snapshot_id="bad-window",
        models=(_spec(max_input=-1),),
    )
    report = sdk.verify_snapshot(snapshot)
    assert not report.ok
    assert "context_windows" in {check.name for check in report.failed()}


def test_verify_accepts_zero_window_for_not_applicable_side() -> None:
    # Embedding and moderation records publish 0 for the side that does not
    # apply (no generated output); that is a declared value, not corruption.
    snapshot = DailySnapshot(
        as_of_date="2025-06-02",
        snapshot_id="zero-window",
        models=(_spec(max_input=8192, max_output=0),),
    )
    report = sdk.verify_snapshot(snapshot)
    assert "context_windows" not in {check.name for check in report.failed()}


def test_verify_accepts_cache_price_within_rounding_tolerance() -> None:
    # A rounded cache price (0.3) next to a precise input price (0.2954) is
    # provider rounding, not corrupt data.
    snapshot = DailySnapshot(
        as_of_date="2025-06-02",
        snapshot_id="rounded-cache",
        models=(_spec(input_cost=0.2954, cache_cost=0.3),),
    )
    report = sdk.verify_snapshot(snapshot)
    assert "cache_read_not_above_input" not in {
        check.name for check in report.failed()
    }


def test_verify_rejects_empty_snapshot() -> None:
    snapshot = DailySnapshot(
        as_of_date="2025-06-02", snapshot_id="empty", models=()
    )
    report = sdk.verify_snapshot(snapshot)
    assert not report.ok
    assert "models_present" in {check.name for check in report.failed()}


# ---------------------------------------------------------------- model lookup


def test_find_model_exact_canonical_slug() -> None:
    spec = sdk.find_model(sdk.load_seed_snapshot(), "openai/gpt-4o")
    assert spec.canonical_slug == "openai/gpt-4o"


def test_find_model_alias() -> None:
    spec = sdk.find_model(sdk.load_seed_snapshot(), "llama-3.3-70b")
    assert spec.canonical_slug == "meta/llama-3.3-70b-instruct"


def test_find_model_display_name_case_insensitive() -> None:
    spec = sdk.find_model(sdk.load_seed_snapshot(), "claude 3.5 sonnet")
    assert spec.canonical_slug == "anthropic/claude-3-5-sonnet"


def test_find_model_slug_suffix() -> None:
    spec = sdk.find_model(sdk.load_seed_snapshot(), "gpt-4o-mini")
    assert spec.canonical_slug == "openai/gpt-4o-mini"


def _live_style_snapshot() -> DailySnapshot:
    """A small catalog in the shape the live merged feeds produce: the
    best-known models under bare slugs, plus reseller-prefixed listings of
    the same base models."""
    return DailySnapshot(
        as_of_date="2026-12-04",
        snapshot_id="live-test",
        models=(
            _spec("abliteration/abliterated-model"),
            _spec("gpt-4o"),
            _spec("llama-3.1-8b-instruct"),
            _spec("llama-3.3-70b-instruct"),
            _spec("scaleway/meta/llama-3.3-70b-instruct"),
        ),
    )


def test_find_model_provider_qualified_seed_id_resolves_to_bare_slug() -> None:
    snapshot = _live_style_snapshot()
    spec = sdk.find_model(snapshot, "openai/gpt-4o")
    assert spec.canonical_slug == "gpt-4o"
    spec = sdk.find_model(snapshot, "meta/llama-3.1-8b-instruct")
    assert spec.canonical_slug == "llama-3.1-8b-instruct"


def test_find_model_tail_match_prefers_primary_over_reseller() -> None:
    snapshot = _live_style_snapshot()
    spec = sdk.find_model(snapshot, "meta/llama-3.3-70b-instruct")
    assert spec.canonical_slug == "llama-3.3-70b-instruct"


def test_find_model_feed_form_identifier_resolves() -> None:
    snapshot = _live_style_snapshot()
    spec = sdk.find_model(snapshot, "meta-llama/llama-3.3-70b-instruct")
    assert spec.canonical_slug == "llama-3.3-70b-instruct"


def test_find_model_unknown_names_the_snapshot() -> None:
    with pytest.raises(SdkError, match="not in snapshot seed-2025-06-01"):
        sdk.find_model(sdk.load_seed_snapshot(), "no-such-model")


def test_find_model_rejects_blank_identifier() -> None:
    with pytest.raises(SdkError, match="non-empty"):
        sdk.find_model(sdk.load_seed_snapshot(), "  ")


# ---------------------------------------------------------------- file loading


def test_load_snapshot_file_round_trips_flat_snapshot(tmp_path: Path) -> None:
    snapshot = sdk.load_snapshot_file(_write_json(tmp_path / "flat.json", _seed_dict()))
    assert snapshot.snapshot_id == "seed-2025-06-01"


def test_load_snapshot_file_accepts_the_published_envelope(tmp_path: Path) -> None:
    snapshot = sdk.load_snapshot_file(
        _write_json(tmp_path / "latest.json", _latest_envelope())
    )
    assert snapshot.snapshot_id == "2025-06-02"
    assert snapshot.models[0].input_cost_per_million_usd == 2.6


def test_load_snapshot_file_missing_raises_sdk_error(tmp_path: Path) -> None:
    with pytest.raises(SdkError, match="not found"):
        sdk.load_snapshot_file(tmp_path / "absent.json")


def test_load_snapshot_file_invalid_json_raises_sdk_error(tmp_path: Path) -> None:
    path = tmp_path / "broken.json"
    path.write_text("{not json", encoding="utf-8")
    with pytest.raises(SdkError, match="not valid JSON"):
        sdk.load_snapshot_file(path)


def test_load_snapshot_file_schema_error_is_wrapped(tmp_path: Path) -> None:
    path = _write_json(tmp_path / "bad.json", {"snapshot_id": "x"})
    with pytest.raises(SdkError, match="failed schema validation"):
        sdk.load_snapshot_file(path)


def test_load_snapshot_file_enforces_byte_cap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = _write_json(tmp_path / "flat.json", _seed_dict())
    monkeypatch.setattr(sdk, "MAX_SEED_BYTES", 16)
    with pytest.raises(SdkError, match="cannot read snapshot file"):
        sdk.load_snapshot_file(path)


# ---------------------------------------------------------------- calculators


def test_cost_report_matches_pricing_primitives() -> None:
    spec = _spec()
    report = sdk.cost_report(
        spec,
        input_tokens=8000,
        output_tokens=500,
        cache_hit_rate=0.25,
        retry_rate=0.1,
    )
    rate = pricing.effective_rate(spec, cache_hit_rate=0.25, retry_rate=0.1)
    cost = pricing.request_cost(
        spec, input_tokens=8000, output_tokens=500, cache_hit_rate=0.25, retry_rate=0.1
    )
    assert report["effective"]["input_per_million_usd"] == (
        rate.effective_input_per_million_usd
    )
    assert report["effective"]["output_per_million_usd"] == (
        rate.effective_output_per_million_usd
    )
    assert report["request_cost_usd"] == cost.total_usd


def test_cost_report_cache_hits_lower_the_bill() -> None:
    spec = _spec()
    plain = sdk.cost_report(spec, input_tokens=10000, output_tokens=0)
    cached = sdk.cost_report(
        spec, input_tokens=10000, output_tokens=0, cache_hit_rate=0.5
    )
    assert cached["request_cost_usd"] < plain["request_cost_usd"]
    assert cached["effective"]["cache_savings_per_million_usd"] == 0.625


def test_cost_report_requires_known_prices() -> None:
    with pytest.raises(PricingError, match="no known input price"):
        sdk.cost_report(
            _spec(input_cost=None), input_tokens=10, output_tokens=10
        )


def test_vram_report_matches_estimator() -> None:
    profile = sdk.bundled_architecture("meta/llama-3.3-70b-instruct")
    assert profile is not None
    report = sdk.vram_report(profile, quantization="int4", context_tokens=8192)
    estimate = vram.estimate_vram(
        profile.profile(),
        profile.architecture,
        quantization="int4",
        kv_cache_quantization="fp16",
        context_tokens=8192,
        batch_size=1,
    )
    assert report["weights_gib"] == estimate.weight_gib
    assert report["kv_cache_gib"] == estimate.kv_cache_gib
    assert report["activation_gib"] == estimate.activation_gib
    assert report["total_gib"] == estimate.total_gib


def test_quantized_weights_need_less_vram() -> None:
    profile = sdk.bundled_architecture("qwen/qwen2.5-7b-instruct")
    assert profile is not None
    fp16 = sdk.vram_report(profile, quantization="fp16")
    int4 = sdk.vram_report(profile, quantization="int4")
    assert int4["weights_gib"] < fp16["weights_gib"]
    assert int4["kv_cache_gib"] == fp16["kv_cache_gib"]


def test_vram_report_rejects_unknown_quantization() -> None:
    profile = sdk.bundled_architecture("qwen/qwen2.5-7b-instruct")
    assert profile is not None
    with pytest.raises(VramError):
        sdk.vram_report(profile, quantization="bf8")


def test_breakeven_report_matches_engine() -> None:
    spec = _spec(
        "meta/llama-3.3-70b-instruct",
        input_cost=0.59,
        output_cost=0.79,
        cache_cost=0.295,
    )
    offer = sdk.default_gpu_options()[0]
    profile = sdk.bundled_architecture(spec.canonical_slug)
    assert profile is not None
    report = sdk.breakeven_report(
        spec,
        offer,
        daily_token_volume=50_000_000.0,
    )
    expected = breakeven.break_even(
        spec,
        offer.to_offer(),
        daily_token_volume=50_000_000.0,
        gpu_hours_per_day=24.0,
        quantization="fp16",
        context_tokens=8192,
        architecture=profile.architecture,
        parameter_count_billions=profile.parameter_count_billions,
    )
    assert report["daily_gpu_cost_usd"] == expected.daily_gpu_cost_usd
    assert report["daily_api_cost_usd"] == expected.daily_api_cost_usd
    assert report["break_even_daily_tokens"] == expected.break_even_daily_tokens
    assert report["required_vram_gib"] == expected.required_vram_gib
    assert report["min_gpus"] == expected.min_gpus
    assert report["cheaper"] == expected.cheaper
    assert report["self_host_cheaper"] == breakeven.is_self_host_cheaper(expected)
    # fp16 at 8192 ctx needs 134.13 GiB: six 24 GiB cards at $0.44/h
    assert report["required_vram_gib"] == pytest.approx(134.13, abs=0.01)
    assert report["min_gpus"] == 6
    assert report["daily_gpu_cost_usd"] == 63.36


def test_breakeven_report_gpt4o_is_api_only() -> None:
    report = sdk.breakeven_report(
        _spec(),
        sdk.default_gpu_options()[0],
        daily_token_volume=100_000_000.0,
    )
    assert report["cheaper"] == "api_only"
    assert report["daily_gpu_cost_usd"] is None
    assert report["monthly_gpu_cost_usd"] is None
    assert report["required_vram_gib"] is None
    assert report["min_gpus"] is None
    assert report["break_even_daily_tokens"] is None
    assert report["self_host_cheaper"] is None
    assert report["verdict"].startswith("API-only")
    assert report["daily_api_cost_usd"] is not None


def test_breakeven_report_llama_verdict_flips_with_volume() -> None:
    snapshot = sdk.load_seed_snapshot()
    spec = sdk.find_model(snapshot, "meta/llama-3.3-70b-instruct")
    offer = sdk.default_gpu_options()[0]

    at_50m = sdk.breakeven_report(spec, offer, daily_token_volume=50_000_000.0)
    assert at_50m["min_gpus"] == 6
    assert at_50m["daily_gpu_cost_usd"] == 63.36
    assert at_50m["daily_api_cost_usd"] == 32.0
    assert at_50m["cheaper"] == "hosted_api"

    at_100m = sdk.breakeven_report(spec, offer, daily_token_volume=100_000_000.0)
    assert at_100m["daily_gpu_cost_usd"] == 63.36
    assert at_100m["daily_api_cost_usd"] == 64.0
    assert at_100m["cheaper"] == "self_host"
    assert "6 x RTX 4090" in at_100m["verdict"]


def test_breakeven_report_rejects_more_than_a_day() -> None:
    with pytest.raises(BreakEvenError):
        sdk.breakeven_report(
            _spec(),
            sdk.default_gpu_options()[0],
            daily_token_volume=1_000_000.0,
            gpu_hours_per_day=25.0,
        )


# ---------------------------------------------------------------- live sync


def _transport_returning(payload: object, calls: list | None = None):
    raw = json.dumps(payload).encode("utf-8")

    def transport(url: str, **kwargs: object) -> bytes:
        if calls is not None:
            calls.append({"url": url, **kwargs})
        return raw

    return transport


def test_sync_latest_writes_cache_and_returns_network_snapshot(tmp_path: Path) -> None:
    cache = tmp_path / "nested" / "cache" / "latest.json"
    calls: list[dict] = []
    result = sdk.sync_latest(
        now=NOW,
        cache_path=cache,
        transport=_transport_returning(_latest_envelope(), calls),
    )
    assert result.source == "network"
    assert result.fetched_at == "2025-06-02T01:02:03Z"
    assert result.net_error is None
    assert result.snapshot.snapshot_id == "2025-06-02"
    assert result.snapshot.models[0].input_cost_per_million_usd == 2.6
    assert cache.is_file()
    assert calls == [
        {
            "url": sdk.DEFAULT_LATEST_URL,
            "max_bytes": sdk.MAX_LATEST_BYTES,
            "timeout_s": sdk.DEFAULT_TIMEOUT_S,
        }
    ]


def test_sync_latest_cache_body_is_versioned_canonical_json(tmp_path: Path) -> None:
    cache = tmp_path / "latest.json"
    sdk.sync_latest(
        now=NOW,
        cache_path=cache,
        transport=_transport_returning(_latest_envelope()),
    )
    body = json.loads(cache.read_text(encoding="utf-8"))
    assert body["cache_version"] == sdk.CACHE_VERSION
    assert body["url"] == sdk.DEFAULT_LATEST_URL
    assert body["fetched_at"] == "2025-06-02T01:02:03Z"
    assert body["snapshot"]["snapshot_id"] == "2025-06-02"


def test_sync_latest_falls_back_to_cache_and_records_the_failure(
    tmp_path: Path,
) -> None:
    cache = tmp_path / "latest.json"
    sdk.sync_latest(
        now=NOW,
        cache_path=cache,
        transport=_transport_returning(_latest_envelope()),
    )

    def failing(url: str, **kwargs: object) -> bytes:
        raise OSError("network down")

    result = sdk.sync_latest(now=NOW, cache_path=cache, transport=failing)
    assert result.source == "cache"
    assert result.snapshot.snapshot_id == "2025-06-02"
    assert result.fetched_at == "2025-06-02T01:02:03Z"
    assert result.net_error is not None
    assert "network down" in result.net_error


def test_sync_latest_without_cache_raises_with_both_causes(tmp_path: Path) -> None:
    def failing(url: str, **kwargs: object) -> bytes:
        raise TimeoutError("timed out")

    with pytest.raises(SdkError) as excinfo:
        sdk.sync_latest(
            now=NOW, cache_path=tmp_path / "missing.json", transport=failing
        )
    message = str(excinfo.value)
    assert "timed out" in message
    assert "no cache exists" in message


def test_sync_latest_rejects_a_corrupt_cache(tmp_path: Path) -> None:
    cache = tmp_path / "latest.json"
    cache.write_text("not json", encoding="utf-8")

    def failing(url: str, **kwargs: object) -> bytes:
        raise OSError("offline")

    with pytest.raises(SdkError, match="unusable"):
        sdk.sync_latest(now=NOW, cache_path=cache, transport=failing)


def test_sync_latest_rejects_a_cache_for_another_url(tmp_path: Path) -> None:
    cache = tmp_path / "latest.json"
    sdk.sync_latest(
        now=NOW,
        cache_path=cache,
        transport=_transport_returning(_latest_envelope()),
    )

    def failing(url: str, **kwargs: object) -> bytes:
        raise OSError("offline")

    with pytest.raises(SdkError, match="cache holds"):
        sdk.sync_latest(
            now=NOW,
            url="https://example.com/other.json",
            cache_path=cache,
            transport=failing,
        )


def test_sync_latest_uses_cache_when_payload_cannot_be_parsed(
    tmp_path: Path,
) -> None:
    cache = tmp_path / "latest.json"
    sdk.sync_latest(
        now=NOW,
        cache_path=cache,
        transport=_transport_returning(_latest_envelope()),
    )
    result = sdk.sync_latest(
        now=NOW,
        cache_path=cache,
        transport=_transport_returning({"unexpected": True}),
    )
    assert result.source == "cache"
    assert result.net_error is not None
    assert "schema validation" in result.net_error


def test_sync_latest_names_missing_pricing_objects(tmp_path: Path) -> None:
    payload = {
        "snapshot": {"snapshot_id": "2025-06-03", "as_of_date": "2025-06-03"},
        "models": [{"canonical_slug": "openai/gpt-4o"}],
    }
    with pytest.raises(SdkError, match="pricing"):
        sdk.sync_latest(
            now=NOW,
            cache_path=tmp_path / "latest.json",
            transport=_transport_returning(payload),
        )


def test_sync_latest_rejects_non_https_url(tmp_path: Path) -> None:
    with pytest.raises(SdkError, match="https"):
        sdk.sync_latest(
            now=NOW,
            url="http://example.com/latest.json",
            cache_path=tmp_path / "latest.json",
        )


def test_sync_latest_requires_an_aware_datetime(tmp_path: Path) -> None:
    with pytest.raises(SdkError, match="timezone-aware"):
        sdk.sync_latest(
            now=datetime(2025, 6, 2, 1, 2, 3),
            cache_path=tmp_path / "latest.json",
        )


def test_sync_latest_rejects_non_positive_byte_cap(tmp_path: Path) -> None:
    with pytest.raises(SdkError, match="max_bytes"):
        sdk.sync_latest(
            now=NOW, cache_path=tmp_path / "latest.json", max_bytes=0
        )


def test_default_transport_sends_no_credentials(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, object] = {}

    def fake_fetch(
        url: str,
        max_bytes: int,
        timeout_s: float = 30.0,
        headers: dict[str, str] | None = None,
    ) -> bytes:
        captured.update(url=url, max_bytes=max_bytes, timeout_s=timeout_s, headers=headers)
        return b"{}"

    monkeypatch.setattr(sdk.io_guard, "fetch_bounded_bytes", fake_fetch)
    raw = sdk.default_transport("https://example.com/latest.json", max_bytes=5, timeout_s=2.0)
    assert raw == b"{}"
    assert captured == {
        "url": "https://example.com/latest.json",
        "max_bytes": 5,
        "timeout_s": 2.0,
        "headers": {},
    }


def test_core_modules_never_read_the_wall_clock() -> None:
    package = Path(cli.__file__).resolve().parent
    for module in ("sdk.py", "cli.py"):
        source = (package / module).read_text(encoding="utf-8")
        assert "datetime.now(" not in source
        assert "time.time(" not in source
        assert "utcnow(" not in source


# ---------------------------------------------------------------- CLI: list


def test_cli_list_text(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["list"]) == 0
    out = capsys.readouterr().out
    assert "snapshot: seed-2025-06-01 (2025-06-01)" in out
    assert "openai/gpt-4o" in out
    assert "meta/llama-3.3-70b-instruct" in out


def test_cli_list_json(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["list", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["snapshot_id"] == "seed-2025-06-01"
    assert len(payload["models"]) == 13


def test_cli_list_reads_an_explicit_snapshot(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = _write_json(tmp_path / "flat.json", _seed_dict())
    assert cli.main(["list", "--snapshot", str(path), "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["as_of_date"] == "2025-06-01"


# ---------------------------------------------------------------- CLI: calc


def test_cli_calc_defaults(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["calc", "--model", "gpt-4o"]) == 0
    out = capsys.readouterr().out
    assert "model: openai/gpt-4o (GPT-4o)" in out
    assert "request cost: $0.025" in out


def test_cli_calc_json_matches_sdk(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(
        [
            "calc",
            "--model",
            "openai/gpt-4o",
            "--input-tokens",
            "1000",
            "--output-tokens",
            "200",
            "--cache-hit-rate",
            "0.5",
            "--json",
        ]
    ) == 0
    payload = json.loads(capsys.readouterr().out)
    expected = sdk.cost_report(
        _spec(), input_tokens=1000, output_tokens=200, cache_hit_rate=0.5
    )
    assert payload["request_cost_usd"] == expected["request_cost_usd"]
    assert payload["effective"]["input_per_million_usd"] == (
        expected["effective"]["input_per_million_usd"]
    )


def test_cli_calc_unknown_model_exits_1(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["calc", "--model", "nope"]) == 1
    err = capsys.readouterr().err
    assert "SdkError" in err
    assert "nope" in err
    assert "Traceback" not in err


def test_cli_calc_negative_tokens_exits_1(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["calc", "--model", "gpt-4o", "--input-tokens", "-1"]) == 1
    assert "PricingError" in capsys.readouterr().err


# ---------------------------------------------------------------- CLI: vram


def test_cli_vram_uses_bundled_architecture(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["vram", "--model", "llama-3.3-70b"]) == 0
    out = capsys.readouterr().out
    assert "weights:" in out
    assert "kv cache:" in out
    assert "total:" in out


def test_cli_vram_json_matches_sdk(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(
        [
            "vram",
            "--model",
            "qwen2.5-7b",
            "--quantization",
            "int8",
            "--context",
            "4096",
            "--json",
        ]
    ) == 0
    payload = json.loads(capsys.readouterr().out)
    profile = sdk.bundled_architecture("qwen/qwen2.5-7b-instruct")
    assert profile is not None
    expected = sdk.vram_report(
        profile, quantization="int8", context_tokens=4096
    )
    assert payload == expected


def test_cli_vram_accepts_full_architecture_overrides(
    capsys: pytest.CaptureFixture[str],
) -> None:
    args = [
        "vram",
        "--model",
        "openai/gpt-4o",
        "--params",
        "7.6",
        "--layers",
        "28",
        "--hidden-size",
        "3584",
        "--heads",
        "28",
        "--kv-heads",
        "4",
        "--head-dim",
        "128",
        "--json",
    ]
    assert cli.main(args) == 0
    payload = json.loads(capsys.readouterr().out)
    profile = site_builder.ArchitectureProfile(
        canonical_slug="openai/gpt-4o",
        parameter_count_billions=7.6,
        architecture=vram.ModelArchitecture(
            num_layers=28,
            hidden_size=3584,
            num_attention_heads=28,
            num_kv_heads=4,
            head_dim=128,
        ),
        license=None,
    )
    assert payload["weights_gib"] == sdk.vram_report(profile)["weights_gib"]


def test_cli_vram_partial_override_lists_missing_flags(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert cli.main(["vram", "--model", "gpt-4o", "--params", "7.6"]) == 1
    err = capsys.readouterr().err
    assert "--layers" in err
    assert "--hidden-size" in err
    assert "--heads" in err


def test_cli_vram_without_bundled_or_override_architecture(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert cli.main(["vram", "--model", "gpt-4o"]) == 1
    assert "no bundled architecture" in capsys.readouterr().err


# ---------------------------------------------------------------- CLI: breakeven


def test_cli_breakeven_json_matches_sdk(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(
        [
            "breakeven",
            "--model",
            "gpt-4o",
            "--daily-tokens",
            "50000000",
            "--gpu",
            "rtx-4090",
            "--json",
        ]
    ) == 0
    payload = json.loads(capsys.readouterr().out)
    offer = sdk.default_gpu_options()[0]
    expected = sdk.breakeven_report(
        _spec(),
        offer,
        daily_token_volume=50_000_000.0,
        snapshot=sdk.load_seed_snapshot(),
    )
    assert payload == expected


def test_cli_breakeven_text_verdict(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["breakeven", "--model", "gpt-4o"]) == 0
    out = capsys.readouterr().out
    assert "daily gpu cost: n/a" in out
    assert "break-even daily tokens: n/a" in out
    assert (
        "verdict: API-only (no published architecture profile; "
        "self-hosting cannot be evaluated)"
    ) in out
    assert "verdict: self-host" not in out


def test_cli_breakeven_unknown_gpu_lists_ids(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert cli.main(["breakeven", "--model", "gpt-4o", "--gpu", "v100"]) == 1
    err = capsys.readouterr().err
    assert "a100-80gb" in err
    assert "rtx-4090" in err


def test_cli_breakeven_custom_rental_needs_vram(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert cli.main(["breakeven", "--model", "gpt-4o", "--hourly-usd", "1.0"]) == 1
    assert "--vram-gib" in capsys.readouterr().err


def test_cli_breakeven_custom_rental_is_used(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert cli.main(
        [
            "breakeven",
            "--model",
            "meta/llama-3.1-8b-instruct",
            "--hourly-usd",
            "0.5",
            "--vram-gib",
            "48",
            "--gpu-name",
            "L40S",
            "--json",
        ]
    ) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["gpu"]["name"] == "L40S"
    assert payload["min_gpus"] == 1
    assert payload["daily_gpu_cost_usd"] == 12.0


def test_cli_breakeven_llama_json_parity(capsys: pytest.CaptureFixture[str]) -> None:
    base = [
        "breakeven",
        "--model",
        "meta/llama-3.3-70b-instruct",
        "--gpu",
        "rtx-4090",
        "--quant",
        "fp16",
        "--context",
        "8192",
        "--json",
    ]
    assert cli.main([*base, "--daily-tokens", "50000000"]) == 0
    at_50m = json.loads(capsys.readouterr().out)
    assert at_50m["required_vram_gib"] == pytest.approx(134.13, abs=0.01)
    assert at_50m["min_gpus"] == 6
    assert at_50m["daily_gpu_cost_usd"] == 63.36
    assert at_50m["daily_api_cost_usd"] == 32.0
    assert at_50m["cheaper"] == "hosted_api"

    assert cli.main([*base, "--daily-tokens", "100000000"]) == 0
    at_100m = json.loads(capsys.readouterr().out)
    assert at_100m["daily_gpu_cost_usd"] == 63.36
    assert at_100m["daily_api_cost_usd"] == 64.0
    assert at_100m["cheaper"] == "self_host"


def test_cli_breakeven_llama_text_verdict(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(
        [
            "breakeven",
            "--model",
            "meta/llama-3.3-70b-instruct",
            "--gpu",
            "rtx-4090",
            "--daily-tokens",
            "100000000",
        ]
    ) == 0
    out = capsys.readouterr().out
    assert "required vram: 134.13 GiB" in out
    assert "gpu count: 6 x RTX 4090" in out
    assert "daily gpu cost: $63.36" in out
    assert "daily api cost: $64" in out
    assert "verdict: self-host (6 x RTX 4090)" in out


def test_cli_breakeven_int4_needs_fewer_gpus(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert cli.main(
        [
            "breakeven",
            "--model",
            "meta/llama-3.3-70b-instruct",
            "--gpu",
            "rtx-4090",
            "--quant",
            "int4",
            "--json",
        ]
    ) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["min_gpus"] == 2
    assert payload["daily_gpu_cost_usd"] == 21.12


def _snapshot_file(tmp_path: Path, *specs: ModelSpec) -> Path:
    models = [
        {
            "canonical_slug": spec.canonical_slug,
            "display_name": spec.display_name,
            "provider": spec.provider,
            "source": spec.source,
            "input_cost_per_million_usd": spec.input_cost_per_million_usd,
            "output_cost_per_million_usd": spec.output_cost_per_million_usd,
            "cache_read_cost_per_million_usd": spec.cache_read_cost_per_million_usd,
            "max_input_tokens": spec.max_input_tokens,
            "max_output_tokens": spec.max_output_tokens,
            "aliases": list(spec.aliases),
        }
        for spec in specs
    ]
    payload = {
        "as_of_date": "2025-06-01",
        "snapshot_id": "test-2025-06-01",
        "models": models,
    }
    return _write_json(tmp_path / "snapshot.json", payload)


def test_cli_breakeven_unpriced_model(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = _snapshot_file(tmp_path, _spec("acme/unpriced", input_cost=None))
    assert cli.main(
        ["breakeven", "--model", "acme/unpriced", "--snapshot", str(path), "--json"]
    ) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["cheaper"] == "pricing_unavailable"
    assert payload["daily_api_cost_usd"] is None
    assert payload["daily_gpu_cost_usd"] is None

    assert cli.main(
        ["breakeven", "--model", "acme/unpriced", "--snapshot", str(path)]
    ) == 0
    out = capsys.readouterr().out
    assert "daily api cost: n/a" in out
    assert "verdict: pricing unavailable" in out
    assert "$0" not in out


def test_cli_breakeven_free_model_is_zero_not_na(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    free = _spec("openrouter/free", input_cost=0.0, output_cost=0.0, cache_cost=None)
    path = _snapshot_file(tmp_path, free)
    assert cli.main(
        ["breakeven", "--model", "openrouter/free", "--snapshot", str(path), "--json"]
    ) == 0
    payload = json.loads(capsys.readouterr().out)
    # a genuine $0 price computes to a $0.00 API cost, never n/a
    assert payload["daily_api_cost_usd"] == 0.0
    assert payload["cheaper"] == "api_only"

    assert cli.main(
        ["breakeven", "--model", "openrouter/free", "--snapshot", str(path)]
    ) == 0
    out = capsys.readouterr().out
    assert "daily api cost: $0" in out
    assert "daily api cost: n/a" not in out


# ---------------------------------------------------------------- CLI: diff


def test_cli_diff_identical_snapshots(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = _write_json(tmp_path / "seed.json", _seed_dict())
    assert cli.main(["diff", "--previous", str(path)]) == 0
    assert "no changes" in capsys.readouterr().out


def test_cli_diff_reports_a_price_drop(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    payload = _seed_dict()
    for record in payload["models"]:
        if record["canonical_slug"] == "openai/gpt-4o":
            record["input_cost_per_million_usd"] = 2.0
    current = _write_json(tmp_path / "current.json", payload)
    assert cli.main(
        [
            "diff",
            "--previous",
            str(sdk.seed_snapshot_path()),
            "--current",
            str(current),
            "--json",
        ]
    ) == 0
    diff = json.loads(capsys.readouterr().out)
    assert len(diff["price_changes"]) == 1
    change = diff["price_changes"][0]
    assert change["canonical_slug"] == "openai/gpt-4o"
    assert change["field"] == "input_cost_per_million_usd"
    assert change["new_value"] == 2.0
    assert change["change_ratio"] == pytest.approx(-0.2)


def test_cli_diff_missing_file_exits_1(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert cli.main(["diff", "--previous", str(tmp_path / "gone.json")]) == 1
    assert "SdkError" in capsys.readouterr().err


# ---------------------------------------------------------------- CLI: build-site


def test_cli_build_site_writes_the_full_static_site(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out_dir = tmp_path / "site"
    assert cli.main(["build-site", "--output", str(out_dir)]) == 0
    out = capsys.readouterr().out
    assert "wrote " in out
    written = int(out.split("wrote ")[1].split(" ")[0])
    files = [path for path in out_dir.rglob("*") if path.is_file()]
    assert written == len(files)
    for relative in (
        "index.html",
        "calculator/index.html",
        "changelog/index.html",
        "api/v1/latest.json",
        "feed.xml",
        "sitemap.xml",
        "robots.txt",
        "models/openai-gpt-4o.html",
        "badges/openai-gpt-4o.svg",
    ):
        assert (out_dir / relative).is_file(), relative
    latest = json.loads((out_dir / "api/v1/latest.json").read_text(encoding="utf-8"))
    assert latest["snapshot"]["snapshot_id"] == "seed-2025-06-01"


def test_cli_build_site_with_previous_renders_a_changelog(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    payload = _seed_dict()
    for record in payload["models"]:
        if record["canonical_slug"] == "openai/gpt-4o":
            record["output_cost_per_million_usd"] = 12.0
    previous = _write_json(tmp_path / "previous.json", payload)
    out_dir = tmp_path / "site"
    assert cli.main(
        [
            "build-site",
            "--previous",
            str(previous),
            "--output",
            str(out_dir),
        ]
    ) == 0
    capsys.readouterr()
    changelog = (out_dir / "changelog/index.html").read_text(encoding="utf-8")
    assert "gpt-4o" in changelog
    assert "12" in changelog


# ---------------------------------------------------------------- CLI: verify


def test_cli_verify_seed_is_ok(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["verify"]) == 0
    out = capsys.readouterr().out
    assert "result: OK" in out
    assert "models: 13" in out
    assert "sha256:" in out


def test_cli_verify_json(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["verify", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is True
    assert payload["model_count"] == 13
    assert len(payload["digest"]) == 64


def test_cli_verify_flags_an_unsound_snapshot(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    payload = _seed_dict()
    for record in payload["models"]:
        if record["canonical_slug"] == "openai/gpt-4o":
            record["cache_read_cost_per_million_usd"] = 99.0
    path = _write_json(tmp_path / "bad.json", payload)
    assert cli.main(["verify", "--snapshot", str(path)]) == 1
    out = capsys.readouterr().out
    assert "FAIL cache_read_not_above_input" in out
    assert "result: FAILED (1)" in out


def test_cli_verify_rejects_unreadable_snapshot(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "broken.json"
    path.write_text("[]", encoding="utf-8")
    assert cli.main(["verify", "--snapshot", str(path)]) == 1
    assert "SdkError" in capsys.readouterr().err


# ---------------------------------------------------------------- CLI: parser


def test_cli_version_action(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as excinfo:
        cli.main(["--version"])
    assert excinfo.value.code == 0
    assert __version__ in capsys.readouterr().out


def test_cli_requires_a_subcommand(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as excinfo:
        cli.main([])
    assert excinfo.value.code == 2
    assert "usage:" in capsys.readouterr().err


def test_cli_unknown_subcommand_exits_2() -> None:
    with pytest.raises(SystemExit) as excinfo:
        cli.main(["frobnicate"])
    assert excinfo.value.code == 2


def test_cli_handlers_all_have_a_command() -> None:
    parser = cli.build_parser()
    actions = [
        action
        for action in parser._subparsers._group_actions
        if hasattr(action, "choices")
    ]
    assert len(actions) == 1
    commands = set(actions[0].choices)
    assert commands == {
        "calc",
        "vram",
        "breakeven",
        "list",
        "diff",
        "build-site",
        "verify",
        "deploy-check",
    }


# ------------------------------------------------------- dataset export (M6)


def _export_snapshot(*specs: ModelSpec) -> DailySnapshot:
    models = specs or (
        _spec("openai/gpt-4o"),
        _spec("anthropic/claude-3-haiku", input_cost=0.25, output_cost=1.25, cache_cost=0.03),
    )
    return DailySnapshot(as_of_date="2025-06-01", snapshot_id="seed-2025-06-01", models=tuple(models))


def test_hf_snapshot_rows_are_sorted_and_complete() -> None:
    snapshot = _export_snapshot()
    rows = hf_export.snapshot_rows(snapshot)
    assert [row["canonical_slug"] for row in rows] == [
        "anthropic/claude-3-haiku",
        "openai/gpt-4o",
    ]
    for row in rows:
        assert set(row) == set(hf_export.ROW_FIELDS)
        assert row["as_of_date"] == "2025-06-01"
        assert row["snapshot_id"] == "seed-2025-06-01"
    assert rows[1]["input_cost_per_million_usd"] == 2.5


def test_hf_snapshot_rows_join_aliases_and_keep_nulls() -> None:
    spec = ModelSpec(
        canonical_slug="openai/gpt-4o",
        display_name="GPT-4o",
        provider="OpenAI",
        source="litellm",
        input_cost_per_million_usd=None,
        output_cost_per_million_usd=10.0,
        cache_read_cost_per_million_usd=None,
        max_input_tokens=128000,
        max_output_tokens=16384,
        aliases=("gpt-4o", "gpt-4o-2024-08-06"),
    )
    row = hf_export.snapshot_rows(_export_snapshot(spec))[0]
    assert row["aliases"] == "gpt-4o|gpt-4o-2024-08-06"
    assert row["input_cost_per_million_usd"] is None


def test_hf_render_jsonl_emits_one_canonical_line_per_row() -> None:
    rows = hf_export.snapshot_rows(_export_snapshot())
    payload = hf_export.render_jsonl(rows).decode("utf-8")
    lines = payload.strip().split("\n")
    assert len(lines) == len(rows) == 2
    parsed = [json.loads(line) for line in lines]
    assert [item["canonical_slug"] for item in parsed] == [
        "anthropic/claude-3-haiku",
        "openai/gpt-4o",
    ]
    for line in lines:
        assert line == json.dumps(json.loads(line), sort_keys=True, separators=(",", ":"))


def test_hf_render_jsonl_rejects_empty_and_incomplete_rows() -> None:
    with pytest.raises(ExportError):
        hf_export.render_jsonl([])
    with pytest.raises(ExportError):
        hf_export.render_jsonl([{"canonical_slug": "openai/gpt-4o"}])


def test_hf_export_writes_jsonl_card_and_manifest(tmp_path: Path) -> None:
    result = hf_export.export_snapshot(_export_snapshot(), tmp_path / "dataset", parquet=False)
    assert result.row_count == 2
    assert result.parquet_path is None
    assert result.parquet_status == "disabled by caller"
    assert Path(result.jsonl_path).is_file()
    assert Path(result.dataset_card_path).is_file()
    manifest = json.loads(Path(result.manifest_path).read_text(encoding="utf-8"))
    assert manifest["formats"] == ["jsonl"]
    assert manifest["row_count"] == 2
    assert manifest["parquet_required"] is False
    assert manifest["canonical_sha256"] == sdk.snapshot_digest(_export_snapshot())
    card = Path(result.dataset_card_path).read_text(encoding="utf-8")
    assert "seed-2025-06-01" in card
    assert manifest["canonical_sha256"] in card
    assert "`input_cost_per_million_usd`" in card


def test_hf_export_falls_back_to_jsonl_without_pyarrow(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(sys.modules, "pyarrow", None)
    result = hf_export.export_snapshot(_export_snapshot(), tmp_path / "dataset")
    assert result.parquet_path is None
    assert "pyarrow not installed" in result.parquet_status
    manifest = json.loads(Path(result.manifest_path).read_text(encoding="utf-8"))
    assert manifest["formats"] == ["jsonl"]
    assert not (tmp_path / "dataset" / "snapshot.parquet").exists()


def test_hf_export_writes_parquet_rows_when_pyarrow_is_present(tmp_path: Path) -> None:
    pyarrow_parquet = pytest.importorskip("pyarrow.parquet")
    result = hf_export.export_snapshot(_export_snapshot(), tmp_path / "dataset")
    assert result.parquet_path is not None
    assert result.parquet_status == "available"
    table = pyarrow_parquet.read_table(result.parquet_path)
    assert table.num_rows == 2
    assert set(table.column_names) == set(hf_export.ROW_FIELDS)
    assert table.column("canonical_slug").to_pylist() == [
        "anthropic/claude-3-haiku",
        "openai/gpt-4o",
    ]
    manifest = json.loads(Path(result.manifest_path).read_text(encoding="utf-8"))
    assert manifest["formats"] == ["jsonl", "parquet"]


def test_hf_export_rejects_bad_inputs(tmp_path: Path) -> None:
    with pytest.raises(ExportError):
        hf_export.export_snapshot("not a snapshot", tmp_path / "dataset")  # type: ignore[arg-type]
    empty = DailySnapshot(as_of_date="2025-06-01", snapshot_id="empty", models=())
    with pytest.raises(ExportError):
        hf_export.export_snapshot(empty, tmp_path / "dataset")
    with pytest.raises(ExportError):
        hf_export.export_snapshot(_export_snapshot(), tmp_path, dataset_id="no-slash")
    file_path = tmp_path / "not-a-dir"
    file_path.write_text("{}", encoding="utf-8")
    with pytest.raises(ExportError):
        hf_export.export_snapshot(_export_snapshot(), file_path)


def test_hf_main_exports_the_seed_snapshot(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out_dir = tmp_path / "seed-export"
    assert hf_export.main(["--output", str(out_dir), "--no-parquet", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["formats"] == ["jsonl"]
    assert payload["row_count"] >= 1
    assert (out_dir / "snapshot.jsonl").is_file()
    assert payload["digest"] == sdk.snapshot_digest(sdk.load_seed_snapshot())


def test_hf_main_reports_a_missing_snapshot(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    missing = tmp_path / "missing.json"
    assert hf_export.main(["--snapshot", str(missing), "--output", str(tmp_path / "o")]) == 1
    assert "SdkError" in capsys.readouterr().err


def test_dataset_card_frontmatter_scopes_data_files_to_jsonl(tmp_path: Path) -> None:
    result = hf_export.export_snapshot(_export_snapshot(), tmp_path / "dataset", parquet=False)
    card = Path(result.dataset_card_path).read_text(encoding="utf-8")
    frontmatter = card.split("---", 2)[1]
    assert "configs:" in frontmatter
    assert "data_files:" in frontmatter
    assert "path: snapshot.jsonl" in frontmatter
    assert "dataset_manifest.json" not in frontmatter


def test_dataset_card_frontmatter_points_at_parquet_when_emitted(tmp_path: Path) -> None:
    pytest.importorskip("pyarrow.parquet")
    result = hf_export.export_snapshot(_export_snapshot(), tmp_path / "dataset")
    assert result.parquet_path is not None
    card = Path(result.dataset_card_path).read_text(encoding="utf-8")
    frontmatter = card.split("---", 2)[1]
    assert "path: snapshot.parquet" in frontmatter
    assert "dataset_manifest.json" not in frontmatter


def test_sdk_default_latest_limit_covers_the_full_live_catalog() -> None:
    assert sdk.MAX_LATEST_BYTES == 25_000_000
