"""Offline tests for M2: pricing, VRAM, break-even and the backfill miner."""

from __future__ import annotations

import urllib.error
from datetime import UTC, datetime

import pytest

from llmcostledger import backfill, breakeven, pricing, vram
from llmcostledger.errors import (
    AnchorSanityError,
    BackfillError,
    BreakEvenError,
    PricingError,
    VramError,
)
from llmcostledger.models import ModelSpec, OpenWeightProfile

GIB = float(1024**3)


def _spec(
    *,
    slug: str = "test/model",
    input_cost: float | None = 3.0,
    output_cost: float | None = 15.0,
    cache_cost: float | None = 0.3,
) -> ModelSpec:
    return ModelSpec(
        canonical_slug=slug,
        display_name=slug,
        provider="test",
        source="litellm",
        input_cost_per_million_usd=input_cost,
        output_cost_per_million_usd=output_cost,
        cache_read_cost_per_million_usd=cache_cost,
        max_input_tokens=128000,
        max_output_tokens=4096,
        aliases=(slug,),
    )


def _profile(
    *, params: float = 7.0, open_weights: bool = True, slug: str = "meta/llama"
) -> OpenWeightProfile:
    return OpenWeightProfile(
        canonical_slug=slug,
        parameter_count_billions=params,
        open_weights=open_weights,
    )


def _arch(
    *,
    layers: int = 32,
    hidden: int = 4096,
    heads: int = 32,
    kv_heads: int | None = 8,
    head_dim: int | None = 128,
) -> vram.ModelArchitecture:
    return vram.ModelArchitecture(
        num_layers=layers,
        hidden_size=hidden,
        num_attention_heads=heads,
        num_kv_heads=kv_heads,
        head_dim=head_dim,
    )


# --------------------------------------------------------------------------
# pricing
# --------------------------------------------------------------------------


def test_effective_rate_without_cache_or_retries_is_list_price() -> None:
    rate = pricing.effective_rate(_spec(), cache_hit_rate=0.0)

    assert rate.effective_input_per_million_usd == pytest.approx(3.0)
    assert rate.effective_output_per_million_usd == pytest.approx(15.0)
    assert rate.cache_savings_per_million_usd == pytest.approx(0.0)


def test_effective_rate_full_cache_hit_uses_cache_price() -> None:
    rate = pricing.effective_rate(_spec(), cache_hit_rate=1.0)

    assert rate.effective_input_per_million_usd == pytest.approx(0.3)
    assert rate.cache_savings_per_million_usd == pytest.approx(2.7)


def test_effective_rate_half_cache_hit_is_weighted() -> None:
    rate = pricing.effective_rate(_spec(), cache_hit_rate=0.5)

    expected = 0.5 * 3.0 + 0.5 * 0.3
    assert rate.effective_input_per_million_usd == pytest.approx(expected)


def test_effective_rate_retry_overhead_multiplies_both_sides() -> None:
    rate = pricing.effective_rate(_spec(), cache_hit_rate=0.0, retry_rate=0.2)

    assert rate.effective_input_per_million_usd == pytest.approx(3.0 * 1.2)
    assert rate.effective_output_per_million_usd == pytest.approx(15.0 * 1.2)
    assert rate.cache_savings_per_million_usd == pytest.approx(0.0)


def test_effective_rate_without_cache_price_bills_hits_at_list_price() -> None:
    rate = pricing.effective_rate(_spec(cache_cost=None), cache_hit_rate=1.0)

    assert rate.effective_input_per_million_usd == pytest.approx(3.0)
    assert rate.cache_savings_per_million_usd == pytest.approx(0.0)


def test_effective_rate_clamps_cache_price_above_list_price() -> None:
    rate = pricing.effective_rate(_spec(cache_cost=9.0), cache_hit_rate=1.0)

    assert rate.effective_input_per_million_usd == pytest.approx(3.0)
    assert rate.cache_savings_per_million_usd == pytest.approx(0.0)


def test_request_cost_splits_cached_and_uncached_input() -> None:
    cost = pricing.request_cost(
        _spec(),
        input_tokens=1000,
        output_tokens=500,
        cache_hit_rate=0.5,
    )

    assert cost.cached_input_tokens == 500
    expected = (500 * 3.0 + 500 * 0.3 + 500 * 15.0) / 1_000_000
    assert cost.total_usd == pytest.approx(expected)
    assert cost.billed_attempts == pytest.approx(1.0)


def test_request_cost_bills_every_retry() -> None:
    base = pricing.request_cost(
        _spec(),
        input_tokens=1000,
        output_tokens=500,
        cache_hit_rate=0.5,
    )
    retried = pricing.request_cost(
        _spec(),
        input_tokens=1000,
        output_tokens=500,
        cache_hit_rate=0.5,
        retry_rate=0.1,
    )

    assert retried.billed_attempts == pytest.approx(1.1)
    assert retried.total_usd == pytest.approx(base.total_usd * 1.1)


def test_blended_effective_cost_respects_input_share() -> None:
    blended = pricing.blended_effective_cost(
        _spec(), cache_hit_rate=0.0, input_token_share=0.75
    )

    assert blended == pytest.approx(0.75 * 3.0 + 0.25 * 15.0)


@pytest.mark.parametrize("bad_rate", [-0.01, 1.01, float("nan"), True, "0.5"])
def test_invalid_rates_are_rejected(bad_rate: object) -> None:
    with pytest.raises(PricingError):
        pricing.effective_rate(_spec(), cache_hit_rate=bad_rate)  # type: ignore[arg-type]


def test_missing_input_price_is_a_typed_failure() -> None:
    with pytest.raises(PricingError, match="no known input price"):
        pricing.effective_rate(_spec(input_cost=None), cache_hit_rate=0.0)


def test_negative_tokens_are_rejected() -> None:
    with pytest.raises(PricingError):
        pricing.request_cost(
            _spec(), input_tokens=-1, output_tokens=0, cache_hit_rate=0.0
        )


# --------------------------------------------------------------------------
# vram
# --------------------------------------------------------------------------


def test_weight_bytes_per_quantization() -> None:
    profile = _profile(params=7.0)
    expected = {
        "fp16": 7e9 * 2.0 / GIB,
        "int8": 7e9 * 1.0 / GIB,
        "int4": 7e9 * 0.5 / GIB,
    }

    for quantization, gib in expected.items():
        estimate = vram.estimate_vram(profile, _arch(), quantization=quantization)
        assert estimate.weight_gib == pytest.approx(gib, abs=1e-6)
        assert estimate.quantization == quantization


def test_kv_cache_is_exact_for_known_architecture() -> None:
    # 2 * 32 layers * 8 kv heads * 128 head_dim * 8192 tokens * 2 bytes = 1 GiB
    kv = vram.kv_cache_bytes(_arch(), context_tokens=8192)

    assert kv == pytest.approx(GIB)


def test_kv_cache_scales_with_batch_and_context() -> None:
    base = vram.kv_cache_bytes(_arch(), context_tokens=8192, batch_size=1)
    doubled = vram.kv_cache_bytes(_arch(), context_tokens=8192, batch_size=2)
    long_context = vram.kv_cache_bytes(_arch(), context_tokens=16384)

    assert doubled == pytest.approx(2 * base)
    assert long_context == pytest.approx(2 * base)


def test_kv_cache_halves_with_int8_kv_quantization() -> None:
    fp16 = vram.kv_cache_bytes(_arch(), context_tokens=8192)
    int8 = vram.kv_cache_bytes(
        _arch(), context_tokens=8192, kv_cache_quantization="int8"
    )

    assert int8 == pytest.approx(fp16 / 2)


def test_activation_bytes_are_hidden_times_context_times_two() -> None:
    # 8192 * 4096 hidden * 2 bytes = 0.0625 GiB
    activations = vram.activation_bytes(_arch(), context_tokens=8192)

    assert activations == pytest.approx(0.0625 * GIB)


def test_total_is_sum_of_parts() -> None:
    estimate = vram.estimate_vram(_profile(), _arch(), context_tokens=8192)

    parts = estimate.weight_gib + estimate.kv_cache_gib + estimate.activation_gib
    assert estimate.total_gib == pytest.approx(parts, abs=1e-5)


def test_kv_heads_default_to_attention_heads() -> None:
    arch = _arch(kv_heads=None)
    with_default = vram.kv_cache_bytes(arch, context_tokens=1024)
    explicit = vram.kv_cache_bytes(_arch(kv_heads=32), context_tokens=1024)

    assert with_default == pytest.approx(explicit)


def test_head_dim_defaults_to_hidden_over_heads() -> None:
    arch = _arch(head_dim=None)
    with_default = vram.kv_cache_bytes(arch, context_tokens=1024)
    explicit = vram.kv_cache_bytes(_arch(head_dim=128), context_tokens=1024)

    assert with_default == pytest.approx(explicit)


def test_closed_weights_model_cannot_be_estimated() -> None:
    with pytest.raises(VramError, match="no open weights"):
        vram.estimate_vram(_profile(open_weights=False), _arch())


def test_unknown_quantization_is_a_typed_failure() -> None:
    with pytest.raises(VramError, match="quantization must be one of"):
        vram.estimate_vram(_profile(), _arch(), quantization="fp8")


def test_zero_context_is_rejected() -> None:
    with pytest.raises(VramError, match="context_tokens"):
        vram.estimate_vram(_profile(), _arch(), context_tokens=0)


def test_max_context_fits_budget_and_next_token_does_not() -> None:
    profile = _profile()
    arch = _arch()
    estimate_at_8k = vram.estimate_vram(profile, arch, context_tokens=8192)
    budget = estimate_at_8k.total_gib + 1.0

    tokens = vram.max_context_tokens_for_budget(profile, arch, budget_gib=budget)

    assert tokens > 8192
    fits = vram.estimate_vram(profile, arch, context_tokens=tokens)
    over = vram.estimate_vram(profile, arch, context_tokens=tokens + 1)
    assert fits.total_gib <= budget
    assert over.total_gib > budget


def test_max_context_is_zero_when_weights_alone_exceed_budget() -> None:
    tokens = vram.max_context_tokens_for_budget(_profile(), _arch(), budget_gib=1.0)

    assert tokens == 0


def test_fits_on_gpu_compares_total_against_capacity() -> None:
    estimate = vram.estimate_vram(_profile(), _arch(), context_tokens=8192)

    assert vram.fits_on_gpu(estimate, estimate.total_gib + 0.01)
    assert not vram.fits_on_gpu(estimate, estimate.total_gib - 0.01)


# --------------------------------------------------------------------------
# breakeven
# --------------------------------------------------------------------------


def _offer(hourly: float = 2.0, vram_gib: float = 24.0) -> breakeven.GpuRentalOffer:
    return breakeven.GpuRentalOffer(name="a10g", hourly_usd=hourly, vram_gib=vram_gib)


def test_daily_gpu_cost_is_hourly_rate_times_hours() -> None:
    result = breakeven.break_even(
        _spec(),
        _offer(),
        daily_token_volume=10_000_000,
        gpu_hours_per_day=12.0,
        architecture=_arch(),
        parameter_count_billions=7.0,
    )

    assert result.min_gpus == 1
    assert result.daily_gpu_cost_usd == pytest.approx(24.0)


def test_break_even_volume_solves_both_sides_equal() -> None:
    spec = _spec(input_cost=1.0, output_cost=2.0, cache_cost=0.1)
    result = breakeven.break_even(
        spec,
        _offer(),
        daily_token_volume=10_000_000,
        input_token_share=0.75,
        architecture=_arch(),
        parameter_count_billions=7.0,
    )
    blended = 0.75 * 1.0 + 0.25 * 2.0
    expected_tokens = 48.0 / (blended / 1_000_000)

    assert result.break_even_daily_tokens == pytest.approx(expected_tokens)
    at_break_even = breakeven.break_even(
        spec,
        _offer(),
        daily_token_volume=expected_tokens,
        input_token_share=0.75,
        architecture=_arch(),
        parameter_count_billions=7.0,
    )
    assert at_break_even.daily_api_cost_usd == pytest.approx(
        at_break_even.daily_gpu_cost_usd
    )


def test_daily_api_cost_matches_blended_rate() -> None:
    spec = _spec(input_cost=1.0, output_cost=2.0, cache_cost=0.1)
    result = breakeven.break_even(
        spec, _offer(), daily_token_volume=10_000_000, input_token_share=0.75
    )

    assert result.daily_api_cost_usd == pytest.approx(12.5)


def test_self_host_is_cheaper_above_break_even() -> None:
    spec = _spec(input_cost=1.0, output_cost=2.0, cache_cost=0.1)
    break_even = 48.0 / ((0.75 * 1.0 + 0.25 * 2.0) / 1_000_000)

    above = breakeven.break_even(
        spec,
        _offer(),
        daily_token_volume=break_even * 2,
        input_token_share=0.75,
        architecture=_arch(),
        parameter_count_billions=7.0,
    )
    below = breakeven.break_even(
        spec,
        _offer(),
        daily_token_volume=break_even / 2,
        input_token_share=0.75,
        architecture=_arch(),
        parameter_count_billions=7.0,
    )

    assert breakeven.is_self_host_cheaper(above)
    assert not breakeven.is_self_host_cheaper(below)


def test_zero_api_price_is_free_not_undefined() -> None:
    result = breakeven.break_even(
        _spec(input_cost=0.0, output_cost=0.0, cache_cost=0.0),
        _offer(),
        daily_token_volume=1000,
        architecture=_arch(),
        parameter_count_billions=7.0,
    )

    # a genuine $0 price is a price: the API side costs $0.00, and only
    # the break-even volume is undefined (the API wins at every volume)
    assert result.daily_api_cost_usd == 0.0
    assert result.daily_gpu_cost_usd is not None
    assert result.break_even_daily_tokens is None
    assert result.cheaper == "hosted_api"
    assert not breakeven.is_self_host_cheaper(result)


def test_zero_gpu_hours_makes_the_gpu_free() -> None:
    result = breakeven.break_even(
        _spec(),
        _offer(),
        daily_token_volume=1,
        gpu_hours_per_day=0.0,
        architecture=_arch(),
        parameter_count_billions=7.0,
    )

    assert result.daily_gpu_cost_usd == pytest.approx(0.0)


def test_closed_weight_model_is_api_only() -> None:
    result = breakeven.break_even(
        _spec(), _offer(), daily_token_volume=10_000_000
    )

    # no architecture profile: no GPU side may be invented
    assert result.cheaper == "api_only"
    assert result.daily_gpu_cost_usd is None
    assert result.monthly_gpu_cost_usd is None
    assert result.required_vram_gib is None
    assert result.min_gpus is None
    assert result.break_even_daily_tokens is None
    assert result.daily_api_cost_usd is not None and result.daily_api_cost_usd > 0
    assert not breakeven.is_self_host_cheaper(result)


@pytest.mark.parametrize(
    "spec",
    [
        _spec(input_cost=None),
        _spec(output_cost=None),
        _spec(input_cost=None, output_cost=None),
    ],
)
def test_unpriced_model_is_pricing_unavailable(spec: ModelSpec) -> None:
    result = breakeven.break_even(
        spec,
        _offer(),
        daily_token_volume=10_000_000,
        architecture=_arch(),
        parameter_count_billions=7.0,
    )

    # an undeclared price is unknown, never $0, and never compared
    assert result.cheaper == "pricing_unavailable"
    assert result.daily_api_cost_usd is None
    assert result.daily_gpu_cost_usd is None
    assert result.break_even_daily_tokens is None
    assert not breakeven.is_self_host_cheaper(result)


def _llama_70b_spec() -> ModelSpec:
    return _spec(
        slug="meta/llama-3.3-70b-instruct",
        input_cost=0.59,
        output_cost=0.79,
        cache_cost=0.295,
    )


def _llama_70b_arch() -> vram.ModelArchitecture:
    return vram.ModelArchitecture(
        num_layers=80,
        hidden_size=8192,
        num_attention_heads=64,
        num_kv_heads=8,
        head_dim=128,
    )


def test_llama_70b_multi_gpu_parity_at_50m_and_100m() -> None:
    offer = breakeven.GpuRentalOffer(name="RTX 4090", hourly_usd=0.44, vram_gib=24.0)

    at_50m = breakeven.break_even(
        _llama_70b_spec(),
        offer,
        daily_token_volume=50_000_000,
        quantization="fp16",
        context_tokens=8192,
        architecture=_llama_70b_arch(),
        parameter_count_billions=70.6,
    )
    assert at_50m.required_vram_gib == pytest.approx(134.13, abs=0.01)
    assert at_50m.min_gpus == 6
    assert at_50m.daily_gpu_cost_usd == pytest.approx(63.36)
    assert at_50m.daily_api_cost_usd == pytest.approx(32.0)
    assert at_50m.monthly_gpu_cost_usd == pytest.approx(63.36 * 30)
    assert at_50m.monthly_api_cost_usd == pytest.approx(32.0 * 30)
    assert at_50m.break_even_daily_tokens == pytest.approx(99_000_000.0)
    assert at_50m.cheaper == "hosted_api"
    assert not breakeven.is_self_host_cheaper(at_50m)

    at_100m = breakeven.break_even(
        _llama_70b_spec(),
        offer,
        daily_token_volume=100_000_000,
        quantization="fp16",
        context_tokens=8192,
        architecture=_llama_70b_arch(),
        parameter_count_billions=70.6,
    )
    assert at_100m.daily_gpu_cost_usd == pytest.approx(63.36)
    assert at_100m.daily_api_cost_usd == pytest.approx(64.0)
    assert at_100m.cheaper == "self_host"
    assert breakeven.is_self_host_cheaper(at_100m)


def test_llama_70b_int4_needs_fewer_gpus() -> None:
    offer = breakeven.GpuRentalOffer(name="RTX 4090", hourly_usd=0.44, vram_gib=24.0)
    result = breakeven.break_even(
        _llama_70b_spec(),
        offer,
        daily_token_volume=100_000_000,
        quantization="int4",
        context_tokens=8192,
        architecture=_llama_70b_arch(),
        parameter_count_billions=70.6,
    )

    assert result.min_gpus == 2
    assert result.daily_gpu_cost_usd == pytest.approx(21.12)


def test_architecture_and_params_must_come_together() -> None:
    with pytest.raises(BreakEvenError, match="together"):
        breakeven.break_even(
            _spec(),
            _offer(),
            daily_token_volume=1000,
            architecture=_arch(),
        )


@pytest.mark.parametrize("hours", [-1.0, 25.0])
def test_gpu_hours_per_day_is_bounded(hours: float) -> None:
    with pytest.raises(BreakEvenError, match="gpu_hours_per_day"):
        breakeven.break_even(
            _spec(), _offer(), daily_token_volume=1, gpu_hours_per_day=hours
        )


def test_negative_daily_volume_is_rejected() -> None:
    with pytest.raises(BreakEvenError, match="daily_token_volume"):
        breakeven.break_even(_spec(), _offer(), daily_token_volume=-1.0)


def test_offer_requires_a_name() -> None:
    with pytest.raises(BreakEvenError, match="name"):
        breakeven.break_even(
            _spec(),
            breakeven.GpuRentalOffer(name="  ", hourly_usd=1.0, vram_gib=24.0),
            daily_token_volume=1.0,
        )


# --------------------------------------------------------------------------
# backfill helpers
# --------------------------------------------------------------------------


SHA_A = "a" * 40
SHA_B = "b" * 40
SHA_C = "c" * 40
NOW = datetime(2026, 12, 3, 12, 0, 0, tzinfo=UTC)


def _config(**overrides: object) -> backfill.BackfillConfig:
    values: dict[str, object] = {
        "min_model_count": 3,
        "anchor_models": ("gpt-4o",),
        "per_page": 2,
        "max_pages": 4,
        "months": 18,
    }
    values.update(overrides)
    return backfill.BackfillConfig(**values)  # type: ignore[arg-type]


def _payload(extra_models: int = 2, *, include_anchor: bool = True) -> dict[str, object]:
    models: dict[str, object] = {}
    for index in range(extra_models):
        models[f"vendor/model-{index}"] = {
            "max_tokens": 8192,
            "input_cost_per_token": 1e-6,
            "output_cost_per_token": 2e-6,
        }
    if include_anchor:
        models["gpt-4o"] = {
            "max_input_tokens": 128000,
            "max_output_tokens": 16384,
            "input_cost_per_token": 2.5e-6,
            "output_cost_per_token": 10e-6,
        }
    return models


def _commit(sha: str, date: str) -> dict[str, object]:
    return {"sha": sha, "commit": {"committer": {"date": date}}}

COMMIT_DATES = {
    SHA_A: "2026-11-01T00:00:00Z",
    SHA_B: "2026-12-01T00:00:00Z",
    SHA_C: "2025-12-15T00:00:00Z",
}


class _FakeTransport:
    def __init__(self, handler: object) -> None:
        self._handler = handler
        self.calls: list[dict[str, object]] = []

    def get_json(
        self,
        url: str,
        *,
        headers: dict[str, str],
        max_bytes: int,
        timeout_s: float,
    ) -> object:
        self.calls.append(
            {
                "url": url,
                "headers": dict(headers),
                "max_bytes": max_bytes,
                "timeout_s": timeout_s,
            }
        )
        return self._handler(url)  # type: ignore[operator]


def _sha_from_raw_url(url: str) -> str | None:
    if not url.startswith(backfill.RAW_CONTENT_BASE):
        return None
    return url.split("/")[-2]


def _paged_transport(
    pages: dict[int, list[dict[str, object]]],
    payloads: dict[str, dict[str, object]],
) -> _FakeTransport:
    def handler(url: str) -> object:
        raw_sha = _sha_from_raw_url(url)
        if raw_sha is not None:
            return payloads[raw_sha]
        page = int(url.rsplit("page=", 1)[1])
        return pages.get(page, [])

    return _FakeTransport(handler)


# --------------------------------------------------------------------------
# backfill window and config
# --------------------------------------------------------------------------


def test_window_bounds_span_eighteen_months() -> None:
    since, until = backfill.window_bounds(NOW, 18)

    assert since == "2025-06-03T12:00:00Z"
    assert until == "2026-12-03T12:00:00Z"


def test_window_bounds_clamp_day_to_shorter_month() -> None:
    since, _ = backfill.window_bounds(
        datetime(2026, 8, 31, 0, 0, tzinfo=UTC), 18
    )

    assert since == "2025-02-28T00:00:00Z"


def test_naive_datetime_is_rejected() -> None:
    with pytest.raises(BackfillError, match="timezone-aware"):
        backfill.window_bounds(datetime(2026, 12, 3), 18)


@pytest.mark.parametrize(
    "overrides",
    [
        {"months": 0},
        {"per_page": 0},
        {"per_page": 101},
        {"max_pages": 0},
        {"min_model_count": 0},
        {"timeout_s": 0},
        {"repo": "litellm"},
        {"anchor_models": ("Claude 3.5 Sonnet",)},
    ],
)
def test_invalid_backfill_config_is_rejected(overrides: dict[str, object]) -> None:
    with pytest.raises(BackfillError):
        _config(**overrides)


# --------------------------------------------------------------------------
# backfill commits listing
# --------------------------------------------------------------------------


def test_list_commits_builds_bounded_commits_url() -> None:
    transport = _paged_transport({1: [_commit(SHA_A, COMMIT_DATES[SHA_A])]}, {})
    config = _config()

    commits = backfill.list_commits(
        transport, config, "2025-06-03T12:00:00Z", "2026-12-03T12:00:00Z"
    )

    assert [commit.sha for commit in commits] == [SHA_A]
    call = transport.calls[0]
    url = str(call["url"])
    assert url.startswith("https://api.github.com/repos/BerriAI/litellm/commits?")
    assert "path=model_prices_and_context_window.json" in url
    assert "since=2025-06-03T12%3A00%3A00Z" in url
    assert "until=2026-12-03T12%3A00%3A00Z" in url
    assert call["max_bytes"] == config.max_bytes_per_response
    assert call["timeout_s"] == config.timeout_s
    assert commits[0].committed_at_utc == "2026-11-01T00:00:00Z"


def test_list_commits_paginates_until_short_page() -> None:
    pages = {
        1: [_commit(SHA_A, COMMIT_DATES[SHA_A]), _commit(SHA_B, COMMIT_DATES[SHA_B])],
        2: [_commit(SHA_C, COMMIT_DATES[SHA_C])],
    }
    transport = _paged_transport(pages, {})

    commits = backfill.list_commits(
        transport, _config(), "2025-06-03T12:00:00Z", "2026-12-03T12:00:00Z"
    )

    assert [commit.sha for commit in commits] == [SHA_A, SHA_B, SHA_C]
    assert len(transport.calls) == 2


def test_list_commits_deduplicates_shas() -> None:
    pages = {
        1: [_commit(SHA_A, COMMIT_DATES[SHA_A]), _commit(SHA_A, COMMIT_DATES[SHA_A])],
    }
    transport = _paged_transport(pages, {})

    commits = backfill.list_commits(
        transport, _config(), "2025-01-01T00:00:00Z", "2026-01-01T00:00:00Z"
    )

    assert [commit.sha for commit in commits] == [SHA_A]


def test_list_commits_raises_instead_of_paging_past_bound() -> None:
    full_page = [_commit(SHA_A, COMMIT_DATES[SHA_A]), _commit(SHA_B, COMMIT_DATES[SHA_B])]
    transport = _FakeTransport(lambda url: full_page)

    with pytest.raises(BackfillError, match="max_pages=2"):
        backfill.list_commits(
            transport,
            _config(max_pages=2),
            "2025-01-01T00:00:00Z",
            "2026-01-01T00:00:00Z",
        )
    assert len(transport.calls) == 2


def test_list_commits_rejects_non_list_payload() -> None:
    transport = _FakeTransport(lambda url: {"message": "Not Found"})

    with pytest.raises(BackfillError, match="must be a list"):
        backfill.list_commits(
            transport, _config(), "2025-01-01T00:00:00Z", "2026-01-01T00:00:00Z"
        )


def test_list_commits_rejects_invalid_sha() -> None:
    transport = _FakeTransport(
        lambda url: [_commit("not-a-sha", "2026-11-01T00:00:00Z")]
    )

    with pytest.raises(BackfillError, match="invalid sha"):
        backfill.list_commits(
            transport, _config(), "2025-01-01T00:00:00Z", "2026-01-01T00:00:00Z"
        )


def test_token_adds_authorization_header_only_when_present() -> None:
    transport = _paged_transport({1: []}, {})
    backfill.list_commits(
        transport, _config(), "2025-01-01T00:00:00Z", "2026-01-01T00:00:00Z"
    )
    assert "Authorization" not in transport.calls[0]["headers"]

    transport = _paged_transport({1: []}, {})
    backfill.list_commits(
        transport,
        _config(),
        "2025-01-01T00:00:00Z",
        "2026-01-01T00:00:00Z",
        token="secret-value",
    )
    assert transport.calls[0]["headers"]["Authorization"] == "Bearer secret-value"


def test_github_token_from_env_reports_absent_token() -> None:
    assert backfill.github_token_from_env({}) is None
    assert backfill.github_token_from_env({"GITHUB_TOKEN": "   "}) is None
    assert backfill.github_token_from_env({"GITHUB_TOKEN": " abc "}) == "abc"


# --------------------------------------------------------------------------
# backfill snapshot fetch and anchor checks
# --------------------------------------------------------------------------


def test_fetch_snapshot_uses_raw_content_at_the_sha() -> None:
    payload = _payload()
    transport = _paged_transport({}, {SHA_A: payload})

    fetched = backfill.fetch_snapshot(transport, _config(), SHA_A)

    assert fetched == payload
    assert transport.calls[0]["url"] == (
        "https://raw.githubusercontent.com/BerriAI/litellm/"
        f"{SHA_A}/model_prices_and_context_window.json"
    )


def test_fetch_snapshot_rejects_malformed_sha() -> None:
    with pytest.raises(BackfillError, match="invalid commit sha"):
        backfill.fetch_snapshot(_paged_transport({}, {}), _config(), "../../main")


def test_fetch_snapshot_requires_json_object() -> None:
    transport = _paged_transport({}, {SHA_A: ["not", "a", "map"]})  # type: ignore[dict-item]

    with pytest.raises(AnchorSanityError, match="must be a JSON object"):
        backfill.fetch_snapshot(transport, _config(), SHA_A)


def test_check_anchor_reports_counts() -> None:
    payload = _payload(extra_models=4)
    report, snapshot = backfill.check_anchor(
        _config(), SHA_A, payload, COMMIT_DATES[SHA_A]
    )

    assert report.sha == SHA_A
    assert report.model_count == len(payload)
    assert report.normalized_count == len(snapshot.models)
    assert report.anchors_present == ("gpt-4o",)
    assert snapshot.snapshot_id == f"litellm@{SHA_A}"
    assert snapshot.as_of_date == "2026-11-01"


def test_check_anchor_rejects_too_few_models() -> None:
    payload = _payload(extra_models=1)

    with pytest.raises(AnchorSanityError, match="min_model_count=3"):
        backfill.check_anchor(_config(), SHA_A, payload, COMMIT_DATES[SHA_A])


def test_check_anchor_rejects_missing_anchor_model() -> None:
    payload = _payload(extra_models=3, include_anchor=False)

    with pytest.raises(AnchorSanityError, match="anchor models missing"):
        backfill.check_anchor(_config(), SHA_A, payload, COMMIT_DATES[SHA_A])


def test_check_anchor_rejects_non_object_entry() -> None:
    payload = _payload()
    payload["vendor/broken"] = "oops"

    with pytest.raises(AnchorSanityError, match="must be an object"):
        backfill.check_anchor(_config(), SHA_A, payload, COMMIT_DATES[SHA_A])


def test_check_anchor_rejects_schema_failure() -> None:
    payload = _payload()
    payload["vendor/bad-tokens"] = {"max_tokens": -5}

    with pytest.raises(AnchorSanityError, match="schema validation"):
        backfill.check_anchor(_config(), SHA_A, payload, COMMIT_DATES[SHA_A])


# --------------------------------------------------------------------------
# backfill end to end
# --------------------------------------------------------------------------


def _run(payloads: dict[str, dict[str, object]], token: str | None = None):
    pages = {
        1: [_commit(SHA_A, COMMIT_DATES[SHA_A]), _commit(SHA_B, COMMIT_DATES[SHA_B])],
        2: [],
    }
    transport = _paged_transport(pages, payloads)
    result = backfill.run_backfill(transport, _config(), NOW, token=token)
    return result, transport


def test_run_backfill_produces_one_snapshot_per_commit() -> None:
    payloads = {SHA_A: _payload(), SHA_B: _payload(extra_models=3)}

    result, _ = _run(payloads)

    assert result.commits_seen == 2
    assert len(result.snapshots) == 2
    assert [snapshot.snapshot_id for snapshot in result.snapshots] == [
        f"litellm@{SHA_A}",
        f"litellm@{SHA_B}",
    ]
    assert result.since_utc == "2025-06-03T12:00:00Z"
    assert result.until_utc == "2026-12-03T12:00:00Z"
    assert [report.model_count for report in result.anchors] == [
        len(payloads[SHA_A]),
        len(payloads[SHA_B]),
    ]


def test_run_backfill_records_unauthenticated_mode() -> None:
    result, transport = _run({SHA_A: _payload(), SHA_B: _payload()})
    assert result.authenticated is False
    assert all("Authorization" not in call["headers"] for call in transport.calls)

    result, transport = _run({SHA_A: _payload(), SHA_B: _payload()}, token="tok")
    assert result.authenticated is True
    assert transport.calls[0]["headers"]["Authorization"] == "Bearer tok"


def test_run_backfill_from_env_without_token_mines_unauthenticated() -> None:
    payloads = {SHA_A: _payload(), SHA_B: _payload()}
    pages = {
        1: [_commit(SHA_A, COMMIT_DATES[SHA_A]), _commit(SHA_B, COMMIT_DATES[SHA_B])],
        2: [],
    }
    transport = _paged_transport(pages, payloads)

    result = backfill.run_backfill_from_env(transport, _config(), NOW, environ={})

    assert result.authenticated is False
    assert result.commits_seen == 2


def test_run_backfill_is_deterministic_for_a_fixed_clock() -> None:
    payloads = {SHA_A: _payload(), SHA_B: _payload(extra_models=3)}

    first, _ = _run(payloads)
    second, _ = _run(payloads)

    assert first == second


def test_urllib_transport_wraps_http_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(*args: object, **kwargs: object) -> bytes:
        raise urllib.error.HTTPError(
            "https://api.github.com/x", 403, "rate limited", {}, None  # type: ignore[arg-type]
        )

    monkeypatch.setattr(backfill, "fetch_bounded_bytes", boom)

    with pytest.raises(BackfillError, match="HTTP 403"):
        backfill.UrllibTransport().get_json(
            "https://api.github.com/x", headers={}, max_bytes=10, timeout_s=1.0
        )


def test_urllib_transport_reports_invalid_json(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(backfill, "fetch_bounded_bytes", lambda *a, **k: b"{not json")

    with pytest.raises(BackfillError, match="not valid JSON"):
        backfill.UrllibTransport().get_json(
            "https://api.github.com/x", headers={}, max_bytes=10, timeout_s=1.0
        )


# --------------------------------------------------------------------------
# M2 invariants
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "module_name",
    ["pricing", "vram", "breakeven", "backfill"],
)
def test_m2_sources_have_no_wall_clock_stubs_or_placeholders(
    module_name: str,
) -> None:
    import importlib
    from pathlib import Path

    module = importlib.import_module(f"llmcostledger.{module_name}")
    source = Path(module.__file__).read_text(encoding="utf-8")

    for banned in (
        "datetime.now",
        "utcnow",
        "time.time",
        "NotImplementedError",
        "TODO",
        "FIXME",
        "except:",
    ):
        assert banned not in source, f"{module_name}.py contains {banned!r}"


def test_backfill_skips_sample_spec_entry() -> None:
    payload = _payload()
    payload["sample_spec"] = {
        "max_input_tokens": "max input tokens, if the provider specifies it",
        "max_output_tokens": "max output tokens, if the provider specifies it",
        "deprecation_date": "date when the model becomes deprecated",
    }
    _snapshot, merged = backfill.normalize_snapshot(SHA_A, COMMIT_DATES[SHA_A], payload)
    slugs = {spec.canonical_slug for spec in merged}
    assert "sample-spec" not in slugs
    assert "gpt-4o" in slugs
    report, _ = backfill.check_anchor(_config(), SHA_A, payload, COMMIT_DATES[SHA_A])
    assert report.model_count == len(payload)
    assert report.normalized_count == len(merged)
