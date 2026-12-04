"""Effective per-million-token pricing under cache hits and retry overhead.

Every function here is pure: no wall clock, no I/O, no global state. A retry
re-sends the whole request and is billed again, so the retry rate multiplies
expected cost. A cache hit bills the cached-input price for the hit share and
the regular input price for the rest; when a model has no cache-read price,
the hit share is billed at the input price (no discount).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from .errors import PricingError
from .models import ModelSpec

_TOKENS_PER_MILLION = 1_000_000.0
_ROUND_DIGITS = 6


@dataclass(frozen=True)
class EffectiveRate:
    """Cost per million tokens after the cache discount and retry overhead."""

    canonical_slug: str
    cache_hit_rate: float
    retry_rate: float
    effective_input_per_million_usd: float
    effective_output_per_million_usd: float
    cache_savings_per_million_usd: float


@dataclass(frozen=True)
class RequestCost:
    """Cost of one logical request, including the attempts it needed."""

    canonical_slug: str
    input_tokens: int
    output_tokens: int
    cached_input_tokens: int
    billed_attempts: float
    total_usd: float


def _validate_rate(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise PricingError(f"{name} must be a number, got {value!r}")
    number = float(value)
    if not math.isfinite(number):
        raise PricingError(f"{name} must be finite, got {number}")
    if number < 0.0 or number > 1.0:
        raise PricingError(f"{name} must be within [0, 1], got {number}")
    return number


def _require_prices(spec: ModelSpec) -> tuple[float, float]:
    if spec.input_cost_per_million_usd is None:
        raise PricingError(
            f"model {spec.canonical_slug!r} has no known input price"
        )
    if spec.output_cost_per_million_usd is None:
        raise PricingError(
            f"model {spec.canonical_slug!r} has no known output price"
        )
    return (
        float(spec.input_cost_per_million_usd),
        float(spec.output_cost_per_million_usd),
    )


def _cache_price(spec: ModelSpec, input_price: float) -> float:
    """Return the price billed for cached input tokens on a hit."""
    cached = spec.cache_read_cost_per_million_usd
    if cached is None or cached > input_price:
        return input_price
    return float(cached)


def effective_rate(
    spec: ModelSpec,
    *,
    cache_hit_rate: float,
    retry_rate: float = 0.0,
) -> EffectiveRate:
    """Per-million input/output cost after caching and retries.

    cache_savings_per_million_usd is the input-side saving before the retry
    multiplier, so it isolates the cache effect.
    """
    hit_rate = _validate_rate(cache_hit_rate, "cache_hit_rate")
    retries = _validate_rate(retry_rate, "retry_rate")
    input_price, output_price = _require_prices(spec)
    cached_price = _cache_price(spec, input_price)

    input_after_cache = (1.0 - hit_rate) * input_price + hit_rate * cached_price
    attempt_multiplier = 1.0 + retries
    return EffectiveRate(
        canonical_slug=spec.canonical_slug,
        cache_hit_rate=hit_rate,
        retry_rate=retries,
        effective_input_per_million_usd=round(
            input_after_cache * attempt_multiplier, _ROUND_DIGITS
        ),
        effective_output_per_million_usd=round(
            output_price * attempt_multiplier, _ROUND_DIGITS
        ),
        cache_savings_per_million_usd=round(input_price - input_after_cache, _ROUND_DIGITS),
    )


def blended_effective_cost(
    spec: ModelSpec,
    *,
    cache_hit_rate: float,
    retry_rate: float = 0.0,
    input_token_share: float = 0.75,
) -> float:
    """Cost per million total tokens for a mixed input/output workload."""
    share = _validate_rate(input_token_share, "input_token_share")
    rate = effective_rate(spec, cache_hit_rate=cache_hit_rate, retry_rate=retry_rate)
    blended = (
        share * rate.effective_input_per_million_usd
        + (1.0 - share) * rate.effective_output_per_million_usd
    )
    return round(blended, _ROUND_DIGITS)


def request_cost(
    spec: ModelSpec,
    *,
    input_tokens: int,
    output_tokens: int,
    cache_hit_rate: float,
    retry_rate: float = 0.0,
) -> RequestCost:
    """Cost in USD of one logical request with its token mix."""
    hit_rate = _validate_rate(cache_hit_rate, "cache_hit_rate")
    retries = _validate_rate(retry_rate, "retry_rate")
    for name, value in (("input_tokens", input_tokens), ("output_tokens", output_tokens)):
        if isinstance(value, bool) or not isinstance(value, int):
            raise PricingError(f"{name} must be an integer, got {value!r}")
        if value < 0:
            raise PricingError(f"{name} must be non-negative, got {value}")
    input_price, output_price = _require_prices(spec)
    cached_price = _cache_price(spec, input_price)

    cached_tokens = int(input_tokens * hit_rate)
    uncached_tokens = input_tokens - cached_tokens
    attempts = 1.0 + retries
    attempt_usd = (
        uncached_tokens * input_price
        + cached_tokens * cached_price
        + output_tokens * output_price
    ) / _TOKENS_PER_MILLION
    return RequestCost(
        canonical_slug=spec.canonical_slug,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        cached_input_tokens=cached_tokens,
        billed_attempts=round(attempts, _ROUND_DIGITS),
        total_usd=round(attempt_usd * attempts, _ROUND_DIGITS),
    )
