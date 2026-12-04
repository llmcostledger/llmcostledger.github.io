"""GPU rental versus API break-even for a daily token volume.

Pure arithmetic: an API cost comes from pricing.blended_effective_cost and a
GPU cost comes from a declared hourly rental rate and the hours per day the
instance is held. Break-even is the daily token volume at which both sides
cost the same; above it self-hosting is cheaper, below it the API is.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from . import pricing
from .errors import BreakEvenError
from .models import BreakEvenResult, ModelSpec

_TOKENS_PER_MILLION = 1_000_000.0
_ROUND_DIGITS = 6


@dataclass(frozen=True)
class GpuRentalOffer:
    """A GPU rental quote as published by a cloud provider."""

    name: str
    hourly_usd: float
    vram_gib: float


def _require_finite(value: object, name: str, *, minimum: float = 0.0) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise BreakEvenError(f"{name} must be a number, got {value!r}")
    number = float(value)
    if not math.isfinite(number):
        raise BreakEvenError(f"{name} must be finite, got {number}")
    if number < minimum:
        raise BreakEvenError(f"{name} must be at least {minimum}, got {number}")
    return number


def _validate_offer(offer: GpuRentalOffer) -> None:
    if not offer.name.strip():
        raise BreakEvenError("gpu offer name must be non-empty")
    _require_finite(offer.hourly_usd, "offer.hourly_usd")
    _require_finite(offer.vram_gib, "offer.vram_gib", minimum=1e-9)


def break_even(
    spec: ModelSpec,
    offer: GpuRentalOffer,
    *,
    daily_token_volume: float,
    input_token_share: float = 0.75,
    cache_hit_rate: float = 0.0,
    retry_rate: float = 0.0,
    gpu_hours_per_day: float = 24.0,
) -> BreakEvenResult:
    """Compare daily GPU rental cost against daily API cost for one model."""
    _validate_offer(offer)
    volume = _require_finite(daily_token_volume, "daily_token_volume")
    hours = _require_finite(gpu_hours_per_day, "gpu_hours_per_day")
    if hours > 24.0:
        raise BreakEvenError(f"gpu_hours_per_day must be at most 24, got {hours}")

    blended = pricing.blended_effective_cost(
        spec,
        cache_hit_rate=cache_hit_rate,
        retry_rate=retry_rate,
        input_token_share=input_token_share,
    )
    if blended <= 0.0:
        raise BreakEvenError(
            f"model {spec.canonical_slug!r} has zero blended API cost; "
            "break-even is undefined"
        )

    per_token_usd = blended / _TOKENS_PER_MILLION
    daily_gpu_cost = offer.hourly_usd * hours
    daily_api_cost = volume * per_token_usd
    return BreakEvenResult(
        canonical_slug=spec.canonical_slug,
        daily_token_volume=round(volume, _ROUND_DIGITS),
        daily_gpu_cost_usd=round(daily_gpu_cost, _ROUND_DIGITS),
        daily_api_cost_usd=round(daily_api_cost, _ROUND_DIGITS),
        break_even_daily_tokens=round(daily_gpu_cost / per_token_usd, _ROUND_DIGITS),
    )


def is_self_host_cheaper(result: BreakEvenResult) -> bool:
    """True when the GPU side costs less per day than the API side."""
    return result.daily_gpu_cost_usd < result.daily_api_cost_usd
