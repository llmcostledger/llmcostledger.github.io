"""GPU rental versus API break-even for a daily token volume.

Pure arithmetic: an API cost comes from pricing.blended_effective_cost and a
GPU cost comes from a declared hourly rental rate, the hours per day the
instance is held, and the smallest whole GPU count that holds the model's
VRAM footprint. Break-even is the daily token volume at which both sides
cost the same; above it self-hosting is cheaper, below it the API is.

Two cases have no GPU side at all, mirroring the site calculator: a model
whose weights are not published (no architecture profile) is API-only, and
a model with no declared API price cannot be compared at all.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from . import pricing, vram
from .errors import BreakEvenError
from .models import BreakEvenResult, ModelSpec, OpenWeightProfile

_TOKENS_PER_MILLION = 1_000_000.0
_ROUND_DIGITS = 6
_DAYS_PER_MONTH = 30.0
_QUANTIZATIONS = ("fp16", "int8", "int4")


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
    quantization: str = "fp16",
    context_tokens: int = 8192,
    architecture: vram.ModelArchitecture | None = None,
    parameter_count_billions: float | None = None,
) -> BreakEvenResult:
    """Compare daily GPU rental cost against daily API cost for one model.

    Without an architecture profile the model is API-only: no GPU cost is
    invented for weights that are not published. With one, the GPU side
    rents the smallest whole GPU count whose combined VRAM holds the
    footprint from vram.estimate_vram at the given quantization and
    context length, exactly as the site calculator does.
    """
    _validate_offer(offer)
    volume = _require_finite(daily_token_volume, "daily_token_volume")
    hours = _require_finite(gpu_hours_per_day, "gpu_hours_per_day")
    if hours > 24.0:
        raise BreakEvenError(f"gpu_hours_per_day must be at most 24, got {hours}")
    if quantization not in _QUANTIZATIONS:
        raise BreakEvenError(
            f"quantization must be one of {list(_QUANTIZATIONS)}, got {quantization!r}"
        )
    if isinstance(context_tokens, bool) or not isinstance(context_tokens, int):
        raise BreakEvenError(f"context_tokens must be an integer, got {context_tokens!r}")
    if context_tokens < 1:
        raise BreakEvenError(f"context_tokens must be positive, got {context_tokens}")
    if (architecture is None) != (parameter_count_billions is None):
        raise BreakEvenError(
            "architecture and parameter_count_billions must be given together"
        )
    params = (
        _require_finite(parameter_count_billions, "parameter_count_billions", minimum=1e-9)
        if parameter_count_billions is not None
        else None
    )

    required_vram_gib: float | None = None
    min_gpus: int | None = None
    if architecture is not None and params is not None:
        estimate = vram.estimate_vram(
            OpenWeightProfile(
                canonical_slug=spec.canonical_slug,
                parameter_count_billions=params,
                open_weights=True,
            ),
            architecture,
            quantization=quantization,
            kv_cache_quantization="fp16",
            context_tokens=context_tokens,
            batch_size=1,
        )
        required_vram_gib = estimate.total_gib
        min_gpus = max(1, math.ceil(required_vram_gib / offer.vram_gib))

    if (
        spec.input_cost_per_million_usd is None
        or spec.output_cost_per_million_usd is None
    ):
        # An undeclared price is unknown, not zero: no side of the
        # comparison can be priced, so no verdict is offered.
        return BreakEvenResult(
            canonical_slug=spec.canonical_slug,
            daily_token_volume=round(volume, _ROUND_DIGITS),
            daily_gpu_cost_usd=None,
            daily_api_cost_usd=None,
            break_even_daily_tokens=None,
            required_vram_gib=required_vram_gib,
            min_gpus=min_gpus,
            cheaper="pricing_unavailable",
        )

    blended = pricing.blended_effective_cost(
        spec,
        cache_hit_rate=cache_hit_rate,
        retry_rate=retry_rate,
        input_token_share=input_token_share,
    )
    per_token_usd = blended / _TOKENS_PER_MILLION
    daily_api_cost = round(volume * per_token_usd, _ROUND_DIGITS)
    monthly_api_cost = round(daily_api_cost * _DAYS_PER_MONTH, _ROUND_DIGITS)

    if min_gpus is None:
        return BreakEvenResult(
            canonical_slug=spec.canonical_slug,
            daily_token_volume=round(volume, _ROUND_DIGITS),
            daily_gpu_cost_usd=None,
            daily_api_cost_usd=daily_api_cost,
            break_even_daily_tokens=None,
            monthly_api_cost_usd=monthly_api_cost,
            cheaper="api_only",
        )

    daily_gpu_cost = round(min_gpus * offer.hourly_usd * hours, _ROUND_DIGITS)
    monthly_gpu_cost = round(daily_gpu_cost * _DAYS_PER_MONTH, _ROUND_DIGITS)
    if blended <= 0.0:
        # A free API has no finite break-even volume: it costs $0 at
        # every volume, so the hosted side always wins.
        return BreakEvenResult(
            canonical_slug=spec.canonical_slug,
            daily_token_volume=round(volume, _ROUND_DIGITS),
            daily_gpu_cost_usd=daily_gpu_cost,
            daily_api_cost_usd=daily_api_cost,
            break_even_daily_tokens=None,
            required_vram_gib=required_vram_gib,
            min_gpus=min_gpus,
            monthly_gpu_cost_usd=monthly_gpu_cost,
            monthly_api_cost_usd=monthly_api_cost,
            cheaper="hosted_api",
        )
    return BreakEvenResult(
        canonical_slug=spec.canonical_slug,
        daily_token_volume=round(volume, _ROUND_DIGITS),
        daily_gpu_cost_usd=daily_gpu_cost,
        daily_api_cost_usd=daily_api_cost,
        break_even_daily_tokens=round(daily_gpu_cost / per_token_usd, _ROUND_DIGITS),
        required_vram_gib=required_vram_gib,
        min_gpus=min_gpus,
        monthly_gpu_cost_usd=monthly_gpu_cost,
        monthly_api_cost_usd=monthly_api_cost,
        cheaper="self_host" if daily_gpu_cost < daily_api_cost else "hosted_api",
    )


def is_self_host_cheaper(result: BreakEvenResult) -> bool:
    """True when the GPU side costs less per day than the API side."""
    return result.cheaper == "self_host"
