"""Frozen data models shared across the ledger."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal


@dataclass(frozen=True)
class ModelSpec:
    """A normalized model record from either source."""

    canonical_slug: str
    display_name: str
    provider: str
    source: Literal["openrouter", "litellm"]
    input_cost_per_million_usd: float | None
    output_cost_per_million_usd: float | None
    cache_read_cost_per_million_usd: float | None
    max_input_tokens: int | None
    max_output_tokens: int | None
    aliases: tuple[str, ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class PriceChange:
    """A detected price movement for one model between two snapshots."""

    canonical_slug: str
    field: str
    old_value: float | None
    new_value: float | None
    change_ratio: float | None


@dataclass(frozen=True)
class DailySnapshot:
    """An immutable snapshot of the ledger as of an explicit date."""

    as_of_date: str
    snapshot_id: str
    models: tuple[ModelSpec, ...]
    quarantine: tuple[QuarantineEntry, ...] = field(default_factory=tuple)
    acceptance: tuple[QuarantineEntry, ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class QuarantineReport:
    """Why a sync run was quarantined."""

    reason: str
    metric: str
    observed: float
    threshold: float
    snapshot_id: str


@dataclass(frozen=True)
class QuarantineEntry:
    """One model price anomaly decided by a sync run, with provenance.

    The entry records the candidate value, the field it belongs to, the
    source that reported it, and why the run decided as it did. ``status``
    is "quarantined" for a price still held back (the accepted snapshot
    keeps the model's last accepted record), "corroborated" for an anomaly
    a second source confirmed during the same run (the candidate value was
    accepted), or "overridden" for an anomaly a named manual override
    accepted. Quarantined entries persist inside a snapshot under its
    ``quarantine`` key; corroborated and overridden entries persist under
    its ``acceptance`` key, so an acceptance stays auditable after the run
    that made it. ``override_reason`` carries the operator's stated reason
    for an overridden entry and is None otherwise.
    """

    canonical_slug: str
    field: str
    previous_value: float | None
    candidate_value: float | None
    change_ratio: float | None
    source: str
    reason: str
    status: str
    first_snapshot_id: str
    last_snapshot_id: str
    override_reason: str | None = None


@dataclass(frozen=True)
class VramEstimate:
    """VRAM requirement estimate for an open-weight model."""

    canonical_slug: str
    quantization: Literal["fp16", "int8", "int4"]
    weight_gib: float
    kv_cache_gib: float
    activation_gib: float
    total_gib: float


@dataclass(frozen=True)
class BreakEvenResult:
    """GPU rental vs API break-even result.

    A cost field is None when that side cannot be priced: an unpriced
    model has no API cost, and a model without a published architecture
    profile has no GPU cost. ``cheaper`` is one of "self_host",
    "hosted_api", "api_only" or "pricing_unavailable".
    """

    canonical_slug: str
    daily_token_volume: float
    daily_gpu_cost_usd: float | None
    daily_api_cost_usd: float | None
    break_even_daily_tokens: float | None
    required_vram_gib: float | None = None
    min_gpus: int | None = None
    monthly_gpu_cost_usd: float | None = None
    monthly_api_cost_usd: float | None = None
    cheaper: str = "hosted_api"


@dataclass(frozen=True)
class OpenWeightProfile:
    """Open-weight metadata for a model."""

    canonical_slug: str
    parameter_count_billions: float
    open_weights: bool
    license: str | None = None
