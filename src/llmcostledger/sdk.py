"""Public Python SDK for llmcostledger.

The SDK ships a curated seed snapshot inside the wheel, so `pip install
llmcostledger` answers pricing, VRAM and break-even questions with no network
access. `sync_latest` refreshes the snapshot from the published JSON API and
keeps a versioned on-disk cache that is used when the network is unavailable.

Core logic takes an explicit `datetime` for every timestamp; the CLI is the
only place that reads the wall clock.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from . import breakeven, io_guard, pricing, site_builder, sources, vram
from .canonical import canonical_dumpb
from .errors import BoundedIOError, CostLedgerError, SdkError
from .models import DailySnapshot, ModelSpec
from .normalizer import canonical_slug as _canonical_slug

DEFAULT_LATEST_URL = "https://llmcostledger.github.io/api/v1/latest.json"
DEFAULT_SITE_URL = "https://llmcostledger.github.io"
SEED_SNAPSHOT_ID = "seed-2025-06-01"

MAX_SEED_BYTES = 8_000_000
MAX_LATEST_BYTES = 25_000_000
# Providers publish rounded cache prices (a round 0.3 next to a precise
# 0.2954 input price is a 1.6% gap), so the cache-read sanity check allows a
# small rounding tolerance before it calls a record corrupt.
_CACHE_PRICE_TOLERANCE = 1.05
MAX_CACHE_BYTES = 16_000_000
DEFAULT_TIMEOUT_S = 20.0
CACHE_VERSION = 1
CACHE_RELATIVE_PATH = Path(".cache") / "llmcostledger" / "latest.json"

Transport = Callable[..., bytes]


@dataclass(frozen=True)
class SyncLatestResult:
    """Outcome of a live sync attempt."""

    snapshot: DailySnapshot
    source: str
    fetched_at: str
    cache_path: str | None
    net_error: str | None = None


@dataclass(frozen=True)
class CheckResult:
    """One verification check over a snapshot."""

    name: str
    ok: bool
    detail: str


@dataclass(frozen=True)
class VerificationReport:
    """Structured result of verifying a snapshot."""

    snapshot_id: str
    as_of_date: str
    model_count: int
    digest: str
    checks: tuple[CheckResult, ...]

    @property
    def ok(self) -> bool:
        return all(check.ok for check in self.checks)

    def failed(self) -> tuple[CheckResult, ...]:
        return tuple(check for check in self.checks if not check.ok)


def seed_snapshot_path() -> Path:
    """Filesystem path of the snapshot bundled with the installed package."""
    return Path(__file__).resolve().parent / "data" / "snapshot_seed.json"


def default_gpu_options() -> tuple[site_builder.GpuOption, ...]:
    """Rental quotes the CLI and the generated site start from."""
    return (
        site_builder.GpuOption(
            gpu_id="rtx-4090", name="RTX 4090", hourly_usd=0.44, vram_gib=24.0
        ),
        site_builder.GpuOption(
            gpu_id="a100-80gb", name="A100 80GB", hourly_usd=1.79, vram_gib=80.0
        ),
        site_builder.GpuOption(
            gpu_id="h100-80gb", name="H100 80GB", hourly_usd=2.99, vram_gib=80.0
        ),
    )


def default_architectures() -> tuple[site_builder.ArchitectureProfile, ...]:
    """Declared open-weight architectures for the seed models."""
    return (
        site_builder.ArchitectureProfile(
            canonical_slug="meta/llama-3.3-70b-instruct",
            parameter_count_billions=70.6,
            architecture=vram.ModelArchitecture(
                num_layers=80,
                hidden_size=8192,
                num_attention_heads=64,
                num_kv_heads=8,
                head_dim=128,
            ),
            license="llama3.3",
        ),
        site_builder.ArchitectureProfile(
            canonical_slug="meta/llama-3.1-8b-instruct",
            parameter_count_billions=8.03,
            architecture=vram.ModelArchitecture(
                num_layers=32,
                hidden_size=4096,
                num_attention_heads=32,
                num_kv_heads=8,
                head_dim=128,
            ),
            license="llama3.1",
        ),
        site_builder.ArchitectureProfile(
            canonical_slug="mistral/mistral-large",
            parameter_count_billions=123.0,
            architecture=vram.ModelArchitecture(
                num_layers=88,
                hidden_size=7168,
                num_attention_heads=32,
                num_kv_heads=8,
                head_dim=128,
            ),
            license="mrl",
        ),
        site_builder.ArchitectureProfile(
            canonical_slug="mistral/mistral-small",
            parameter_count_billions=22.2,
            architecture=vram.ModelArchitecture(
                num_layers=56,
                hidden_size=5120,
                num_attention_heads=32,
                num_kv_heads=8,
                head_dim=128,
            ),
            license="apache-2.0",
        ),
        site_builder.ArchitectureProfile(
            canonical_slug="qwen/qwen2.5-72b-instruct",
            parameter_count_billions=72.7,
            architecture=vram.ModelArchitecture(
                num_layers=80,
                hidden_size=8192,
                num_attention_heads=64,
                num_kv_heads=8,
                head_dim=128,
            ),
            license="apache-2.0",
        ),
        site_builder.ArchitectureProfile(
            canonical_slug="qwen/qwen2.5-7b-instruct",
            parameter_count_billions=7.62,
            architecture=vram.ModelArchitecture(
                num_layers=28,
                hidden_size=3584,
                num_attention_heads=28,
                num_kv_heads=4,
                head_dim=128,
            ),
            license="apache-2.0",
        ),
    )


def default_site_config() -> site_builder.SiteBuildConfig:
    """Site configuration used by the `build-site` subcommand."""
    return site_builder.SiteBuildConfig(
        site_url=DEFAULT_SITE_URL,
        gpu_options=default_gpu_options(),
        default_gpu_id="a100-80gb",
        architecture_profiles=default_architectures(),
    )


def bundled_architecture(canonical_slug: str) -> site_builder.ArchitectureProfile | None:
    """Architecture profile bundled for a canonical slug, or None.

    Matches the way the site builder does: exact slug, then the model tail,
    so a reseller-prefixed live slug still finds its base model's profile.
    """
    return site_builder.match_architecture_profile(
        default_architectures(), canonical_slug
    )


def default_cache_path() -> Path:
    """Per-user cache location for the latest published snapshot."""
    return Path.home() / CACHE_RELATIVE_PATH


def _decode_json(raw: bytes, label: str) -> Any:
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise SdkError(f"{label} is not UTF-8: {exc}") from exc
    try:
        return json.loads(text)
    except json.JSONDecodeError as exc:
        raise SdkError(f"{label} is not valid JSON: {exc}") from exc


def _read_json_file(path: Path, max_bytes: int, label: str) -> Any:
    try:
        raw = io_guard.read_bounded_bytes(path, max_bytes)
    except FileNotFoundError as exc:
        raise SdkError(f"{label} not found at {path}") from exc
    except (BoundedIOError, OSError) as exc:
        raise SdkError(f"cannot read {label} at {path}: {exc}") from exc
    return _decode_json(raw, f"{label} at {path}")


def load_snapshot_file(path: str | Path) -> DailySnapshot:
    """Load and validate a snapshot JSON file with a byte cap."""
    payload = _read_json_file(Path(path), MAX_SEED_BYTES, "snapshot file")
    return _snapshot_from_payload(payload, f"snapshot file at {path}")


def load_seed_snapshot() -> DailySnapshot:
    """Load the curated snapshot bundled inside the wheel."""
    payload = _read_json_file(seed_snapshot_path(), MAX_SEED_BYTES, "seed snapshot")
    return _snapshot_from_payload(payload, "bundled seed snapshot")


_LATEST_FIELD_FOR_PRICE = {
    "input_cost_per_million_usd": "input_per_million_usd",
    "output_cost_per_million_usd": "output_per_million_usd",
    "cache_read_cost_per_million_usd": "cache_read_per_million_usd",
}


def _synthesized_ledger(
    envelope: Mapping[str, Any],
    records: list,
    label: str,
) -> list[dict[str, Any]]:
    """Rebuild ledger entries from per-record stale marks.

    Current site builds publish the full quarantine ledger in the envelope
    and this fallback never runs for them. It exists for payloads that mark
    prices stale without publishing the ledger: the held fields are known
    from the record, the held (published) price is the previous value, and
    everything the payload does not carry (the candidate value, the exact
    reason) is recorded as absent rather than invented. A payload that
    marks a price stale without even naming the held fields is rejected:
    silently dropping the stale status would present a held-back price as
    current, which is the failure this fallback exists to prevent.
    """
    marked: dict[str, Mapping[str, Any]] = {}
    for record in records:
        if not isinstance(record, Mapping):
            continue
        if record.get("price_status") == "stale_quarantined":
            slug = record.get("canonical_slug")
            if isinstance(slug, str):
                marked[slug] = record
    for slug in envelope.get("quarantined_models") or []:
        if isinstance(slug, str) and slug not in marked:
            marked[slug] = {}
    if not marked:
        return []
    snapshot_id = envelope.get("snapshot_id")
    entries: list[dict[str, Any]] = []
    for slug in sorted(marked):
        record = marked[slug]
        held_fields = record.get("held_fields")
        if not isinstance(held_fields, list) or not held_fields:
            raise SdkError(
                f"{label} marks {slug!r} as stale_quarantined but publishes "
                "neither the quarantine ledger nor the held fields; "
                "refusing to drop the stale status"
            )
        pricing_obj = record.get("pricing")
        if not isinstance(pricing_obj, Mapping):
            raise SdkError(f"{label} model record {slug!r} needs a 'pricing' object")
        for field_name in held_fields:
            latest_key = _LATEST_FIELD_FOR_PRICE.get(field_name)
            if latest_key is None:
                raise SdkError(
                    f"{label} names unknown held field {field_name!r} for {slug!r}"
                )
            entries.append(
                {
                    "canonical_slug": slug,
                    "field": field_name,
                    "previous_value": pricing_obj.get(latest_key),
                    "candidate_value": None,
                    "change_ratio": None,
                    "source": record.get("source"),
                    "reason": (
                        "price held back by the daily sync quarantine; the "
                        "candidate value is not published in this payload"
                    ),
                    "status": "quarantined",
                    "first_snapshot_id": snapshot_id,
                    "last_snapshot_id": snapshot_id,
                }
            )
    return entries


def _snapshot_from_payload(payload: object, label: str) -> DailySnapshot:
    """Accept the published envelope or a flat snapshot object."""
    if not isinstance(payload, Mapping):
        raise SdkError(f"{label} must contain a JSON object")
    if "snapshot" in payload:
        envelope = payload["snapshot"]
        records = payload.get("models")
        if not isinstance(envelope, Mapping):
            raise SdkError(f"{label} has a non-object 'snapshot' field")
        if not isinstance(records, list):
            raise SdkError(f"{label} has no 'models' list")
        rebuilt: dict[str, Any] = {
            "as_of_date": envelope.get("as_of_date"),
            "snapshot_id": envelope.get("snapshot_id"),
            "models": [_latest_record_to_entry(record, label) for record in records],
        }
        # The published envelope carries the snapshot's quarantine ledger
        # and acceptance record in its snapshot block; without this pass
        # through, a consumer would see only the held-back numeric price
        # and none of its stale status.
        for key in ("quarantine", "acceptance"):
            if key in envelope:
                rebuilt[key] = envelope[key]
        if "quarantine" not in rebuilt:
            synthesized = _synthesized_ledger(envelope, records, label)
            if synthesized:
                rebuilt["quarantine"] = synthesized
        payload = rebuilt
    try:
        return sources.snapshot_from_dict(payload)
    except CostLedgerError as exc:
        raise SdkError(f"{label} failed schema validation: {exc}") from exc


def find_model(snapshot: DailySnapshot, identifier: str) -> ModelSpec:
    """Resolve a canonical slug, alias or display name to one model record."""
    if not isinstance(identifier, str) or not identifier.strip():
        raise SdkError("model identifier must be a non-empty string")
    needle = identifier.strip()
    folded = needle.casefold()
    for spec in snapshot.models:
        if spec.canonical_slug == needle:
            return spec
    # A feed-form identifier (``meta-llama/llama-3.3-70b-instruct``) resolves
    # through the same canonicalization the normalizer applies to feeds.
    canonical = _canonical_slug(needle)
    if canonical != needle:
        for spec in snapshot.models:
            if spec.canonical_slug == canonical:
                return spec
    for spec in snapshot.models:
        if folded in {alias.casefold() for alias in spec.aliases}:
            return spec
    # A provider-qualified seed-style identifier (``meta/llama-3.1-8b-instruct``)
    # names the same base model the live catalog lists under its bare slug:
    # match the model tail exactly before falling back to suffix matching, so
    # the primary record wins over a reseller listing that merely ends alike.
    if "/" in needle:
        tail = needle.rsplit("/", 1)[-1]
        for spec in snapshot.models:
            if spec.canonical_slug == tail:
                return spec
    for spec in snapshot.models:
        if spec.canonical_slug.casefold().endswith("/" + folded):
            return spec
    for spec in snapshot.models:
        if spec.display_name.casefold() == folded:
            return spec
    raise SdkError(f"model {identifier!r} is not in snapshot {snapshot.snapshot_id}")


def price_status(snapshot: DailySnapshot, identifier: str) -> str:
    """The published status of one model's prices in a snapshot.

    One of "stale_quarantined" (a price is held back at its last accepted
    value), "overridden" (an anomaly was accepted by a named manual
    override), "corroborated" (an anomaly was accepted because a second
    source confirmed it) or "accepted" (the ordinary case: the price was
    accepted from the feeds with no anomaly decision). Only a corroborated
    price was independently confirmed by two sources; "accepted" makes no
    such claim. The identifier resolves exactly like find_model.
    """
    spec = find_model(snapshot, identifier)
    slug = spec.canonical_slug
    if any(entry.canonical_slug == slug for entry in snapshot.quarantine):
        return "stale_quarantined"
    statuses = {
        entry.status for entry in snapshot.acceptance if entry.canonical_slug == slug
    }
    if "overridden" in statuses:
        return "overridden"
    if "corroborated" in statuses:
        return "corroborated"
    return "accepted"


def cost_report(
    spec: ModelSpec,
    *,
    input_tokens: int,
    output_tokens: int,
    cache_hit_rate: float = 0.0,
    retry_rate: float = 0.0,
    input_token_share: float = 0.75,
    snapshot: DailySnapshot | None = None,
) -> dict[str, Any]:
    """Request cost, effective per-million rates and blended rate for one model.

    When the snapshot the spec came from is passed, the payload also
    carries the model's price_status, so a held-back (stale) price is
    never presented as a plain current price.
    """
    rate = pricing.effective_rate(
        spec, cache_hit_rate=cache_hit_rate, retry_rate=retry_rate
    )
    cost = pricing.request_cost(
        spec,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        cache_hit_rate=cache_hit_rate,
        retry_rate=retry_rate,
    )
    blended = pricing.blended_effective_cost(
        spec,
        cache_hit_rate=cache_hit_rate,
        retry_rate=retry_rate,
        input_token_share=input_token_share,
    )
    payload: dict[str, Any] = {
        "model": spec.canonical_slug,
        "display_name": spec.display_name,
        "request": {
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "cache_hit_rate": cache_hit_rate,
            "retry_rate": retry_rate,
        },
        "effective": {
            "input_per_million_usd": rate.effective_input_per_million_usd,
            "output_per_million_usd": rate.effective_output_per_million_usd,
            "cache_savings_per_million_usd": rate.cache_savings_per_million_usd,
        },
        "blended_per_million_usd": blended,
        "request_cost_usd": cost.total_usd,
    }
    if snapshot is not None:
        payload["price_status"] = price_status(snapshot, spec.canonical_slug)
    return payload


def vram_report(
    profile: site_builder.ArchitectureProfile,
    *,
    quantization: str = "int4",
    context_tokens: int = 8192,
    batch_size: int = 1,
    kv_cache_quantization: str = "fp16",
) -> dict[str, Any]:
    """Weights, KV cache, activation and total VRAM for a declared architecture."""
    estimate = vram.estimate_vram(
        profile.profile(),
        profile.architecture,
        quantization=quantization,
        kv_cache_quantization=kv_cache_quantization,
        context_tokens=context_tokens,
        batch_size=batch_size,
    )
    return {
        "model": profile.canonical_slug,
        "parameter_count_billions": profile.parameter_count_billions,
        "quantization": estimate.quantization,
        "kv_cache_quantization": kv_cache_quantization,
        "context_tokens": context_tokens,
        "batch_size": batch_size,
        "weights_gib": estimate.weight_gib,
        "kv_cache_gib": estimate.kv_cache_gib,
        "activation_gib": estimate.activation_gib,
        "total_gib": estimate.total_gib,
    }


def _breakeven_verdict(result: Any, gpu_name: str) -> str:
    """Human-readable verdict sentence, worded like the site calculator."""
    if result.cheaper == "pricing_unavailable":
        return (
            "Pricing unavailable: no published API price for this model, "
            "so no cost comparison can be made."
        )
    if result.cheaper == "api_only":
        return (
            "API-only: no published architecture profile for this model, "
            "so self-hosting cannot be evaluated."
        )
    if result.cheaper == "self_host":
        if result.min_gpus is not None and result.min_gpus > 1:
            return (
                f"Self-hosting on {result.min_gpus} x {gpu_name} is cheaper "
                "at this volume."
            )
        return "Self-hosting is cheaper at this volume."
    return "The hosted API is cheaper at this volume."


def breakeven_report(
    spec: ModelSpec,
    offer: site_builder.GpuOption,
    *,
    daily_token_volume: float,
    input_token_share: float = 0.75,
    cache_hit_rate: float = 0.0,
    retry_rate: float = 0.0,
    gpu_hours_per_day: float = 24.0,
    quantization: str = "fp16",
    context_tokens: int = 8192,
    snapshot: DailySnapshot | None = None,
) -> dict[str, Any]:
    """Daily API cost against GPU rental cost and the break-even volume.

    The GPU side follows the site calculator: a model with a bundled
    architecture profile rents the smallest whole GPU count that holds
    its VRAM footprint; a model without one is API-only and reports no
    GPU cost. When the snapshot the spec came from is passed, the payload
    also carries the model's price_status.
    """
    profile = bundled_architecture(spec.canonical_slug)
    result = breakeven.break_even(
        spec,
        offer.to_offer(),
        daily_token_volume=daily_token_volume,
        input_token_share=input_token_share,
        cache_hit_rate=cache_hit_rate,
        retry_rate=retry_rate,
        gpu_hours_per_day=gpu_hours_per_day,
        quantization=quantization,
        context_tokens=context_tokens,
        architecture=profile.architecture if profile is not None else None,
        parameter_count_billions=(
            profile.parameter_count_billions if profile is not None else None
        ),
    )
    payload: dict[str, Any] = {
        "model": spec.canonical_slug,
        "gpu": {
            "name": offer.name,
            "gpu_id": offer.gpu_id,
            "hourly_usd": offer.hourly_usd,
            "vram_gib": offer.vram_gib,
            "hours_per_day": gpu_hours_per_day,
        },
        "workload": {
            "daily_token_volume": result.daily_token_volume,
            "input_token_share": input_token_share,
            "cache_hit_rate": cache_hit_rate,
            "retry_rate": retry_rate,
            "quantization": quantization,
            "context_tokens": context_tokens,
        },
        "required_vram_gib": result.required_vram_gib,
        "min_gpus": result.min_gpus,
        "daily_gpu_cost_usd": result.daily_gpu_cost_usd,
        "daily_api_cost_usd": result.daily_api_cost_usd,
        "monthly_gpu_cost_usd": result.monthly_gpu_cost_usd,
        "monthly_api_cost_usd": result.monthly_api_cost_usd,
        "break_even_daily_tokens": result.break_even_daily_tokens,
        "cheaper": result.cheaper,
        "verdict": _breakeven_verdict(result, offer.name),
        "self_host_cheaper": (
            None
            if result.cheaper in ("api_only", "pricing_unavailable")
            else breakeven.is_self_host_cheaper(result)
        ),
    }
    if snapshot is not None:
        payload["price_status"] = price_status(snapshot, spec.canonical_slug)
    return payload


def snapshot_digest(snapshot: DailySnapshot) -> str:
    """Stable SHA-256 of the canonical snapshot encoding."""
    return hashlib.sha256(canonical_dumpb(sources.snapshot_to_dict(snapshot))).hexdigest()


def verify_snapshot(snapshot: DailySnapshot) -> VerificationReport:
    """Run deterministic sanity checks over a snapshot and its digest."""
    checks: list[CheckResult] = []

    checks.append(
        CheckResult(
            "identity",
            bool(snapshot.snapshot_id.strip()) and bool(snapshot.as_of_date.strip()),
            f"snapshot_id={snapshot.snapshot_id!r} as_of_date={snapshot.as_of_date!r}",
        )
    )
    checks.append(
        CheckResult(
            "models_present",
            len(snapshot.models) > 0,
            f"{len(snapshot.models)} model records",
        )
    )
    slugs = [spec.canonical_slug for spec in snapshot.models]
    checks.append(
        CheckResult(
            "unique_slugs",
            len(set(slugs)) == len(slugs),
            f"{len(set(slugs))} unique of {len(slugs)}",
        )
    )

    priced = [
        spec
        for spec in snapshot.models
        if spec.input_cost_per_million_usd is not None
        and spec.output_cost_per_million_usd is not None
    ]
    checks.append(
        CheckResult(
            "priced_models",
            len(priced) > 0,
            f"{len(priced)} of {len(snapshot.models)} carry input and output prices",
        )
    )

    bad_prices: list[str] = []
    cache_above_input: list[str] = []
    for spec in snapshot.models:
        for name, value in (
            ("input_cost_per_million_usd", spec.input_cost_per_million_usd),
            ("output_cost_per_million_usd", spec.output_cost_per_million_usd),
            ("cache_read_cost_per_million_usd", spec.cache_read_cost_per_million_usd),
        ):
            if value is None:
                continue
            if not math.isfinite(value) or value < 0.0:
                bad_prices.append(f"{spec.canonical_slug}.{name}={value!r}")
        cached = spec.cache_read_cost_per_million_usd
        if (
            cached is not None
            and spec.input_cost_per_million_usd is not None
            and cached > spec.input_cost_per_million_usd * _CACHE_PRICE_TOLERANCE
        ):
            cache_above_input.append(spec.canonical_slug)
    checks.append(
        CheckResult(
            "prices_finite_non_negative",
            not bad_prices,
            "all prices finite and zero or more"
            if not bad_prices
            else "; ".join(bad_prices),
        )
    )
    checks.append(
        CheckResult(
            "cache_read_not_above_input",
            not cache_above_input,
            "cached input never costs more than fresh input beyond rounding"
            if not cache_above_input
            else "cache read above input for " + ", ".join(cache_above_input),
        )
    )

    # The two window fields are independent provider-reported limits, not a
    # containment pair: several providers publish max_output_tokens as the
    # total context window (a power-of-two figure just above the input
    # limit), speech records pair a small text input limit with a large
    # output figure, and embedding/moderation records publish 0 for the
    # side that does not apply. The integrity rule is non-negativity only.
    bad_windows = [
        spec.canonical_slug
        for spec in snapshot.models
        if (spec.max_input_tokens is not None and spec.max_input_tokens < 0)
        or (spec.max_output_tokens is not None and spec.max_output_tokens < 0)
    ]
    checks.append(
        CheckResult(
            "context_windows",
            not bad_windows,
            "context windows are non-negative when declared"
            if not bad_windows
            else "invalid context windows for " + ", ".join(bad_windows),
        )
    )

    slug_set = set(slugs)
    quarantine_problems: list[str] = []
    seen_entries: set[tuple[str, str]] = set()
    for entry in snapshot.quarantine:
        if entry.canonical_slug not in slug_set:
            quarantine_problems.append(
                f"{entry.canonical_slug} is not a model in the snapshot"
            )
        if entry.status != "quarantined":
            quarantine_problems.append(
                f"{entry.canonical_slug}.{entry.field} has status "
                f"{entry.status!r}; a stored snapshot may only carry "
                "quarantined entries"
            )
        key = (entry.canonical_slug, entry.field)
        if key in seen_entries:
            quarantine_problems.append(
                f"{entry.canonical_slug}.{entry.field} is recorded twice"
            )
        seen_entries.add(key)
    checks.append(
        CheckResult(
            "quarantine_consistent",
            not quarantine_problems,
            f"{len(snapshot.quarantine)} held-back price entries, all "
            "pointing at models in the snapshot"
            if not quarantine_problems
            else "; ".join(quarantine_problems),
        )
    )

    acceptance_problems: list[str] = []
    seen_acceptance: set[tuple[str, str]] = set()
    quarantine_keys = {
        (entry.canonical_slug, entry.field) for entry in snapshot.quarantine
    }
    for entry in snapshot.acceptance:
        if entry.canonical_slug not in slug_set:
            acceptance_problems.append(
                f"{entry.canonical_slug} is not a model in the snapshot"
            )
        if entry.status not in ("corroborated", "overridden"):
            acceptance_problems.append(
                f"{entry.canonical_slug}.{entry.field} has status "
                f"{entry.status!r}; the acceptance record may only carry "
                "corroborated or overridden entries"
            )
        if entry.status == "overridden" and not (
            entry.override_reason and entry.override_reason.strip()
        ):
            acceptance_problems.append(
                f"{entry.canonical_slug}.{entry.field} is overridden "
                "without a recorded override reason"
            )
        key = (entry.canonical_slug, entry.field)
        if key in seen_acceptance:
            acceptance_problems.append(
                f"{entry.canonical_slug}.{entry.field} is recorded twice"
            )
        seen_acceptance.add(key)
        if key in quarantine_keys:
            acceptance_problems.append(
                f"{entry.canonical_slug}.{entry.field} is recorded as both "
                "quarantined and accepted"
            )
    checks.append(
        CheckResult(
            "acceptance_consistent",
            not acceptance_problems,
            f"{len(snapshot.acceptance)} corroborated or overridden "
            "entries, all pointing at models in the snapshot"
            if not acceptance_problems
            else "; ".join(acceptance_problems),
        )
    )

    # The ledgers must agree with the values actually published: a held
    # field is published at the entry's previous value, an accepted field
    # at its candidate value. A ledger that names the right models with
    # the wrong numbers would otherwise pass every check above while the
    # published prices silently differ from the recorded decision.
    spec_by_slug = {spec.canonical_slug: spec for spec in snapshot.models}
    ledger_value_problems: list[str] = []
    for entry in snapshot.quarantine:
        spec = spec_by_slug.get(entry.canonical_slug)
        if spec is None:
            continue  # already reported by quarantine_consistent
        published = getattr(spec, entry.field)
        if published != entry.previous_value:
            ledger_value_problems.append(
                f"{entry.canonical_slug}.{entry.field} is published as "
                f"{published!r} but the quarantine entry holds it at "
                f"{entry.previous_value!r}"
            )
    for entry in snapshot.acceptance:
        spec = spec_by_slug.get(entry.canonical_slug)
        if spec is None:
            continue  # already reported by acceptance_consistent
        published = getattr(spec, entry.field)
        if published != entry.candidate_value:
            ledger_value_problems.append(
                f"{entry.canonical_slug}.{entry.field} is published as "
                f"{published!r} but the acceptance entry records the "
                f"accepted value {entry.candidate_value!r}"
            )
    checks.append(
        CheckResult(
            "ledger_values_match",
            not ledger_value_problems,
            "published prices match the quarantine and acceptance ledgers"
            if not ledger_value_problems
            else "; ".join(ledger_value_problems),
        )
    )

    return VerificationReport(
        snapshot_id=snapshot.snapshot_id,
        as_of_date=snapshot.as_of_date,
        model_count=len(snapshot.models),
        digest=snapshot_digest(snapshot),
        checks=tuple(checks),
    )


def deployed_snapshot_id(payload: object) -> str | None:
    """The snapshot id a published latest.json payload reports, or None.

    Accepts the API envelope (``snapshot.snapshot_id``) and a bare
    snapshot object (``snapshot_id``). Anything else — a missing key, a
    non-string value, a non-object payload — yields None rather than an
    error: this reads data published by an older or newer site build,
    and a probe must not fail on a shape it does not recognize.
    """
    if not isinstance(payload, Mapping):
        return None
    block = payload.get("snapshot")
    if isinstance(block, Mapping):
        value = block.get("snapshot_id")
        if isinstance(value, str) and value:
            return value
    value = payload.get("snapshot_id")
    if isinstance(value, str) and value:
        return value
    return None


def deploy_reconciliation(committed_snapshot_id: str, deployed: str | None) -> str:
    """Classify the deployed site against the committed snapshot.

    Returns "current" when the site serves the committed snapshot,
    "stale" when it serves a different one (a Pages deploy is owed),
    and "unknown" when the deployed id could not be determined. Only
    "stale" calls for a dispatch: "unknown" must never trigger a deploy
    on a guess, and "current" needs none.
    """
    if deployed is None:
        return "unknown"
    if deployed == committed_snapshot_id:
        return "current"
    return "stale"


def fetch_deployed_snapshot_id(
    url: str = DEFAULT_LATEST_URL,
    *,
    transport: Transport | None = None,
    max_bytes: int = MAX_LATEST_BYTES,
    timeout_s: float = DEFAULT_TIMEOUT_S,
) -> str | None:
    """Read the live site's latest.json and return its snapshot id.

    Returns None on any fetch or parse failure. Reconciliation is a
    probe hosted inside another run; a site that cannot be read is
    "unknown", never a reason to fail the host run or to dispatch a
    deploy on a guess.
    """
    fetch = transport if transport is not None else default_transport
    try:
        raw = fetch(url, max_bytes=max_bytes, timeout_s=timeout_s)
        payload = _decode_json(raw, f"payload from {url}")
    except (CostLedgerError, OSError, ValueError):
        return None
    return deployed_snapshot_id(payload)


def _latest_timestamp(now: datetime) -> str:
    if not isinstance(now, datetime):
        raise SdkError(f"now must be a datetime, got {type(now).__name__}")
    if now.tzinfo is None:
        raise SdkError("now must be timezone-aware")
    return now.astimezone(UTC).replace(microsecond=0).strftime(
        "%Y-%m-%dT%H:%M:%SZ"
    )


def _snapshot_from_latest_payload(payload: object, url: str) -> DailySnapshot:
    """Accept the published latest.json envelope or a bare snapshot object."""
    return _snapshot_from_payload(payload, f"payload from {url}")


def _latest_record_to_entry(record: object, label: str) -> dict[str, Any]:
    if not isinstance(record, Mapping):
        raise SdkError(f"{label} has a non-object model record")
    pricing_obj = record.get("pricing")
    context_obj = record.get("context")
    if not isinstance(pricing_obj, Mapping) or not isinstance(context_obj, Mapping):
        raise SdkError(
            f"{label} model record {record.get('canonical_slug')!r} needs "
            "'pricing' and 'context' objects"
        )
    aliases = record.get("aliases")
    return {
        "canonical_slug": record.get("canonical_slug"),
        "display_name": record.get("display_name"),
        "provider": record.get("provider"),
        "source": record.get("source"),
        "input_cost_per_million_usd": pricing_obj.get("input_per_million_usd"),
        "output_cost_per_million_usd": pricing_obj.get("output_per_million_usd"),
        "cache_read_cost_per_million_usd": pricing_obj.get(
            "cache_read_per_million_usd"
        ),
        "max_input_tokens": context_obj.get("max_input_tokens"),
        "max_output_tokens": context_obj.get("max_output_tokens"),
        "aliases": list(aliases) if isinstance(aliases, list) else [],
    }


def default_transport(url: str, *, max_bytes: int, timeout_s: float) -> bytes:
    """Fetch the published snapshot with a byte cap and a timeout, no credentials."""
    return io_guard.fetch_bounded_bytes(url, max_bytes, timeout_s=timeout_s, headers={})


def _write_cache(
    target: Path, payload: Mapping[str, Any], url: str, fetched_at: str
) -> None:
    body = {
        "cache_version": CACHE_VERSION,
        "url": url,
        "fetched_at": fetched_at,
        "snapshot": dict(payload),
    }
    try:
        io_guard.atomic_write_bytes(target, canonical_dumpb(body))
    except OSError as exc:
        raise SdkError(f"cannot write sync cache at {target}: {exc}") from exc


def _read_cache(target: Path, url: str, net_error: str) -> SyncLatestResult:
    try:
        raw = io_guard.read_bounded_bytes(target, MAX_CACHE_BYTES)
    except FileNotFoundError as exc:
        raise SdkError(
            f"live sync failed ({net_error}) and no cache exists at {target}"
        ) from exc
    except (BoundedIOError, OSError) as exc:
        raise SdkError(
            f"live sync failed ({net_error}) and cache at {target} is unreadable: {exc}"
        ) from exc
    try:
        body = _decode_json(raw, f"cache at {target}")
        if not isinstance(body, Mapping):
            raise SdkError("cache body must be a JSON object")
        version = body.get("cache_version")
        if version != CACHE_VERSION:
            raise SdkError(f"cache version {version!r} is not {CACHE_VERSION}")
        cached_url = body.get("url")
        if cached_url != url:
            raise SdkError(f"cache holds {cached_url!r}, requested {url!r}")
        fetched_at = body.get("fetched_at")
        if not isinstance(fetched_at, str) or not fetched_at:
            raise SdkError("cache has no fetched_at stamp")
        snapshot = _snapshot_from_payload(body.get("snapshot"), f"cache at {target}")
    except (CostLedgerError, OSError, ValueError) as exc:
        raise SdkError(
            f"live sync failed ({net_error}) and cache at {target} is unusable: {exc}"
        ) from exc
    return SyncLatestResult(
        snapshot=snapshot,
        source="cache",
        fetched_at=fetched_at,
        cache_path=str(target),
        net_error=net_error,
    )


def sync_latest(
    *,
    now: datetime,
    url: str = DEFAULT_LATEST_URL,
    cache_path: str | Path | None = None,
    transport: Transport | None = None,
    max_bytes: int = MAX_LATEST_BYTES,
    timeout_s: float = DEFAULT_TIMEOUT_S,
) -> SyncLatestResult:
    """Fetch the latest published snapshot, falling back to the local cache.

    A network or payload failure is recorded in `net_error`; when no usable
    cache exists the failure is raised as SdkError with both causes named.
    """
    if not isinstance(url, str) or not url.startswith("https://"):
        raise SdkError(f"sync url must be an https URL, got {url!r}")
    if isinstance(max_bytes, bool) or not isinstance(max_bytes, int) or max_bytes < 1:
        raise SdkError(f"max_bytes must be a positive integer, got {max_bytes!r}")
    if not isinstance(timeout_s, (int, float)) or isinstance(timeout_s, bool):
        raise SdkError(f"timeout_s must be a number, got {timeout_s!r}")
    if float(timeout_s) <= 0.0 or not math.isfinite(float(timeout_s)):
        raise SdkError(f"timeout_s must be a positive finite number, got {timeout_s!r}")
    fetched_at = _latest_timestamp(now)

    target = Path(cache_path) if cache_path is not None else default_cache_path()
    fetch: Transport = transport if transport is not None else default_transport

    snapshot: DailySnapshot | None = None
    net_error: str | None = None
    try:
        raw = fetch(url, max_bytes=max_bytes, timeout_s=timeout_s)
        payload = _decode_json(raw, f"payload from {url}")
        snapshot = _snapshot_from_latest_payload(payload, url)
    except (CostLedgerError, OSError) as exc:
        net_error = f"{type(exc).__name__}: {exc}"

    if snapshot is not None:
        _write_cache(
            target, sources.snapshot_to_dict(snapshot), url=url, fetched_at=fetched_at
        )
        return SyncLatestResult(
            snapshot=snapshot,
            source="network",
            fetched_at=fetched_at,
            cache_path=str(target),
            net_error=None,
        )

    return _read_cache(target, url, net_error or "unknown failure")


__all__ = [
    "CACHE_VERSION",
    "DEFAULT_LATEST_URL",
    "DEFAULT_SITE_URL",
    "DEFAULT_TIMEOUT_S",
    "MAX_CACHE_BYTES",
    "MAX_LATEST_BYTES",
    "MAX_SEED_BYTES",
    "SEED_SNAPSHOT_ID",
    "CheckResult",
    "SyncLatestResult",
    "VerificationReport",
    "breakeven_report",
    "bundled_architecture",
    "cost_report",
    "default_architectures",
    "default_cache_path",
    "default_gpu_options",
    "default_site_config",
    "default_transport",
    "deploy_reconciliation",
    "deployed_snapshot_id",
    "fetch_deployed_snapshot_id",
    "find_model",
    "load_seed_snapshot",
    "load_snapshot_file",
    "price_status",
    "seed_snapshot_path",
    "snapshot_digest",
    "sync_latest",
    "verify_snapshot",
    "vram_report",
]
