"""Dual-source atomic sync.

The OpenRouter and LiteLLM feeds are parsed, merged with a fixed precedence,
quarantined against the last accepted snapshot, diffed, and only then written
as one atomic file. Precedence is deterministic and documented in
resolve_alias_collisions: LiteLLM wins every field it defines, OpenRouter fills
the gaps, and context windows merge to the larger known bound.

No wall clock is read here: the caller passes as_of_date and snapshot_id, and
the only write goes through atomic_write_bytes, so a rejected candidate never
replaces the accepted snapshot on disk.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

from .canonical import canonical_dumpb
from .diff_engine import LedgerDiff, diff_snapshots
from .errors import EntrySkipped, SchemaValidationError, SyncError
from .io_guard import atomic_write_bytes
from .models import DailySnapshot, ModelSpec
from .normalizer import (
    is_schema_documentation_entry,
    normalize_litellm_entry,
    normalize_openrouter_entry,
    resolve_alias_collisions,
)
from .quarantine import (
    QuarantineDecision,
    QuarantinePolicy,
    enforce_quarantine,
    evaluate_quarantine,
)

PRECEDENCE: tuple[str, ...] = ("litellm", "openrouter")
SOURCES: tuple[str, ...] = ("openrouter", "litellm")
_DATE_PATTERN = re.compile(r"^\d{4}-\d{2}-\d{2}$")


@dataclass(frozen=True)
class SkippedEntry:
    """One source record skipped during parsing, with the reason."""

    source: str
    identifier: str
    reason: str


@dataclass(frozen=True)
class SyncResult:
    """One accepted sync run."""

    snapshot: DailySnapshot
    decision: QuarantineDecision
    diff: LedgerDiff
    written_path: str | None
    skipped: tuple[SkippedEntry, ...] = ()


def _require_mapping(value: object, name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise SyncError(f"{name} must be a JSON object, got {type(value).__name__}")
    return value


def parse_openrouter_feed(
    payload: object, skipped: list[SkippedEntry] | None = None
) -> list[ModelSpec]:
    """Parse an OpenRouter /api/v1/models payload into normalized specs.

    Both the wrapped form {"data": [...]} and a bare list are accepted.
    Routing sentinel entries (negative prices) are skipped; when ``skipped``
    is given, each skip is recorded there with its reason.
    """
    if isinstance(payload, Mapping):
        if "data" not in payload:
            raise SyncError("openrouter payload has no 'data' list")
        entries = payload["data"]
    elif isinstance(payload, Sequence) and not isinstance(payload, (str, bytes)):
        entries = payload
    else:
        raise SyncError(
            "openrouter payload must be an object with 'data' or a list, got "
            f"{type(payload).__name__}"
        )
    if not isinstance(entries, Sequence) or isinstance(entries, (str, bytes)):
        raise SyncError(
            f"openrouter 'data' must be a list, got {type(entries).__name__}"
        )
    specs: list[ModelSpec] = []
    for index, entry in enumerate(entries):
        if not isinstance(entry, dict):
            raise SyncError(
                f"openrouter entry {index} must be an object, "
                f"got {type(entry).__name__}"
            )
        try:
            specs.append(normalize_openrouter_entry(entry))
        except EntrySkipped as exc:
            if skipped is not None:
                identifier = entry.get("id")
                skipped.append(
                    SkippedEntry(
                        source="openrouter",
                        identifier=identifier if isinstance(identifier, str) else f"#{index}",
                        reason=str(exc),
                    )
                )
        except SchemaValidationError as exc:
            raise SyncError(f"openrouter entry {index}: {exc}") from exc
    return specs


def parse_litellm_feed(
    payload: object, skipped: list[SkippedEntry] | None = None
) -> list[ModelSpec]:
    """Parse a LiteLLM model_prices_and_context_window.json payload into specs.

    Schema documentation entries (the `sample_spec` template and its kin) are
    skipped; when ``skipped`` is given, each skip is recorded with its reason.
    """
    mapping = _require_mapping(payload, "litellm payload")
    specs: list[ModelSpec] = []
    for identifier, entry in mapping.items():
        if not isinstance(identifier, str) or not identifier:
            raise SyncError(f"litellm key must be a non-empty string, got {identifier!r}")
        if not isinstance(entry, dict):
            raise SyncError(
                f"litellm entry {identifier!r} must be an object, "
                f"got {type(entry).__name__}"
            )
        if is_schema_documentation_entry(identifier, entry):
            if skipped is not None:
                skipped.append(
                    SkippedEntry(
                        source="litellm",
                        identifier=identifier,
                        reason="schema documentation entry, not a model record",
                    )
                )
            continue
        try:
            specs.append(normalize_litellm_entry(identifier, entry))
        except SchemaValidationError as exc:
            raise SyncError(f"litellm entry {identifier!r}: {exc}") from exc
    return specs


def merge_sources(
    openrouter: Sequence[ModelSpec],
    litellm: Sequence[ModelSpec],
) -> list[ModelSpec]:
    """Merge the two source lists using the fixed precedence order.

    LiteLLM wins each field it defines, OpenRouter fills the gaps, aliases
    union, and the result is sorted by canonical slug.
    """
    for name, specs in (("openrouter", openrouter), ("litellm", litellm)):
        for spec in specs:
            if not isinstance(spec, ModelSpec):
                raise SyncError(
                    f"{name} list holds a non-ModelSpec: {type(spec).__name__}"
                )
    return resolve_alias_collisions([*litellm, *openrouter])


def _validate_as_of_date(value: object) -> str:
    if not isinstance(value, str) or not _DATE_PATTERN.match(value):
        raise SyncError(f"as_of_date must be YYYY-MM-DD, got {value!r}")
    try:
        date.fromisoformat(value)
    except ValueError as exc:
        raise SyncError(f"as_of_date is not a calendar date: {value!r}") from exc
    return value


def build_snapshot(
    openrouter_payload: object,
    litellm_payload: object,
    *,
    as_of_date: str,
    snapshot_id: str,
) -> DailySnapshot:
    """Parse both feeds, merge them, and freeze the result as one snapshot."""
    snapshot, _skipped = _build_snapshot(
        openrouter_payload,
        litellm_payload,
        as_of_date=as_of_date,
        snapshot_id=snapshot_id,
    )
    return snapshot


def _build_snapshot(
    openrouter_payload: object,
    litellm_payload: object,
    *,
    as_of_date: str,
    snapshot_id: str,
) -> tuple[DailySnapshot, tuple[SkippedEntry, ...]]:
    _validate_as_of_date(as_of_date)
    if not isinstance(snapshot_id, str) or not snapshot_id:
        raise SyncError(f"snapshot_id must be a non-empty string, got {snapshot_id!r}")
    skipped: list[SkippedEntry] = []
    merged = merge_sources(
        parse_openrouter_feed(openrouter_payload, skipped),
        parse_litellm_feed(litellm_payload, skipped),
    )
    if not merged:
        raise SyncError("merged feed is empty; refusing to build a snapshot")
    snapshot = DailySnapshot(
        as_of_date=as_of_date,
        snapshot_id=snapshot_id,
        models=tuple(merged),
    )
    return snapshot, tuple(skipped)


def snapshot_to_dict(snapshot: DailySnapshot) -> dict[str, Any]:
    """Serialize a snapshot to a JSON-ready dict in a fixed field order."""
    if not isinstance(snapshot, DailySnapshot):
        raise SyncError(f"snapshot must be a DailySnapshot, got {type(snapshot).__name__}")
    models: list[dict[str, Any]] = []
    for spec in sorted(snapshot.models, key=lambda item: item.canonical_slug):
        models.append(
            {
                "canonical_slug": spec.canonical_slug,
                "display_name": spec.display_name,
                "provider": spec.provider,
                "source": spec.source,
                "input_cost_per_million_usd": spec.input_cost_per_million_usd,
                "output_cost_per_million_usd": spec.output_cost_per_million_usd,
                "cache_read_cost_per_million_usd": (
                    spec.cache_read_cost_per_million_usd
                ),
                "max_input_tokens": spec.max_input_tokens,
                "max_output_tokens": spec.max_output_tokens,
                "aliases": list(spec.aliases),
            }
        )
    return {
        "as_of_date": snapshot.as_of_date,
        "snapshot_id": snapshot.snapshot_id,
        "models": models,
    }


def _optional_price(entry: Mapping[str, Any], field: str, slug: str) -> float | None:
    value = entry.get(field)
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise SyncError(f"model {slug!r} field {field} is not numeric: {value!r}")
    number = float(value)
    if not math.isfinite(number) or number < 0:
        raise SyncError(
            f"model {slug!r} field {field} is not a finite non-negative number: "
            f"{value!r}"
        )
    return number


def _optional_int(entry: Mapping[str, Any], field: str, slug: str) -> int | None:
    value = entry.get(field)
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise SyncError(
            f"model {slug!r} field {field} is not a non-negative integer: {value!r}"
        )
    return value


def _required_str(entry: Mapping[str, Any], field: str, slug: str) -> str:
    value = entry.get(field)
    if not isinstance(value, str) or not value:
        raise SyncError(f"model {slug!r} field {field} must be a non-empty string")
    return value


def snapshot_from_dict(payload: object) -> DailySnapshot:
    """Read a snapshot written by snapshot_to_dict, rejecting malformed input."""
    mapping = _require_mapping(payload, "snapshot payload")
    as_of_date = _validate_as_of_date(mapping.get("as_of_date"))
    snapshot_id = mapping.get("snapshot_id")
    if not isinstance(snapshot_id, str) or not snapshot_id:
        raise SyncError(f"snapshot_id must be a non-empty string, got {snapshot_id!r}")
    entries = mapping.get("models")
    if not isinstance(entries, list):
        raise SyncError(f"models must be a list, got {type(entries).__name__}")
    specs: list[ModelSpec] = []
    for index, entry in enumerate(entries):
        if not isinstance(entry, Mapping):
            raise SyncError(
                f"models[{index}] must be an object, got {type(entry).__name__}"
            )
        slug = entry.get("canonical_slug")
        if not isinstance(slug, str) or not slug:
            raise SyncError(f"models[{index}] has no canonical_slug")
        source = entry.get("source")
        if source not in SOURCES:
            raise SyncError(f"model {slug!r} has unknown source {source!r}")
        aliases = entry.get("aliases")
        if not isinstance(aliases, list) or not all(
            isinstance(alias, str) for alias in aliases
        ):
            raise SyncError(f"model {slug!r} aliases must be a list of strings")
        specs.append(
            ModelSpec(
                canonical_slug=slug,
                display_name=_required_str(entry, "display_name", slug),
                provider=_required_str(entry, "provider", slug),
                source=source,
                input_cost_per_million_usd=_optional_price(
                    entry, "input_cost_per_million_usd", slug
                ),
                output_cost_per_million_usd=_optional_price(
                    entry, "output_cost_per_million_usd", slug
                ),
                cache_read_cost_per_million_usd=_optional_price(
                    entry, "cache_read_cost_per_million_usd", slug
                ),
                max_input_tokens=_optional_int(entry, "max_input_tokens", slug),
                max_output_tokens=_optional_int(entry, "max_output_tokens", slug),
                aliases=tuple(dict.fromkeys(aliases)),
            )
        )
    merged = resolve_alias_collisions(specs)
    if len(merged) != len(specs):
        raise SyncError("snapshot payload repeats a canonical slug")
    return DailySnapshot(
        as_of_date=as_of_date,
        snapshot_id=snapshot_id,
        models=tuple(merged),
    )


def sync_sources(
    previous: DailySnapshot | None,
    openrouter_payload: object,
    litellm_payload: object,
    *,
    as_of_date: str,
    snapshot_id: str,
    output_path: str | Path | None = None,
    force_override: bool = False,
    policy: QuarantinePolicy | None = None,
) -> SyncResult:
    """Run one dual-source sync.

    The candidate is built, diffed against the previous snapshot, evaluated by
    the quarantine and only written when it is allowed. A blocked run raises
    QuarantineTrippedError and leaves output_path untouched.
    """
    if previous is not None and not isinstance(previous, DailySnapshot):
        raise SyncError(f"previous must be a DailySnapshot, got {type(previous).__name__}")
    candidate, skipped = _build_snapshot(
        openrouter_payload,
        litellm_payload,
        as_of_date=as_of_date,
        snapshot_id=snapshot_id,
    )
    decision = evaluate_quarantine(
        previous,
        candidate,
        policy=policy,
        force_override=force_override,
    )
    enforce_quarantine(decision)
    diff = diff_snapshots(previous, candidate)
    written_path: str | None = None
    if output_path is not None:
        data = canonical_dumpb(snapshot_to_dict(candidate))
        atomic_write_bytes(output_path, data)
        written_path = str(output_path)
    return SyncResult(
        snapshot=candidate,
        decision=decision,
        diff=diff,
        written_path=written_path,
        skipped=skipped,
    )


__all__ = [
    "PRECEDENCE",
    "SOURCES",
    "SkippedEntry",
    "SyncResult",
    "build_snapshot",
    "merge_sources",
    "parse_litellm_feed",
    "parse_openrouter_feed",
    "snapshot_from_dict",
    "snapshot_to_dict",
    "sync_sources",
]
