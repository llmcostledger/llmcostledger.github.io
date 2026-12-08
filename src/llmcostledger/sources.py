"""Dual-source atomic sync.

The OpenRouter and LiteLLM feeds are parsed, merged with a fixed precedence,
quarantined against the last accepted snapshot, diffed, and only then written
as one atomic file. Precedence is deterministic and documented in
resolve_alias_collisions: LiteLLM wins every field it defines, OpenRouter fills
the gaps, and context windows merge to the larger known bound.

Quarantine has two levels. A systemic trip (model count collapse, median
price jump, price anomalies too widespread to isolate) blocks the run and
nothing is written. Isolated per-model anomalies do not block: the accepted
snapshot keeps the model's last accepted record, and a quarantine entry in
the snapshot records the held-back candidate value with its provenance. An
isolated anomaly is accepted in the same run only when the other source
independently reports the same price for that model and field
(corroborated), or when a scoped override names the model; anything else
stays quarantined and is re-evaluated against the same accepted baseline on
the next run. Corroborated and overridden acceptances are persisted in the
snapshot's acceptance record, with the override reason, so they stay
auditable after the run.

SyncResult.changed is the publication decision: it is true when the model
diff is non-empty OR the persisted quarantine ledger changed (a model was
held, a held candidate value moved, or a hold resolved), even when every
accepted price is identical. Ledger comparison ignores last_snapshot_id,
which is informational only: a model that stays held at the same candidate
value does not force a commit every day. Any run that produces acceptance
entries also produces a non-empty diff (an accepted anomaly is a price
change), so the acceptance record needs no comparison of its own; it rides
along with the commit its run already triggers.

No wall clock is read here: the caller passes as_of_date and snapshot_id, and
the only write goes through atomic_write_bytes, so a rejected candidate never
replaces the accepted snapshot on disk.
"""

from __future__ import annotations

import math
import re
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

from .canonical import canonical_dumpb
from .diff_engine import LedgerDiff, diff_snapshots
from .errors import EntrySkipped, SchemaValidationError, SyncError
from .io_guard import atomic_write_bytes
from .models import DailySnapshot, ModelSpec, QuarantineEntry
from .normalizer import (
    is_schema_documentation_entry,
    normalize_litellm_entry,
    normalize_openrouter_entry,
    resolve_alias_collisions,
)
from .quarantine import (
    ModelAnomaly,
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
    quarantine: tuple[QuarantineEntry, ...] = ()
    changed: bool = False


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


def _parse_feeds(
    openrouter_payload: object,
    litellm_payload: object,
) -> tuple[list[ModelSpec], list[ModelSpec], tuple[SkippedEntry, ...]]:
    """Parse both feeds, keeping the per-source spec lists separate.

    The separate lists matter beyond the merge: quarantine verification
    compares the two sources against each other, which the merged record
    alone cannot do.
    """
    skipped: list[SkippedEntry] = []
    openrouter_specs = parse_openrouter_feed(openrouter_payload, skipped)
    litellm_specs = parse_litellm_feed(litellm_payload, skipped)
    return openrouter_specs, litellm_specs, tuple(skipped)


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
    openrouter_specs, litellm_specs, skipped = _parse_feeds(
        openrouter_payload, litellm_payload
    )
    merged = merge_sources(openrouter_specs, litellm_specs)
    if not merged:
        raise SyncError("merged feed is empty; refusing to build a snapshot")
    snapshot = DailySnapshot(
        as_of_date=as_of_date,
        snapshot_id=snapshot_id,
        models=tuple(merged),
    )
    return snapshot, skipped


def _entry_to_dict(entry: QuarantineEntry) -> dict[str, Any]:
    """Serialize one quarantine or acceptance entry in a fixed field order."""
    payload: dict[str, Any] = {
        "canonical_slug": entry.canonical_slug,
        "field": entry.field,
        "previous_value": entry.previous_value,
        "candidate_value": entry.candidate_value,
        "change_ratio": entry.change_ratio,
        "source": entry.source,
        "reason": entry.reason,
        "status": entry.status,
        "first_snapshot_id": entry.first_snapshot_id,
        "last_snapshot_id": entry.last_snapshot_id,
    }
    if entry.override_reason is not None:
        payload["override_reason"] = entry.override_reason
    return payload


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
    payload: dict[str, Any] = {
        "as_of_date": snapshot.as_of_date,
        "snapshot_id": snapshot.snapshot_id,
        "models": models,
    }
    if snapshot.quarantine:
        # The quarantine ledger is written only when it is non-empty, so a
        # snapshot with no held-back prices serializes exactly as before.
        payload["quarantine"] = [
            _entry_to_dict(entry)
            for entry in sorted(
                snapshot.quarantine,
                key=lambda item: (item.canonical_slug, item.field),
            )
        ]
    if snapshot.acceptance:
        # The acceptance record is written only when the run that produced
        # this snapshot corroborated or overrode at least one anomaly.
        payload["acceptance"] = [
            _entry_to_dict(entry)
            for entry in sorted(
                snapshot.acceptance,
                key=lambda item: (item.canonical_slug, item.field),
            )
        ]
    return payload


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


_QUARANTINE_STATUSES = ("quarantined",)
_ACCEPTANCE_STATUSES = ("corroborated", "overridden")
# Snapshots written by the first reliability patch called a corroborated
# acceptance "verified"; accept the old word on read and normalize it.
_STATUS_ALIASES = {"verified": "corroborated"}


def _optional_ratio(entry: Mapping[str, Any], field: str, slug: str) -> float | None:
    value = entry.get(field)
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise SyncError(f"quarantine entry {slug!r} field {field} is not numeric: {value!r}")
    number = float(value)
    if not math.isfinite(number):
        raise SyncError(
            f"quarantine entry {slug!r} field {field} is not finite: {value!r}"
        )
    return number


def _entries_from_payload(
    mapping: Mapping[str, Any],
    key: str,
    statuses: tuple[str, ...],
) -> tuple[QuarantineEntry, ...]:
    """Read one entry list (quarantine ledger or acceptance record)."""
    raw = mapping.get(key)
    if raw is None:
        return ()
    if not isinstance(raw, list):
        raise SyncError(f"{key} must be a list, got {type(raw).__name__}")
    entries: list[QuarantineEntry] = []
    seen: set[tuple[str, str]] = set()
    for index, item in enumerate(raw):
        if not isinstance(item, Mapping):
            raise SyncError(
                f"{key}[{index}] must be an object, got {type(item).__name__}"
            )
        slug = item.get("canonical_slug")
        if not isinstance(slug, str) or not slug:
            raise SyncError(f"{key}[{index}] has no canonical_slug")
        field_name = item.get("field")
        if field_name not in (
            "input_cost_per_million_usd",
            "output_cost_per_million_usd",
            "cache_read_cost_per_million_usd",
        ):
            raise SyncError(
                f"{key} entry {slug!r} has unknown field {field_name!r}"
            )
        if (slug, field_name) in seen:
            raise SyncError(
                f"{key} repeats model {slug!r} field {field_name!r}"
            )
        seen.add((slug, field_name))
        source = item.get("source")
        if source not in SOURCES:
            raise SyncError(f"{key} entry {slug!r} has unknown source {source!r}")
        status = item.get("status")
        if isinstance(status, str):
            status = _STATUS_ALIASES.get(status, status)
        if status not in statuses:
            raise SyncError(
                f"{key} entry {slug!r} has unknown status {status!r}"
            )
        reason = item.get("reason")
        if not isinstance(reason, str) or not reason:
            raise SyncError(f"{key} entry {slug!r} reason must be a non-empty string")
        override_reason = item.get("override_reason")
        if override_reason is not None and (
            not isinstance(override_reason, str) or not override_reason.strip()
        ):
            raise SyncError(
                f"{key} entry {slug!r} override_reason must be a non-empty "
                "string when present"
            )
        if status == "overridden" and not override_reason:
            raise SyncError(
                f"{key} entry {slug!r} is overridden without an "
                "override_reason; the acceptance would not be auditable"
            )
        entries.append(
            QuarantineEntry(
                canonical_slug=slug,
                field=field_name,
                previous_value=_optional_price(item, "previous_value", slug),
                candidate_value=_optional_price(item, "candidate_value", slug),
                change_ratio=_optional_ratio(item, "change_ratio", slug),
                source=source,
                reason=reason,
                status=status,
                first_snapshot_id=_required_str(item, "first_snapshot_id", slug),
                last_snapshot_id=_required_str(item, "last_snapshot_id", slug),
                override_reason=override_reason,
            )
        )
    entries.sort(key=lambda entry: (entry.canonical_slug, entry.field))
    return tuple(entries)


def _quarantine_from_payload(
    mapping: Mapping[str, Any],
) -> tuple[QuarantineEntry, ...]:
    """Read the optional quarantine ledger written by snapshot_to_dict."""
    return _entries_from_payload(mapping, "quarantine", _QUARANTINE_STATUSES)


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
        quarantine=_quarantine_from_payload(mapping),
        acceptance=_entries_from_payload(mapping, "acceptance", _ACCEPTANCE_STATUSES),
    )


def _source_index(specs: Sequence[ModelSpec]) -> dict[str, ModelSpec]:
    """Collapse one feed's specs by canonical slug, as the merge would."""
    return {spec.canonical_slug: spec for spec in resolve_alias_collisions(list(specs))}


def _corroborated(
    anomaly: ModelAnomaly,
    openrouter_index: dict[str, ModelSpec],
    litellm_index: dict[str, ModelSpec],
    policy: QuarantinePolicy,
) -> bool:
    """True when both feeds independently report the candidate value.

    The two feeds price different services (provider list prices versus a
    router's prices), so presence in the second feed proves nothing by
    itself. Corroboration requires both feeds to carry the model and to
    agree with the candidate value for the anomalous field within the
    policy tolerance; a removed price is corroborated only when both feeds
    dropped the price too.
    """
    candidate_value = anomaly.candidate_value
    for index in (openrouter_index, litellm_index):
        spec = index.get(anomaly.canonical_slug)
        if spec is None:
            return False
        value = getattr(spec, anomaly.field)
        if candidate_value is None:
            if value is not None:
                return False
            continue
        if value is None:
            return False
        if candidate_value == 0:
            if value != 0:
                return False
            continue
        if abs(value - candidate_value) / candidate_value > policy.verify_tolerance_ratio:
            return False
    return True


def _entry_from_anomaly(
    anomaly: ModelAnomaly,
    status: str,
    first_snapshot_id: str,
    last_snapshot_id: str,
    override_reason: str | None = None,
) -> QuarantineEntry:
    return QuarantineEntry(
        canonical_slug=anomaly.canonical_slug,
        field=anomaly.field,
        previous_value=anomaly.previous_value,
        candidate_value=anomaly.candidate_value,
        change_ratio=anomaly.change_ratio,
        source=anomaly.source,
        reason=anomaly.reason,
        status=status,
        first_snapshot_id=first_snapshot_id,
        last_snapshot_id=last_snapshot_id,
        override_reason=override_reason,
    )


def _with_acceptance(
    snapshot: DailySnapshot,
    run_entries: list[QuarantineEntry],
) -> DailySnapshot:
    """Attach this run's corroborated/overridden entries to a snapshot."""
    acceptance = tuple(
        sorted(
            (
                entry
                for entry in run_entries
                if entry.status in _ACCEPTANCE_STATUSES
            ),
            key=lambda entry: (entry.canonical_slug, entry.field),
        )
    )
    if not acceptance:
        return snapshot
    return DailySnapshot(
        as_of_date=snapshot.as_of_date,
        snapshot_id=snapshot.snapshot_id,
        models=snapshot.models,
        quarantine=snapshot.quarantine,
        acceptance=acceptance,
    )


def _apply_quarantine(
    previous: DailySnapshot,
    candidate: DailySnapshot,
    decision: QuarantineDecision,
    openrouter_specs: Sequence[ModelSpec],
    litellm_specs: Sequence[ModelSpec],
    policy: QuarantinePolicy | None,
    override_reason: str | None = None,
) -> tuple[DailySnapshot, tuple[QuarantineEntry, ...]]:
    """Build the accepted snapshot from an allowed decision.

    Isolated anomalies are corroborated against the second source where
    possible; a model is held back when any of its anomalous fields stays
    uncorroborated, and its last accepted record is kept whole. Held-back
    entries persist in the accepted snapshot's quarantine ledger, carrying
    the first snapshot id that quarantined them; corroborated and
    overridden entries persist in its acceptance record.
    """
    if policy is None:
        policy = QuarantinePolicy()
    run_entries: list[QuarantineEntry] = []
    for anomaly in decision.overridden:
        run_entries.append(
            _entry_from_anomaly(
                anomaly,
                "overridden",
                candidate.snapshot_id,
                candidate.snapshot_id,
                override_reason=override_reason,
            )
        )
    if not decision.isolated:
        run_entries.sort(key=lambda entry: (entry.canonical_slug, entry.field))
        return _with_acceptance(candidate, run_entries), tuple(run_entries)

    openrouter_index = _source_index(openrouter_specs)
    litellm_index = _source_index(litellm_specs)
    by_slug: dict[str, list[ModelAnomaly]] = {}
    for anomaly in decision.isolated:
        by_slug.setdefault(anomaly.canonical_slug, []).append(anomaly)

    held: dict[str, list[ModelAnomaly]] = {}
    for slug in sorted(by_slug):
        slug_anomalies = by_slug[slug]
        if all(
            _corroborated(anomaly, openrouter_index, litellm_index, policy)
            for anomaly in slug_anomalies
        ):
            for anomaly in slug_anomalies:
                run_entries.append(
                    _entry_from_anomaly(
                        anomaly,
                        "corroborated",
                        candidate.snapshot_id,
                        candidate.snapshot_id,
                    )
                )
        else:
            held[slug] = slug_anomalies

    if not held:
        run_entries.sort(key=lambda entry: (entry.canonical_slug, entry.field))
        return _with_acceptance(candidate, run_entries), tuple(run_entries)

    previous_models = {spec.canonical_slug: spec for spec in previous.models}
    previous_entries = {
        (entry.canonical_slug, entry.field): entry for entry in previous.quarantine
    }
    accepted_models: list[ModelSpec] = []
    for spec in candidate.models:
        if spec.canonical_slug in held:
            accepted_models.append(previous_models[spec.canonical_slug])
        else:
            accepted_models.append(spec)
    persisted: list[QuarantineEntry] = []
    for slug in sorted(held):
        for anomaly in held[slug]:
            prior = previous_entries.get((slug, anomaly.field))
            first_id = prior.first_snapshot_id if prior is not None else candidate.snapshot_id
            entry = _entry_from_anomaly(
                anomaly, "quarantined", first_id, candidate.snapshot_id
            )
            persisted.append(entry)
            run_entries.append(entry)
    persisted.sort(key=lambda entry: (entry.canonical_slug, entry.field))
    accepted = DailySnapshot(
        as_of_date=candidate.as_of_date,
        snapshot_id=candidate.snapshot_id,
        models=tuple(accepted_models),
        quarantine=tuple(persisted),
    )
    accepted = _with_acceptance(accepted, run_entries)
    run_entries.sort(key=lambda entry: (entry.canonical_slug, entry.field))
    return accepted, tuple(run_entries)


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
    override_models: Collection[str] = (),
    override_reason: str | None = None,
) -> SyncResult:
    """Run one dual-source sync.

    The candidate is built, evaluated by the quarantine, and only written
    when it is allowed. A systemic trip raises QuarantineTrippedError and
    leaves output_path untouched. Isolated anomalies are held back or
    corroborated as described in _apply_quarantine, and the diff and the
    write cover the accepted snapshot, never the raw candidate.
    """
    if previous is not None and not isinstance(previous, DailySnapshot):
        raise SyncError(f"previous must be a DailySnapshot, got {type(previous).__name__}")
    _validate_as_of_date(as_of_date)
    if not isinstance(snapshot_id, str) or not snapshot_id:
        raise SyncError(f"snapshot_id must be a non-empty string, got {snapshot_id!r}")
    openrouter_specs, litellm_specs, skipped = _parse_feeds(
        openrouter_payload, litellm_payload
    )
    if previous is not None:
        # A feed that parses to zero records while its source supplied
        # models to the baseline is a source outage or a broken payload,
        # never a legitimate catalog state: both production feeds carry
        # hundreds to thousands of records. Fail closed instead of
        # publishing a catalog silently missing that source's models. A
        # source absent from the baseline (a first run, or a single-feed
        # library call) is not guarded: there is nothing of that source
        # to lose. The per-source supply signal in the quarantine covers
        # partial losses.
        previous_sources = {spec.source for spec in previous.models}
        if not openrouter_specs and "openrouter" in previous_sources:
            raise SyncError(
                "openrouter feed produced no model records; refusing to "
                "sync against an established baseline without a source"
            )
        if not litellm_specs and "litellm" in previous_sources:
            raise SyncError(
                "litellm feed produced no model records; refusing to "
                "sync against an established baseline without a source"
            )
    merged = merge_sources(openrouter_specs, litellm_specs)
    if not merged:
        raise SyncError("merged feed is empty; refusing to build a snapshot")
    candidate = DailySnapshot(
        as_of_date=as_of_date,
        snapshot_id=snapshot_id,
        models=tuple(merged),
    )
    decision = evaluate_quarantine(
        previous,
        candidate,
        policy=policy,
        force_override=force_override,
        override_models=override_models,
        override_reason=override_reason,
    )
    enforce_quarantine(decision)
    if previous is None:
        accepted = candidate
        run_entries: tuple[QuarantineEntry, ...] = ()
    else:
        accepted, run_entries = _apply_quarantine(
            previous,
            candidate,
            decision,
            openrouter_specs,
            litellm_specs,
            policy,
            override_reason=override_reason,
        )
    diff = diff_snapshots(previous, accepted)
    changed = (
        previous is None
        or not diff.is_empty
        or _ledger_key(previous.quarantine) != _ledger_key(accepted.quarantine)
    )
    written_path: str | None = None
    if output_path is not None:
        data = canonical_dumpb(snapshot_to_dict(accepted))
        atomic_write_bytes(output_path, data)
        written_path = str(output_path)
    return SyncResult(
        snapshot=accepted,
        decision=decision,
        diff=diff,
        written_path=written_path,
        skipped=skipped,
        quarantine=run_entries,
        changed=changed,
    )


def _ledger_key(
    entries: tuple[QuarantineEntry, ...],
) -> tuple[tuple[object, ...], ...]:
    """The publication-relevant identity of a quarantine ledger.

    last_snapshot_id is excluded on purpose: it advances on every run that
    re-confirms a hold, and a model that stays held at the same candidate
    value must not force a commit every day. Every other field (including
    first_snapshot_id, the held candidate value and the status) is part of
    the published state, so a change to any of them is a change worth
    committing.
    """
    return tuple(
        (
            entry.canonical_slug,
            entry.field,
            entry.previous_value,
            entry.candidate_value,
            entry.change_ratio,
            entry.source,
            entry.reason,
            entry.status,
            entry.first_snapshot_id,
            entry.override_reason,
        )
        for entry in entries
    )


SYNC_OUTCOMES = ("changed", "quarantine_changed", "unchanged")


def sync_outcome(previous: DailySnapshot | None, result: SyncResult) -> str:
    """Classify one accepted run for the sync status record.

    "changed" when model data moved, "quarantine_changed" when only the
    quarantine ledger moved (a hold appeared, moved or resolved) and
    "unchanged" when the run confirmed the published state exactly. A
    blocked or failed run never reaches this function: it produces no
    record, so the last success stays the last record.
    """
    if previous is None or not result.diff.is_empty:
        return "changed"
    if result.changed:
        return "quarantine_changed"
    return "unchanged"


def build_sync_status(
    *,
    as_of_date: str,
    live_snapshot_id: str,
    outcome: str,
    quarantine: tuple[QuarantineEntry, ...],
) -> dict[str, Any]:
    """Build the deterministic sync status record for one successful run.

    The record names the last successful run date, the snapshot that is
    live after the run, and the run outcome, so a reader can tell a
    successful unchanged-data run (fresh date, outcome "unchanged") from a
    missed or failed run (stale date) without any new schedule. The record
    is date-grained on purpose: a second run on the same day with the same
    outcome produces the identical record, so committing it again would be
    churn and callers compare before writing.
    """
    _validate_as_of_date(as_of_date)
    if not isinstance(live_snapshot_id, str) or not live_snapshot_id:
        raise SyncError(
            f"live_snapshot_id must be a non-empty string, got {live_snapshot_id!r}"
        )
    if outcome not in SYNC_OUTCOMES:
        raise SyncError(
            f"outcome must be one of {SYNC_OUTCOMES}, got {outcome!r}"
        )
    held = [entry for entry in quarantine if entry.status == "quarantined"]
    return {
        "last_success_date": as_of_date,
        "live_snapshot_id": live_snapshot_id,
        "outcome": outcome,
        "quarantined_models": sorted({entry.canonical_slug for entry in held}),
        "quarantined_field_count": len(held),
    }


__all__ = [
    "PRECEDENCE",
    "SOURCES",
    "SYNC_OUTCOMES",
    "SkippedEntry",
    "SyncResult",
    "build_snapshot",
    "build_sync_status",
    "merge_sources",
    "parse_litellm_feed",
    "parse_openrouter_feed",
    "snapshot_from_dict",
    "snapshot_to_dict",
    "sync_outcome",
    "sync_sources",
]
