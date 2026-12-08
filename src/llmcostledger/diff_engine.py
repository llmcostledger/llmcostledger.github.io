"""Snapshot diffing and changelog rendering.

A diff compares two DailySnapshot values and reports three families of
change: price movements (drop or hike) on the per-million input, output and
cache-read prices; context-window changes on max_input_tokens and
max_output_tokens; and structural presence changes, where a model that
disappeared is a deprecation and a model that appeared is an addition.

Every comparison is order-independent: the output is sorted by canonical slug,
then by field name, so two runs over the same data produce identical tuples.
A price that appears or disappears (one side is None) is a price change too:
it is recorded with ``change_ratio`` None, because no relative change exists
for a transition to or from an undeclared price. Percentages are the signed
relative change (new - old) / old, so -0.4 is a 40 percent drop and 0.2 is a
20 percent hike.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from .errors import DiffError
from .models import DailySnapshot, ModelSpec, PriceChange

ChangeType = Literal[
    "price_drop", "price_hike", "context_change", "deprecation", "addition"
]

PRICE_FIELDS: tuple[str, ...] = (
    "input_cost_per_million_usd",
    "output_cost_per_million_usd",
    "cache_read_cost_per_million_usd",
)
CONTEXT_FIELDS: tuple[str, ...] = ("max_input_tokens", "max_output_tokens")

_ROUND_DIGITS = 6


@dataclass(frozen=True)
class ChangeEntry:
    """A non-price change between two snapshots."""

    change_type: ChangeType
    canonical_slug: str
    field: str | None
    old_value: float | int | None
    new_value: float | int | None


@dataclass(frozen=True)
class LedgerDiff:
    """Everything that changed between two snapshots, deterministically ordered."""

    previous_snapshot_id: str | None
    current_snapshot_id: str
    price_changes: tuple[PriceChange, ...]
    structural_changes: tuple[ChangeEntry, ...]

    @property
    def is_empty(self) -> bool:
        """True when the two snapshots are identical in every tracked field."""
        return not self.price_changes and not self.structural_changes


def _require_snapshot(value: object, name: str) -> DailySnapshot:
    if not isinstance(value, DailySnapshot):
        raise DiffError(
            f"{name} must be a DailySnapshot, got {type(value).__name__}"
        )
    return value


def _index_models(snapshot: DailySnapshot, name: str) -> dict[str, ModelSpec]:
    indexed: dict[str, ModelSpec] = {}
    for spec in snapshot.models:
        if spec.canonical_slug in indexed:
            raise DiffError(
                f"snapshot {snapshot.snapshot_id} ({name}) repeats model "
                f"{spec.canonical_slug!r}"
            )
        indexed[spec.canonical_slug] = spec
    return indexed


def _field_value(spec: ModelSpec, field: str) -> float | int | None:
    value = getattr(spec, field)
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise DiffError(
            f"model {spec.canonical_slug!r} field {field} is not numeric: {value!r}"
        )
    return value


def _relative_change(old: float, new: float) -> float:
    if old <= 0:
        raise DiffError(f"relative change needs a positive old value, got {old!r}")
    return round((new - old) / old, _ROUND_DIGITS)


def diff_snapshots(
    previous: DailySnapshot | None,
    current: DailySnapshot,
) -> LedgerDiff:
    """Compare two snapshots; a None previous means there is nothing to compare.

    The first snapshot of a series therefore yields an empty diff, not one
    addition entry per model.
    """
    current = _require_snapshot(current, "current")
    if previous is None:
        return LedgerDiff(
            previous_snapshot_id=None,
            current_snapshot_id=current.snapshot_id,
            price_changes=(),
            structural_changes=(),
        )
    previous = _require_snapshot(previous, "previous")
    old_models = _index_models(previous, "previous")
    new_models = _index_models(current, "current")

    price_changes: list[PriceChange] = []
    structural: list[ChangeEntry] = []
    common = sorted(set(old_models) & set(new_models))

    for slug in common:
        old_spec = old_models[slug]
        new_spec = new_models[slug]
        for field in PRICE_FIELDS:
            old_value = _field_value(old_spec, field)
            new_value = _field_value(new_spec, field)
            if old_value == new_value:
                continue
            if old_value is None or new_value is None:
                # A price appearing or disappearing is a genuine change, but
                # it has no relative change: record it with a None ratio
                # instead of dropping it (or dividing by None).
                price_changes.append(
                    PriceChange(
                        canonical_slug=slug,
                        field=field,
                        old_value=(
                            None if old_value is None else float(old_value)
                        ),
                        new_value=(
                            None if new_value is None else float(new_value)
                        ),
                        change_ratio=None,
                    )
                )
                continue
            if float(old_value) == 0.0:
                # A price leaving a free-tier baseline of zero also has no
                # relative change; record it with a None ratio rather than
                # dividing by zero.
                price_changes.append(
                    PriceChange(
                        canonical_slug=slug,
                        field=field,
                        old_value=0.0,
                        new_value=float(new_value),
                        change_ratio=None,
                    )
                )
                continue
            ratio = _relative_change(float(old_value), float(new_value))
            price_changes.append(
                PriceChange(
                    canonical_slug=slug,
                    field=field,
                    old_value=float(old_value),
                    new_value=float(new_value),
                    change_ratio=ratio,
                )
            )
        for field in CONTEXT_FIELDS:
            old_value = _field_value(old_spec, field)
            new_value = _field_value(new_spec, field)
            if old_value == new_value:
                continue
            structural.append(
                ChangeEntry(
                    change_type="context_change",
                    canonical_slug=slug,
                    field=field,
                    old_value=old_value,
                    new_value=new_value,
                )
            )

    for slug in sorted(set(old_models) - set(new_models)):
        structural.append(
            ChangeEntry(
                change_type="deprecation",
                canonical_slug=slug,
                field=None,
                old_value=None,
                new_value=None,
            )
        )
    for slug in sorted(set(new_models) - set(old_models)):
        structural.append(
            ChangeEntry(
                change_type="addition",
                canonical_slug=slug,
                field=None,
                old_value=None,
                new_value=None,
            )
        )

    price_changes.sort(key=lambda change: (change.canonical_slug, change.field))
    structural.sort(
        key=lambda change: (
            change.canonical_slug,
            change.change_type,
            change.field or "",
        )
    )
    return LedgerDiff(
        previous_snapshot_id=previous.snapshot_id,
        current_snapshot_id=current.snapshot_id,
        price_changes=tuple(price_changes),
        structural_changes=tuple(structural),
    )


def _format_number(value: float | None) -> str:
    if value is None:
        return "none"
    if isinstance(value, int):
        return str(value)
    return f"{value:g}"


def _format_ratio(ratio: float | None) -> str:
    if ratio is None:
        return "n/a"
    return f"{ratio * 100:+.1f}%"


def render_changelog(diff: LedgerDiff) -> str:
    """Render a deterministic, emoji-free markdown changelog for one diff."""
    if not isinstance(diff, LedgerDiff):
        raise DiffError(f"diff must be a LedgerDiff, got {type(diff).__name__}")
    previous = diff.previous_snapshot_id or "initial"
    lines = [f"## {previous} -> {diff.current_snapshot_id}"]
    if diff.is_empty:
        lines.append("- no changes")
        return "\n".join(lines) + "\n"
    for change in diff.price_changes:
        if change.change_ratio is None:
            label = (
                "price_set"
                if change.old_value is None or change.old_value == 0
                else "price_removed"
            )
        else:
            label = "price_drop" if change.change_ratio < 0 else "price_hike"
        lines.append(
            f"- {label} {change.canonical_slug} {change.field}: "
            f"{_format_number(change.old_value)} -> {_format_number(change.new_value)} "
            f"({_format_ratio(change.change_ratio)})"
        )
    for change in diff.structural_changes:
        if change.change_type == "context_change":
            lines.append(
                f"- context_change {change.canonical_slug} {change.field}: "
                f"{_format_number(change.old_value)} -> "
                f"{_format_number(change.new_value)}"
            )
        else:
            lines.append(f"- {change.change_type} {change.canonical_slug}")
    return "\n".join(lines) + "\n"


__all__ = [
    "CONTEXT_FIELDS",
    "PRICE_FIELDS",
    "ChangeEntry",
    "ChangeType",
    "LedgerDiff",
    "diff_snapshots",
    "render_changelog",
]
