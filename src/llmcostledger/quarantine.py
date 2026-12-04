"""Anomaly quarantine for candidate snapshots.

A sync run is blocked when the candidate differs from the last accepted
snapshot in a way that looks like a broken upstream feed rather than a real
price move:

- the model count fell by more than 35 percent;
- the median input price across models present in both snapshots rose by more
  than 10x (a unit or currency mistake, not a hike);
- any shared model's input price fell by more than 35 percent (a sudden drop
  that must not be published before a reviewer looks at it).

Thresholds are strictly exclusive: a drop of exactly 35 percent passes. A
workflow_dispatch run sets force_override=True, which records the report but
lets the run through. Every threshold to this module is passed in through a
QuarantinePolicy; no wall clock is read and no I/O is done here.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from statistics import median

from .errors import QuarantineConfigError, QuarantineTrippedError
from .models import DailySnapshot, ModelSpec, QuarantineReport

MODEL_COUNT_METRIC = "model_count_drop"
MEDIAN_JUMP_METRIC = "median_input_price_jump"
PRICE_DROP_METRIC = "input_price_drop"

_SIGNAL_ORDER = (MODEL_COUNT_METRIC, MEDIAN_JUMP_METRIC, PRICE_DROP_METRIC)


@dataclass(frozen=True)
class QuarantinePolicy:
    """Thresholds for one quarantine evaluation. All ratios are fractions."""

    max_model_drop_ratio: float = 0.35
    max_price_drop_ratio: float = 0.35
    max_median_price_jump_ratio: float = 10.0

    def __post_init__(self) -> None:
        _require_ratio("max_model_drop_ratio", self.max_model_drop_ratio)
        _require_ratio("max_price_drop_ratio", self.max_price_drop_ratio)
        jump = self.max_median_price_jump_ratio
        if isinstance(jump, bool) or not isinstance(jump, (int, float)):
            raise QuarantineConfigError(
                f"max_median_price_jump_ratio must be a number, got {jump!r}"
            )
        if not math.isfinite(float(jump)) or float(jump) <= 1.0:
            raise QuarantineConfigError(
                "max_median_price_jump_ratio must be finite and above 1.0, "
                f"got {jump!r}"
            )


def _require_ratio(name: str, value: object) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise QuarantineConfigError(f"{name} must be a number, got {value!r}")
    number = float(value)
    if not math.isfinite(number) or not 0.0 < number < 1.0:
        raise QuarantineConfigError(
            f"{name} must be finite and strictly between 0 and 1, got {value!r}"
        )


@dataclass(frozen=True)
class QuarantineSignal:
    """One observed metric against its threshold."""

    metric: str
    observed: float
    threshold: float
    tripped: bool


@dataclass(frozen=True)
class QuarantineDecision:
    """The outcome of evaluating a candidate snapshot for acceptance."""

    allowed: bool
    force_override: bool
    report: QuarantineReport | None
    signals: tuple[QuarantineSignal, ...]


def _require_snapshot(value: object, name: str) -> DailySnapshot:
    if not isinstance(value, DailySnapshot):
        raise QuarantineConfigError(
            f"{name} must be a DailySnapshot, got {type(value).__name__}"
        )
    return value


def _index(snapshot: DailySnapshot) -> dict[str, ModelSpec]:
    indexed: dict[str, ModelSpec] = {}
    for spec in snapshot.models:
        if spec.canonical_slug in indexed:
            raise QuarantineConfigError(
                f"snapshot {snapshot.snapshot_id} repeats model "
                f"{spec.canonical_slug!r}"
            )
        indexed[spec.canonical_slug] = spec
    return indexed


def _price(spec: ModelSpec) -> float | None:
    value = spec.input_cost_per_million_usd
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise QuarantineConfigError(
            f"model {spec.canonical_slug!r} input price is not numeric: {value!r}"
        )
    number = float(value)
    if not math.isfinite(number) or number < 0:
        raise QuarantineConfigError(
            f"model {spec.canonical_slug!r} input price is not a finite "
            f"non-negative number: {value!r}"
        )
    return number


def _round(value: float) -> float:
    return round(value, 6)


def _describe(metric: str, report: QuarantineReport) -> str:
    return (
        f"snapshot {report.snapshot_id} quarantined on {metric}: "
        f"observed {report.observed}, threshold {report.threshold}; {report.reason}"
    )


def describe_report(report: QuarantineReport) -> str:
    """Render a quarantine report as one deterministic, plain-text line."""
    if not isinstance(report, QuarantineReport):
        raise QuarantineConfigError(
            f"report must be a QuarantineReport, got {type(report).__name__}"
        )
    return _describe(report.metric, report)


def evaluate_quarantine(
    previous: DailySnapshot | None,
    candidate: DailySnapshot,
    policy: QuarantinePolicy | None = None,
    force_override: bool = False,
) -> QuarantineDecision:
    """Evaluate every quarantine signal for one candidate snapshot.

    A missing previous snapshot is a first run: there is no baseline to
    compare against, so nothing can be anomalous.
    """
    if policy is None:
        policy = QuarantinePolicy()
    if not isinstance(policy, QuarantinePolicy):
        raise QuarantineConfigError(
            f"policy must be a QuarantinePolicy, got {type(policy).__name__}"
        )
    if not isinstance(force_override, bool):
        raise QuarantineConfigError(
            f"force_override must be a bool, got {force_override!r}"
        )
    candidate = _require_snapshot(candidate, "candidate")
    if previous is not None:
        previous = _require_snapshot(previous, "previous")

    old_models = _index(previous) if previous is not None else {}
    new_models = _index(candidate)
    old_count = len(old_models)
    new_count = len(new_models)

    if old_count:
        model_drop = _round((old_count - new_count) / old_count)
    else:
        model_drop = 0.0
    model_signal = QuarantineSignal(
        metric=MODEL_COUNT_METRIC,
        observed=model_drop,
        threshold=policy.max_model_drop_ratio,
        tripped=old_count > 0 and model_drop > policy.max_model_drop_ratio,
    )

    common = sorted(set(old_models) & set(new_models))
    paired: list[tuple[float, float]] = []
    for slug in common:
        old_price = _price(old_models[slug])
        new_price = _price(new_models[slug])
        if old_price is None or new_price is None:
            continue
        paired.append((old_price, new_price))

    old_median = median([old for old, _ in paired]) if paired else 0.0
    new_median = median([new for _, new in paired]) if paired else 0.0
    if old_median > 0:
        median_ratio = _round(new_median / old_median)
    else:
        median_ratio = 1.0
    median_signal = QuarantineSignal(
        metric=MEDIAN_JUMP_METRIC,
        observed=median_ratio,
        threshold=policy.max_median_price_jump_ratio,
        tripped=old_median > 0 and median_ratio > policy.max_median_price_jump_ratio,
    )

    worst_drop = 0.0
    for old_price, new_price in paired:
        if old_price <= 0:
            continue
        drop = (old_price - new_price) / old_price
        worst_drop = max(worst_drop, drop)
    price_signal = QuarantineSignal(
        metric=PRICE_DROP_METRIC,
        observed=_round(worst_drop),
        threshold=policy.max_price_drop_ratio,
        tripped=worst_drop > policy.max_price_drop_ratio,
    )

    signals = (model_signal, median_signal, price_signal)
    tripped = [signal for signal in signals if signal.tripped]
    report: QuarantineReport | None = None
    if tripped:
        first = tripped[0]
        report = QuarantineReport(
            reason=_reason(first, old_count, new_count),
            metric=first.metric,
            observed=first.observed,
            threshold=first.threshold,
            snapshot_id=candidate.snapshot_id,
        )
    return QuarantineDecision(
        allowed=report is None or force_override,
        force_override=force_override,
        report=report,
        signals=signals,
    )


def _reason(signal: QuarantineSignal, old_count: int, new_count: int) -> str:
    if signal.metric == MODEL_COUNT_METRIC:
        return (
            f"model count fell from {old_count} to {new_count} "
            f"({signal.observed:.1%}), above the {signal.threshold:.0%} ceiling"
        )
    if signal.metric == MEDIAN_JUMP_METRIC:
        return (
            "median input price rose "
            f"{signal.observed:g}x, above the {signal.threshold:g}x ceiling"
        )
    return (
        f"largest input price drop was {signal.observed:.1%}, "
        f"above the {signal.threshold:.0%} ceiling"
    )


def enforce_quarantine(decision: QuarantineDecision) -> None:
    """Raise QuarantineTrippedError unless the decision allows acceptance."""
    if not isinstance(decision, QuarantineDecision):
        raise QuarantineConfigError(
            f"decision must be a QuarantineDecision, got {type(decision).__name__}"
        )
    if decision.allowed:
        return
    if decision.report is None:
        raise QuarantineConfigError(
            "a blocked decision must carry a quarantine report"
        )
    raise QuarantineTrippedError(describe_report(decision.report))


__all__ = [
    "MEDIAN_JUMP_METRIC",
    "MODEL_COUNT_METRIC",
    "PRICE_DROP_METRIC",
    "QuarantineDecision",
    "QuarantinePolicy",
    "QuarantineSignal",
    "describe_report",
    "enforce_quarantine",
    "evaluate_quarantine",
]
