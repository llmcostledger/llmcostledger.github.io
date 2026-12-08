"""Anomaly quarantine for candidate snapshots.

Two levels of protection run against the last accepted snapshot.

Systemic signals fail closed: when the candidate differs from the accepted
snapshot in a way that looks like a broken upstream feed, the whole run is
blocked and nothing is published.

- the model count fell by more than 35 percent;
- one source lost more than 35 percent of the models it supplied to the
  previous snapshot (a source-specific outage, truncation or
  disappearance; the merged model-count signal cannot see this when the
  source supplies less than the catalog-wide ceiling — one of the two
  feeds supplies under 5 percent of the catalog);
- the median price across models present in both snapshots rose by more
  than 10x on any of the input, output or cache-read fields (a unit or
  currency mistake, not a hike);
- price collapses are too widespread to isolate: more than 5 percent of the
  priced models present in both snapshots carry a dropped or removed price;
- price jumps are too widespread to be ordinary repricing: more than 25
  percent of the priced models present in both snapshots more than doubled
  on at least one price field. The per-model bar for this breadth signal is
  deliberately lower (2x) than the isolation bar (10x): one source's prices
  shifting together is the signature of a source-specific fault, while
  genuine same-day doublings hit a handful of models at most.

Below that systemic ceiling, individual price anomalies are isolated
instead of blocking every legitimate update. A model whose input, output or
cache-read price fell by more than 35 percent, jumped by more than 10x, or
disappeared is held back: the caller keeps the model's last accepted record
and records a QuarantineEntry with the candidate value, the field, the
source and the reason. A feed-wide unit error is caught by the median and
breadth signals before isolation is considered. Whether an isolated anomaly
is later verified against a second source or accepted through a scoped
override is the caller's decision; this module only detects and classifies.

Overrides are scoped, never blanket. The old force_override switch was
removed: passing force_override=True raises QuarantineConfigError. A caller
may name individual models in override_models together with an
override_reason; those models' anomalies are reported as overridden and do
not block or isolate. An override never bypasses a systemic signal.

Thresholds are strictly exclusive: a drop of exactly 35 percent passes.
Every threshold is passed in through a QuarantinePolicy; no wall clock is
read and no I/O is done here.
"""

from __future__ import annotations

import math
from collections.abc import Collection
from dataclasses import dataclass, field
from statistics import median

from .diff_engine import PRICE_FIELDS
from .errors import QuarantineConfigError, QuarantineTrippedError
from .models import DailySnapshot, ModelSpec, QuarantineReport

MODEL_COUNT_METRIC = "model_count_drop"
SOURCE_SUPPLY_METRIC = "source_supply_drop"
MEDIAN_JUMP_METRIC = "median_input_price_jump"
MEDIAN_OUTPUT_JUMP_METRIC = "median_output_price_jump"
MEDIAN_CACHE_JUMP_METRIC = "median_cache_read_price_jump"
PRICE_DROP_METRIC = "input_price_drop"
ANOMALOUS_SHARE_METRIC = "anomalous_model_share"
JUMP_SHARE_METRIC = "anomalous_jump_share"

_MEDIAN_METRICS = {
    "input_cost_per_million_usd": MEDIAN_JUMP_METRIC,
    "output_cost_per_million_usd": MEDIAN_OUTPUT_JUMP_METRIC,
    "cache_read_cost_per_million_usd": MEDIAN_CACHE_JUMP_METRIC,
}

_SIGNAL_ORDER = (
    MODEL_COUNT_METRIC,
    SOURCE_SUPPLY_METRIC,
    MEDIAN_JUMP_METRIC,
    MEDIAN_OUTPUT_JUMP_METRIC,
    MEDIAN_CACHE_JUMP_METRIC,
    PRICE_DROP_METRIC,
    ANOMALOUS_SHARE_METRIC,
    JUMP_SHARE_METRIC,
)

_FIELD_SHORT = {
    "input_cost_per_million_usd": "input",
    "output_cost_per_million_usd": "output",
    "cache_read_cost_per_million_usd": "cache_read",
}


@dataclass(frozen=True)
class QuarantinePolicy:
    """Thresholds for one quarantine evaluation. All ratios are fractions."""

    max_model_drop_ratio: float = 0.35
    max_source_supply_drop_ratio: float = 0.35
    min_source_supply_share: float = 0.01
    max_price_drop_ratio: float = 0.35
    max_median_price_jump_ratio: float = 10.0
    max_anomalous_model_ratio: float = 0.05
    max_price_jump_ratio: float = 10.0
    jump_share_model_ratio: float = 2.0
    max_anomalous_jump_ratio: float = 0.25
    verify_tolerance_ratio: float = 0.05

    def __post_init__(self) -> None:
        _require_ratio("max_model_drop_ratio", self.max_model_drop_ratio)
        _require_ratio(
            "max_source_supply_drop_ratio", self.max_source_supply_drop_ratio
        )
        _require_ratio("min_source_supply_share", self.min_source_supply_share)
        _require_ratio("max_price_drop_ratio", self.max_price_drop_ratio)
        _require_ratio("max_anomalous_model_ratio", self.max_anomalous_model_ratio)
        _require_ratio("max_anomalous_jump_ratio", self.max_anomalous_jump_ratio)
        _require_jump("max_median_price_jump_ratio", self.max_median_price_jump_ratio)
        _require_jump("max_price_jump_ratio", self.max_price_jump_ratio)
        _require_jump("jump_share_model_ratio", self.jump_share_model_ratio)
        tolerance = self.verify_tolerance_ratio
        if isinstance(tolerance, bool) or not isinstance(tolerance, (int, float)):
            raise QuarantineConfigError(
                f"verify_tolerance_ratio must be a number, got {tolerance!r}"
            )
        number = float(tolerance)
        if not math.isfinite(number) or not 0.0 <= number < 1.0:
            raise QuarantineConfigError(
                "verify_tolerance_ratio must be finite and in [0, 1), "
                f"got {tolerance!r}"
            )


def _require_ratio(name: str, value: object) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise QuarantineConfigError(f"{name} must be a number, got {value!r}")
    number = float(value)
    if not math.isfinite(number) or not 0.0 < number < 1.0:
        raise QuarantineConfigError(
            f"{name} must be finite and strictly between 0 and 1, got {value!r}"
        )


def _require_jump(name: str, value: object) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise QuarantineConfigError(f"{name} must be a number, got {value!r}")
    if not math.isfinite(float(value)) or float(value) <= 1.0:
        raise QuarantineConfigError(
            f"{name} must be finite and above 1.0, got {value!r}"
        )


@dataclass(frozen=True)
class QuarantineSignal:
    """One observed metric against its threshold."""

    metric: str
    observed: float
    threshold: float
    tripped: bool


@dataclass(frozen=True)
class ModelAnomaly:
    """One anomalous price field on one model, with provenance."""

    canonical_slug: str
    field: str
    previous_value: float | None
    candidate_value: float | None
    change_ratio: float | None
    source: str
    metric: str
    reason: str


@dataclass(frozen=True)
class QuarantineDecision:
    """The outcome of evaluating a candidate snapshot for acceptance."""

    allowed: bool
    force_override: bool
    report: QuarantineReport | None
    signals: tuple[QuarantineSignal, ...]
    anomalies: tuple[ModelAnomaly, ...] = field(default_factory=tuple)
    isolated: tuple[ModelAnomaly, ...] = field(default_factory=tuple)
    overridden: tuple[ModelAnomaly, ...] = field(default_factory=tuple)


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


def _price_field(spec: ModelSpec, field_name: str) -> float | None:
    value = getattr(spec, field_name)
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise QuarantineConfigError(
            f"model {spec.canonical_slug!r} field {field_name} is not numeric: "
            f"{value!r}"
        )
    number = float(value)
    if not math.isfinite(number) or number < 0:
        raise QuarantineConfigError(
            f"model {spec.canonical_slug!r} field {field_name} is not a finite "
            f"non-negative number: {value!r}"
        )
    return number


def _round(value: float) -> float:
    return round(value, 6)


def _model_anomalies(
    old_spec: ModelSpec,
    new_spec: ModelSpec,
    policy: QuarantinePolicy,
) -> list[ModelAnomaly]:
    """Every anomalous price field for one model present in both snapshots."""
    slug = old_spec.canonical_slug
    found: list[ModelAnomaly] = []
    for field_name in PRICE_FIELDS:
        short = _FIELD_SHORT[field_name]
        old_value = _price_field(old_spec, field_name)
        new_value = _price_field(new_spec, field_name)
        if old_value is None:
            # A price appearing where none was declared is new information,
            # not an anomaly; the diff records it as a price change.
            continue
        if new_value is None:
            found.append(
                ModelAnomaly(
                    canonical_slug=slug,
                    field=field_name,
                    previous_value=old_value,
                    candidate_value=None,
                    change_ratio=None,
                    source=new_spec.source,
                    metric=f"{short}_price_removed",
                    reason=(
                        f"{short} price of {old_value} per million was "
                        "removed by the candidate feed"
                    ),
                )
            )
            continue
        if old_value <= 0:
            # A free-tier baseline has no ratio to judge a move against.
            continue
        drop = (old_value - new_value) / old_value
        if drop > policy.max_price_drop_ratio:
            found.append(
                ModelAnomaly(
                    canonical_slug=slug,
                    field=field_name,
                    previous_value=old_value,
                    candidate_value=new_value,
                    change_ratio=_round(-drop),
                    source=new_spec.source,
                    metric=f"{short}_price_drop",
                    reason=(
                        f"{short} price fell {drop:.1%} from {old_value} to "
                        f"{new_value} per million, above the "
                        f"{policy.max_price_drop_ratio:.0%} ceiling"
                    ),
                )
            )
        elif new_value / old_value > policy.max_price_jump_ratio:
            jump = new_value / old_value
            found.append(
                ModelAnomaly(
                    canonical_slug=slug,
                    field=field_name,
                    previous_value=old_value,
                    candidate_value=new_value,
                    change_ratio=_round(jump - 1.0),
                    source=new_spec.source,
                    metric=f"{short}_price_jump",
                    reason=(
                        f"{short} price rose {jump:g}x from {old_value} to "
                        f"{new_value} per million, above the "
                        f"{policy.max_price_jump_ratio:g}x ceiling"
                    ),
                )
            )
    return found


def _validate_overrides(
    override_models: Collection[str],
    override_reason: str | None,
    candidate_models: dict[str, ModelSpec],
) -> frozenset[str]:
    if isinstance(override_models, (str, bytes)) or not isinstance(
        override_models, Collection
    ):
        raise QuarantineConfigError(
            "override_models must be a collection of model slugs, got "
            f"{type(override_models).__name__}"
        )
    slugs: set[str] = set()
    for slug in override_models:
        if not isinstance(slug, str) or not slug:
            raise QuarantineConfigError(
                f"override model slug must be a non-empty string, got {slug!r}"
            )
        slugs.add(slug)
    if slugs and (not isinstance(override_reason, str) or not override_reason.strip()):
        raise QuarantineConfigError(
            "override_models requires a non-empty override_reason so the "
            "acceptance is auditable"
        )
    if not slugs and override_reason is not None:
        raise QuarantineConfigError(
            "override_reason was given without any override_models"
        )
    unknown = sorted(slug for slug in slugs if slug not in candidate_models)
    if unknown:
        raise QuarantineConfigError(
            "override_models names models absent from the candidate: "
            + ", ".join(unknown)
        )
    return frozenset(slugs)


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
    override_models: Collection[str] = (),
    override_reason: str | None = None,
) -> QuarantineDecision:
    """Evaluate every quarantine signal for one candidate snapshot.

    A missing previous snapshot is a first run: there is no baseline to
    compare against, so nothing can be anomalous. When no systemic signal
    trips, the decision allows the run and lists the per-model anomalies to
    isolate (``isolated``) or that a scoped override accepted
    (``overridden``); the caller decides how isolation is applied.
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
    if force_override:
        raise QuarantineConfigError(
            "blanket force_override was removed: name the models to accept "
            "in override_models and give an override_reason; a systemic "
            "trip cannot be overridden"
        )
    candidate = _require_snapshot(candidate, "candidate")
    if previous is not None:
        previous = _require_snapshot(previous, "previous")
    override_slugs = _validate_overrides(override_models, override_reason, _index(candidate))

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
    supply_signal, supply_worst = _source_supply_signal(
        old_models, new_models, policy
    )

    common = sorted(set(old_models) & set(new_models))
    paired_by_field: dict[str, list[tuple[float, float]]] = {
        field_name: [] for field_name in PRICE_FIELDS
    }
    anomalies: list[ModelAnomaly] = []
    anomalous_slugs: set[str] = set()
    collapse_slugs: set[str] = set()
    jump_slugs: set[str] = set()
    priced_slugs = 0
    for slug in common:
        old_spec = old_models[slug]
        new_spec = new_models[slug]
        for field_name in PRICE_FIELDS:
            old_price = _price_field(old_spec, field_name)
            new_price = _price_field(new_spec, field_name)
            if old_price is not None and new_price is not None:
                paired_by_field[field_name].append((old_price, new_price))
                if old_price > 0 and (
                    new_price <= 0
                    or max(new_price / old_price, old_price / new_price)
                    > policy.jump_share_model_ratio
                ):
                    jump_slugs.add(slug)
        if any(
            _price_field(old_spec, field_name) is not None
            for field_name in PRICE_FIELDS
        ):
            priced_slugs += 1
        found = _model_anomalies(old_spec, new_spec, policy)
        if found:
            anomalous_slugs.add(slug)
            anomalies.extend(found)
            if any(
                anomaly.metric.endswith(("_price_drop", "_price_removed"))
                for anomaly in found
            ):
                collapse_slugs.add(slug)

    median_signals: list[QuarantineSignal] = []
    for field_name in PRICE_FIELDS:
        pairs = paired_by_field[field_name]
        old_median = median([old for old, _ in pairs]) if pairs else 0.0
        new_median = median([new for _, new in pairs]) if pairs else 0.0
        if old_median > 0:
            median_ratio = _round(new_median / old_median)
        else:
            median_ratio = 1.0
        median_signals.append(
            QuarantineSignal(
                metric=_MEDIAN_METRICS[field_name],
                observed=median_ratio,
                threshold=policy.max_median_price_jump_ratio,
                tripped=(
                    old_median > 0
                    and median_ratio > policy.max_median_price_jump_ratio
                ),
            )
        )

    paired = paired_by_field["input_cost_per_million_usd"]
    worst_drop = 0.0
    for old_price, new_price in paired:
        if old_price <= 0:
            continue
        drop = (old_price - new_price) / old_price
        worst_drop = max(worst_drop, drop)

    share = len(collapse_slugs) / priced_slugs if priced_slugs else 0.0
    widespread = share > policy.max_anomalous_model_ratio
    price_signal = QuarantineSignal(
        metric=PRICE_DROP_METRIC,
        observed=_round(worst_drop),
        threshold=policy.max_price_drop_ratio,
        # A large worst drop blocks the run only when price collapses are
        # too widespread to isolate; a lone bad price is isolated instead.
        tripped=worst_drop > policy.max_price_drop_ratio and widespread,
    )
    share_signal = QuarantineSignal(
        metric=ANOMALOUS_SHARE_METRIC,
        observed=_round(share),
        threshold=policy.max_anomalous_model_ratio,
        tripped=widespread and bool(collapse_slugs),
    )
    jump_share = len(jump_slugs) / priced_slugs if priced_slugs else 0.0
    jump_signal = QuarantineSignal(
        metric=JUMP_SHARE_METRIC,
        observed=_round(jump_share),
        threshold=policy.max_anomalous_jump_ratio,
        tripped=jump_share > policy.max_anomalous_jump_ratio and bool(jump_slugs),
    )

    signals = (
        model_signal,
        supply_signal,
        *median_signals,
        price_signal,
        share_signal,
        jump_signal,
    )
    tripped = [signal for signal in signals if signal.tripped]
    anomalies_t = tuple(anomalies)
    if tripped:
        first = tripped[0]
        report = QuarantineReport(
            reason=_reason(
                first,
                old_count,
                new_count,
                len(collapse_slugs),
                priced_slugs,
                len(jump_slugs),
                supply_worst,
            ),
            metric=first.metric,
            observed=first.observed,
            threshold=first.threshold,
            snapshot_id=candidate.snapshot_id,
        )
        return QuarantineDecision(
            allowed=False,
            force_override=False,
            report=report,
            signals=signals,
            anomalies=anomalies_t,
        )
    isolated = tuple(
        anomaly for anomaly in anomalies_t
        if anomaly.canonical_slug not in override_slugs
    )
    overridden = tuple(
        anomaly for anomaly in anomalies_t
        if anomaly.canonical_slug in override_slugs
    )
    return QuarantineDecision(
        allowed=True,
        force_override=False,
        report=None,
        signals=signals,
        anomalies=anomalies_t,
        isolated=isolated,
        overridden=overridden,
    )


def _source_supply_signal(
    old_models: dict[str, ModelSpec],
    new_models: dict[str, ModelSpec],
    policy: QuarantinePolicy,
) -> tuple[QuarantineSignal, tuple[str, int, int] | None]:
    """Worst per-source supply loss between the two snapshots.

    A model counts as lost for a source when a model that source
    supplied in the previous snapshot is absent from the candidate
    altogether. A model the other source still supplies is not lost,
    even though the merged record now carries the other source's label:
    relabeling is not an outage, disappearance is. The guard applies
    only to sources that supplied at least ``min_source_supply_share``
    of the previous catalog, so a two-model source vanishing from a
    large catalog is churn, not an outage. Returns the signal and the
    worst (source, previous count, lost count) triple for the report.
    """
    old_total = len(old_models)
    if not old_total:
        return (
            QuarantineSignal(
                metric=SOURCE_SUPPLY_METRIC,
                observed=0.0,
                threshold=policy.max_source_supply_drop_ratio,
                tripped=False,
            ),
            None,
        )
    old_by_source: dict[str, set[str]] = {}
    for slug, spec in old_models.items():
        old_by_source.setdefault(spec.source, set()).add(slug)
    candidate_slugs = set(new_models)
    worst_drop = 0.0
    worst: tuple[str, int, int] | None = None
    for source in sorted(old_by_source):
        previous_slugs = old_by_source[source]
        previous_count = len(previous_slugs)
        if previous_count / old_total < policy.min_source_supply_share:
            continue
        lost_count = len(previous_slugs - candidate_slugs)
        drop = lost_count / previous_count
        if drop > worst_drop:
            worst_drop = drop
            worst = (source, previous_count, lost_count)
    return (
        QuarantineSignal(
            metric=SOURCE_SUPPLY_METRIC,
            observed=_round(worst_drop),
            threshold=policy.max_source_supply_drop_ratio,
            tripped=worst_drop > policy.max_source_supply_drop_ratio,
        ),
        worst,
    )


def _reason(
    signal: QuarantineSignal,
    old_count: int,
    new_count: int,
    anomalous_count: int,
    priced_count: int,
    jump_count: int = 0,
    supply_worst: tuple[str, int, int] | None = None,
) -> str:
    if signal.metric == MODEL_COUNT_METRIC:
        return (
            f"model count fell from {old_count} to {new_count} "
            f"({signal.observed:.1%}), above the {signal.threshold:.0%} ceiling"
        )
    if signal.metric == SOURCE_SUPPLY_METRIC and supply_worst is not None:
        source, source_old, source_lost = supply_worst
        return (
            f"source {source} supplied {source_old} models in the previous "
            f"snapshot and {source_lost} of them are absent from the "
            f"candidate ({signal.observed:.1%} lost), above the "
            f"{signal.threshold:.0%} ceiling for one source"
        )
    if signal.metric in _MEDIAN_METRICS.values():
        field_label = {
            MEDIAN_JUMP_METRIC: "input",
            MEDIAN_OUTPUT_JUMP_METRIC: "output",
            MEDIAN_CACHE_JUMP_METRIC: "cache-read",
        }[signal.metric]
        return (
            f"median {field_label} price rose "
            f"{signal.observed:g}x, above the {signal.threshold:g}x ceiling"
        )
    if signal.metric == PRICE_DROP_METRIC:
        return (
            f"largest input price drop was {signal.observed:.1%}, "
            f"above the {signal.threshold:.0%} ceiling, and price collapses "
            f"cover {anomalous_count} of {priced_count} priced models, too "
            "widespread to isolate"
        )
    if signal.metric == JUMP_SHARE_METRIC:
        return (
            f"price jumps cover {jump_count} of {priced_count} priced "
            f"models ({signal.observed:.1%}), above the {signal.threshold:.0%} "
            "ceiling for isolated quarantine"
        )
    return (
        f"price collapses cover {anomalous_count} of {priced_count} priced "
        f"models ({signal.observed:.1%}), above the {signal.threshold:.0%} "
        "ceiling for isolated quarantine"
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
    "ANOMALOUS_SHARE_METRIC",
    "JUMP_SHARE_METRIC",
    "MEDIAN_CACHE_JUMP_METRIC",
    "MEDIAN_JUMP_METRIC",
    "MEDIAN_OUTPUT_JUMP_METRIC",
    "MODEL_COUNT_METRIC",
    "PRICE_DROP_METRIC",
    "SOURCE_SUPPLY_METRIC",
    "ModelAnomaly",
    "QuarantineDecision",
    "QuarantinePolicy",
    "QuarantineSignal",
    "describe_report",
    "enforce_quarantine",
    "evaluate_quarantine",
]
