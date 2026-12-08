"""Build the static site, JSON API, feed, sitemap and SVG badges.

Everything the site publishes is derived from one canonical
:class:`~llmcostledger.models.DailySnapshot` plus an explicit
:class:`SiteBuildConfig` that declares GPU rental quotes and open-weight
architecture profiles. Nothing is looked up at run time, no wall clock is
read (the date comes from the snapshot), and no package outside the standard
library is imported.

Rendering is pure: every ``render_*`` function returns a string, and
:func:`build_site` renders the whole site in memory, validates every path,
and only then writes each file atomically through
:func:`llmcostledger.io_guard.atomic_write_bytes`. A validation failure
therefore leaves the output directory untouched instead of half-written.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass
from datetime import UTC, date, datetime
from email.utils import format_datetime
from pathlib import Path
from urllib.parse import parse_qs, urlsplit
from xml.sax.saxutils import escape as xml_escape
from xml.sax.saxutils import quoteattr

from . import breakeven, pricing, vram
from .diff_engine import LedgerDiff, diff_snapshots
from .drift_bridge import DEFAULT_DRIFT_FEED_URL, DriftFeed
from .errors import (
    BadgeError,
    BreakEvenError,
    SimulatorQueryError,
    SiteBuildError,
)
from .io_guard import atomic_write_bytes
from .models import DailySnapshot, ModelSpec, OpenWeightProfile, PriceChange
from .sources import snapshot_to_dict
from .svg_badges import (
    format_price,
    humanize_tokens,
    render_context_badge,
    render_price_badge,
    render_sync_badge,
    slug_segment,
)
from .templates import (
    SIMULATOR_SCRIPT,
    SITE_CSS,
    escape,
    render_document,
    render_footer,
    render_stat_list,
    render_table,
)

API_SCHEMA_VERSION = "1.0"
API_ROOT = "/api/v1"
PRICE_FIELDS: tuple[str, ...] = (
    "input_cost_per_million_usd",
    "output_cost_per_million_usd",
    "cache_read_cost_per_million_usd",
)
_QUANT_BYTES: dict[str, float] = {"fp16": 2.0, "int8": 1.0, "int4": 0.5}
_KV_BYTES: dict[str, float] = {"fp16": 2.0, "int8": 1.0}
_ACTIVATION_BYTES = 2.0
_SLUG_PATTERN = re.compile(r"[a-z0-9][a-z0-9._-]*")


def _finite_positive(
    value: object, name: str, *, minimum: float = 0.0
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise SiteBuildError(f"{name} must be a number, got {value!r}")
    number = float(value)
    if not math.isfinite(number):
        raise SiteBuildError(f"{name} must be finite, got {number}")
    if number <= minimum:
        raise SiteBuildError(f"{name} must be greater than {minimum}, got {number}")
    return number


def _finite_non_negative(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise SiteBuildError(f"{name} must be a number, got {value!r}")
    number = float(value)
    if not math.isfinite(number):
        raise SiteBuildError(f"{name} must be finite, got {number}")
    if number < 0.0:
        raise SiteBuildError(f"{name} must be zero or more, got {number}")
    return number


@dataclass(frozen=True)
class GpuOption:
    """A GPU rental quote, addressable by a stable id in URLs and JSON."""

    gpu_id: str
    name: str
    hourly_usd: float
    vram_gib: float

    def __post_init__(self) -> None:
        if not isinstance(self.gpu_id, str) or not _SLUG_PATTERN.fullmatch(self.gpu_id):
            raise SiteBuildError(
                f"gpu id must be lower-case alphanumeric with dashes, got {self.gpu_id!r}"
            )
        if not isinstance(self.name, str) or not self.name.strip():
            raise SiteBuildError("gpu name must be a non-empty string")
        for field_name, value in (
            ("hourly_usd", self.hourly_usd),
            ("vram_gib", self.vram_gib),
        ):
            number = _finite_positive(value, field_name)
            object.__setattr__(self, field_name, number)

    def to_offer(self) -> breakeven.GpuRentalOffer:
        return breakeven.GpuRentalOffer(
            name=self.name,
            hourly_usd=float(self.hourly_usd),
            vram_gib=float(self.vram_gib),
        )


@dataclass(frozen=True)
class ArchitectureProfile:
    """Declared open-weight architecture for one canonical model slug."""

    canonical_slug: str
    parameter_count_billions: float
    architecture: vram.ModelArchitecture
    license: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.canonical_slug, str) or not self.canonical_slug.strip():
            raise SiteBuildError("architecture profile needs a canonical slug")
        object.__setattr__(
            self,
            "parameter_count_billions",
            _finite_positive(self.parameter_count_billions, "parameter_count_billions"),
        )
        if not isinstance(self.architecture, vram.ModelArchitecture):
            raise SiteBuildError("architecture must be a ModelArchitecture")
        if self.license is not None and (
            not isinstance(self.license, str) or not self.license.strip()
        ):
            raise SiteBuildError("license must be a non-empty string when given")

    def profile(self) -> OpenWeightProfile:
        return OpenWeightProfile(
            canonical_slug=self.canonical_slug,
            parameter_count_billions=float(self.parameter_count_billions),
            open_weights=True,
            license=self.license,
        )


@dataclass(frozen=True)
class SimulatorDefaults:
    """Inputs the calculator starts from and the reference workload it reports."""

    batch_size: int = 1
    input_token_share: float = 0.75
    cache_hit_rate: float = 0.0
    retry_rate: float = 0.0
    gpu_hours_per_day: float = 24.0
    request_input_tokens: int = 8000
    request_output_tokens: int = 500
    reference_daily_tokens: float = 100_000_000.0
    quantizations: tuple[str, ...] = ("fp16", "int8", "int4")
    contexts: tuple[int, ...] = (4096, 8192, 32768, 131072)
    default_quantization: str = "int4"
    default_context: int = 8192

    def __post_init__(self) -> None:
        for name, value in (
            ("batch_size", self.batch_size),
            ("request_input_tokens", self.request_input_tokens),
            ("request_output_tokens", self.request_output_tokens),
            ("default_context", self.default_context),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise SiteBuildError(f"{name} must be a positive integer, got {value!r}")
        for name, value, maximum in (
            ("input_token_share", self.input_token_share, 1.0),
            ("cache_hit_rate", self.cache_hit_rate, 1.0),
            ("retry_rate", self.retry_rate, 10.0),
        ):
            _finite_non_negative(value, name)
            if float(value) > maximum:
                raise SiteBuildError(f"{name} must be at most {maximum}, got {value}")
        hours = _finite_positive(self.gpu_hours_per_day, "gpu_hours_per_day")
        if hours > 24.0:
            raise SiteBuildError(f"gpu_hours_per_day must be at most 24, got {hours}")
        _finite_positive(self.reference_daily_tokens, "reference_daily_tokens")
        if not self.quantizations:
            raise SiteBuildError("quantizations must not be empty")
        for quant in self.quantizations:
            if quant not in _QUANT_BYTES:
                raise SiteBuildError(
                    f"unknown quantization {quant!r}; choose from {sorted(_QUANT_BYTES)}"
                )
        if self.default_quantization not in self.quantizations:
            raise SiteBuildError(
                f"default_quantization {self.default_quantization!r} is not offered"
            )
        if not self.contexts or any(ctx < 1 for ctx in self.contexts):
            raise SiteBuildError("contexts must be positive integers")
        if self.default_context < 1:
            raise SiteBuildError("default_context must be positive")


@dataclass(frozen=True)
class SiteBuildConfig:
    """Everything the site needs that the price feeds do not carry."""

    site_url: str
    gpu_options: tuple[GpuOption, ...]
    default_gpu_id: str
    architecture_profiles: tuple[ArchitectureProfile, ...] = ()
    simulator: SimulatorDefaults = SimulatorDefaults()
    site_title: str = "llmcostledger"
    site_description: str = (
        "Hosted LLM prices per million tokens, context windows, open-weight VRAM "
        "estimates and the daily token volume where a rented GPU beats the API."
    )
    organization: str = "llmcostledger"
    default_model_slug: str | None = None
    drift_feed_url: str = DEFAULT_DRIFT_FEED_URL

    def __post_init__(self) -> None:
        if not isinstance(self.site_url, str) or not self.site_url:
            raise SiteBuildError("site_url must be a non-empty string")
        parts = urlsplit(self.site_url)
        if parts.scheme != "https":
            raise SiteBuildError(f"site_url must use https, got {self.site_url!r}")
        if not parts.hostname:
            raise SiteBuildError(f"site_url has no host, got {self.site_url!r}")
        if parts.query or parts.fragment:
            raise SiteBuildError("site_url must not carry a query or fragment")
        object.__setattr__(self, "site_url", self.site_url.rstrip("/"))
        if not self.gpu_options:
            raise SiteBuildError("at least one GPU option is required")
        ids = [option.gpu_id for option in self.gpu_options]
        if len(set(ids)) != len(ids):
            raise SiteBuildError(f"gpu options repeat an id: {sorted(ids)}")
        if self.default_gpu_id not in ids:
            raise SiteBuildError(
                f"default_gpu_id {self.default_gpu_id!r} is not among {sorted(ids)}"
            )
        if not isinstance(self.simulator, SimulatorDefaults):
            raise SiteBuildError("simulator must be a SimulatorDefaults")
        slugs = [profile.canonical_slug for profile in self.architecture_profiles]
        if len(set(slugs)) != len(slugs):
            raise SiteBuildError(f"architecture profiles repeat a slug: {sorted(slugs)}")
        if self.default_model_slug is not None and not isinstance(
            self.default_model_slug, str
        ):
            raise SiteBuildError("default_model_slug must be a string or None")
        for name, value in (
            ("site_title", self.site_title),
            ("site_description", self.site_description),
            ("organization", self.organization),
            ("drift_feed_url", self.drift_feed_url),
        ):
            if not isinstance(value, str) or not value.strip():
                raise SiteBuildError(f"{name} must be a non-empty string")


def _require_snapshot(value: object, name: str) -> DailySnapshot:
    if not isinstance(value, DailySnapshot):
        raise SiteBuildError(f"{name} must be a DailySnapshot, got {type(value).__name__}")
    return value


def _require_config(value: object) -> SiteBuildConfig:
    if not isinstance(value, SiteBuildConfig):
        raise SiteBuildError(
            f"config must be a SiteBuildConfig, got {type(value).__name__}"
        )
    return value


def _sorted_specs(snapshot: DailySnapshot) -> tuple[ModelSpec, ...]:
    return tuple(sorted(snapshot.models, key=lambda spec: spec.canonical_slug))


def absolute_url(config: SiteBuildConfig, path: str) -> str:
    """Join a site-absolute path onto the configured origin."""
    if not path.startswith("/"):
        raise SiteBuildError(f"path must start with a slash, got {path!r}")
    return config.site_url + path


def model_segments(snapshot: DailySnapshot) -> dict[str, str]:
    """Map every canonical slug onto a unique, safe file-name segment.

    Distinct canonical slugs can sanitize to the same segment (for example
    ``bedrock-mantle/anthropic.claude-fable-5`` and
    ``bedrock/mantle/anthropic.claude-fable-5``). Collisions are resolved
    deterministically: the first slug in sorted order keeps the plain
    segment, later ones gain a short SHA-256 suffix of their canonical slug,
    extended until unique. Every consumer reads segments from this mapping,
    so pages, JSON records and badges stay consistent.
    """
    segments: dict[str, str] = {}
    taken: dict[str, str] = {}
    for spec in _sorted_specs(snapshot):
        try:
            segment = slug_segment(spec.canonical_slug)
        except BadgeError as exc:
            raise SiteBuildError(str(exc)) from exc
        if segment in taken:
            digest = hashlib.sha256(spec.canonical_slug.encode("utf-8")).hexdigest()
            base = segment
            width = 8
            segment = f"{base}-{digest[:width]}"
            while segment in taken:
                width += 8
                if width > len(digest):
                    raise SiteBuildError(
                        f"cannot disambiguate slug {spec.canonical_slug!r} "
                        f"from {taken[base]!r}"
                    )
                segment = f"{base}-{digest[:width]}"
        taken[segment] = spec.canonical_slug
        segments[spec.canonical_slug] = segment
    return segments


def _find_spec(snapshot: DailySnapshot, canonical_slug: str) -> ModelSpec:
    for spec in snapshot.models:
        if spec.canonical_slug == canonical_slug:
            return spec
    raise SimulatorQueryError(f"unknown model {canonical_slug!r}")


def _resolve_query_spec(snapshot: DailySnapshot, raw: str) -> ModelSpec:
    """Resolve a ``?model=`` value to one spec.

    Accepts the canonical slug, a declared alias, or a short form that is
    the unique model whose slug ends with ``/<value>`` (so ``gpt-4o``
    resolves to ``openai/gpt-4o``). Anything else is an unknown model.
    """
    for spec in snapshot.models:
        if spec.canonical_slug == raw:
            return spec
    folded = raw.casefold()
    for spec in snapshot.models:
        if folded in {alias.casefold() for alias in spec.aliases}:
            return spec
    if "/" in folded:
        # A provider-qualified value names the base model the live catalog
        # lists under its bare slug (``openai/gpt-4o`` -> ``gpt-4o``).
        tail = folded.rsplit("/", 1)[-1]
        for spec in snapshot.models:
            if spec.canonical_slug.casefold() == tail:
                return spec
    suffix_matches = [
        spec
        for spec in snapshot.models
        if spec.canonical_slug.casefold().endswith("/" + folded)
    ]
    if len(suffix_matches) == 1:
        return suffix_matches[0]
    raise SimulatorQueryError(f"unknown model {raw!r}")


def _find_gpu(config: SiteBuildConfig, gpu_id: str) -> GpuOption:
    for option in config.gpu_options:
        if option.gpu_id == gpu_id:
            return option
    raise SimulatorQueryError(f"unknown gpu {gpu_id!r}")


def _profile_tail(canonical_slug: str) -> str:
    """The model part of a slug, without any provider path segments."""
    return canonical_slug.rsplit("/", 1)[-1]


def match_architecture_profile(
    profiles: tuple[ArchitectureProfile, ...], canonical_slug: str
) -> ArchitectureProfile | None:
    """Find the architecture profile for a model slug, or None.

    Exact canonical slug first. Feeds also name the same base model through
    reseller prefixes (``deepinfra/qwen/...``, ``scaleway/meta/...``), so a
    second pass compares the model tail: the architecture is a property of
    the base model, not of the listing that carried it into the catalog.
    """
    for profile in profiles:
        if profile.canonical_slug == canonical_slug:
            return profile
    tail = _profile_tail(canonical_slug)
    for profile in profiles:
        if _profile_tail(profile.canonical_slug) == tail:
            return profile
    return None


def _find_profile(
    config: SiteBuildConfig, canonical_slug: str
) -> ArchitectureProfile | None:
    return match_architecture_profile(config.architecture_profiles, canonical_slug)


def has_api_price(spec: ModelSpec) -> bool:
    """True when the source declared both an input and an output price."""
    return (
        spec.input_cost_per_million_usd is not None
        and spec.output_cost_per_million_usd is not None
    )


@dataclass(frozen=True)
class SimulatorQuery:
    """Validated calculator inputs parsed from a query string."""

    model_slug: str
    quantization: str
    context_tokens: int
    gpu_id: str
    daily_token_volume: float


@dataclass(frozen=True)
class SimulatorResult:
    """One calculator answer: memory, cost and break-even for one scenario."""

    canonical_slug: str
    display_name: str
    quantization: str
    context_tokens: int
    gpu_id: str
    gpu_name: str
    gpu_vram_gib: float
    weight_gib: float | None
    kv_cache_gib: float | None
    activation_gib: float | None
    total_vram_gib: float | None
    fits: bool | None
    blended_per_million_usd: float
    request_usd: float
    daily_gpu_cost_usd: float | None
    daily_api_cost_usd: float | None
    break_even_daily_tokens: float | None
    self_host_cheaper: bool | None
    gpu_count: int = 1
    note: str | None = None


def _default_model_slug(snapshot: DailySnapshot, config: SiteBuildConfig) -> str:
    if config.default_model_slug is not None:
        _find_spec(snapshot, config.default_model_slug)
        return config.default_model_slug
    priced = [spec for spec in _sorted_specs(snapshot) if has_api_price(spec)]
    if not priced:
        if not snapshot.models:
            raise SiteBuildError("snapshot carries no models to publish")
        return _sorted_specs(snapshot)[0].canonical_slug
    return priced[0].canonical_slug

def simulate(
    snapshot: DailySnapshot,
    canonical_slug: str,
    *,
    quantization: str,
    context_tokens: int,
    gpu_id: str,
    daily_token_volume: float,
    config: SiteBuildConfig,
) -> SimulatorResult:
    """Compute memory, cost and break-even for one scenario.

    Cost and break-even delegate to :mod:`pricing` and :mod:`breakeven`; VRAM
    delegates to :mod:`vram`. A model without a declared architecture profile
    is treated as API-only: the memory fields stay ``None`` and no GPU-side
    cost or self-hosting verdict is produced. A model that needs more VRAM
    than one GPU offers is priced on the smallest whole GPU count that holds
    it. A model with a zero API price cannot have a finite break-even volume;
    that is recorded in ``note`` instead of being hidden.
    """
    snapshot = _require_snapshot(snapshot, "snapshot")
    config = _require_config(config)
    spec = _find_spec(snapshot, canonical_slug)
    defaults = config.simulator
    if quantization not in defaults.quantizations:
        raise SimulatorQueryError(
            f"quantization must be one of {list(defaults.quantizations)}, "
            f"got {quantization!r}"
        )
    if isinstance(context_tokens, bool) or not isinstance(context_tokens, int):
        raise SimulatorQueryError(
            f"context_tokens must be an integer, got {context_tokens!r}"
        )
    if context_tokens < 1:
        raise SimulatorQueryError(f"context_tokens must be positive, got {context_tokens}")
    if isinstance(daily_token_volume, bool) or not isinstance(
        daily_token_volume, (int, float)
    ):
        raise SimulatorQueryError(
            f"daily_token_volume must be a number, got {daily_token_volume!r}"
        )
    volume = float(daily_token_volume)
    if not math.isfinite(volume) or volume < 0.0:
        raise SimulatorQueryError(
            f"daily_token_volume must be finite and non-negative, got {volume}"
        )
    gpu = _find_gpu(config, gpu_id)
    if not has_api_price(spec):
        raise SimulatorQueryError(
            f"model {canonical_slug!r} has no declared input and output price"
        )

    blended = pricing.blended_effective_cost(
        spec,
        cache_hit_rate=defaults.cache_hit_rate,
        retry_rate=defaults.retry_rate,
        input_token_share=defaults.input_token_share,
    )
    request = pricing.request_cost(
        spec,
        input_tokens=defaults.request_input_tokens,
        output_tokens=defaults.request_output_tokens,
        cache_hit_rate=defaults.cache_hit_rate,
        retry_rate=defaults.retry_rate,
    )

    weight_gib: float | None = None
    kv_gib: float | None = None
    activation_gib: float | None = None
    total_gib: float | None = None
    fits: bool | None = None
    profile = _find_profile(config, canonical_slug)
    if profile is not None:
        estimate = vram.estimate_vram(
            profile.profile(),
            profile.architecture,
            quantization=quantization,
            kv_cache_quantization="fp16",
            context_tokens=context_tokens,
            batch_size=defaults.batch_size,
        )
        weight_gib = estimate.weight_gib
        kv_gib = estimate.kv_cache_gib
        activation_gib = estimate.activation_gib
        total_gib = estimate.total_gib
        fits = vram.fits_on_gpu(estimate, float(gpu.vram_gib))

    # A model that does not fit on one GPU needs several: the honest
    # comparison rents the smallest whole number of GPUs that holds it.
    # breakeven.break_even works that count out from the same VRAM
    # estimate, so the engine and this simulator cannot disagree.
    note: str | None = None
    daily_gpu: float | None = None
    daily_api: float | None = None
    break_even_tokens: float | None = None
    self_host_cheaper: bool | None = None
    gpu_count = 1
    try:
        economics = breakeven.break_even(
            spec,
            gpu.to_offer(),
            daily_token_volume=volume,
            input_token_share=defaults.input_token_share,
            cache_hit_rate=defaults.cache_hit_rate,
            retry_rate=defaults.retry_rate,
            gpu_hours_per_day=defaults.gpu_hours_per_day,
            quantization=quantization,
            context_tokens=context_tokens,
            architecture=profile.architecture if profile is not None else None,
            parameter_count_billions=(
                profile.parameter_count_billions if profile is not None else None
            ),
        )
    except BreakEvenError as exc:
        note = f"break-even undefined: {exc}"
    else:
        daily_gpu = economics.daily_gpu_cost_usd
        daily_api = economics.daily_api_cost_usd
        break_even_tokens = economics.break_even_daily_tokens
        if economics.min_gpus is not None:
            gpu_count = economics.min_gpus
            self_host_cheaper = breakeven.is_self_host_cheaper(economics)
        if (
            profile is not None
            and economics.break_even_daily_tokens is None
            and economics.cheaper == "hosted_api"
        ):
            # A zero API price has no finite break-even volume; that is
            # recorded, not hidden.
            note = (
                "the API price is zero, so no finite break-even volume "
                "exists; the hosted API is cheaper at every volume"
            )

    if profile is None:
        # No declared architecture means the weights are not published
        # (closed API-only models): there is no self-hosting scenario to
        # price, so the GPU side of the comparison is withdrawn entirely
        # rather than answered with a one-GPU guess.
        daily_gpu = None
        break_even_tokens = None
        self_host_cheaper = None
        note = (
            "no published architecture profile; this model is API-only, so "
            "no self-hosting break-even is computed"
        )

    return SimulatorResult(
        canonical_slug=spec.canonical_slug,
        display_name=spec.display_name,
        quantization=quantization,
        context_tokens=context_tokens,
        gpu_id=gpu.gpu_id,
        gpu_name=gpu.name,
        gpu_vram_gib=float(gpu.vram_gib),
        weight_gib=weight_gib,
        kv_cache_gib=kv_gib,
        activation_gib=activation_gib,
        total_vram_gib=total_gib,
        fits=fits,
        blended_per_million_usd=blended,
        request_usd=request.total_usd,
        daily_gpu_cost_usd=daily_gpu,
        daily_api_cost_usd=daily_api,
        break_even_daily_tokens=break_even_tokens,
        self_host_cheaper=self_host_cheaper,
        gpu_count=gpu_count,
        note=note,
    )


def _parse_positive_int(raw: str, name: str) -> int:
    try:
        value = int(raw, 10)
    except ValueError:
        raise SimulatorQueryError(f"{name} must be an integer, got {raw!r}") from None
    if value < 1:
        raise SimulatorQueryError(f"{name} must be positive, got {value}")
    return value


def parse_simulator_query(
    query: str,
    snapshot: DailySnapshot,
    *,
    config: SiteBuildConfig,
) -> SimulatorQuery:
    """Parse ``?model=&quant=&ctx=&gpu=&volume=`` into validated inputs.

    Missing parameters take the configured defaults, unknown parameters are
    ignored so older links keep working, and a value that cannot be honoured
    raises :class:`SimulatorQueryError` rather than being silently replaced.
    """
    snapshot = _require_snapshot(snapshot, "snapshot")
    config = _require_config(config)
    if not isinstance(query, str):
        raise SimulatorQueryError(f"query must be a string, got {query!r}")
    text = query.removeprefix("?")
    parsed = parse_qs(text, keep_blank_values=False, strict_parsing=False)
    defaults = config.simulator

    raw_model = parsed.get("model", [""])[0].strip()
    model_slug = raw_model or _default_model_slug(snapshot, config)
    spec = _resolve_query_spec(snapshot, model_slug)
    if not has_api_price(spec):
        raise SimulatorQueryError(
            f"model {spec.canonical_slug!r} has no declared input and output price"
        )

    raw_quant = parsed.get("quant", [""])[0].strip().lower()
    quantization = raw_quant or defaults.default_quantization
    if quantization not in defaults.quantizations:
        raise SimulatorQueryError(
            f"quantization must be one of {list(defaults.quantizations)}, "
            f"got {quantization!r}"
        )

    raw_ctx = parsed.get("ctx", [""])[0].strip()
    context_tokens = (
        _parse_positive_int(raw_ctx, "ctx") if raw_ctx else defaults.default_context
    )

    raw_gpu = parsed.get("gpu", [""])[0].strip()
    gpu_id = raw_gpu or config.default_gpu_id
    _find_gpu(config, gpu_id)

    raw_volume = parsed.get("volume", [""])[0].strip()
    volume = defaults.reference_daily_tokens
    if raw_volume:
        try:
            volume = float(raw_volume)
        except ValueError:
            raise SimulatorQueryError(
                f"volume must be a number, got {raw_volume!r}"
            ) from None
        if not math.isfinite(volume) or volume < 0.0:
            raise SimulatorQueryError(
                f"volume must be finite and non-negative, got {volume}"
            )

    return SimulatorQuery(
        model_slug=spec.canonical_slug,
        quantization=quantization,
        context_tokens=context_tokens,
        gpu_id=gpu_id,
        daily_token_volume=volume,
    )


def _nav_items() -> tuple[tuple[str, str], ...]:
    return (
        ("/", "Ledger"),
        ("/calculator/", "Calculator"),
        ("/changelog/", "Changelog"),
        ("/drift/", "Drift"),
        ("/api/v1/latest.json", "API"),
    )


def _page(
    config: SiteBuildConfig,
    snapshot: DailySnapshot,
    *,
    title: str,
    description: str,
    path: str,
    body: str,
    og_image: str | None = None,
    json_ld: str | None = None,
    head_extra: str = "",
) -> str:
    return render_document(
        title=title,
        description=description,
        canonical_url=absolute_url(config, path),
        site_title=config.site_title,
        css_href="/assets/site.css",
        body=body,
        nav_items=_nav_items(),
        current_path=path,
        og_type="website",
        og_image=absolute_url(config, og_image) if og_image else None,
        json_ld=json_ld,
        head_extra=head_extra,
        footer_html=render_footer(
            config.site_title,
            snapshot_id=snapshot.snapshot_id,
            as_of_date=snapshot.as_of_date,
        ),
    )


def _json_ld(payload: dict[str, object]) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _fmt_gib(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.2f} GiB"


def _fmt_tokens_per_day(value: float | None) -> str:
    if value is None:
        return "n/a"
    return f"{humanize_tokens(round(value))} tokens/day"


def _money(value: float | None, digits: int = 2) -> str:
    return "n/a" if value is None else f"${value:,.{digits}f}"


def _price_cell(value: float | None) -> str:
    return escape(format_price(value))


def _model_link(segments: dict[str, str], spec: ModelSpec) -> str:
    return (
        f'<a href="/models/{segments[spec.canonical_slug]}.html">'
        f"{escape(spec.display_name)}</a>"
    )


def _change_tag(change: PriceChange) -> tuple[str, str]:
    """CSS direction class and delta text for one price change.

    A change to or from an undeclared price has no ratio; it is labelled as
    the price appearing or disappearing instead of a percentage.
    """
    if change.change_ratio is None:
        return "", "new price" if change.old_value is None else "price removed"
    direction = "down" if change.change_ratio < 0 else "up"
    return direction, f"{change.change_ratio * 100:+.1f}%"


def _change_model_link(segments: dict[str, str], slug: str) -> str:
    segment = segments.get(slug)
    if segment is None:
        # A model that left the catalog has no page in the current snapshot.
        segment = slug_segment(slug)
    return f'<a href="/models/{segment}.html">{escape(slug)}</a>'


def _change_rows(diff: LedgerDiff, segments: dict[str, str]) -> list[list[str]]:
    rows: list[list[str]] = []
    for change in diff.price_changes:
        direction, delta = _change_tag(change)
        rows.append(
            [
                _change_model_link(segments, change.canonical_slug),
                escape(PRICE_FIELD_LABELS.get(change.field, change.field)),
                _price_cell(change.old_value),
                _price_cell(change.new_value),
                f'<span class="tag {direction}">{escape(delta)}</span>',
            ]
        )
    for change in diff.structural_changes:
        old = "n/a" if change.old_value is None else f"{change.old_value:,}"
        new = "n/a" if change.new_value is None else f"{change.new_value:,}"
        rows.append(
            [
                _change_model_link(segments, change.canonical_slug),
                escape(change.change_type),
                escape(change.field or "-"),
                escape(old),
                escape(new),
            ]
        )
    return rows


def _change_list(
    diff: LedgerDiff, segments: dict[str, str], limit: int = 8
) -> str:
    if diff.is_empty:
        return '<p class="note">No price or context changes in this snapshot.</p>'
    items: list[str] = []
    for change in diff.price_changes[:limit]:
        direction, delta = _change_tag(change)
        items.append(
            f'<li class="{direction}"><em>{escape(change.canonical_slug)}</em> '
            f"{escape(PRICE_FIELD_LABELS.get(change.field, change.field))} "
            f"{_price_cell(change.old_value)} to {_price_cell(change.new_value)} "
            f"({escape(delta)})</li>"
        )
    for change in diff.structural_changes[: max(0, limit - len(items))]:
        items.append(
            f"<li><em>{escape(change.canonical_slug)}</em> "
            f"{escape(change.change_type)} {escape(change.field or '-')}</li>"
        )
    return '<ul class="changes">' + "".join(items) + "</ul>"


PRICE_FIELD_LABELS: dict[str, str] = {
    "input_cost_per_million_usd": "input / 1M",
    "output_cost_per_million_usd": "output / 1M",
    "cache_read_cost_per_million_usd": "cache read / 1M",
}


def render_index_page(
    snapshot: DailySnapshot,
    config: SiteBuildConfig,
    *,
    diff: LedgerDiff | None = None,
    sync_status: dict[str, object] | None = None,
) -> str:
    """The ledger home page: headline numbers and the full price table.

    ``sync_status`` is the daily sync's status record when the build has
    one: the page then shows the last successful sync date and outcome
    next to the snapshot date, so a fresh sync over unchanged data is
    not mistaken for a stale site, or the other way round.
    """
    snapshot = _require_snapshot(snapshot, "snapshot")
    config = _require_config(config)
    segments = model_segments(snapshot)
    specs = _sorted_specs(snapshot)
    statuses = _price_statuses(snapshot)
    priced = [spec for spec in specs if has_api_price(spec)]
    cheapest = min(
        priced,
        key=lambda spec: (spec.input_cost_per_million_usd, spec.canonical_slug),
    ) if priced else None
    widest = max(
        (spec for spec in specs if spec.max_input_tokens),
        key=lambda spec: spec.max_input_tokens or 0,
        default=None,
    )
    open_weight_count = sum(
        1 for spec in specs if _find_profile(config, spec.canonical_slug) is not None
    )
    stat_items: list[tuple[str, str]] = [
        ("Models tracked", str(len(specs))),
        (
            "Cheapest input",
            format_price(cheapest.input_cost_per_million_usd) + " / 1M"
            if cheapest
            else "n/a",
        ),
        ("Widest context", humanize_tokens(widest.max_input_tokens) if widest else "n/a"),
        ("Open-weight profiles", str(open_weight_count)),
        ("Snapshot", snapshot.as_of_date),
    ]
    if sync_status is not None:
        stat_items.append(
            (
                "Last successful sync",
                f"{sync_status['last_success_date']} ({sync_status['outcome']})",
            )
        )
    stats = render_stat_list(stat_items)
    rows = []
    for spec in specs:
        stale_tag = (
            ' <span class="tag">stale</span>'
            if statuses[spec.canonical_slug] == "stale_quarantined"
            else ""
        )
        rows.append(
            [
                f'<span class="model">{_model_link(segments, spec)}</span>' + stale_tag,
                escape(spec.provider),
                _price_cell(spec.input_cost_per_million_usd),
                _price_cell(spec.output_cost_per_million_usd),
                _price_cell(spec.cache_read_cost_per_million_usd),
                escape(humanize_tokens(spec.max_input_tokens))
                if spec.max_input_tokens
                else "n/a",
                f'<span class="tag">{escape(spec.source)}</span>',
            ]
        )
    table = render_table(
        caption=(
            f"Hosted API prices per million tokens, snapshot {snapshot.snapshot_id}. "
            "Prices come from the OpenRouter and LiteLLM feeds; LiteLLM wins on a tie."
        ),
        columns=(
            ("model", "Model"),
            ("provider", "Provider"),
            ("input", "Input / 1M"),
            ("output", "Output / 1M"),
            ("cache", "Cache read / 1M"),
            ("context", "Context"),
            ("source", "Source"),
        ),
        rows=rows,
        numeric_columns=(2, 3, 4, 5),
    )
    body = (
        '<section class="hero">'
        f'<p class="eyebrow">ledger as of {escape(snapshot.as_of_date)}</p>'
        "<h1>What hosted LLM tokens cost, and the volume where a GPU is cheaper.</h1>"
        '<p class="lede">Every published price, context window and cache rate for '
        f"{len(specs)} models in one table, with the daily token volume at which a "
        "rented GPU undercuts the API.</p>"
        '<div class="hero-actions">'
        '<a class="button primary" href="/calculator/">Open the break-even calculator</a>'
        '<a class="button" href="/api/v1/latest.json">JSON API</a>'
        '<a class="button" href="/feed.xml">RSS</a>'
        "</div></section>"
        f"{stats}"
        "<h2>The ledger</h2>"
        f"{table}"
        "<h2>Recent changes</h2>"
        f"{_change_list(diff, segments) if diff is not None else _empty_changes_note()}"
        "<h2>How the numbers are made</h2>"
        '<div class="grid-2">'
        '<div class="card"><h3>Effective cost</h3>'
        "<p>A cached input token is billed at the model's cache-read rate, and a "
        "retry re-sends the request, so retries multiply cost. The calculator "
        "shows both.</p></div>"
        '<div class="card"><h3>Break-even volume</h3>'
        "<p>A rented GPU costs its hourly rate times the hours it is held. Dividing "
        "that by the blended cost per token gives the daily volume where the two "
        "sides meet.</p></div>"
        "</div>"
    )
    json_ld = _json_ld(
        {
            "@context": "https://schema.org",
            "@type": "WebSite",
            "name": config.site_title,
            "url": config.site_url + "/",
            "description": config.site_description,
        }
    )
    return _page(
        config,
        snapshot,
        title=(
            "LLM API prices per 1M tokens and GPU break-even | " + config.site_title
        ),
        description=(
            f"Prices per million tokens for {len(specs)} hosted LLMs, context "
            "windows, VRAM estimates and the daily token volume where self-hosting "
            "a GPU is cheaper. Updated " + snapshot.as_of_date + "."
        ),
        path="/",
        body=body,
        json_ld=json_ld,
    )


def _empty_changes_note() -> str:
    return (
        '<p class="note">This is the first snapshot in the series, so there is '
        "nothing to compare yet.</p>"
    )


def render_model_page(
    snapshot: DailySnapshot,
    canonical_slug: str,
    config: SiteBuildConfig,
    *,
    segments: dict[str, str] | None = None,
) -> str:
    """One model: prices, context, badges, reference cost and deep links."""
    snapshot = _require_snapshot(snapshot, "snapshot")
    config = _require_config(config)
    spec = _find_spec(snapshot, canonical_slug)
    if segments is None:
        segments = model_segments(snapshot)
    segment = segments[spec.canonical_slug]
    page_path = f"/models/{segment}.html"
    page_url = absolute_url(config, page_path)
    badge_path = f"/badges/{segment}.svg"
    profile = _find_profile(config, spec.canonical_slug)
    defaults = config.simulator
    gpu = _find_gpu(config, config.default_gpu_id)

    facts = [
        ("Provider", spec.provider),
        ("Source", spec.source),
        ("Input / 1M", format_price(spec.input_cost_per_million_usd)),
        ("Output / 1M", format_price(spec.output_cost_per_million_usd)),
        ("Cache read / 1M", format_price(spec.cache_read_cost_per_million_usd)),
        (
            "Context window",
            humanize_tokens(spec.max_input_tokens) if spec.max_input_tokens else "n/a",
        ),
        (
            "Max output",
            humanize_tokens(spec.max_output_tokens) if spec.max_output_tokens else "n/a",
        ),
        ("Parameters", f"{profile.parameter_count_billions:g}B" if profile else "not declared"),
        ("License", (profile.license if profile and profile.license else "not declared")),
    ]
    fact_rows = "".join(
        f"<dt>{escape(name)}</dt><dd>{escape(value)}</dd>" for name, value in facts
    )

    held_entries = [
        entry
        for entry in snapshot.quarantine
        if entry.canonical_slug == spec.canonical_slug
    ]
    stale_html = ""
    if held_entries:
        field_labels = {
            "input_cost_per_million_usd": "input",
            "output_cost_per_million_usd": "output",
            "cache_read_cost_per_million_usd": "cache read",
        }
        held_fields = ", ".join(
            sorted({field_labels.get(entry.field, entry.field) for entry in held_entries})
        )
        stale_html = (
            '<p class="note">Price status: stale. The prices above are the last '
            "accepted values, held since snapshot "
            f"{escape(held_entries[0].first_snapshot_id)}, because the latest "
            f"feed reported a change to the {escape(held_fields)} "
            "price that no second source corroborated. The candidate values "
            "are recorded in the snapshot "
            "quarantine ledger and are not published as current prices.</p>"
        )

    override_entries = [
        entry
        for entry in snapshot.acceptance
        if entry.canonical_slug == spec.canonical_slug
        and entry.status == "overridden"
    ]
    override_html = ""
    if override_entries and not held_entries:
        override_html = (
            '<p class="note">Price status: accepted by manual override. The '
            "latest feed reported a change beyond the quarantine ceiling "
            "for this model and a named override accepted it; the reason "
            "is recorded in the snapshot acceptance ledger.</p>"
        )

    if has_api_price(spec):
        try:
            result = simulate(
                snapshot,
                spec.canonical_slug,
                quantization=defaults.default_quantization,
                context_tokens=defaults.default_context,
                gpu_id=gpu.gpu_id,
                daily_token_volume=defaults.reference_daily_tokens,
                config=config,
            )
        except SimulatorQueryError as exc:
            cost_html = f'<p class="note">Cost estimate unavailable: {escape(exc)}</p>'
        else:
            cost_html = (
                '<dl class="facts">'
                f"<dt>Blended / 1M</dt><dd>{escape(format_price(result.blended_per_million_usd))}</dd>"
                f"<dt>Reference request</dt><dd>{escape(_money(result.request_usd, 6))} "
                f"({defaults.request_input_tokens:,} in / {defaults.request_output_tokens:,} out)</dd>"
                f"<dt>Break-even at {escape(_money(result.daily_gpu_cost_usd))}/day</dt>"
                f"<dd>{escape(_fmt_tokens_per_day(result.break_even_daily_tokens))}</dd>"
                "</dl>"
            )
    else:
        cost_html = (
            '<p class="note">Neither feed declares a price for this model, so no '
            "cost is shown.</p>"
        )

    vram_html = (
        f'<p class="note">Declared architecture: {escape(str(profile.architecture.num_layers))} '
        f"layers, hidden {escape(str(profile.architecture.hidden_size))}, "
        f"{escape(str(profile.architecture.resolved_kv_heads()))} KV heads at "
        f"{escape(str(profile.architecture.resolved_head_dim()))} dimensions.</p>"
        if profile
        else '<p class="note">No open-weight architecture is declared for this model, '
        "so the simulator reports cost and break-even without a VRAM estimate.</p>"
    )

    badge_row = (
        '<div class="badge-row">'
        f'<img src="{escape(badge_path)}" height="20" alt="price per million tokens for {escape(spec.display_name)}">'
        f'<img src="{escape("/badges/" + segment + "-context.svg")}" height="20" '
        f'alt="context window for {escape(spec.display_name)}" loading="lazy">'
        f'<img src="{escape("/badges/" + segment + "-sync.svg")}" height="20" '
        f'alt="last sync date for {escape(spec.display_name)}" loading="lazy">'
        "</div>"
    )
    embed = (
        f"![price per 1M]({absolute_url(config, badge_path)}) "
        f"![context]({absolute_url(config, '/badges/' + segment + '-context.svg')})"
    )

    body = (
        '<section class="hero">'
        f'<p class="eyebrow">{escape(spec.provider)} | {escape(spec.source)}</p>'
        f"<h1>{escape(spec.display_name)}</h1>"
        f'<p class="lede">{escape(format_price(spec.input_cost_per_million_usd))} per '
        f"million input tokens and "
        f"{escape(format_price(spec.output_cost_per_million_usd))} per million output "
        f"tokens, context {escape(humanize_tokens(spec.max_input_tokens)) if spec.max_input_tokens else 'n/a'}.</p>"
        '<div class="hero-actions">'
        f'<a class="button primary" href="/calculator/?model={escape(spec.canonical_slug)}">'
        "Run this model in the calculator</a>"
        f'<a class="button" href="{escape(api_model_path(segment))}">Model JSON</a>'
        "</div></section>"
        "<h2>Published terms</h2>"
        f'<dl class="facts">{fact_rows}</dl>'
        f"{stale_html}"
        f"{override_html}"
        "<h2>Cost at the default workload</h2>"
        f"{cost_html}"
        "<h2>Memory and badges</h2>"
        f"{vram_html}{badge_row}"
        "<h3>Embed the badges</h3>"
        f"<pre><code>{escape(embed)}</code></pre>"
        "<h2>Sources and API</h2>"
        "<p>Prices are read from the OpenRouter model list and the LiteLLM "
        "model_prices_and_context_window file; when both declare a model, the "
        "LiteLLM record wins. Every field on this page is also available as JSON.</p>"
        f'<pre><code>{escape("curl " + absolute_url(config, api_model_path(segment)))}</code></pre>'
    )
    offers: dict[str, object] = {}
    if spec.input_cost_per_million_usd is not None:
        offers = {
            "@type": "Offer",
            "price": f"{spec.input_cost_per_million_usd:.2f}",
            "priceCurrency": "USD",
            "url": page_url,
        }
    json_ld_payload: dict[str, object] = {
        "@context": "https://schema.org",
        "@type": "Product",
        "name": spec.display_name,
        "brand": {"@type": "Brand", "name": spec.provider},
        "description": (
            f"{spec.display_name} from {spec.provider}: "
            f"{format_price(spec.input_cost_per_million_usd)} per million input "
            f"tokens, context "
            f"{humanize_tokens(spec.max_input_tokens) if spec.max_input_tokens else 'n/a'}."
        ),
        "url": page_url,
    }
    if offers:
        json_ld_payload["offers"] = offers
    return _page(
        config,
        snapshot,
        title=f"{spec.display_name} price, context and VRAM | {config.site_title}",
        description=(
            f"{spec.display_name} costs {format_price(spec.input_cost_per_million_usd)} "
            f"per million input tokens and {format_price(spec.output_cost_per_million_usd)} "
            "per million output tokens"
            + (
                f", with a {humanize_tokens(spec.max_input_tokens)} token context window."
                if spec.max_input_tokens
                else "."
            )
        ),
        path=page_path,
        body=body,
        og_image=badge_path,
        json_ld=_json_ld(json_ld_payload),
    )


def _price_statuses(snapshot: DailySnapshot) -> dict[str, str]:
    """The published price status of every model in a snapshot.

    "accepted" is the ordinary case and claims nothing beyond acceptance
    from the feeds. "corroborated" marks a price whose anomaly a second
    source confirmed in the run that produced this snapshot, "overridden"
    a price a named manual override accepted, and "stale_quarantined" a
    price held back at its last accepted value. A held-back price outranks
    an acceptance for the same model: part of the record is stale.
    """
    model_slugs = {spec.canonical_slug for spec in snapshot.models}
    statuses = {slug: "accepted" for slug in model_slugs}
    for entry in snapshot.acceptance:
        if entry.canonical_slug not in model_slugs:
            continue
        if entry.status == "overridden":
            statuses[entry.canonical_slug] = "overridden"
        elif statuses[entry.canonical_slug] == "accepted":
            statuses[entry.canonical_slug] = "corroborated"
    for entry in snapshot.quarantine:
        if entry.canonical_slug in model_slugs:
            statuses[entry.canonical_slug] = "stale_quarantined"
    return statuses


def _held_fields(snapshot: DailySnapshot) -> dict[str, list[str]]:
    """The price fields held back per model, sorted, for API records."""
    held: dict[str, set[str]] = {}
    for entry in snapshot.quarantine:
        held.setdefault(entry.canonical_slug, set()).add(entry.field)
    return {slug: sorted(fields) for slug, fields in held.items()}


def api_model_path(segment: str) -> str:
    """Public JSON path for one model record."""
    return f"{API_ROOT}/models/{segment}.json"


def _model_api_record(
    spec: ModelSpec,
    config: SiteBuildConfig,
    segment: str,
    *,
    price_status: str = "accepted",
    held_fields: tuple[str, ...] = (),
) -> dict[str, object]:
    profile = _find_profile(config, spec.canonical_slug)
    record: dict[str, object] = {
        "canonical_slug": spec.canonical_slug,
        "display_name": spec.display_name,
        "provider": spec.provider,
        "source": spec.source,
        "price_status": price_status,
        "pricing": {
            "input_per_million_usd": spec.input_cost_per_million_usd,
            "output_per_million_usd": spec.output_cost_per_million_usd,
            "cache_read_per_million_usd": spec.cache_read_cost_per_million_usd,
        },
        "context": {
            "max_input_tokens": spec.max_input_tokens,
            "max_output_tokens": spec.max_output_tokens,
        },
        "open_weights": (
            {
                "parameters_billions": profile.parameter_count_billions,
                "license": profile.license,
                "layers": profile.architecture.num_layers,
                "hidden_size": profile.architecture.hidden_size,
                "kv_heads": profile.architecture.resolved_kv_heads(),
                "head_dim": profile.architecture.resolved_head_dim(),
            }
            if profile
            else None
        ),
        "aliases": list(spec.aliases),
        "urls": {
            "page": f"/models/{segment}.html",
            "json": api_model_path(segment),
            "badge_price": f"/badges/{segment}.svg",
            "badge_context": f"/badges/{segment}-context.svg",
            "badge_sync": f"/badges/{segment}-sync.svg",
        },
    }
    if held_fields:
        record["held_fields"] = list(held_fields)
    return record


def render_latest_api(
    snapshot: DailySnapshot,
    config: SiteBuildConfig,
    *,
    diff: LedgerDiff | None = None,
    sync_status: dict[str, object] | None = None,
) -> str:
    """The full dataset as deterministic JSON for programmatic consumers.

    When the build carries the daily sync's status record it is copied
    into the envelope as ``sync_status``: the last successful sync date
    and outcome are repository facts, published alongside the snapshot
    they describe, so an API consumer can tell a successful
    unchanged-data run from a missed one without guessing from the
    snapshot date alone.
    """
    snapshot = _require_snapshot(snapshot, "snapshot")
    config = _require_config(config)
    segments = model_segments(snapshot)
    model_slugs = {spec.canonical_slug for spec in snapshot.models}
    quarantined_slugs = sorted(
        {entry.canonical_slug for entry in snapshot.quarantine} & model_slugs
    )
    statuses = _price_statuses(snapshot)
    held_fields = _held_fields(snapshot)
    models = [
        _model_api_record(
            spec,
            config,
            segments[spec.canonical_slug],
            price_status=statuses[spec.canonical_slug],
            held_fields=tuple(held_fields.get(spec.canonical_slug, ())),
        )
        for spec in _sorted_specs(snapshot)
    ]
    snapshot_block: dict[str, object] = {
        "snapshot_id": snapshot.snapshot_id,
        "as_of_date": snapshot.as_of_date,
        "model_count": len(models),
        "quarantined_model_count": len(quarantined_slugs),
        "quarantined_models": quarantined_slugs,
    }
    # The full ledger and acceptance record travel with the envelope, so
    # an API consumer can see why a price is stale or how it was accepted,
    # not just the status word. Serialized exactly as in the snapshot
    # file, and only when non-empty.
    serialized = snapshot_to_dict(snapshot)
    if "quarantine" in serialized:
        snapshot_block["quarantine"] = serialized["quarantine"]
    if "acceptance" in serialized:
        snapshot_block["acceptance"] = serialized["acceptance"]
    payload: dict[str, object] = {
        "schema_version": API_SCHEMA_VERSION,
        "site": {
            "title": config.site_title,
            "description": config.site_description,
            "url": config.site_url,
        },
        "snapshot": snapshot_block,
        "gpus": [
            {
                "id": option.gpu_id,
                "name": option.name,
                "hourly_usd": option.hourly_usd,
                "vram_gib": option.vram_gib,
            }
            for option in config.gpu_options
        ],
        "simulator_defaults": {
            "quantization": config.simulator.default_quantization,
            "context_tokens": config.simulator.default_context,
            "gpu": config.default_gpu_id,
            "daily_token_volume": config.simulator.reference_daily_tokens,
            "input_token_share": config.simulator.input_token_share,
            "cache_hit_rate": config.simulator.cache_hit_rate,
            "retry_rate": config.simulator.retry_rate,
        },
        "endpoints": {
            "latest": f"{API_ROOT}/latest.json",
            "snapshot": (
                f"{API_ROOT}/snapshots/{slug_segment(snapshot.snapshot_id)}.json"
            ),
            "model_template": f"{API_ROOT}/models/{'{file_slug}'}.json",
            "feed": "/feed.xml",
            "sitemap": "/sitemap.xml",
        },
        "models": models,
        "changes": _diff_api_payload(diff),
    }
    if sync_status is not None:
        payload["sync_status"] = dict(sync_status)
    return json.dumps(payload, sort_keys=True, indent=2, ensure_ascii=False) + "\n"


def _diff_api_payload(diff: LedgerDiff | None) -> dict[str, object] | None:
    if diff is None:
        return None
    return {
        "previous_snapshot_id": diff.previous_snapshot_id,
        "current_snapshot_id": diff.current_snapshot_id,
        "empty": diff.is_empty,
        "price_changes": [
            {
                "canonical_slug": change.canonical_slug,
                "field": change.field,
                "old_value": change.old_value,
                "new_value": change.new_value,
                "change_ratio": change.change_ratio,
            }
            for change in diff.price_changes
        ],
        "structural_changes": [
            {
                "canonical_slug": change.canonical_slug,
                "change_type": change.change_type,
                "field": change.field,
                "old_value": change.old_value,
                "new_value": change.new_value,
            }
            for change in diff.structural_changes
        ],
    }


def render_changelog_api(
    snapshot: DailySnapshot,
    config: SiteBuildConfig,
    *,
    diff: LedgerDiff | None = None,
) -> str:
    """The changelog as deterministic JSON, mirroring the changelog page and feed."""
    snapshot = _require_snapshot(snapshot, "snapshot")
    config = _require_config(config)
    payload: dict[str, object] = {
        "schema_version": API_SCHEMA_VERSION,
        "site": {
            "title": config.site_title,
            "description": config.site_description,
            "url": config.site_url,
        },
        "snapshot": {
            "snapshot_id": snapshot.snapshot_id,
            "as_of_date": snapshot.as_of_date,
            "model_count": len(snapshot.models),
        },
        "changes": _diff_api_payload(diff),
    }
    return json.dumps(payload, sort_keys=True, indent=2, ensure_ascii=False) + "\n"


def render_changelog_page(
    snapshot: DailySnapshot,
    config: SiteBuildConfig,
    *,
    diff: LedgerDiff | None,
) -> str:
    """The changelog: every price and structure change in this snapshot."""
    snapshot = _require_snapshot(snapshot, "snapshot")
    config = _require_config(config)
    if diff is None:
        table = _empty_changes_note()
        count_note = "No previous snapshot to compare."
    else:
        rows = _change_rows(diff, model_segments(snapshot))
        table = (
            render_table(
                caption=(
                    f"Changes from {diff.previous_snapshot_id} to "
                    f"{diff.current_snapshot_id}"
                ),
                columns=(
                    ("model", "Model"),
                    ("field", "Field"),
                    ("old", "Before"),
                    ("new", "After"),
                    ("delta", "Delta"),
                ),
                rows=rows,
                numeric_columns=(2, 3, 4),
            )
            if rows
            else '<p class="note">No tracked field moved in this snapshot.</p>'
        )
        count_note = (
            f"{len(diff.price_changes)} price changes and "
            f"{len(diff.structural_changes)} structural changes."
        )
    body = (
        '<section class="hero">'
        f'<p class="eyebrow" id="{escape(snapshot.snapshot_id)}">'
        f"snapshot {escape(snapshot.snapshot_id)}</p>"
        "<h1>Changelog</h1>"
        f'<p class="lede">{escape(count_note)} Each row is a field that moved between '
        "the previous accepted snapshot and this one.</p>"
        '<div class="hero-actions">'
        '<a class="button primary" href="/feed.xml">Subscribe by RSS</a>'
        f'<a class="button" href="{escape(API_ROOT + "/latest.json")}">JSON API</a>'
        "</div></section>"
        f"{table}"
        "<h2>Reading the feed</h2>"
        "<p>The RSS feed carries one item per snapshot, so a feed reader shows the "
        "date a price moved rather than every page rebuild. Machine consumers "
        "should read the JSON API, which carries the signed change ratio for each "
        "field.</p>"
    )
    return _page(
        config,
        snapshot,
        title=f"Price and context changelog, {snapshot.as_of_date} | {config.site_title}",
        description=(
            f"Changes in snapshot {snapshot.snapshot_id} as of {snapshot.as_of_date}: "
            f"{count_note.rstrip('.')}."
        ),
        path="/changelog/",
        body=body,
    )


def simulator_payload(snapshot: DailySnapshot, config: SiteBuildConfig) -> dict[str, object]:
    """The data blob the calculator script reads. Mirrors the Python engine inputs."""
    snapshot = _require_snapshot(snapshot, "snapshot")
    config = _require_config(config)
    defaults = config.simulator
    statuses = _price_statuses(snapshot)
    models = []
    for spec in _sorted_specs(snapshot):
        profile = _find_profile(config, spec.canonical_slug)
        arch: dict[str, object] | None = None
        if profile is not None:
            architecture = profile.architecture
            arch = {
                "layers": architecture.num_layers,
                "hidden": architecture.hidden_size,
                "heads": architecture.num_attention_heads,
                "kv_heads": architecture.resolved_kv_heads(),
                "head_dim": architecture.resolved_head_dim(),
                "activation_multiplier": architecture.activation_multiplier,
            }
        models.append(
            {
                "slug": spec.canonical_slug,
                "name": spec.display_name,
                "input": spec.input_cost_per_million_usd,
                "output": spec.output_cost_per_million_usd,
                "cache": spec.cache_read_cost_per_million_usd,
                "price_status": statuses[spec.canonical_slug],
                "params_b": (
                    profile.parameter_count_billions if profile is not None else None
                ),
                "arch": arch,
            }
        )
    return {
        "gib": vram.GIB,
        "quant_bytes": dict(_QUANT_BYTES),
        "kv_bytes": dict(_KV_BYTES),
        "activation_bytes": _ACTIVATION_BYTES,
        "gpus": [
            {
                "id": option.gpu_id,
                "name": option.name,
                "hourly": option.hourly_usd,
                "vram_gib": option.vram_gib,
            }
            for option in config.gpu_options
        ],
        "models": models,
        "defaults": {
            "model": _default_model_slug(snapshot, config),
            "quant": defaults.default_quantization,
            "ctx": defaults.default_context,
            "gpu": config.default_gpu_id,
            "volume": defaults.reference_daily_tokens,
            "batch": defaults.batch_size,
            "input_share": defaults.input_token_share,
            "cache_hit": defaults.cache_hit_rate,
            "retry": defaults.retry_rate,
            "gpu_hours": defaults.gpu_hours_per_day,
            "request_input_tokens": defaults.request_input_tokens,
            "request_output_tokens": defaults.request_output_tokens,
        },
    }


def _sim_data_script(payload: dict[str, object]) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    encoded = encoded.replace("<", "\\u003c").replace("&", "\\u0026")
    return (
        '<script type="application/json" id="sim-data">' + encoded + "</script>"
    )


def _select(name: str, label: str, options: list[tuple[str, str]], selected: str) -> str:
    rendered = "".join(
        f'<option value="{escape(value)}"'
        + (' selected' if value == selected else "")
        + f">{escape(text)}</option>"
        for value, text in options
    )
    return (
        f'<div class="field"><label for="sim-{escape(name)}">{escape(label)}</label>'
        f'<select id="sim-{escape(name)}" name="{escape(name)}">{rendered}</select></div>'
    )


def _out_row(row_id: str, label: str, value: str) -> str:
    return (
        f'<div class="out-row"><span>{escape(label)}</span>'
        f'<strong id="{escape(row_id)}">{escape(value)}</strong></div>'
    )


def render_calculator_page(
    snapshot: DailySnapshot,
    config: SiteBuildConfig,
    *,
    query: str = "",
) -> str:
    """The interactive simulator: cost, VRAM, KV cache and break-even.

    The page ships the same inputs the Python engine uses and a script that
    recomputes on every change and on the ``?model=&quant=&ctx=&gpu=&volume=``
    query string, so a shared link opens the same scenario. Without the
    script, the server-rendered numbers for the parsed query remain readable.
    """
    snapshot = _require_snapshot(snapshot, "snapshot")
    config = _require_config(config)
    defaults = config.simulator
    parsed = parse_simulator_query(query, snapshot, config=config)
    result: SimulatorResult | None
    try:
        result = simulate(
            snapshot,
            parsed.model_slug,
            quantization=parsed.quantization,
            context_tokens=parsed.context_tokens,
            gpu_id=parsed.gpu_id,
            daily_token_volume=parsed.daily_token_volume,
            config=config,
        )
    except SimulatorQueryError as exc:
        result = None
        simulation_error: str | None = str(exc)
    else:
        simulation_error = None

    gpu = _find_gpu(config, parsed.gpu_id)
    statuses = _price_statuses(snapshot)
    model_options = [
        (
            spec.canonical_slug,
            spec.display_name
            + (
                " (stale price)"
                if statuses[spec.canonical_slug] == "stale_quarantined"
                else ""
            ),
        )
        for spec in _sorted_specs(snapshot)
    ]
    stale_note = ""
    if statuses.get(parsed.model_slug) == "stale_quarantined":
        stale_note = (
            '<p class="status bad">This model\'s prices are stale: they are '
            "the last accepted values, held back by the quarantine while "
            "the feed reports a change that is not yet verified. The "
            "numbers below use the held prices.</p>"
        )
    quant_options = [(quant, quant.upper()) for quant in defaults.quantizations]
    gpu_options = [(option.gpu_id, f"{option.name} at ${option.hourly_usd:.2f}/h") for option in config.gpu_options]

    if result is not None:
        memory_rows = (
            _out_row("out-weight", "Weights", _fmt_gib(result.weight_gib))
            + _out_row("out-kv", "KV cache", _fmt_gib(result.kv_cache_gib))
            + _out_row("out-act", "Activations", _fmt_gib(result.activation_gib))
            + _out_row("out-total", "Total VRAM", _fmt_gib(result.total_vram_gib))
            + _out_row("out-blended", "Blended cost / 1M tokens", f"${result.blended_per_million_usd:.4f}")
            + _out_row("out-request", "Reference request", _money(result.request_usd, 6))
            + _out_row("out-gpu-day", "GPU cost per day", _money(result.daily_gpu_cost_usd))
            + _out_row("out-api-day", "API cost per day", _money(result.daily_api_cost_usd))
            + _out_row(
                "out-breakeven",
                "Break-even volume",
                _fmt_tokens_per_day(result.break_even_daily_tokens),
            )
        )
        if result.fits is None:
            fit_text = (
                "No published architecture profile for this model; "
                "it is available through the hosted API only."
            )
            fit_class = "status"
        elif result.fits:
            fit_text = f"Fits in {gpu.name} ({gpu.vram_gib:g} GiB)."
            fit_class = "status good"
        else:
            fit_text = (
                f"Does not fit on 1 x {gpu.name} ({gpu.vram_gib:g} GiB): needs "
                f"{result.total_vram_gib:.2f} GiB, so it requires at least "
                f"{result.gpu_count} x {gpu.name}."
            )
            fit_class = "status bad"
        if result.self_host_cheaper is None:
            verdict_text = result.note or "Break-even unavailable."
            verdict_class = "status"
        elif result.self_host_cheaper:
            if result.gpu_count > 1:
                verdict_text = (
                    f"Self-hosting on {result.gpu_count} x {gpu.name} is cheaper "
                    "at this volume."
                )
            else:
                verdict_text = "Self-hosting is cheaper at this volume."
            verdict_class = "status good"
        else:
            verdict_text = "The hosted API is cheaper at this volume."
            verdict_class = "status bad"
    else:
        memory_rows = (
            _out_row("out-weight", "Weights", "n/a")
            + _out_row("out-kv", "KV cache", "n/a")
            + _out_row("out-act", "Activations", "n/a")
            + _out_row("out-total", "Total VRAM", "n/a")
            + _out_row("out-blended", "Blended cost / 1M tokens", "n/a")
            + _out_row("out-request", "Reference request", "n/a")
            + _out_row("out-gpu-day", "GPU cost per day", "n/a")
            + _out_row("out-api-day", "API cost per day", "n/a")
        )
        fit_text = "Cost inputs unavailable for this model."
        fit_class = "status bad"
        verdict_text = (
            f"Simulation failed for {parsed.model_slug}: {simulation_error}"
            if simulation_error
            else "Choose a model with a declared price."
        )
        verdict_class = "status bad"

    glance_rows: list[list[str]] = []
    glance_skips: list[tuple[str, str]] = []
    segments = model_segments(snapshot)
    for spec in _sorted_specs(snapshot):
        if not has_api_price(spec):
            glance_skips.append((spec.display_name, "no declared input and output price"))
            continue
        try:
            glance = simulate(
                snapshot,
                spec.canonical_slug,
                quantization=defaults.default_quantization,
                context_tokens=defaults.default_context,
                gpu_id=config.default_gpu_id,
                daily_token_volume=defaults.reference_daily_tokens,
                config=config,
            )
        except SimulatorQueryError as exc:
            glance_skips.append((spec.display_name, str(exc)))
            continue
        glance_rows.append(
            [
                _model_link(segments, spec),
                _fmt_gib(glance.total_vram_gib),
                (
                    "no profile"
                    if glance.fits is None
                    else ("yes" if glance.fits else "no")
                ),
                f"${glance.blended_per_million_usd:.4f}",
                _fmt_tokens_per_day(glance.break_even_daily_tokens),
            ]
        )
    glance_table = render_table(
        caption=(
            f"At {defaults.default_quantization.upper()}, {humanize_tokens(defaults.default_context)} "
            f"context and {gpu.name} at ${gpu.hourly_usd:.2f}/h held "
            f"{defaults.gpu_hours_per_day:g} h/day"
        ),
        columns=(
            ("model", "Model"),
            ("vram", "Total VRAM"),
            ("fits", "Fits"),
            ("blended", "Blended / 1M"),
            ("break_even", "Break-even"),
        ),
        rows=glance_rows,
        numeric_columns=(1, 3, 4),
    )
    if glance_skips:
        count = len(glance_skips)
        noun = "model" if count == 1 else "models"
        skipped_items = "".join(
            f"<li><strong>{escape(name)}</strong>: {escape(reason)}</li>"
            for name, reason in glance_skips
        )
        glance_table += (
            '<div class="note" id="glance-skipped">'
            f"<p>{count} {noun} left out of the table above, with the reason:</p>"
            f"<ul>{skipped_items}</ul></div>"
        )

    body = (
        '<section class="hero">'
        '<p class="eyebrow">cost, VRAM and break-even</p>'
        "<h1>When does a rented GPU beat the API?</h1>"
        '<p class="lede">Pick a model, a quantization, a context length and a GPU. '
        "The page computes resident weights, the KV cache, the activation working "
        "set, the effective price after cache hits and retries, and the daily token "
        "volume where the GPU costs the same as the API.</p></section>"
        '<form id="sim-form" class="sim" method="get" action="/calculator/">'
        '<div class="sim-form">'
        + _select("model", "Model", model_options, parsed.model_slug)
        + _select("quant", "Weights", quant_options, parsed.quantization)
        + '<div class="field"><label for="sim-ctx">Context tokens</label>'
        f'<input id="sim-ctx" name="ctx" type="number" min="1" step="1" '
        f'value="{parsed.context_tokens}"></div>'
        + _select("gpu", "GPU", gpu_options, parsed.gpu_id)
        + '<div class="field"><label for="sim-volume">Daily tokens</label>'
        f'<input id="sim-volume" name="volume" type="number" min="0" step="1000000" '
        f'value="{parsed.daily_token_volume:g}"></div>'
        '<button class="button primary" type="submit">Recalculate</button>'
        "</div>"
        "<div>"
        f'<div class="out">{memory_rows}</div>'
        '<p id="sim-error" class="status bad" hidden></p>'
        f'<p id="out-fit" class="{fit_class}">{escape(fit_text)}</p>'
        f'<p id="out-verdict" class="{verdict_class}">{escape(verdict_text)}</p>'
        f"{stale_note}"
        '<p class="note">GPU rates are reference rental prices declared in the site '
        "configuration, not live quotes. VRAM is an analytical estimate for "
        "batch 1 with fp16 KV cache.</p>"
        "</div></form>"
        "<h2>At a glance</h2>"
        f"{glance_table}"
        "<h2>Share a scenario</h2>"
        "<p>The current inputs are written back into the address bar as "
        "<code>?model=&amp;quant=&amp;ctx=&amp;gpu=&amp;volume=</code>, so the link "
        "reproduces the same numbers.</p>"
        f"{_sim_data_script(simulator_payload(snapshot, config))}"
        f"<script>{SIMULATOR_SCRIPT}</script>"
    )
    return _page(
        config,
        snapshot,
        title=f"GPU versus API break-even calculator | {config.site_title}",
        description=(
            "Estimate VRAM, KV cache, effective cost per million tokens and the "
            "daily token volume where a rented GPU is cheaper than a hosted API."
        ),
        path="/calculator/",
        body=body,
    )


def render_drift_page(
    snapshot: DailySnapshot,
    config: SiteBuildConfig,
    *,
    drift: DriftFeed | None,
    drift_error: str | None = None,
) -> str:
    """The drift bridge page: what the public open-weight feed says, and how it
    lines up with the price ledger."""
    snapshot = _require_snapshot(snapshot, "snapshot")
    config = _require_config(config)
    ledger_slugs = {spec.canonical_slug for spec in snapshot.models}
    if drift is None:
        reason = escape(drift_error) if drift_error else "not fetched for this build"
        table = (
            f'<p class="status bad">The public drift feed was not available: {reason}.</p>'
        )
        counts = "unavailable"
    else:
        rows = []
        for entry in drift.entries:
            in_ledger = entry.canonical_slug in ledger_slugs
            rows.append(
                [
                    escape(entry.canonical_slug),
                    (
                        "yes"
                        if entry.open_weights
                        else ("no" if entry.open_weights is False else "unknown")
                    ),
                    escape(entry.last_updated_utc or "n/a"),
                    escape(entry.notes or ""),
                    (
                        f'<span class="tag {"open" if in_ledger else ""}">'
                        f'{"in ledger" if in_ledger else "not priced"}</span>'
                    ),
                ]
            )
        table = render_table(
            caption=(
                f"Drift feed {drift.source_url}, hash {drift.feed_hash[:12]}, "
                f"generated {drift.generated_at_utc or 'unknown'}"
            ),
            columns=(
                ("model", "Model"),
                ("open", "Open weights"),
                ("updated", "Last update"),
                ("notes", "Note"),
                ("ledger", "Priced here"),
            ),
            rows=rows,
        )
        matched = sum(1 for entry in drift.entries if entry.canonical_slug in ledger_slugs)
        counts = (
            f"{drift.model_count} models in the drift feed, "
            f"{matched} of them priced in this ledger"
        )
    body = (
        '<section class="hero">'
        '<p class="eyebrow">open-weight drift</p>'
        "<h1>Which open models moved, and which ones we can price.</h1>"
        f'<p class="lede">{escape(counts)}. The drift feed is a public JSON file on '
        "Hugging Face, fetched with a bounded, token-free GET; nothing private is "
        "sent.</p></section>"
        f"{table}"
        "<h2>Feed contract</h2>"
        "<p>The bridge accepts an object with a <code>models</code> array; each "
        "entry needs <code>canonical_slug</code> and may carry "
        "<code>open_weights</code>, <code>last_updated_utc</code> and "
        "<code>notes</code>. An entry that breaks the contract fails the build "
        "instead of being dropped.</p>"
    )
    return _page(
        config,
        snapshot,
        title=f"Open-weight drift against the price ledger | {config.site_title}",
        description=(
            "Open-weight model drift from the public Hugging Face feed, matched "
            "against the models this ledger prices."
        ),
        path="/drift/",
        body=body,
    )


def _rfc822(as_of_date: str) -> str:
    try:
        parsed = date.fromisoformat(as_of_date)
    except ValueError:
        raise SiteBuildError(
            f"snapshot as_of_date must be ISO-8601, got {as_of_date!r}"
        ) from None
    moment = datetime(parsed.year, parsed.month, parsed.day, tzinfo=UTC)
    return format_datetime(moment, usegmt=True)


def render_rss_feed(
    snapshot: DailySnapshot,
    config: SiteBuildConfig,
    *,
    diff: LedgerDiff | None = None,
) -> str:
    """RSS 2.0 with one item per snapshot, newest first."""
    snapshot = _require_snapshot(snapshot, "snapshot")
    config = _require_config(config)
    published = _rfc822(snapshot.as_of_date)
    entries: list[str] = []
    if diff is not None and not diff.is_empty:
        parts = []
        for change in diff.price_changes[:20]:
            _, delta = _change_tag(change)
            old = "none" if change.old_value is None else f"{change.old_value:g}"
            new = "none" if change.new_value is None else f"{change.new_value:g}"
            parts.append(
                f"{change.canonical_slug} {change.field} {old} to {new} ({delta})"
            )
        for change in diff.structural_changes[:20]:
            parts.append(
                f"{change.canonical_slug} {change.change_type} {change.field or '-'}"
            )
        summary = "; ".join(parts)
    elif diff is not None:
        summary = "No price or context changes in this snapshot."
    else:
        summary = "First snapshot in the series."
    total_models = len(snapshot.models)
    priced_models = sum(1 for model in snapshot.models if has_api_price(model))
    title = (
        f"Snapshot {snapshot.snapshot_id}: {total_models} models tracked "
        f"({priced_models} fully priced)"
    )
    link = absolute_url(config, f"/changelog/#{snapshot.snapshot_id}")
    entries.append(
        "    <item>\n"
        f"      <title>{xml_escape(title)}</title>\n"
        f"      <link>{xml_escape(link)}</link>\n"
        f"      <guid isPermaLink=\"false\">{xml_escape('snapshot:' + snapshot.snapshot_id)}</guid>\n"
        f"      <pubDate>{xml_escape(published)}</pubDate>\n"
        f"      <description>{xml_escape(summary)}</description>\n"
        "    </item>"
    )
    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<rss version="2.0" xmlns:atom="http://www.w3.org/2005/Atom">\n'
        "  <channel>\n"
        f"    <title>{xml_escape(config.site_title + ' changelog')}</title>\n"
        f"    <link>{xml_escape(config.site_url + '/changelog/')}</link>\n"
        f"    <description>{xml_escape(config.site_description)}</description>\n"
        "    <language>en</language>\n"
        f"    <lastBuildDate>{xml_escape(published)}</lastBuildDate>\n"
        f"    <atom:link href={quoteattr(absolute_url(config, '/feed.xml'))} "
        'rel="self" type="application/rss+xml"/>\n'
        + "\n".join(entries)
        + "\n  </channel>\n</rss>\n"
    )


def render_sitemap(
    snapshot: DailySnapshot,
    config: SiteBuildConfig,
) -> str:
    """sitemap.xml listing every indexable page with its last modification date."""
    snapshot = _require_snapshot(snapshot, "snapshot")
    config = _require_config(config)
    segments = model_segments(snapshot)
    lastmod = snapshot.as_of_date
    paths: list[tuple[str, str, str]] = [
        ("/", "1.0", "weekly"),
        ("/calculator/", "0.9", "weekly"),
        ("/changelog/", "0.7", "daily"),
        ("/drift/", "0.5", "daily"),
    ]
    for spec in _sorted_specs(snapshot):
        paths.append((f"/models/{segments[spec.canonical_slug]}.html", "0.8", "weekly"))
    entries = "".join(
        "  <url>\n"
        f"    <loc>{xml_escape(absolute_url(config, path))}</loc>\n"
        f"    <lastmod>{xml_escape(lastmod)}</lastmod>\n"
        f"    <changefreq>{xml_escape(change_frequency)}</changefreq>\n"
        f"    <priority>{xml_escape(priority)}</priority>\n"
        "  </url>\n"
        for path, priority, change_frequency in paths
    )
    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n'
        f"{entries}</urlset>\n"
    )


def render_robots(config: SiteBuildConfig) -> str:
    """robots.txt pointing crawlers at the sitemap."""
    config = _require_config(config)
    return (
        "User-agent: *\n"
        "Allow: /\n"
        "Disallow: /api/v1/snapshots/\n"
        f"Sitemap: {absolute_url(config, '/sitemap.xml')}\n"
    )


def render_badges(
    snapshot: DailySnapshot,
    config: SiteBuildConfig,
    *,
    segments: dict[str, str] | None = None,
) -> dict[str, str]:
    """Every SVG badge, keyed by site-absolute path.

    Badge files use the collision-free segment mapping, exactly like the
    pages and JSON records, so two slugs that sanitize alike still get
    distinct badge files instead of overwriting each other.
    """
    snapshot = _require_snapshot(snapshot, "snapshot")
    config = _require_config(config)
    if segments is None:
        segments = model_segments(snapshot)
    badges: dict[str, str] = {}
    statuses = _price_statuses(snapshot)
    for spec in _sorted_specs(snapshot):
        segment = segments[spec.canonical_slug]
        badges[f"/badges/{segment}.svg"] = render_price_badge(
            spec, price_status=statuses[spec.canonical_slug]
        )
        badges[f"/badges/{segment}-context.svg"] = render_context_badge(spec)
        badges[f"/badges/{segment}-sync.svg"] = render_sync_badge(snapshot)
    return badges


_SAFE_SEGMENT = re.compile(r"[A-Za-z0-9._-]+")


def _validate_relative_path(path: str) -> str:
    if not isinstance(path, str) or not path:
        raise SiteBuildError(f"output path must be a non-empty string, got {path!r}")
    if path.startswith("/") or "\\" in path:
        raise SiteBuildError(f"output path must be relative and use slashes, got {path!r}")
    segments = path.split("/")
    for segment in segments:
        if segment in ("", ".", ".."):
            raise SiteBuildError(f"output path has an unsafe segment: {path!r}")
        if not _SAFE_SEGMENT.fullmatch(segment):
            raise SiteBuildError(f"output path has an unsafe segment: {path!r}")
    if path.endswith(".tmp"):
        raise SiteBuildError(f"output path collides with the atomic writer: {path!r}")
    return path


def site_asset_paths() -> tuple[str, ...]:
    """Static assets that are not derived from data."""
    return ("/assets/site.css",)


def render_site_files(
    snapshot: DailySnapshot,
    config: SiteBuildConfig,
    *,
    diff: LedgerDiff | None = None,
    drift: DriftFeed | None = None,
    drift_error: str | None = None,
    include_snapshots: bool = True,
    sync_status: dict[str, object] | None = None,
) -> dict[str, bytes]:
    """Render every file of the site in memory, keyed by relative path."""
    snapshot = _require_snapshot(snapshot, "snapshot")
    config = _require_config(config)
    segments = model_segments(snapshot)
    latest = render_latest_api(snapshot, config, diff=diff, sync_status=sync_status)
    files: dict[str, str] = {
        "index.html": render_index_page(snapshot, config, diff=diff, sync_status=sync_status),
        "calculator/index.html": render_calculator_page(snapshot, config),
        "changelog/index.html": render_changelog_page(snapshot, config, diff=diff),
        "drift/index.html": render_drift_page(
            snapshot, config, drift=drift, drift_error=drift_error
        ),
        "assets/site.css": SITE_CSS,
        "api/v1/latest.json": latest,
        "api/v1/changelog.json": render_changelog_api(snapshot, config, diff=diff),
        "api/models.json": latest,
        "feed.xml": render_rss_feed(snapshot, config, diff=diff),
        "rss.xml": render_rss_feed(snapshot, config, diff=diff),
        "sitemap.xml": render_sitemap(snapshot, config),
        "robots.txt": render_robots(config),
    }
    if include_snapshots:
        files[f"api/v1/snapshots/{slug_segment(snapshot.snapshot_id)}.json"] = latest
    statuses = _price_statuses(snapshot)
    held_fields = _held_fields(snapshot)
    for spec in _sorted_specs(snapshot):
        segment = segments[spec.canonical_slug]
        files[f"models/{segment}.html"] = render_model_page(
            snapshot, spec.canonical_slug, config, segments=segments
        )
        record = _model_api_record(
            spec,
            config,
            segment,
            price_status=statuses[spec.canonical_slug],
            held_fields=tuple(held_fields.get(spec.canonical_slug, ())),
        )
        files[api_model_path(segment).lstrip("/")] = (
            json.dumps(record, sort_keys=True, indent=2, ensure_ascii=False) + "\n"
        )
    files.update(
        {
            path.lstrip("/"): svg
            for path, svg in render_badges(
                snapshot, config, segments=segments
            ).items()
        }
    )
    encoded: dict[str, bytes] = {}
    for path, text in files.items():
        _validate_relative_path(path)
        encoded[path] = text.encode("utf-8")
    return encoded


def build_site(
    snapshot: DailySnapshot,
    config: SiteBuildConfig,
    output_dir: str | Path,
    *,
    diff: LedgerDiff | None = None,
    drift: DriftFeed | None = None,
    drift_error: str | None = None,
    sync_status: dict[str, object] | None = None,
) -> tuple[str, ...]:
    """Render the site and write it atomically; return the written paths.

    Rendering and path validation happen before the first write, so a failure
    leaves the existing output directory as it was.
    """
    files = render_site_files(
        snapshot,
        config,
        diff=diff,
        drift=drift,
        drift_error=drift_error,
        sync_status=sync_status,
    )
    root = Path(output_dir)
    if root.exists() and not root.is_dir():
        raise SiteBuildError(f"output path {root} exists and is not a directory")
    written: list[str] = []
    for path in sorted(files):
        try:
            atomic_write_bytes(root / path, files[path])
        except OSError as exc:
            raise SiteBuildError(f"cannot write {path}: {exc}") from exc
        written.append(path)
    return tuple(written)


def build_site_from_snapshots(
    previous: DailySnapshot | None,
    current: DailySnapshot,
    config: SiteBuildConfig,
    output_dir: str | Path,
    *,
    drift: DriftFeed | None = None,
    drift_error: str | None = None,
    sync_status: dict[str, object] | None = None,
) -> tuple[str, ...]:
    """Build the site from a snapshot pair, diffing them for the changelog."""
    current = _require_snapshot(current, "current")
    if previous is not None:
        previous = _require_snapshot(previous, "previous")
        diff = diff_snapshots(previous, current)
    else:
        diff = None
    return build_site(
        current,
        config,
        output_dir,
        diff=diff,
        drift=drift,
        drift_error=drift_error,
        sync_status=sync_status,
    )


__all__ = [
    "API_ROOT",
    "API_SCHEMA_VERSION",
    "PRICE_FIELDS",
    "ArchitectureProfile",
    "GpuOption",
    "SimulatorDefaults",
    "SimulatorQuery",
    "SimulatorResult",
    "SiteBuildConfig",
    "absolute_url",
    "build_site",
    "build_site_from_snapshots",
    "has_api_price",
    "match_architecture_profile",
    "model_segments",
    "parse_simulator_query",
    "render_badges",
    "render_calculator_page",
    "render_changelog_api",
    "render_changelog_page",
    "render_drift_page",
    "render_index_page",
    "render_latest_api",
    "render_model_page",
    "render_robots",
    "render_rss_feed",
    "render_site_files",
    "render_sitemap",
    "simulate",
    "simulator_payload",
]
