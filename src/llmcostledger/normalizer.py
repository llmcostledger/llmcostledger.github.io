"""Version-tolerant schema normalization and canonical alias resolution.

Accepts OpenRouter /api/v1/models entries and LiteLLM
model_prices_and_context_window.json entries in both legacy and modern
schemas, and maps provider-specific aliases to canonical slugs.
"""

from __future__ import annotations

import math
import re
from typing import Any

from .errors import SchemaValidationError
from .models import ModelSpec

_COST_PER_MILLION = 1_000_000.0

# Known provider prefixes stripped from model identifiers to reach the
# canonical slug.
_PROVIDER_PREFIXES = (
    "anthropic/",
    "openai/",
    "google/",
    "meta-llama/",
    "mistralai/",
    "deepseek-ai/",
    "deepseek/",
    "qwen/",
    "cohere/",
    "x-ai/",
    "xai/",
    "amazon/",
    "microsoft/",
    "nousresearch/",
    "01-ai/",
    "ai21/",
    "perplexity/",
    "gradio/",
    " Together/",
)

# Canonical slug families used for alias collapse: each pattern maps any
# dated/aliased variant onto the canonical family slug.
_ALIAS_FAMILIES: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"^claude-3[.-]5-sonnet(-\d{8})?$"), "claude-3-5-sonnet"),
    (re.compile(r"^claude-3[.-]5-haiku(-\d{8})?$"), "claude-3-5-haiku"),
    (re.compile(r"^claude-3-opus(-\d{8})?$"), "claude-3-opus"),
    (re.compile(r"^claude-3-sonnet(-\d{8})?$"), "claude-3-sonnet"),
    (re.compile(r"^claude-3-haiku(-\d{8})?$"), "claude-3-haiku"),
    (re.compile(r"^gpt-4o-mini(-\d{4}-\d{2}-\d{2})?$"), "gpt-4o-mini"),
    (re.compile(r"^gpt-4o(-\d{4}-\d{2}-\d{2})?$"), "gpt-4o"),
    (re.compile(r"^llama-3\.1-(\d+)b-instruct(-bf16)?(-\d{5})?$"), r"llama-3.1-\1b-instruct"),
    (re.compile(r"^llama-3\.1-70b-versatile$"), "llama-3.1-70b-instruct"),
    (re.compile(r"^deepseek-chat(-\d{6})?$"), "deepseek-chat"),
    (re.compile(r"^deepseek-reasoner(-\d{6})?$"), "deepseek-reasoner"),
)


def _fail(entry: dict[str, Any], message: str) -> SchemaValidationError:
    name = entry.get("id") or entry.get("model") or entry.get("name") or "<unknown>"
    return SchemaValidationError(f"entry {name!r}: {message}")


def _require_finite_nonnegative(value: Any, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise SchemaValidationError(f"field {field!r} must be a number, got {value!r}")
    number = float(value)
    if not math.isfinite(number):
        raise SchemaValidationError(f"field {field!r} must be finite, got {number}")
    if number < 0:
        raise SchemaValidationError(f"field {field!r} must be non-negative, got {number}")
    return number


def _require_nonnegative_int(value: Any, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise SchemaValidationError(f"field {field!r} must be an integer, got {value!r}")
    if value < 0:
        raise SchemaValidationError(f"field {field!r} must be non-negative, got {value}")
    return value


def canonical_slug(identifier: str) -> str:
    """Map a provider-qualified or dated identifier to its canonical slug."""
    text = identifier.strip().lower()
    for prefix in _PROVIDER_PREFIXES:
        if text.startswith(prefix):
            text = text[len(prefix) :]
            break
    text = text.replace("_", "-")
    for pattern, family in _ALIAS_FAMILIES:
        matched = pattern.match(text)
        if matched:
            return pattern.sub(family, text)
    return text


def provider_of(identifier: str) -> str:
    """Extract the provider prefix from an identifier, if any."""
    text = identifier.strip().lower()
    for prefix in _PROVIDER_PREFIXES:
        if text.startswith(prefix):
            return prefix.rstrip("/")
    return "unknown"


def _price_per_million(raw_cost: Any, field: str) -> float:
    """Convert a per-token price to per-million, validating it."""
    # Known M1 limitation: the magnitude heuristic below cannot tell a per-token
    # price from a genuine per-million price under 1.0, so a true 0.5 per-million
    # value is scaled to 500. Both feeds are documented in per-token units, so
    # this is accepted until a per-entry unit flag is available.
    per_token = _require_finite_nonnegative(raw_cost, field)
    return per_token * _COST_PER_MILLION if per_token < 1.0 else per_token


def _optional_price_per_million(entry: dict[str, Any], field: str) -> float | None:
    raw = entry.get(field)
    if raw is None:
        return None
    return _price_per_million(raw, field)


def normalize_openrouter_entry(entry: dict[str, Any]) -> ModelSpec:
    """Normalize one OpenRouter /api/v1/models entry.

    OpenRouter reports pricing per token under entry["pricing"] with keys
    "prompt", "completion" and optionally "input_cache_read".
    """
    if not isinstance(entry, dict):
        raise SchemaValidationError("OpenRouter entry must be a JSON object")
    model_id = entry.get("id")
    if not isinstance(model_id, str) or not model_id.strip():
        raise _fail(entry, "missing required string field 'id'")
    pricing = entry.get("pricing")
    if not isinstance(pricing, dict):
        raise _fail(entry, "missing required object field 'pricing'")

    slug = canonical_slug(model_id)
    context_length = entry.get("context_length")
    max_input = (
        _require_nonnegative_int(context_length, "context_length")
        if context_length is not None
        else None
    )
    return ModelSpec(
        canonical_slug=slug,
        display_name=str(entry.get("name") or model_id),
        provider=provider_of(model_id),
        source="openrouter",
        input_cost_per_million_usd=_optional_price_per_million(pricing, "prompt"),
        output_cost_per_million_usd=_optional_price_per_million(pricing, "completion"),
        cache_read_cost_per_million_usd=_optional_price_per_million(
            pricing, "input_cache_read"
        ),
        max_input_tokens=max_input,
        max_output_tokens=None,
        aliases=(model_id.strip().lower(),),
    )


def normalize_litellm_entry(identifier: str, entry: dict[str, Any]) -> ModelSpec:
    """Normalize one LiteLLM model_prices_and_context_window.json entry.

    Modern schema: max_input_tokens, max_output_tokens,
    cache_read_input_token_cost. Legacy schema: a single max_tokens and
    max_input_tokens absent.
    """
    if not isinstance(entry, dict):
        raise SchemaValidationError("LiteLLM entry must be a JSON object")
    if not isinstance(identifier, str) or not identifier.strip():
        raise SchemaValidationError("LiteLLM entry key must be a non-empty string")

    slug = canonical_slug(identifier)

    max_output = entry.get("max_output_tokens")
    max_input = entry.get("max_input_tokens")
    legacy_max = entry.get("max_tokens")
    if max_input is None and legacy_max is not None:
        # Legacy schema: one context window, use it as the input bound.
        max_input = legacy_max
    if max_output is None and legacy_max is not None and max_input is None:
        max_output = legacy_max
    input_value = (
        _require_nonnegative_int(max_input, "max_input_tokens") if max_input is not None else None
    )
    output_value = (
        _require_nonnegative_int(max_output, "max_output_tokens")
        if max_output is not None
        else None
    )

    return ModelSpec(
        canonical_slug=slug,
        display_name=str(entry.get("display_name") or identifier),
        provider=provider_of(identifier),
        source="litellm",
        input_cost_per_million_usd=_optional_price_per_million(
            entry, "input_cost_per_token"
        ),
        output_cost_per_million_usd=_optional_price_per_million(
            entry, "output_cost_per_token"
        ),
        cache_read_cost_per_million_usd=_optional_price_per_million(
            entry, "cache_read_input_token_cost"
        ),
        max_input_tokens=input_value,
        max_output_tokens=output_value,
        aliases=(identifier.strip().lower(),),
    )


def resolve_alias_collisions(specs: list[ModelSpec]) -> list[ModelSpec]:
    """Collapse records sharing a canonical slug deterministically.

    Precedence: litellm beats openrouter (it carries explicit cache-read
    costs), then the lexicographically smallest alias wins as the display
    identity; context windows merge to the larger known bound.
    """
    by_slug: dict[str, ModelSpec] = {}
    for spec in sorted(specs, key=lambda s: (0 if s.source == "litellm" else 1, s.aliases)):
        existing = by_slug.get(spec.canonical_slug)
        if existing is None:
            by_slug[spec.canonical_slug] = spec
            continue
        merged_aliases = tuple(
            sorted(set(existing.aliases) | set(spec.aliases))
        )
        merged = ModelSpec(
            canonical_slug=spec.canonical_slug,
            display_name=existing.display_name,
            provider=existing.provider,
            source=existing.source,
            input_cost_per_million_usd=(
                existing.input_cost_per_million_usd
                if existing.input_cost_per_million_usd is not None
                else spec.input_cost_per_million_usd
            ),
            output_cost_per_million_usd=(
                existing.output_cost_per_million_usd
                if existing.output_cost_per_million_usd is not None
                else spec.output_cost_per_million_usd
            ),
            cache_read_cost_per_million_usd=(
                existing.cache_read_cost_per_million_usd
                if existing.cache_read_cost_per_million_usd is not None
                else spec.cache_read_cost_per_million_usd
            ),
            max_input_tokens=_max_optional(existing.max_input_tokens, spec.max_input_tokens),
            max_output_tokens=_max_optional(
                existing.max_output_tokens, spec.max_output_tokens
            ),
            aliases=merged_aliases,
        )
        by_slug[spec.canonical_slug] = merged
    return sorted(by_slug.values(), key=lambda s: s.canonical_slug)


def _max_optional(a: int | None, b: int | None) -> int | None:
    if a is None:
        return b
    if b is None:
        return a
    return max(a, b)
