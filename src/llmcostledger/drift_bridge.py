"""Bridge to a public Hugging Face Space serving drift_feed.json.

The feed is fetched with a plain bounded GET: an explicit byte cap and timeout
from io_guard, and a fixed header set that never carries a credential. The
bridge is zero-token by construction - DriftBridgeConfig has no token field,
public_headers() emits only Accept and User-Agent, and nothing here reads the
environment or a file for a secret.

The feed schema is deliberately small and version-tolerant: an object with a
"models" list; each entry needs a canonical_slug and may carry open_weights,
last_updated_utc and notes. Unknown keys are ignored so a Space can add fields
without breaking the bridge, but a wrong type or a repeated slug is an error,
never a silent skip.
"""

from __future__ import annotations

import json
import math
import urllib.error
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Protocol
from urllib.parse import urlsplit

from .canonical import sha256_canonical
from .errors import CanonicalizationError, DriftBridgeError
from .io_guard import fetch_bounded_bytes
from .normalizer import canonical_slug

DEFAULT_DRIFT_FEED_URL = "https://llmcostledger-drift.hf.space/drift_feed.json"
HF_SPACE_SUFFIX = ".hf.space"
HF_HOSTS: tuple[str, ...] = ("huggingface.co",)
PUBLIC_USER_AGENT = "llmcostledger-drift-bridge/0.1"


def public_headers() -> dict[str, str]:
    """Return the exact headers used for the public feed. Never carries a token."""
    return {
        "Accept": "application/json",
        "User-Agent": PUBLIC_USER_AGENT,
    }


@dataclass(frozen=True)
class DriftBridgeConfig:
    """Where to fetch the drift feed and how tightly to bound the GET."""

    url: str = DEFAULT_DRIFT_FEED_URL
    max_bytes: int = 2_000_000
    timeout_s: float = 15.0

    def __post_init__(self) -> None:
        _validate_public_url(self.url)
        max_bytes = self.max_bytes
        if isinstance(max_bytes, bool) or not isinstance(max_bytes, int) or max_bytes < 1:
            raise DriftBridgeError(
                f"max_bytes must be a positive integer, got {max_bytes!r}"
            )
        timeout_s = self.timeout_s
        if isinstance(timeout_s, bool) or not isinstance(timeout_s, (int, float)):
            raise DriftBridgeError(f"timeout_s must be a number, got {timeout_s!r}")
        if not math.isfinite(float(timeout_s)) or float(timeout_s) <= 0:
            raise DriftBridgeError(
                f"timeout_s must be finite and positive, got {timeout_s!r}"
            )


def _validate_public_url(url: object) -> str:
    if not isinstance(url, str) or not url:
        raise DriftBridgeError(f"url must be a non-empty string, got {url!r}")
    parts = urlsplit(url)
    if parts.scheme != "https":
        raise DriftBridgeError(f"drift feed url must use https, got {url!r}")
    if parts.username is not None or parts.password is not None:
        raise DriftBridgeError("drift feed url must not carry credentials")
    host = (parts.hostname or "").lower()
    if host in HF_HOSTS or host.endswith(HF_SPACE_SUFFIX):
        return url
    raise DriftBridgeError(
        f"drift feed host must be a Hugging Face Space or huggingface.co, got {host!r}"
    )


class DriftTransport(Protocol):
    """Minimal HTTP JSON transport; tests inject an offline stand-in."""

    def get_json(
        self,
        url: str,
        *,
        headers: Mapping[str, str],
        max_bytes: int,
        timeout_s: float,
    ) -> object: ...


class UrllibTransport:
    """Default transport: bounded GET through io_guard, then JSON decoding."""

    def get_json(
        self,
        url: str,
        *,
        headers: Mapping[str, str],
        max_bytes: int,
        timeout_s: float,
    ) -> object:
        try:
            raw = fetch_bounded_bytes(
                url,
                max_bytes=max_bytes,
                timeout_s=timeout_s,
                headers=dict(headers),
            )
        except urllib.error.HTTPError as exc:
            raise DriftBridgeError(
                f"HTTP {exc.code} while fetching {url}"
            ) from exc
        try:
            return json.loads(raw.decode("utf-8"))
        except UnicodeDecodeError as exc:
            raise DriftBridgeError(f"response from {url} is not UTF-8") from exc
        except json.JSONDecodeError as exc:
            raise DriftBridgeError(f"response from {url} is not valid JSON") from exc


@dataclass(frozen=True)
class DriftEntry:
    """One model's drift record from the public feed."""

    canonical_slug: str
    open_weights: bool | None = None
    last_updated_utc: str | None = None
    notes: str | None = None


@dataclass(frozen=True)
class DriftFeed:
    """A parsed drift feed with a canonical hash for change detection."""

    source_url: str
    generated_at_utc: str | None
    entries: tuple[DriftEntry, ...]
    feed_hash: str

    @property
    def model_count(self) -> int:
        return len(self.entries)

    @property
    def slugs(self) -> tuple[str, ...]:
        return tuple(entry.canonical_slug for entry in self.entries)


def _require_mapping(value: object, name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise DriftBridgeError(f"{name} must be a JSON object, got {type(value).__name__}")
    return value


def _optional_str(entry: Mapping[str, Any], field: str, slug: str) -> str | None:
    value = entry.get(field)
    if value is None:
        return None
    if not isinstance(value, str):
        raise DriftBridgeError(f"drift entry {slug!r} field {field} must be a string")
    return value


def parse_drift_feed(payload: object, *, source_url: str) -> DriftFeed:
    """Validate and freeze one drift_feed.json payload."""
    _validate_public_url(source_url)
    mapping = _require_mapping(payload, "drift feed")
    raw_models = mapping.get("models")
    if not isinstance(raw_models, list):
        raise DriftBridgeError(
            f"drift feed 'models' must be a list, got {type(raw_models).__name__}"
        )
    generated_at = mapping.get("generated_at_utc")
    if generated_at is not None and (
        not isinstance(generated_at, str) or not generated_at
    ):
        raise DriftBridgeError(
            "drift feed 'generated_at_utc' must be a non-empty string"
        )
    entries: list[DriftEntry] = []
    seen: set[str] = set()
    for index, raw in enumerate(raw_models):
        if not isinstance(raw, Mapping):
            raise DriftBridgeError(
                f"drift feed models[{index}] must be an object, "
                f"got {type(raw).__name__}"
            )
        raw_slug = raw.get("canonical_slug")
        if not isinstance(raw_slug, str) or not raw_slug:
            raise DriftBridgeError(
                f"drift feed models[{index}] has no canonical_slug"
            )
        slug = canonical_slug(raw_slug)
        if slug in seen:
            raise DriftBridgeError(f"drift feed repeats model {slug!r}")
        seen.add(slug)
        open_weights = raw.get("open_weights")
        if open_weights is not None and not isinstance(open_weights, bool):
            raise DriftBridgeError(
                f"drift entry {slug!r} field open_weights must be a boolean"
            )
        notes = _optional_str(raw, "notes", slug)
        last_updated = _optional_str(raw, "last_updated_utc", slug)
        if last_updated is not None and not last_updated:
            raise DriftBridgeError(
                f"drift entry {slug!r} field last_updated_utc must not be empty"
            )
        entries.append(
            DriftEntry(
                canonical_slug=slug,
                open_weights=open_weights,
                last_updated_utc=last_updated,
                notes=notes,
            )
        )
    entries.sort(key=lambda item: item.canonical_slug)
    try:
        feed_hash = sha256_canonical(payload)
    except CanonicalizationError as exc:
        raise DriftBridgeError(f"drift feed is not canonicalizable: {exc}") from exc
    return DriftFeed(
        source_url=source_url,
        generated_at_utc=generated_at,
        entries=tuple(entries),
        feed_hash=feed_hash,
    )


def fetch_drift_feed(
    transport: DriftTransport,
    config: DriftBridgeConfig | None = None,
) -> DriftFeed:
    """Fetch and parse the public drift feed with a zero-token bounded GET."""
    if config is None:
        config = DriftBridgeConfig()
    if not isinstance(config, DriftBridgeConfig):
        raise DriftBridgeError(
            f"config must be a DriftBridgeConfig, got {type(config).__name__}"
        )
    payload = transport.get_json(
        config.url,
        headers=public_headers(),
        max_bytes=config.max_bytes,
        timeout_s=config.timeout_s,
    )
    return parse_drift_feed(payload, source_url=config.url)


__all__ = [
    "DEFAULT_DRIFT_FEED_URL",
    "DriftBridgeConfig",
    "DriftEntry",
    "DriftFeed",
    "DriftTransport",
    "UrllibTransport",
    "fetch_drift_feed",
    "parse_drift_feed",
    "public_headers",
]
