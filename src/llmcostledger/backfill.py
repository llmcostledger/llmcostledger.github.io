"""Bounded miner for 18 months of historical LiteLLM price snapshots.

Two GitHub endpoints are used: the Commits API to enumerate commits that
touched the price file inside a window, and the raw content host to read the
file at each commit SHA. Both go through a Transport so the network call,
byte cap and deadline are explicit and testable; the default transport reuses
io_guard.fetch_bounded_bytes.

Every commit is passed through an Anchor Sanity Check before its snapshot is
accepted: the payload must be a JSON object, carry at least min_model_count
models, normalize without a schema failure through the M1 normalizer, and
still contain every anchor model. A failure raises AnchorSanityError naming
the SHA and the reason, never a silent skip.

The clock is injected: callers pass now_utc, so the 18-month window and the
snapshot ids are reproducible. GITHUB_TOKEN is read from the environment when
present and raises the API rate limit; it is never logged, echoed or written.
"""

from __future__ import annotations

import calendar
import json
import os
import re
import urllib.error
import urllib.parse
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any, Protocol

from . import normalizer
from .errors import AnchorSanityError, BackfillError, SchemaValidationError
from .io_guard import fetch_bounded_bytes
from .models import DailySnapshot, ModelSpec

GITHUB_API_BASE = "https://api.github.com"
RAW_CONTENT_BASE = "https://raw.githubusercontent.com"
LITELLM_REPO = "BerriAI/litellm"
LITELLM_PRICES_PATH = "model_prices_and_context_window.json"
TOKEN_ENV_VAR = "GITHUB_TOKEN"

_SHA_PATTERN = re.compile(r"^[0-9a-f]{7,40}$")
_MAX_MONTHS = 240


class Transport(Protocol):
    """Minimal JSON GET transport; implementations must honour both bounds."""

    def get_json(
        self,
        url: str,
        *,
        headers: Mapping[str, str],
        max_bytes: int,
        timeout_s: float,
    ) -> Any:
        """Return decoded JSON or raise a typed error."""


class UrllibTransport:
    """Default transport over io_guard's bounded HTTP reader."""

    def get_json(
        self,
        url: str,
        *,
        headers: Mapping[str, str],
        max_bytes: int,
        timeout_s: float,
    ) -> Any:
        try:
            raw = fetch_bounded_bytes(
                url, max_bytes=max_bytes, timeout_s=timeout_s, headers=dict(headers)
            )
        except urllib.error.HTTPError as exc:
            raise BackfillError(
                f"HTTP {exc.code} from GitHub for {_redact(url)}"
            ) from exc
        try:
            return json.loads(raw)
        except json.JSONDecodeError as exc:
            raise BackfillError(
                f"response from {_redact(url)} is not valid JSON: {exc.msg}"
            ) from exc


@dataclass(frozen=True)
class BackfillConfig:
    """Bounds and anchor expectations for one backfill run."""

    repo: str = LITELLM_REPO
    path: str = LITELLM_PRICES_PATH
    months: int = 18
    per_page: int = 100
    max_pages: int = 100
    max_bytes_per_response: int = 16_000_000
    timeout_s: float = 30.0
    min_model_count: int = 100
    anchor_models: tuple[str, ...] = (
        "gpt-4o",
        "claude-3-5-sonnet",
        "deepseek-chat",
    )

    def __post_init__(self) -> None:
        for name in ("months", "per_page", "max_pages", "max_bytes_per_response"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int):
                raise BackfillError(f"{name} must be an integer, got {value!r}")
        if not 1 <= self.months <= _MAX_MONTHS:
            raise BackfillError(
                f"months must be within [1, {_MAX_MONTHS}], got {self.months}"
            )
        if not 1 <= self.per_page <= 100:
            raise BackfillError(f"per_page must be within [1, 100], got {self.per_page}")
        if self.max_pages < 1:
            raise BackfillError(f"max_pages must be at least 1, got {self.max_pages}")
        if self.max_bytes_per_response < 1:
            raise BackfillError(
                "max_bytes_per_response must be at least 1, "
                f"got {self.max_bytes_per_response}"
            )
        if not isinstance(self.timeout_s, (int, float)) or self.timeout_s <= 0:
            raise BackfillError(f"timeout_s must be positive, got {self.timeout_s!r}")
        if self.min_model_count < 1:
            raise BackfillError(
                f"min_model_count must be at least 1, got {self.min_model_count}"
            )
        if not self.repo.strip() or "/" not in self.repo:
            raise BackfillError(f"repo must be 'owner/name', got {self.repo!r}")
        if not self.path.strip():
            raise BackfillError("path must be non-empty")
        for anchor in self.anchor_models:
            if not anchor or anchor != normalizer.canonical_slug(anchor):
                raise BackfillError(
                    f"anchor model {anchor!r} is not in canonical slug form"
                )


@dataclass(frozen=True)
class CommitRef:
    """One commit that touched the price file inside the window."""

    sha: str
    committed_at_utc: str


@dataclass(frozen=True)
class AnchorReport:
    """Evidence that one commit's payload passed the anchor sanity check."""

    sha: str
    model_count: int
    normalized_count: int
    anchors_present: tuple[str, ...]


@dataclass(frozen=True)
class BackfillResult:
    """A completed run, including whether it ran authenticated."""

    repo: str
    path: str
    since_utc: str
    until_utc: str
    authenticated: bool
    commits_seen: int
    anchors: tuple[AnchorReport, ...]
    snapshots: tuple[DailySnapshot, ...] = field(default_factory=tuple)


def github_token_from_env(environ: Mapping[str, str] | None = None) -> str | None:
    """Read GITHUB_TOKEN if set; returns None in unauthenticated mode."""
    source = os.environ if environ is None else environ
    raw = source.get(TOKEN_ENV_VAR)
    if raw is None or not raw.strip():
        return None
    return raw.strip()


def _redact(url: str) -> str:
    """Drop any query string from a URL before it can reach a message."""
    return urllib.parse.urlsplit(url)._replace(query="").geturl()


def _auth_headers(token: str | None) -> dict[str, str]:
    headers = {
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
        "User-Agent": "llmcostledger-backfill",
    }
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return headers


def _require_aware(value: datetime, name: str) -> datetime:
    if value.tzinfo is None or value.tzinfo.utcoffset(value) is None:
        raise BackfillError(f"{name} must be timezone-aware, got naive {value!r}")
    return value.astimezone(UTC)


def _iso_utc(value: datetime) -> str:
    return value.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def subtract_months(value: datetime, months: int) -> datetime:
    """Subtract whole months, clamping the day to the target month's length."""
    if months < 0:
        raise BackfillError(f"months must be non-negative, got {months}")
    month_index = value.year * 12 + (value.month - 1) - months
    year, month_zero = divmod(month_index, 12)
    if year < 1:
        raise BackfillError(f"month arithmetic fell below year 1: {value!r}")
    day = min(value.day, calendar.monthrange(year, month_zero + 1)[1])
    return value.replace(year=year, month=month_zero + 1, day=day)


def window_bounds(now_utc: datetime, months: int) -> tuple[str, str]:
    """Return the ISO-8601 UTC window (since, until) for the backfill."""
    current = _require_aware(now_utc, "now_utc")
    return _iso_utc(subtract_months(current, months)), _iso_utc(current)


def _commits_url(config: BackfillConfig, since_utc: str, until_utc: str, page: int) -> str:
    query = urllib.parse.urlencode(
        {
            "path": config.path,
            "since": since_utc,
            "until": until_utc,
            "per_page": str(config.per_page),
            "page": str(page),
        }
    )
    return f"{GITHUB_API_BASE}/repos/{config.repo}/commits?{query}"


def _raw_url(config: BackfillConfig, sha: str) -> str:
    quoted = urllib.parse.quote(config.path, safe="/")
    return f"{RAW_CONTENT_BASE}/{config.repo}/{sha}/{quoted}"


def _parse_commit(item: Any) -> CommitRef:
    if not isinstance(item, dict):
        raise BackfillError(f"commit entry must be an object, got {type(item).__name__}")
    sha = item.get("sha")
    if not isinstance(sha, str) or not _SHA_PATTERN.match(sha):
        raise BackfillError(f"commit entry has an invalid sha: {sha!r}")
    commit = item.get("commit")
    if not isinstance(commit, dict):
        raise BackfillError(f"commit {sha} has no commit object")
    committer = commit.get("committer") or commit.get("author")
    if not isinstance(committer, dict):
        raise BackfillError(f"commit {sha} has no committer or author block")
    date_text = committer.get("date")
    if not isinstance(date_text, str):
        raise BackfillError(f"commit {sha} has no ISO date")
    try:
        parsed = datetime.fromisoformat(date_text)
    except ValueError as exc:
        raise BackfillError(f"commit {sha} has an unparsable date: {date_text!r}") from exc
    return CommitRef(sha=sha, committed_at_utc=_iso_utc(_require_aware(parsed, "date")))


def list_commits(
    transport: Transport,
    config: BackfillConfig,
    since_utc: str,
    until_utc: str,
    token: str | None = None,
) -> list[CommitRef]:
    """Enumerate commits touching config.path, newest first, deduplicated by SHA.

    Pagination stops at the first short page and raises rather than looping
    past max_pages.
    """
    headers = _auth_headers(token)
    seen: dict[str, CommitRef] = {}
    for page in range(1, config.max_pages + 1):
        url = _commits_url(config, since_utc, until_utc, page)
        payload = transport.get_json(
            url,
            headers=headers,
            max_bytes=config.max_bytes_per_response,
            timeout_s=config.timeout_s,
        )
        if not isinstance(payload, list):
            raise BackfillError(
                f"commits page {page} for {config.repo} must be a list, "
                f"got {type(payload).__name__}"
            )
        for item in payload:
            commit = _parse_commit(item)
            seen.setdefault(commit.sha, commit)
        if len(payload) < config.per_page:
            return list(seen.values())
    raise BackfillError(
        f"commit pagination reached max_pages={config.max_pages} for {config.repo}; "
        "narrow the window or raise the bound"
    )


def fetch_snapshot(
    transport: Transport,
    config: BackfillConfig,
    sha: str,
    token: str | None = None,
) -> dict[str, Any]:
    """Read the price file at one commit SHA through the bounded transport."""
    if not isinstance(sha, str) or not _SHA_PATTERN.match(sha):
        raise BackfillError(f"invalid commit sha: {sha!r}")
    payload = transport.get_json(
        _raw_url(config, sha),
        headers=_auth_headers(token),
        max_bytes=config.max_bytes_per_response,
        timeout_s=config.timeout_s,
    )
    if not isinstance(payload, dict):
        raise AnchorSanityError(
            f"commit {sha}: price file must be a JSON object, "
            f"got {type(payload).__name__}"
        )
    return payload


def normalize_snapshot(
    sha: str, committed_at_utc: str, payload: Mapping[str, Any]
) -> tuple[DailySnapshot, list[ModelSpec]]:
    """Normalize one historical payload into a deterministic snapshot."""
    specs: list[ModelSpec] = []
    for model_key, entry in payload.items():
        if not isinstance(model_key, str) or not model_key:
            raise AnchorSanityError(
                f"commit {sha}: model key must be a non-empty string, got {model_key!r}"
            )
        if not isinstance(entry, dict):
            raise AnchorSanityError(
                f"commit {sha}: entry {model_key!r} must be an object, "
                f"got {type(entry).__name__}"
            )
        if normalizer.is_schema_documentation_entry(model_key, entry):
            # The file's schema template (sample_spec) is documentation, not
            # a model; historical snapshots carry it too, so skip it cleanly.
            continue
        try:
            specs.append(normalizer.normalize_litellm_entry(model_key, entry))
        except SchemaValidationError as exc:
            raise AnchorSanityError(
                f"commit {sha}: entry {model_key!r} failed schema validation: {exc}"
            ) from exc
    merged = normalizer.resolve_alias_collisions(specs)
    if not merged:
        raise AnchorSanityError(f"commit {sha}: payload normalized to zero models")
    snapshot = DailySnapshot(
        as_of_date=committed_at_utc[:10],
        snapshot_id=f"litellm@{sha}",
        models=tuple(merged),
    )
    return snapshot, merged


def check_anchor(
    config: BackfillConfig,
    sha: str,
    payload: Mapping[str, Any],
    committed_at_utc: str,
) -> tuple[AnchorReport, DailySnapshot]:
    """Apply the anchor sanity checks to one commit's payload.

    Checks, in order: object shape (enforced by fetch_snapshot), a minimum model
    count, schema-valid normalization, and presence of every anchor model.
    """
    model_count = len(payload)
    if model_count < config.min_model_count:
        raise AnchorSanityError(
            f"commit {sha}: {model_count} models is below "
            f"min_model_count={config.min_model_count}"
        )
    snapshot, merged = normalize_snapshot(sha, committed_at_utc, payload)
    slugs = {spec.canonical_slug for spec in merged}
    missing = [anchor for anchor in config.anchor_models if anchor not in slugs]
    if missing:
        raise AnchorSanityError(
            f"commit {sha}: anchor models missing after normalization: "
            + ", ".join(sorted(missing))
        )
    report = AnchorReport(
        sha=sha,
        model_count=model_count,
        normalized_count=len(merged),
        anchors_present=tuple(
            sorted(anchor for anchor in config.anchor_models if anchor in slugs)
        ),
    )
    return report, snapshot


def run_backfill(
    transport: Transport,
    config: BackfillConfig,
    now_utc: datetime,
    token: str | None = None,
) -> BackfillResult:
    """Mine every commit in the window, anchor-checking and normalizing each.

    The result records authenticated=False when no token is supplied, so an
    unauthenticated run is never mistaken for a rate-limited failure.
    """
    since_utc, until_utc = window_bounds(now_utc, config.months)
    commits = list_commits(transport, config, since_utc, until_utc, token)
    reports: list[AnchorReport] = []
    snapshots: list[DailySnapshot] = []
    for commit in commits:
        payload = fetch_snapshot(transport, config, commit.sha, token)
        report, snapshot = check_anchor(
            config, commit.sha, payload, commit.committed_at_utc
        )
        reports.append(report)
        snapshots.append(snapshot)
    return BackfillResult(
        repo=config.repo,
        path=config.path,
        since_utc=since_utc,
        until_utc=until_utc,
        authenticated=token is not None,
        commits_seen=len(commits),
        anchors=tuple(reports),
        snapshots=tuple(snapshots),
    )


def run_backfill_from_env(
    transport: Transport,
    config: BackfillConfig,
    now_utc: datetime,
    environ: Mapping[str, str] | None = None,
) -> BackfillResult:
    """run_backfill with GITHUB_TOKEN taken from the environment when present."""
    return run_backfill(
        transport, config, now_utc, token=github_token_from_env(environ)
    )


def window_start(now_utc: datetime, months: int) -> datetime:
    """Start instant of the window, for callers that need the datetime form."""
    return subtract_months(_require_aware(now_utc, "now_utc"), months)


__all__ = [
    "GITHUB_API_BASE",
    "LITELLM_PRICES_PATH",
    "LITELLM_REPO",
    "RAW_CONTENT_BASE",
    "TOKEN_ENV_VAR",
    "AnchorReport",
    "BackfillConfig",
    "BackfillResult",
    "CommitRef",
    "Transport",
    "UrllibTransport",
    "check_anchor",
    "fetch_snapshot",
    "github_token_from_env",
    "list_commits",
    "normalize_snapshot",
    "run_backfill",
    "run_backfill_from_env",
    "subtract_months",
    "window_bounds",
    "window_start",
]
