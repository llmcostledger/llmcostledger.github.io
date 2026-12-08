#!/usr/bin/env python3
"""Decide whether the deployed site matches the committed sync state.

The daily sync workflow runs this helper once, after the commit step, as
its only deployment decision. It compares two things against the live
site's latest.json: the committed snapshot id, and the complete sync
status record (sync_status.json) exactly as committed. Comparing only
the snapshot id is not enough: a run that changes no prices still
commits a fresh status record (a new last-success date), and the site
owes a redeploy so the published record matches the committed one.

States:

- "current": the site serves the committed snapshot and, when a status
  record is committed, the identical record. No deploy is owed.
- "stale": the site provably serves something else (a different
  snapshot, a missing status record, or a different record). A Pages
  deploy is owed.
- "unknown": the live response could not be read or parsed, or the
  pieces needed for the comparison are absent or malformed. Unknown is
  never a reason to dispatch a deploy: a probe that cannot read the
  site must not guess.

Local input problems (the committed snapshot or status file exists but
cannot be parsed) are different from a bad live response: they mean
the repository state itself is broken, so the helper exits with code 2
and lets the workflow step fail visibly.

Standard library only. The module is importable so the test suite can
exercise the decision logic directly.
"""

from __future__ import annotations

import argparse
import http.client
import json
import sys
import urllib.request
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

DEFAULT_URL = "https://llmcostledger.github.io/api/v1/latest.json"
MAX_BYTES = 25_000_000
TIMEOUT_S = 20.0

CURRENT = "current"
STALE = "stale"
UNKNOWN = "unknown"

_MALFORMED = object()

Transport = Callable[[str, int, float], bytes]


class ReconcileError(Exception):
    """A committed local input exists but cannot be read or parsed."""


def load_committed_snapshot_id(path: Path) -> str:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise ReconcileError(f"cannot read committed snapshot {path}: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise ReconcileError(f"committed snapshot {path} is not valid JSON: {exc}") from exc
    snapshot_id = extract_snapshot_id(payload)
    if snapshot_id is None:
        raise ReconcileError(f"committed snapshot {path} has no snapshot_id")
    return snapshot_id


def load_committed_status(path: Path) -> dict[str, Any] | None:
    """The committed sync status record, or None when no record exists."""
    if not path.exists():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise ReconcileError(f"cannot read committed sync status {path}: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise ReconcileError(f"committed sync status {path} is not valid JSON: {exc}") from exc
    if not isinstance(payload, dict):
        raise ReconcileError(f"committed sync status {path} is not a JSON object")
    return payload


def extract_snapshot_id(payload: object) -> str | None:
    """The snapshot id a latest.json payload reports, or None.

    Accepts the API envelope (``snapshot.snapshot_id``) and a bare
    snapshot object (``snapshot_id``); anything unrecognized yields
    None, mirroring the SDK's probe so both read the same shapes.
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


def extract_sync_status(payload: object) -> Any:
    """The sync status record a latest.json payload carries.

    Returns the record dict, None when the payload has no ``sync_status``
    key (a site built before the record was published, or one built
    without it), and a malformed marker when the key is present but is
    not an object: present-but-wrong-shaped is not the same as absent,
    and neither can be compared safely.
    """
    if not isinstance(payload, Mapping):
        return _MALFORMED
    if "sync_status" not in payload:
        return None
    value = payload["sync_status"]
    if isinstance(value, dict):
        return value
    return _MALFORMED


def decide(
    committed_snapshot_id: str,
    committed_status: Mapping[str, Any] | None,
    deployed_payload: object,
) -> str:
    """Classify the deployed site against the committed state.

    ``deployed_payload`` is the parsed live latest.json, or None when
    the fetch or the JSON parse failed. The full status record is
    compared as a whole: the site builder copies the committed record
    into the payload verbatim, so any difference — a field, a date, an
    extra key — means the site was built from a different record.
    """
    if deployed_payload is None or not isinstance(deployed_payload, Mapping):
        return UNKNOWN
    deployed_id = extract_snapshot_id(deployed_payload)
    if deployed_id is None:
        return UNKNOWN
    deployed_status = extract_sync_status(deployed_payload)
    if deployed_status is _MALFORMED:
        return UNKNOWN
    if deployed_id != committed_snapshot_id:
        return STALE
    if committed_status is not None:
        if deployed_status is None:
            return STALE
        if dict(deployed_status) != dict(committed_status):
            return STALE
    return CURRENT


def _urllib_transport(url: str, max_bytes: int, timeout_s: float) -> bytes:
    request = urllib.request.Request(
        url, headers={"User-Agent": "llmcostledger-deploy-reconcile"}
    )
    with urllib.request.urlopen(request, timeout=timeout_s) as response:
        return response.read(max_bytes + 1)


def fetch_payload(
    url: str,
    *,
    transport: Transport | None = None,
    max_bytes: int = MAX_BYTES,
    timeout_s: float = TIMEOUT_S,
) -> object:
    """Fetch and parse the live latest.json; None on any failure.

    A site that cannot be read, an oversized body, and a body that is
    not JSON all yield None, which the decision treats as "unknown":
    never a dispatch reason and never a failure of the calling run.
    """
    fetch = transport if transport is not None else _urllib_transport
    try:
        raw = fetch(url, max_bytes, timeout_s)
    except (OSError, http.client.HTTPException, ValueError):
        # Any transport failure (DNS, connection, timeout, malformed
        # HTTP) means the site could not be read: unknown, not stale.
        return None
    if len(raw) > max_bytes:
        return None
    try:
        return json.loads(raw)
    except (json.JSONDecodeError, UnicodeDecodeError, ValueError):
        return None


def main(argv: list[str] | None = None, *, transport: Transport | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Compare the committed snapshot and sync status record "
        "with the deployed site and print the reconciliation state."
    )
    parser.add_argument("--snapshot", required=True, help="committed snapshot JSON file")
    parser.add_argument(
        "--sync-status",
        default=None,
        help="committed sync status JSON file (absent file means no record)",
    )
    parser.add_argument("--url", default=DEFAULT_URL, help="deployed latest.json URL")
    parser.add_argument("--json", action="store_true", help="print a JSON report")
    args = parser.parse_args(argv)

    try:
        committed_id = load_committed_snapshot_id(Path(args.snapshot))
        committed_status = (
            load_committed_status(Path(args.sync_status))
            if args.sync_status
            else None
        )
    except ReconcileError as exc:
        print(f"deploy reconcile: {exc}", file=sys.stderr)
        return 2

    payload = fetch_payload(args.url, transport=transport)
    state = decide(committed_id, committed_status, payload)
    deployed_id = extract_snapshot_id(payload) if payload is not None else None
    deployed_status = extract_sync_status(payload) if payload is not None else None
    if deployed_status is _MALFORMED:
        deployed_status = None
    if args.json:
        print(
            json.dumps(
                {
                    "state": state,
                    "committed_snapshot_id": committed_id,
                    "deployed_snapshot_id": deployed_id,
                    "committed_sync_status": committed_status,
                    "deployed_sync_status": deployed_status,
                },
                indent=2,
                sort_keys=True,
            )
        )
    else:
        print(
            f"committed snapshot {committed_id}; deployed snapshot "
            f"{deployed_id or 'unknown'}; state {state}",
            file=sys.stderr,
        )
        print(state)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
