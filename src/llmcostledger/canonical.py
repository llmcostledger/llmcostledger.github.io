"""Deterministic canonical JSON encoding and hashing.

Same input always yields the same bytes: sorted keys, fixed separators,
no insignificant whitespace, and loud rejection of NaN/Infinity.
"""

from __future__ import annotations

import hashlib
import json
import math
from typing import Any

from .errors import CanonicalizationError

MAX_DEPTH = 64


def _check_finite(value: Any, path: str, depth: int) -> None:
    if depth > MAX_DEPTH:
        raise CanonicalizationError(
            f"canonical encoding exceeded MAX_DEPTH={MAX_DEPTH} at {path}"
        )
    if isinstance(value, bool):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise CanonicalizationError(f"non-finite float at {path}: {value!r}")
        return
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise CanonicalizationError(f"non-string dict key at {path}: {key!r}")
            _check_finite(item, f"{path}.{key}", depth + 1)
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            _check_finite(item, f"{path}[{index}]", depth + 1)


def canonical_dumps(obj: Any) -> str:
    """Encode to canonical JSON text with sorted keys and finite floats only."""
    _check_finite(obj, "$", 0)
    return json.dumps(
        obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    )


def canonical_dumpb(obj: Any) -> bytes:
    """Encode to canonical JSON bytes (UTF-8)."""
    return canonical_dumps(obj).encode("utf-8")


def sha256_canonical(obj: Any) -> str:
    """Return the sha256 hex digest of the canonical JSON encoding."""
    return hashlib.sha256(canonical_dumpb(obj)).hexdigest()
