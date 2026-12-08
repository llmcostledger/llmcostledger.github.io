"""Dataset export for a ledger snapshot.

Every export writes JSONL with the standard library only, so the module works
on a bare interpreter with no installed extras. Parquet is written as well
when `pyarrow` is importable; otherwise the JSONL column set stands in, and the
manifest records why Parquet was not produced. Rows carry the snapshot
identity, so several exports can be concatenated without losing provenance.

No wall clock is read: every timestamp comes from the snapshot. Files are
written through atomic replace, and every byte cap is explicit.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from . import io_guard, sdk
from .canonical import canonical_dumps
from .errors import CostLedgerError, ExportError
from .models import DailySnapshot

DEFAULT_OUTPUT_DIR = "hf_dataset"
DEFAULT_DATASET_ID = "llmcostledger/llm-pricing-snapshot"
MAX_SNAPSHOT_BYTES = 8_000_000
MAX_EXPORT_BYTES = 64_000_000

ROW_FIELDS: tuple[str, ...] = (
    "canonical_slug",
    "display_name",
    "provider",
    "source",
    "input_cost_per_million_usd",
    "output_cost_per_million_usd",
    "cache_read_cost_per_million_usd",
    "max_input_tokens",
    "max_output_tokens",
    "aliases",
    "as_of_date",
    "snapshot_id",
    "price_status",
)

_INT_FIELDS = frozenset({"max_input_tokens", "max_output_tokens"})
_STRING_FIELDS = frozenset(
    {"canonical_slug", "display_name", "provider", "source", "aliases", "as_of_date", "snapshot_id", "price_status"}
)
_FLOAT_FIELDS = frozenset(
    {
        "input_cost_per_million_usd",
        "output_cost_per_million_usd",
        "cache_read_cost_per_million_usd",
    }
)


@dataclass(frozen=True)
class ExportResult:
    """Files written by one export and how Parquet was produced."""

    output_dir: str
    snapshot_id: str
    as_of_date: str
    digest: str
    row_count: int
    jsonl_path: str
    parquet_path: str | None
    parquet_status: str
    dataset_card_path: str
    manifest_path: str


def _require_snapshot(value: object, name: str) -> DailySnapshot:
    if not isinstance(value, DailySnapshot):
        raise ExportError(f"{name} must be a DailySnapshot, got {type(value).__name__}")
    return value


def snapshot_rows(snapshot: DailySnapshot) -> tuple[dict[str, Any], ...]:
    """One flat row per model, ordered by canonical slug."""
    snapshot = _require_snapshot(snapshot, "snapshot")
    quarantined = {entry.canonical_slug for entry in snapshot.quarantine}
    accepted: dict[str, str] = {}
    for entry in snapshot.acceptance:
        if entry.status == "overridden":
            accepted[entry.canonical_slug] = "overridden"
        elif entry.canonical_slug not in accepted:
            accepted[entry.canonical_slug] = "corroborated"
    rows: list[dict[str, Any]] = []
    for spec in sorted(snapshot.models, key=lambda item: item.canonical_slug):
        rows.append(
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
                "aliases": "|".join(spec.aliases),
                "as_of_date": snapshot.as_of_date,
                "snapshot_id": snapshot.snapshot_id,
                "price_status": (
                    "stale_quarantined"
                    if spec.canonical_slug in quarantined
                    else accepted.get(spec.canonical_slug, "accepted")
                ),
            }
        )
    return tuple(rows)


def render_jsonl(rows: Sequence[dict[str, Any]]) -> bytes:
    """Newline-delimited canonical JSON, one row per line."""
    if not rows:
        raise ExportError("cannot export an empty row set")
    lines: list[str] = []
    for index, row in enumerate(rows):
        if not isinstance(row, dict):
            raise ExportError(f"row {index} must be a mapping, got {type(row).__name__}")
        missing = [field for field in ROW_FIELDS if field not in row]
        if missing:
            raise ExportError(f"row {index} is missing fields: {', '.join(missing)}")
        lines.append(canonical_dumps(row))
    data = ("\n".join(lines) + "\n").encode("utf-8")
    if len(data) > MAX_EXPORT_BYTES:
        raise ExportError(
            f"JSONL export is {len(data)} bytes, above MAX_EXPORT_BYTES={MAX_EXPORT_BYTES}"
        )
    return data


def _arrow_schema(pyarrow: Any) -> Any:
    types: list[tuple[str, Any]] = []
    for field in ROW_FIELDS:
        if field in _INT_FIELDS:
            types.append((field, pyarrow.int64()))
        elif field in _FLOAT_FIELDS:
            types.append((field, pyarrow.float64()))
        elif field in _STRING_FIELDS:
            types.append((field, pyarrow.string()))
        else:
            raise ExportError(f"row field {field!r} has no declared Arrow type")
    return pyarrow.schema(types)


def _load_parquet_backend() -> tuple[tuple[Any, Any] | None, str]:
    """Return (pyarrow, pyarrow.parquet) or None plus the reason it is absent."""
    try:
        import pyarrow
        import pyarrow.parquet
    except ImportError as exc:
        return None, f"pyarrow not installed: {exc}"
    except OSError as exc:
        return None, f"pyarrow failed to load: {type(exc).__name__}: {exc}"
    return (pyarrow, pyarrow.parquet), "available"


def render_parquet(
    rows: Sequence[dict[str, Any]],
    backend: tuple[Any, Any],
) -> bytes:
    """Encode rows as a Snappy-compressed Parquet file in memory."""
    pyarrow, parquet = backend
    if not rows:
        raise ExportError("cannot export an empty row set")
    try:
        table = pyarrow.Table.from_pylist(list(rows), schema=_arrow_schema(pyarrow))
        sink = pyarrow.BufferOutputStream()
        parquet.write_table(table, sink, compression="snappy")
        data = sink.getvalue().to_pybytes()
    except pyarrow.ArrowException as exc:
        raise ExportError(f"parquet encoding failed: {exc}") from exc
    if len(data) > MAX_EXPORT_BYTES:
        raise ExportError(
            f"parquet export is {len(data)} bytes, above MAX_EXPORT_BYTES={MAX_EXPORT_BYTES}"
        )
    return data


def render_dataset_card(
    snapshot: DailySnapshot,
    row_count: int,
    *,
    digest: str,
    dataset_id: str,
    parquet_available: bool = False,
) -> str:
    """A dataset card describing one exported snapshot.

    The YAML frontmatter declares exactly one data file under
    ``configs.data_files``: the Parquet file when it was emitted, otherwise
    the JSONL file. The manifest is metadata about the export, never a data
    file, so it is kept out of the config on purpose.
    """
    snapshot = _require_snapshot(snapshot, "snapshot")
    if not isinstance(snapshot.snapshot_id, str) or not snapshot.snapshot_id:
        raise ExportError("snapshot_id must be a non-empty string")
    if not isinstance(row_count, int) or isinstance(row_count, bool) or row_count < 1:
        raise ExportError(f"row_count must be a positive integer, got {row_count!r}")
    data_file = "snapshot.parquet" if parquet_available else "snapshot.jsonl"
    frontmatter = (
        "---\n"
        "configs:\n"
        "- config_name: default\n"
        "  data_files:\n"
        "  - split: train\n"
        f"    path: {data_file}\n"
        "---\n"
        "\n"
    )
    fields = "\n".join(f"- `{field}`" for field in ROW_FIELDS)
    return (
        frontmatter
        + f"# {dataset_id}\n"
        "\n"
        "Daily snapshot of published large language model prices, context windows\n"
        "and cache-read rates, exported from the llmcostledger ledger.\n"
        "\n"
        "## Provenance\n"
        "\n"
        f"- snapshot id: `{snapshot.snapshot_id}`\n"
        f"- as of date: `{snapshot.as_of_date}`\n"
        f"- models: {row_count}\n"
        f"- canonical sha256: `{digest}`\n"
        "\n"
        "## Files\n"
        "\n"
        "- `snapshot.jsonl`: one canonical JSON object per line, standard library only.\n"
        "- `snapshot.parquet`: the same rows when pyarrow was available.\n"
        "- `dataset_manifest.json`: format, row count and export status.\n"
        "\n"
        "## Columns\n"
        "\n"
        f"{fields}\n"
        "\n"
        "Prices are US dollars per one million tokens; `aliases` joins several\n"
        "names with a pipe character. Missing prices are null rather than zero.\n"
        "`price_status` is `stale_quarantined` for a model whose prices are the\n"
        "last accepted values, held back because the latest feed reported a\n"
        "change that no second source corroborated; `corroborated` for a price\n"
        "whose change a second source confirmed in the sync run that produced\n"
        "this snapshot; `overridden` for a price a named manual override\n"
        "accepted; and `accepted` for every other model. Only `corroborated`\n"
        "means two sources agreed; `accepted` claims nothing beyond that.\n"
    )


def _manifest(
    *,
    snapshot: DailySnapshot,
    row_count: int,
    digest: str,
    parquet_status: str,
    dataset_id: str,
) -> dict[str, Any]:
    return {
        "dataset_id": dataset_id,
        "snapshot_id": snapshot.snapshot_id,
        "as_of_date": snapshot.as_of_date,
        "row_count": row_count,
        "quarantined_model_count": len(
            {entry.canonical_slug for entry in snapshot.quarantine}
        ),
        "corroborated_model_count": len(
            {
                entry.canonical_slug
                for entry in snapshot.acceptance
                if entry.status == "corroborated"
            }
        ),
        "overridden_model_count": len(
            {
                entry.canonical_slug
                for entry in snapshot.acceptance
                if entry.status == "overridden"
            }
        ),
        "canonical_sha256": digest,
        "fields": list(ROW_FIELDS),
        "formats": ["jsonl", "parquet"] if parquet_status == "available" else ["jsonl"],
        "parquet_status": parquet_status,
        "parquet_required": False,
    }


def export_snapshot(
    snapshot: DailySnapshot,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
    *,
    dataset_id: str = DEFAULT_DATASET_ID,
    parquet: bool = True,
) -> ExportResult:
    """Write JSONL, Parquet when possible, the dataset card and a manifest."""
    snapshot = _require_snapshot(snapshot, "snapshot")
    if not isinstance(dataset_id, str) or "/" not in dataset_id:
        raise ExportError(
            f"dataset_id must be an '<owner>/<name>' string, got {dataset_id!r}"
        )
    root = Path(output_dir)
    if root.exists() and not root.is_dir():
        raise ExportError(f"output path {root} exists and is not a directory")
    rows = snapshot_rows(snapshot)
    if not rows:
        raise ExportError("snapshot has no models to export")
    digest = sdk.snapshot_digest(snapshot)

    parquet_bytes: bytes | None = None
    if parquet:
        backend, status = _load_parquet_backend()
        if backend is not None:
            parquet_bytes = render_parquet(rows, backend)
    else:
        status = "disabled by caller"

    jsonl_data = render_jsonl(rows)
    files: dict[str, bytes] = {
        "snapshot.jsonl": jsonl_data,
        "README.md": render_dataset_card(
            snapshot,
            len(rows),
            digest=digest,
            dataset_id=dataset_id,
            parquet_available=parquet_bytes is not None,
        ).encode("utf-8"),
        "dataset_manifest.json": (
            json.dumps(
                _manifest(
                    snapshot=snapshot,
                    row_count=len(rows),
                    digest=digest,
                    parquet_status=status,
                    dataset_id=dataset_id,
                ),
                indent=2,
                sort_keys=True,
            )
            + "\n"
        ).encode("utf-8"),
    }
    if parquet_bytes is not None:
        files["snapshot.parquet"] = parquet_bytes

    for name in sorted(files):
        try:
            io_guard.atomic_write_bytes(root / name, files[name])
        except OSError as exc:
            raise ExportError(f"cannot write {name} under {root}: {exc}") from exc

    return ExportResult(
        output_dir=str(root),
        snapshot_id=snapshot.snapshot_id,
        as_of_date=snapshot.as_of_date,
        digest=digest,
        row_count=len(rows),
        jsonl_path=str(root / "snapshot.jsonl"),
        parquet_path=str(root / "snapshot.parquet") if parquet_bytes is not None else None,
        parquet_status=status,
        dataset_card_path=str(root / "README.md"),
        manifest_path=str(root / "dataset_manifest.json"),
    )


def export_from_file(
    snapshot_path: str | Path,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
    *,
    dataset_id: str = DEFAULT_DATASET_ID,
    parquet: bool = True,
) -> ExportResult:
    """Load a snapshot file with a byte cap and export it."""
    snapshot = sdk.load_snapshot_file(snapshot_path)
    return export_snapshot(snapshot, output_dir, dataset_id=dataset_id, parquet=parquet)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="llmcostledger.hf_export",
        description=(
            "Export a ledger snapshot as JSONL and, when pyarrow is installed, "
            "Parquet, with a dataset card and manifest."
        ),
    )
    parser.add_argument(
        "--snapshot", help="snapshot JSON file (default: bundled seed snapshot)"
    )
    parser.add_argument("--output", default=DEFAULT_OUTPUT_DIR, help="output directory")
    parser.add_argument("--dataset-id", default=DEFAULT_DATASET_ID)
    parser.add_argument(
        "--no-parquet", action="store_true", help="write JSONL only"
    )
    parser.add_argument("--json", action="store_true", help="emit machine-readable JSON")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.snapshot:
            result = export_from_file(
                args.snapshot,
                args.output,
                dataset_id=args.dataset_id,
                parquet=not args.no_parquet,
            )
        else:
            result = export_snapshot(
                sdk.load_seed_snapshot(),
                args.output,
                dataset_id=args.dataset_id,
                parquet=not args.no_parquet,
            )
    except CostLedgerError as exc:
        print(f"hf_export: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    if args.json:
        print(
            json.dumps(
                {
                    "output_dir": result.output_dir,
                    "snapshot_id": result.snapshot_id,
                    "as_of_date": result.as_of_date,
                    "digest": result.digest,
                    "row_count": result.row_count,
                    "formats": ["jsonl", "parquet"]
                    if result.parquet_path
                    else ["jsonl"],
                    "parquet_status": result.parquet_status,
                    "files": [
                        result.jsonl_path,
                        result.dataset_card_path,
                        result.manifest_path,
                    ]
                    + ([result.parquet_path] if result.parquet_path else []),
                },
                indent=2,
                sort_keys=True,
            )
        )
        return 0
    print(f"snapshot: {result.snapshot_id} (as of {result.as_of_date})")
    print(f"rows: {result.row_count}")
    print(f"sha256: {result.digest}")
    print(f"parquet: {result.parquet_status}")
    print(f"wrote {result.output_dir}")
    return 0


__all__ = [
    "DEFAULT_DATASET_ID",
    "DEFAULT_OUTPUT_DIR",
    "MAX_EXPORT_BYTES",
    "MAX_SNAPSHOT_BYTES",
    "ROW_FIELDS",
    "ExportResult",
    "build_parser",
    "export_from_file",
    "export_snapshot",
    "main",
    "render_dataset_card",
    "render_jsonl",
    "render_parquet",
    "snapshot_rows",
]


if __name__ == "__main__":
    raise SystemExit(main())
