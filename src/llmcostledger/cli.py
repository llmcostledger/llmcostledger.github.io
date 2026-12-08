"""Command-line interface for llmcostledger.

Subcommands: calc, vram, breakeven, list, diff, build-site, verify and
deploy-check. Every command except deploy-check loads either the bundled
seed snapshot or an explicit snapshot file, so the CLI works offline right
after installation; deploy-check reads the deployed site's latest.json.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from . import __version__, diff_engine, sdk, site_builder, vram
from .errors import CostLedgerError, SdkError
from .models import DailySnapshot

PROGRAM = "llmcostledger"


def _emit_json(payload: Any) -> None:
    print(json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False))


def _money(value: float) -> str:
    return f"${value:,.6f}".rstrip("0").rstrip(".")


def _table(headers: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    widths = [len(header) for header in headers]
    for row in rows:
        for index, cell in enumerate(row):
            widths[index] = max(widths[index], len(cell))
    lines = [
        "  ".join(header.ljust(widths[index]) for index, header in enumerate(headers))
    ]
    lines.append("  ".join("-" * width for width in widths))
    for row in rows:
        lines.append(
            "  ".join(
                cell.ljust(widths[index]) for index, cell in enumerate(row)
            ).rstrip()
        )
    return "\n".join(lines)


def _load_snapshot(path: str | None) -> DailySnapshot:
    if path is None:
        return sdk.load_seed_snapshot()
    return sdk.load_snapshot_file(path)


def _resolve_spec(snapshot: DailySnapshot, identifier: str):
    return sdk.find_model(snapshot, identifier)


def _fmt_optional(value: float | None) -> str:
    return "n/a" if value is None else str(value)


def _status_line(status: str) -> str:
    """One-line explanation of a price status for text CLI output."""
    if status == "stale_quarantined":
        return (
            "stale_quarantined (held back at the last accepted price; "
            "the candidate value is in the snapshot quarantine ledger)"
        )
    if status == "overridden":
        return "overridden (accepted by a named manual override; see the acceptance ledger)"
    if status == "corroborated":
        return "corroborated (the change was confirmed by a second source)"
    return status


def _cmd_calc(args: argparse.Namespace) -> int:
    snapshot = _load_snapshot(args.snapshot)
    spec = _resolve_spec(snapshot, args.model)
    report = sdk.cost_report(
        spec,
        input_tokens=args.input_tokens,
        output_tokens=args.output_tokens,
        cache_hit_rate=args.cache_hit_rate,
        retry_rate=args.retry_rate,
        input_token_share=args.input_share,
        snapshot=snapshot,
    )
    if args.json:
        _emit_json(report)
        return 0
    effective = report["effective"]
    print(f"model: {report['model']} ({report['display_name']})")
    print(f"price status: {_status_line(report['price_status'])}")
    print(
        "request: "
        f"{args.input_tokens} input + {args.output_tokens} output tokens, "
        f"cache hit {args.cache_hit_rate:.2f}, retries {args.retry_rate:.2f}"
    )
    print(f"effective input per 1M: {_money(effective['input_per_million_usd'])}")
    print(f"effective output per 1M: {_money(effective['output_per_million_usd'])}")
    print(f"cache savings per 1M: {_money(effective['cache_savings_per_million_usd'])}")
    print(f"blended per 1M: {_money(report['blended_per_million_usd'])}")
    print(f"request cost: {_money(report['request_cost_usd'])}")
    return 0


def _architecture_from_args(args: argparse.Namespace, spec) -> site_builder.ArchitectureProfile:
    overrides = (
        args.params,
        args.layers,
        args.hidden_size,
        args.heads,
        args.kv_heads,
        args.head_dim,
    )
    if any(value is not None for value in overrides):
        required = {
            "--params": args.params,
            "--layers": args.layers,
            "--hidden-size": args.hidden_size,
            "--heads": args.heads,
        }
        missing = [flag for flag, value in required.items() if value is None]
        if missing:
            raise SdkError(
                "architecture overrides need " + ", ".join(missing)
            )
        architecture = vram.ModelArchitecture(
            num_layers=args.layers,
            hidden_size=args.hidden_size,
            num_attention_heads=args.heads,
            num_kv_heads=args.kv_heads if args.kv_heads is not None else args.heads,
            head_dim=(
                args.head_dim
                if args.head_dim is not None
                else args.hidden_size // args.heads
            ),
        )
        return site_builder.ArchitectureProfile(
            canonical_slug=spec.canonical_slug,
            parameter_count_billions=args.params,
            architecture=architecture,
            license=None,
        )
    bundled = sdk.bundled_architecture(spec.canonical_slug)
    if bundled is None:
        raise SdkError(
            f"model {spec.canonical_slug!r} has no bundled architecture; pass "
            "--params --layers --hidden-size --heads (and optionally --kv-heads "
            "--head-dim)"
        )
    return bundled


def _cmd_vram(args: argparse.Namespace) -> int:
    snapshot = _load_snapshot(args.snapshot)
    spec = _resolve_spec(snapshot, args.model)
    profile = _architecture_from_args(args, spec)
    report = sdk.vram_report(
        profile,
        quantization=args.quantization,
        context_tokens=args.context,
        batch_size=args.batch_size,
        kv_cache_quantization=args.kv_cache_quantization,
    )
    if args.json:
        _emit_json(report)
        return 0
    print(f"model: {report['model']}")
    print(
        f"architecture: {args.layers or 'bundled'} layers, "
        f"context {report['context_tokens']}, batch {report['batch_size']}"
    )
    print(f"quantization: {report['quantization']} weights, "
          f"{report['kv_cache_quantization']} kv cache")
    print(f"weights: {report['weights_gib']:.3f} GiB")
    print(f"kv cache: {report['kv_cache_gib']:.3f} GiB")
    print(f"activation: {report['activation_gib']:.3f} GiB")
    print(f"total: {report['total_gib']:.3f} GiB")
    return 0


def _resolve_gpu(args: argparse.Namespace) -> site_builder.GpuOption:
    options = {option.gpu_id: option for option in sdk.default_gpu_options()}
    if args.hourly_usd is not None:
        if args.vram_gib is None:
            raise SdkError("--hourly-usd needs --vram-gib to size the rental")
        return site_builder.GpuOption(
            gpu_id=args.gpu if args.gpu in options else "custom",
            name=args.gpu_name or args.gpu,
            hourly_usd=args.hourly_usd,
            vram_gib=args.vram_gib,
        )
    if args.gpu not in options:
        raise SdkError(
            f"unknown gpu {args.gpu!r}; choose one of {', '.join(sorted(options))} "
            "or pass --hourly-usd and --vram-gib"
        )
    return options[args.gpu]


def _money_or_na(value: float | None) -> str:
    return "n/a" if value is None else _money(value)


def _cmd_breakeven(args: argparse.Namespace) -> int:
    snapshot = _load_snapshot(args.snapshot)
    spec = _resolve_spec(snapshot, args.model)
    offer = _resolve_gpu(args)
    report = sdk.breakeven_report(
        spec,
        offer,
        daily_token_volume=args.daily_tokens,
        input_token_share=args.input_share,
        cache_hit_rate=args.cache_hit_rate,
        retry_rate=args.retry_rate,
        gpu_hours_per_day=args.hours_per_day,
        quantization=args.quant,
        context_tokens=args.context,
        snapshot=snapshot,
    )
    if args.json:
        _emit_json(report)
        return 0
    print(f"model: {report['model']}")
    print(f"price status: {_status_line(report['price_status'])}")
    print(
        f"gpu: {report['gpu']['name']} at "
        f"{_money(report['gpu']['hourly_usd'])}/h, "
        f"{report['gpu']['hours_per_day']} h/day"
    )
    print(f"daily tokens: {report['workload']['daily_token_volume']:,.0f}")
    required = report["required_vram_gib"]
    print(
        "required vram: "
        + ("n/a" if required is None else f"{required:.2f} GiB")
    )
    min_gpus = report["min_gpus"]
    print(
        "gpu count: "
        + ("n/a" if min_gpus is None else f"{min_gpus} x {report['gpu']['name']}")
    )
    print(f"daily gpu cost: {_money_or_na(report['daily_gpu_cost_usd'])}")
    print(f"daily api cost: {_money_or_na(report['daily_api_cost_usd'])}")
    break_even = report["break_even_daily_tokens"]
    print(
        "break-even daily tokens: "
        + ("n/a" if break_even is None else f"{break_even:,.0f}")
    )
    cheaper = report["cheaper"]
    if cheaper == "self_host":
        verdict = f"self-host ({min_gpus} x {report['gpu']['name']})"
    elif cheaper == "hosted_api":
        verdict = "hosted API"
    elif cheaper == "api_only":
        verdict = (
            "API-only (no published architecture profile; "
            "self-hosting cannot be evaluated)"
        )
    else:
        verdict = (
            "pricing unavailable (no published API price for this model, "
            "so no cost comparison can be made)"
        )
    print(f"verdict: {verdict}")
    return 0


def _cmd_list(args: argparse.Namespace) -> int:
    snapshot = _load_snapshot(args.snapshot)
    rows = []
    for spec in sorted(snapshot.models, key=lambda item: item.canonical_slug):
        rows.append(
            [
                spec.canonical_slug,
                spec.provider,
                _fmt_optional(spec.input_cost_per_million_usd),
                _fmt_optional(spec.output_cost_per_million_usd),
                _fmt_optional(spec.cache_read_cost_per_million_usd),
                _fmt_optional(spec.max_input_tokens),
            ]
        )
    if args.json:
        _emit_json(
            {
                "snapshot_id": snapshot.snapshot_id,
                "as_of_date": snapshot.as_of_date,
                "models": [
                    {
                        "canonical_slug": spec.canonical_slug,
                        "provider": spec.provider,
                        "input_cost_per_million_usd": spec.input_cost_per_million_usd,
                        "output_cost_per_million_usd": spec.output_cost_per_million_usd,
                        "cache_read_cost_per_million_usd": (
                            spec.cache_read_cost_per_million_usd
                        ),
                        "max_input_tokens": spec.max_input_tokens,
                        "price_status": sdk.price_status(
                            snapshot, spec.canonical_slug
                        ),
                    }
                    for spec in sorted(
                        snapshot.models, key=lambda item: item.canonical_slug
                    )
                ],
            }
        )
        return 0
    print(f"snapshot: {snapshot.snapshot_id} ({snapshot.as_of_date})")
    print(
        _table(
            ["model", "provider", "input/1M", "output/1M", "cache/1M", "max input"],
            rows,
        )
    )
    flagged: dict[str, list[str]] = {}
    for spec in sorted(snapshot.models, key=lambda item: item.canonical_slug):
        status = sdk.price_status(snapshot, spec.canonical_slug)
        if status != "accepted":
            flagged.setdefault(status, []).append(spec.canonical_slug)
    for status in sorted(flagged):
        print(f"price status {status}: {', '.join(flagged[status])}")
    return 0


def _cmd_diff(args: argparse.Namespace) -> int:
    previous = sdk.load_snapshot_file(args.previous)
    current = _load_snapshot(args.current)
    diff = diff_engine.diff_snapshots(previous, current)
    if args.json:
        _emit_json(dataclasses.asdict(diff))
        return 0
    sys.stdout.write(diff_engine.render_changelog(diff))
    return 0


def _cmd_build_site(args: argparse.Namespace) -> int:
    current = _load_snapshot(args.snapshot)
    previous = sdk.load_snapshot_file(args.previous) if args.previous else None
    diff = diff_engine.diff_snapshots(previous, current) if previous else None
    sync_status = None
    if args.sync_status:
        sync_status = _load_sync_status(args.sync_status)
    written = site_builder.build_site(
        current, sdk.default_site_config(), args.output, diff=diff, sync_status=sync_status
    )
    print(f"wrote {len(written)} files to {args.output}")
    print(f"open {Path(args.output) / 'index.html'}")
    return 0


def _load_sync_status(path: str) -> dict[str, Any]:
    """Load and minimally validate a sync status record for build-site."""
    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise SdkError(f"cannot read sync status record at {path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise SdkError(f"sync status record at {path} must be a JSON object")
    for key in ("last_success_date", "live_snapshot_id", "outcome"):
        if not isinstance(payload.get(key), str) or not payload[key]:
            raise SdkError(f"sync status record at {path} has no usable {key!r}")
    return payload


def _cmd_deploy_check(args: argparse.Namespace) -> int:
    """Compare the committed snapshot with the one the live site serves.

    Exit code 0 means the comparison ran (whatever its outcome); the
    outcome is the JSON/text result. A caller that wants to reconcile
    dispatches a deploy exactly when the state is "stale".
    """
    snapshot = _load_snapshot(args.snapshot)
    deployed = sdk.fetch_deployed_snapshot_id(args.url)
    state = sdk.deploy_reconciliation(snapshot.snapshot_id, deployed)
    payload = {
        "committed_snapshot_id": snapshot.snapshot_id,
        "deployed_snapshot_id": deployed,
        "state": state,
        "url": args.url,
    }
    if args.json:
        _emit_json(payload)
    else:
        print(f"committed snapshot: {snapshot.snapshot_id}")
        print(f"deployed snapshot: {deployed or 'unknown'}")
        print(f"state: {state}")
    return 0


def _cmd_verify(args: argparse.Namespace) -> int:
    snapshot = _load_snapshot(args.snapshot)
    report = sdk.verify_snapshot(snapshot)
    if args.json:
        _emit_json(
            {
                "snapshot_id": report.snapshot_id,
                "as_of_date": report.as_of_date,
                "model_count": report.model_count,
                "digest": report.digest,
                "ok": report.ok,
                "checks": [
                    dataclasses.asdict(check) for check in report.checks
                ],
            }
        )
        return 0 if report.ok else 1
    print(f"snapshot: {report.snapshot_id} (as_of {report.as_of_date})")
    print(f"models: {report.model_count}")
    print(f"sha256: {report.digest}")
    for check in report.checks:
        print(f"{'ok  ' if check.ok else 'FAIL'} {check.name}: {check.detail}")
    print("result: OK" if report.ok else f"result: FAILED ({len(report.failed())})")
    return 0 if report.ok else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=PROGRAM,
        description=(
            "LLM cost ledger: per-request cost, VRAM, self-host break-even, "
            "snapshot listing, diffing, site builds and verification."
        ),
    )
    parser.add_argument("--version", action="version", version=f"{PROGRAM} {__version__}")
    subparsers = parser.add_subparsers(dest="command", required=True)

    calc = subparsers.add_parser("calc", help="cost of one request under cache hits and retries")
    calc.add_argument("--model", required=True, help="canonical slug, alias or display name")
    calc.add_argument("--input-tokens", type=int, default=8000)
    calc.add_argument("--output-tokens", type=int, default=500)
    calc.add_argument("--cache-hit-rate", type=float, default=0.0)
    calc.add_argument("--retry-rate", type=float, default=0.0)
    calc.add_argument("--input-share", type=float, default=0.75)
    calc.add_argument("--snapshot", help="snapshot JSON file (default: bundled seed)")
    calc.add_argument("--json", action="store_true", help="emit machine-readable JSON")
    calc.set_defaults(handler=_cmd_calc)

    vram_cmd = subparsers.add_parser("vram", help="weights, KV cache and total VRAM")
    vram_cmd.add_argument("--model", required=True)
    vram_cmd.add_argument("--quantization", choices=("fp16", "int8", "int4"), default="int4")
    vram_cmd.add_argument(
        "--kv-cache-quantization", choices=("fp16", "int8"), default="fp16"
    )
    vram_cmd.add_argument("--context", type=int, default=8192)
    vram_cmd.add_argument("--batch-size", type=int, default=1)
    vram_cmd.add_argument("--params", type=float, help="parameter count in billions")
    vram_cmd.add_argument("--layers", type=int)
    vram_cmd.add_argument("--hidden-size", type=int)
    vram_cmd.add_argument("--heads", type=int)
    vram_cmd.add_argument("--kv-heads", type=int)
    vram_cmd.add_argument("--head-dim", type=int)
    vram_cmd.add_argument("--snapshot", help="snapshot JSON file (default: bundled seed)")
    vram_cmd.add_argument("--json", action="store_true")
    vram_cmd.set_defaults(handler=_cmd_vram)

    be = subparsers.add_parser("breakeven", help="GPU rental versus API break-even volume")
    be.add_argument("--model", required=True)
    be.add_argument("--daily-tokens", type=float, default=100_000_000.0)
    be.add_argument("--gpu", default="a100-80gb", help="bundled gpu id")
    be.add_argument("--gpu-name", help="label when overriding the rental rate")
    be.add_argument("--hourly-usd", type=float, help="override the hourly rental rate")
    be.add_argument("--vram-gib", type=float, help="required with --hourly-usd")
    be.add_argument("--hours-per-day", type=float, default=24.0)
    be.add_argument(
        "--quant", choices=("fp16", "int8", "int4"), default="fp16",
        help="weight quantization for the VRAM footprint",
    )
    be.add_argument(
        "--context", type=int, default=8192,
        help="context tokens for the VRAM footprint",
    )
    be.add_argument("--cache-hit-rate", type=float, default=0.0)
    be.add_argument("--retry-rate", type=float, default=0.0)
    be.add_argument("--input-share", type=float, default=0.75)
    be.add_argument("--snapshot", help="snapshot JSON file (default: bundled seed)")
    be.add_argument("--json", action="store_true")
    be.set_defaults(handler=_cmd_breakeven)

    list_cmd = subparsers.add_parser("list", help="list models with prices and context")
    list_cmd.add_argument("--snapshot", help="snapshot JSON file (default: bundled seed)")
    list_cmd.add_argument("--json", action="store_true")
    list_cmd.set_defaults(handler=_cmd_list)

    diff_cmd = subparsers.add_parser("diff", help="price, context and presence changes")
    diff_cmd.add_argument("--previous", required=True, help="older snapshot JSON file")
    diff_cmd.add_argument(
        "--current", help="newer snapshot JSON file (default: bundled seed)"
    )
    diff_cmd.add_argument("--json", action="store_true")
    diff_cmd.set_defaults(handler=_cmd_diff)

    build = subparsers.add_parser("build-site", help="render the static site")
    build.add_argument("--snapshot", help="snapshot JSON file (default: bundled seed)")
    build.add_argument("--previous", help="older snapshot for the changelog page")
    build.add_argument("--sync-status", help="sync status record JSON to publish with the site")
    build.add_argument("--output", default="site", help="output directory")
    build.set_defaults(handler=_cmd_build_site)

    deploy_check = subparsers.add_parser(
        "deploy-check", help="compare the committed snapshot with the deployed site"
    )
    deploy_check.add_argument("--snapshot", help="snapshot JSON file (default: bundled seed)")
    deploy_check.add_argument("--url", default=sdk.DEFAULT_LATEST_URL,
                              help="latest.json URL of the deployed site")
    deploy_check.add_argument("--json", action="store_true")
    deploy_check.set_defaults(handler=_cmd_deploy_check)

    verify_cmd = subparsers.add_parser("verify", help="check a snapshot and print its digest")
    verify_cmd.add_argument("--snapshot", help="snapshot JSON file (default: bundled seed)")
    verify_cmd.add_argument("--json", action="store_true")
    verify_cmd.set_defaults(handler=_cmd_verify)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.handler(args))
    except CostLedgerError as exc:
        print(f"{PROGRAM}: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
