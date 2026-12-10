# llmcostledger

A cost ledger for large language model usage: deterministic pricing, VRAM budgeting, self-host break-even, a dual-source price feed, a static site with a JSON API, and a dataset export.

[Site](https://llmcostledger.github.io) · [PyPI](https://pypi.org/project/llmcostledger/) · [Hugging Face dataset](https://huggingface.co/datasets/llmcostledger/llm-pricing-snapshot)

## Why it matters

Provider prices change, model catalogs grow, and a cost figure copied into a spreadsheet or a wiki page is stale the day it is written. Comparing API spend against self-hosting needs three numbers that rarely live in one place: the current price, the VRAM the model needs at a given quantization and context, and the token volume at which a rented GPU becomes cheaper. This package keeps those numbers in one snapshot and produces them with the same code in the CLI, the SDK and the published site.

## How it works

| Part | Module | What it does |
| --- | --- | --- |
| Canonical encoding | `llmcostledger.canonical` | Sorted-key JSON bytes, stable SHA-256, refuses NaN/Infinity |
| Bounded IO | `llmcostledger.io_guard` | Byte-capped HTTP fetches, atomic file writes, bounded reads |
| Normalizer | `llmcostledger.normalizer` | Version-tolerant parsing of provider records |
| Pricing | `llmcostledger.pricing` | Cache-hit share, retries, blended effective cost |
| VRAM | `llmcostledger.vram` | Weights, KV cache and total VRAM per quantization |
| Break-even | `llmcostledger.breakeven` | GPU rental versus API cost at a token volume |
| Sources | `llmcostledger.sources` | OpenRouter + LiteLLM merge with LiteLLM precedence |
| Diff engine | `llmcostledger.diff_engine` | Price drops and hikes, context changes, deprecations |
| Quarantine | `llmcostledger.quarantine` | Blocks systemic feed failures; isolates single-model price drops over 35% and jumps over 10x |
| Drift bridge | `llmcostledger.drift_bridge` | Pulls a public drift feed through the bounded HTTP guard |
| Site builder | `llmcostledger.site_builder` | Static HTML, JSON API, RSS, sitemap, SVG badges |
| CLI | `llmcostledger.cli` | `calc`, `vram`, `breakeven`, `list`, `diff`, `build-site`, `verify` |
| SDK | `llmcostledger.sdk` | Seed loading, reports, verification, bounded live sync |
| Dataset export | `llmcostledger.hf_export` | JSONL always, Parquet when `pyarrow` is installed |

The package has no runtime dependencies: it runs on the Python 3.11 standard library, and a curated snapshot ships inside the wheel, so a fresh `pip install` answers questions with no network access.

**Daily sync.** `daily_sync.yml` reads the two public price feeds with a 16 MB byte cap and a 30 s timeout each, merges them through the alias resolver (LiteLLM wins on a conflict), and runs the anomaly quarantine. The quarantine blocks the whole snapshot when a failure looks systemic: the model count dropping by more than 35%, a median price moving by a factor of more than 10, price drops and removals covering more than 5% of priced models, or more than 25% of priced models moving by more than 2x on some price field. Below that ceiling a single model's input, output or cache-read price that drops by more than 35%, jumps by more than 10x, or disappears is held back: the last accepted record is kept, the candidate value is recorded in the quarantine ledger with its source and reason, and the site marks the model `stale_quarantined`. A held price is accepted when the other feed reports the same value in a later run, or when a manual run names the model in `override_models` with an `override_reason`; the model is then marked `corroborated` or `overridden`, and every other model is `accepted`. A systemic trip cannot be overridden.

The workflow is the only clock adapter: it stamps `as_of_date` and `snapshot_id` from `date -u` and passes them in, so the library never reads the wall clock. A blocked run fails with the reason in the job summary and writes no snapshot. An accepted run rotates `data/latest_snapshot.json` into `data/previous_snapshot.json` when the snapshot changed and commits it, dispatching the Pages deploy; every run also refreshes `sync_status.json` with the run date, snapshot id and outcome (`changed`, `quarantine_changed` or `unchanged`), date-grained so a repeat run on the same day creates no commit.

**Dead-man's switch.** After every run, including failed ones, the workflow asks the Actions API for the last 30 runs of `daily_sync.yml`. Three consecutive failures open an issue labelled `dead-mans-switch`; the next passing run closes it. The alert path needs no extra secret beyond the `issues: write` permission on the job.

## Results and demo

- The site, the PyPI package and the Hugging Face dataset `llmcostledger/llm-pricing-snapshot` were all live (HTTP 200) on 2026-12-10 (source: link status, SOURCE FILES).
- `pyproject.toml` declares version 0.2.0, `requires-python = ">=3.11"` and `dependencies = []` (source: pyproject.toml).
- Four workflows in `.github/workflows/`, none needing a personal access token, a PyPI password or a stored registry credential: `deploy_pages.yml`, `daily_sync.yml`, `publish_pypi.yml`, `sync_hf.yml` (source: README, GitHub Actions).
- `sync_hf.yml` runs weekly (cron `43 7 * * 1`); the daily sync runs at cron `17 6 * * *` (source: README, GitHub Actions).
- The built site ships `api/v1/latest.json`, `api/v1/changelog.json`, `api/models.json`, three SVG badges per model, `feed.xml`, `rss.xml` and `sitemap.xml` (source: README, Static site and JSON API).

To see it working, open `calculator/index.html?model=<slug>` on the live site: it computes cost, VRAM, KV cache and self-host break-even in the browser from the snapshot embedded in the page.

## Quickstart

```bash
python -m pip install .                        # from a checkout
python -m pip install "llmcostledger[hf]"      # adds pyarrow for Parquet export
```

Python 3.11 or newer. pyarrow and pytest are optional extras, never required at runtime.

CLI:

```bash
llmcostledger calc --model openai/gpt-4o --input-tokens 8000 --output-tokens 500
llmcostledger calc --model openai/gpt-4o --cache-hit-rate 0.6 --retry-rate 0.05
llmcostledger vram --model meta/llama-3.3-70b-instruct --quantization int4 --context 8192
llmcostledger breakeven --model meta/llama-3.3-70b-instruct --daily-tokens 100000000 --gpu rtx-4090 --quant fp16 --context 8192
llmcostledger list --json
llmcostledger diff --previous old_snapshot.json --current new_snapshot.json
llmcostledger build-site --snapshot data/latest_snapshot.json --output _site
llmcostledger verify --snapshot data/latest_snapshot.json
```

Every command except diff accepts --snapshot path.json; diff takes --previous and --current. Typed failures exit 1 with a message on stderr; usage errors exit 2. breakeven prices the smallest whole GPU count that holds the model at the requested --quant and --context, exactly like the site calculator.

Python SDK:

```python
from datetime import UTC, datetime

from llmcostledger import sdk

snapshot = sdk.load_seed_snapshot()              # no network, no files needed
spec = sdk.find_model(snapshot, "gpt-4o")        # canonical slug, alias or display name
report = sdk.cost_report(spec, input_tokens=8000, output_tokens=500, cache_hit_rate=0.6)
print(report["request_cost_usd"])

live = sdk.sync_latest(now=datetime.now(UTC))    # bounded GET + versioned disk cache
```

sync_latest reads https://llmcostledger.github.io/api/v1/latest.json with a byte cap, a timeout and an empty header set, and caches the parsed snapshot on disk so a repeated call works offline.

Dataset export:

```bash
python -m llmcostledger.hf_export --snapshot data/latest_snapshot.json --output hf_dataset
python -m llmcostledger.hf_export --output hf_dataset --no-parquet --json
```

The export writes snapshot.jsonl, a README.md dataset card and dataset_manifest.json; with pyarrow importable it also writes snapshot.parquet with an explicit Arrow schema (floats as float64, token counts as int64, everything else string).

Container:

```bash
docker build -t llmcostledger:0.2.0 .
docker run --rm llmcostledger:0.2.0 calc --model openai/gpt-4o
```

The runtime runs as uid 10001 and the image health check is llmcostledger verify.

Local checks, from the repository root:

```bash
PYTHONPATH=./src python -m pytest ./tests --basetemp=./.pytest_tmp -v
ruff check ./src ./tests
```

./repro_fresh.sh [python-binary] repeats the checks from a clean copy in a throwaway virtual environment with --no-index, running the suite, the CLI and the dataset export from outside the repository; it never modifies the checkout and prints the work directory it keeps.

## Limitations
- Parquet export needs the hf extra; without pyarrow only the JSONL column set is produced and the manifest records why Parquet was not written.
- A fresh snapshot depends on daily_sync.yml: sync_latest reads only the published api/v1/latest.json and then serves it from the disk cache.
- Models with no published architecture profile (for example openai/gpt-4o) have no self-hosting side, so breakeven reports them as API-only rather than inventing a one-GPU cost.
## License

MIT.
