#!/usr/bin/env bash
# Reproduce the llmcostledger checks from a clean copy of the source tree.
#
#   ./repro_fresh.sh [python-binary]
#
# The script creates its own virtual environment under a fresh temporary
# directory, installs the package into a throwaway target directory with the
# network disabled, and runs the canonical suite, the CLI and the dataset
# export from a directory that is not the repository. Optional extras already
# installed for the given interpreter (for example pyarrow) are put on the path
# so the optional Parquet path runs too. Nothing in the repository is modified
# and nothing is downloaded.
#
# Exit codes: 0 every check passed, 1 a check failed, 2 the environment lacks
# a tool the script needs.

set -euo pipefail

ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
PYTHON_BIN=${1:-${PYTHON:-python3}}
WORK=$(mktemp -d "${TMPDIR:-/tmp}/llmcostledger-repro.XXXXXX")
VENV=$WORK/venv
SITE=$WORK/site
FAILURES=0

say() { printf '%s\n' "$*"; }

record() {
  local status=$1
  local name=$2
  shift 2
  say "[$status] $name${*:+: $*}"
  if [ "$status" != "PASS" ] && [ "$status" != "SKIP" ]; then
    FAILURES=$((FAILURES + 1))
  fi
}

say "repository: $ROOT"
say "python:     $PYTHON_BIN"
say "work dir:   $WORK"
say

if ! "$PYTHON_BIN" -c 'import sys; raise SystemExit(0 if sys.version_info >= (3, 11) else 1)'; then
  say "error: $PYTHON_BIN is older than Python 3.11" >&2
  exit 2
fi

"$PYTHON_BIN" -m venv --system-site-packages "$VENV"
PY=$VENV/bin/python

if ! "$PY" -m pytest --version >/dev/null 2>&1; then
  say "error: pytest is not importable by $PY" >&2
  say "install it into the interpreter or its system site packages first" >&2
  exit 2
fi

mkdir -p "$WORK/pkg"
cp -a "$ROOT/pyproject.toml" "$ROOT/src" "$WORK/pkg/"

EXTRA_SITE=""
if extra=$("$PYTHON_BIN" -c 'import os, pyarrow; print(os.path.dirname(os.path.dirname(pyarrow.__file__)))'); then
  if [ -d "$extra" ]; then
    EXTRA_SITE=$extra
  fi
fi
say "extras path: ${EXTRA_SITE:-none (pyarrow unavailable for $PYTHON_BIN)}"

say "== canonical suite =="
if PYTHONPATH="$ROOT/src${EXTRA_SITE:+:$EXTRA_SITE}" "$PY" -m pytest \
  "$ROOT/tests" --basetemp="$WORK/pytest_tmp" -q; then
  record PASS "pytest"
else
  record FAIL "pytest"
fi

say
say "== offline install into an isolated target =="
if "$PY" -m pip install --no-index --no-build-isolation --no-deps \
  --target "$SITE" "$WORK/pkg" >"$WORK/pip-install.log" 2>&1; then
  record PASS "pip install --no-index"
else
  tail -5 "$WORK/pip-install.log"
  record FAIL "pip install --no-index" "see $WORK/pip-install.log"
fi

say
say "== CLI and SDK from a neutral working directory =="
NEUTRAL=$WORK/run
mkdir -p "$NEUTRAL"
if (cd "$NEUTRAL" && PYTHONPATH="$SITE" "$PY" -m llmcostledger.cli verify >/dev/null); then
  record PASS "llmcostledger verify"
else
  record FAIL "llmcostledger verify"
fi

if (cd "$NEUTRAL" && PYTHONPATH="$SITE" "$PY" -m llmcostledger.cli calc \
  --model gpt-4o-mini --input-tokens 1000 --output-tokens 500 --json >"$WORK/calc.json"); then
  record PASS "llmcostledger calc"
else
  record FAIL "llmcostledger calc"
fi

say
say "== dataset export =="
if (cd "$NEUTRAL" && PYTHONPATH="$SITE" "$PY" -m llmcostledger.hf_export \
  --output "$WORK/hf_jsonl" --no-parquet --json >"$WORK/hf.jsonl.json"); then
  record PASS "hf_export JSONL"
else
  record FAIL "hf_export JSONL"
fi

if PYTHONPATH="$SITE${EXTRA_SITE:+:$EXTRA_SITE}" "$PY" -c 'import pyarrow' >/dev/null 2>&1; then
  if (cd "$NEUTRAL" && PYTHONPATH="$SITE:$EXTRA_SITE" "$PY" -m llmcostledger.hf_export \
    --output "$WORK/hf_parquet" --json >"$WORK/hf.parquet.json"); then
    record PASS "hf_export Parquet"
  else
    record FAIL "hf_export Parquet"
  fi
else
  record SKIP "hf_export Parquet" "pyarrow is not importable; JSONL fallback is the shipped path"
fi

say
if [ "$FAILURES" -eq 0 ]; then
  say "result: OK (0 failures); work directory kept at $WORK"
  exit 0
fi
say "result: FAILED ($FAILURES checks failed); work directory kept at $WORK" >&2
exit 1
