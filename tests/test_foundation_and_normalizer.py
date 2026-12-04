"""Offline tests for M1: foundation modules and the version-tolerant normalizer."""

from __future__ import annotations

import http.server
import json
import threading
from pathlib import Path

import pytest

from llmcostledger import canonical as canonical_mod
from llmcostledger import io_guard, normalizer
from llmcostledger.errors import (
    BoundedIOError,
    CanonicalizationError,
    SchemaValidationError,
)

# ---------------------------------------------------------------- canonical


def test_canonical_dumps_is_sorted_and_stable() -> None:
    a = canonical_mod.canonical_dumps({"b": 1, "a": [2, 1]})
    b = canonical_mod.canonical_dumps({"a": [2, 1], "b": 1})
    assert a == b == '{"a":[2,1],"b":1}'


def test_canonical_rejects_nan_and_inf() -> None:
    with pytest.raises(CanonicalizationError):
        canonical_mod.canonical_dumps({"x": float("nan")})


def test_sha256_canonical_is_deterministic() -> None:
    value = {"b": 1, "a": 2}
    assert canonical_mod.sha256_canonical(value) == canonical_mod.sha256_canonical(
        {"a": 2, "b": 1}
    )
    assert len(canonical_mod.sha256_canonical(value)) == 64


# ---------------------------------------------------------------- io_guard


class _FixedHandler(http.server.BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        if self.path == "/small":
            body = b'{"ok": true}'
        elif self.path == "/large":
            body = b"x" * 1024
        else:
            body = b"not found"
        self.send_response(200 if self.path in ("/small", "/large") else 404)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args: object) -> None:
        return None


@pytest.fixture()
def local_http_server():
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _FixedHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()
    server.server_close()


def test_fetch_bounded_bytes_success(local_http_server: str) -> None:
    data = io_guard.fetch_bounded_bytes(f"{local_http_server}/small", max_bytes=1000)
    assert json.loads(data) == {"ok": True}


def test_fetch_bounded_bytes_enforces_size_cap(local_http_server: str) -> None:
    with pytest.raises(BoundedIOError):
        io_guard.fetch_bounded_bytes(f"{local_http_server}/large", max_bytes=512)


def test_read_bounded_bytes_enforces_cap(tmp_path: Path) -> None:
    target = tmp_path / "data.bin"
    target.write_bytes(b"y" * 200)
    assert io_guard.read_bounded_bytes(target, max_bytes=200) == b"y" * 200
    with pytest.raises(BoundedIOError):
        io_guard.read_bounded_bytes(target, max_bytes=199)


def test_atomic_write_bytes(tmp_path: Path) -> None:
    target = tmp_path / "nested" / "out.json"
    io_guard.atomic_write_bytes(target, b'{"a":1}')
    assert target.read_bytes() == b'{"a":1}'
    leftovers = [p for p in (tmp_path / "nested").iterdir() if p.name != "out.json"]
    assert leftovers == []


def test_run_bounded_subprocess_captures_output() -> None:
    result = io_guard.run_bounded_subprocess(["python3", "-c", "print('hello')"])
    assert result.returncode == 0
    assert result.stdout.strip() == b"hello"


# ---------------------------------------------------------------- aliases


@pytest.mark.parametrize(
    ("identifier", "expected"),
    [
        ("anthropic/claude-3.5-sonnet", "claude-3-5-sonnet"),
        ("claude-3-5-sonnet-20241022", "claude-3-5-sonnet"),
        ("claude-3.5-sonnet-20240620", "claude-3-5-sonnet"),
        ("openai/gpt-4o-2024-08-06", "gpt-4o"),
        ("gpt-4o-mini", "gpt-4o-mini"),
        ("meta-llama/Llama-3.1-70B-Instruct", "llama-3.1-70b-instruct"),
        ("mistralai/Mistral-7B-Instruct-v0.1", "mistral-7b-instruct-v0.1"),
        ("deepseek-ai/deepseek-chat", "deepseek-chat"),
    ],
)
def test_canonical_slug_resolution(identifier: str, expected: str) -> None:
    assert normalizer.canonical_slug(identifier) == expected


# ------------------------------------------------------- openrouter parser


def _openrouter_entry(model_id: str, prompt: float, completion: float) -> dict:
    return {
        "id": model_id,
        "name": model_id,
        "context_length": 200000,
        "pricing": {
            "prompt": prompt,
            "completion": completion,
            "input_cache_read": prompt / 10,
        },
    }


def test_normalize_openrouter_entry_modern() -> None:
    spec = normalizer.normalize_openrouter_entry(
        _openrouter_entry("anthropic/claude-3.5-sonnet", 3e-06, 15e-06)
    )
    assert spec.canonical_slug == "claude-3-5-sonnet"
    assert spec.source == "openrouter"
    assert spec.input_cost_per_million_usd == pytest.approx(3.0)
    assert spec.output_cost_per_million_usd == pytest.approx(15.0)
    assert spec.cache_read_cost_per_million_usd == pytest.approx(0.3)
    assert spec.max_input_tokens == 200000


def test_normalize_openrouter_missing_pricing_rejected() -> None:
    entry = {"id": "anthropic/claude-3.5-sonnet", "name": "x"}
    with pytest.raises(SchemaValidationError):
        normalizer.normalize_openrouter_entry(entry)


# ----------------------------------------------------------- litellm parser


def test_normalize_litellm_modern_schema() -> None:
    entry = {
        "max_input_tokens": 200000,
        "max_output_tokens": 8192,
        "input_cost_per_token": 3e-06,
        "output_cost_per_token": 15e-06,
        "cache_read_input_token_cost": 0.3e-06,
        "litellm_provider": "anthropic",
    }
    spec = normalizer.normalize_litellm_entry("claude-3-5-sonnet-20241022", entry)
    assert spec.canonical_slug == "claude-3-5-sonnet"
    assert spec.max_input_tokens == 200000
    assert spec.max_output_tokens == 8192
    assert spec.cache_read_cost_per_million_usd == pytest.approx(0.3)
    assert spec.aliases == ("claude-3-5-sonnet-20241022",)


def test_normalize_litellm_legacy_schema_single_max_tokens() -> None:
    entry = {
        "max_tokens": 8192,
        "input_cost_per_token": 0.5e-06,
        "output_cost_per_token": 1.5e-06,
    }
    spec = normalizer.normalize_litellm_entry("gpt-3.5-turbo", entry)
    assert spec.max_input_tokens == 8192
    assert spec.max_output_tokens is None
    assert spec.input_cost_per_million_usd == pytest.approx(0.5)
    assert spec.cache_read_cost_per_million_usd is None


def test_normalize_litellm_per_million_passthrough() -> None:
    entry = {"input_cost_per_token": 3.0, "output_cost_per_token": 15.0}
    spec = normalizer.normalize_litellm_entry("anthropic/claude-3.5-sonnet", entry)
    assert spec.input_cost_per_million_usd == pytest.approx(3.0)
    assert spec.output_cost_per_million_usd == pytest.approx(15.0)


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -3e-06, "free"])
def test_normalize_litellm_bad_price_rejected(bad: object) -> None:
    entry = {"input_cost_per_token": bad, "output_cost_per_token": 1e-06}
    with pytest.raises(SchemaValidationError):
        normalizer.normalize_litellm_entry("claude-3-5-sonnet", entry)


def test_normalize_litellm_negative_context_rejected() -> None:
    entry = {"max_input_tokens": -5, "input_cost_per_token": 1e-06}
    with pytest.raises(SchemaValidationError):
        normalizer.normalize_litellm_entry("claude-3-5-sonnet", entry)


# ------------------------------------------------------ collision resolution


def test_alias_collision_resolution_deterministic() -> None:
    litellm = normalizer.normalize_litellm_entry(
        "claude-3-5-sonnet-20241022",
        {
            "max_input_tokens": 200000,
            "max_output_tokens": 8192,
            "input_cost_per_token": 3e-06,
            "output_cost_per_token": 15e-06,
            "cache_read_input_token_cost": 0.3e-06,
        },
    )
    openrouter = normalizer.normalize_openrouter_entry(
        _openrouter_entry("anthropic/claude-3.5-sonnet", 3.1e-06, 15.1e-06)
    )
    merged_first = normalizer.resolve_alias_collisions([openrouter, litellm])
    merged_second = normalizer.resolve_alias_collisions([litellm, openrouter])
    assert merged_first == merged_second
    assert len(merged_first) == 1
    merged = merged_first[0]
    assert merged.canonical_slug == "claude-3-5-sonnet"
    assert merged.source == "litellm"
    assert merged.input_cost_per_million_usd == pytest.approx(3.0)
    assert merged.cache_read_cost_per_million_usd == pytest.approx(0.3)
    assert merged.aliases == ("anthropic/claude-3.5-sonnet", "claude-3-5-sonnet-20241022")


def test_alias_collision_picks_missing_field_from_other_source() -> None:
    litellm = normalizer.normalize_litellm_entry(
        "gpt-4o",
        {"input_cost_per_token": 2.5e-06, "output_cost_per_token": 10e-06},
    )
    openrouter = normalizer.normalize_openrouter_entry(
        _openrouter_entry("openai/gpt-4o", 2.5e-06, 10e-06)
    )
    merged = normalizer.resolve_alias_collisions([openrouter, litellm])[0]
    assert merged.max_input_tokens == 200000
    assert merged.cache_read_cost_per_million_usd == pytest.approx(0.25)
