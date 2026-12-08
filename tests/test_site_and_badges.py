"""Offline tests for M4: static site, simulator, JSON API, feed and badges."""

from __future__ import annotations

import html.parser
import json
import os
import re
from pathlib import Path
from typing import ClassVar
from xml.etree import ElementTree

import pytest

from llmcostledger import site_builder, svg_badges, templates, vram
from llmcostledger.errors import (
    BadgeError,
    SimulatorQueryError,
    SiteBuildError,
)
from llmcostledger.models import DailySnapshot, ModelSpec

SITE_URL = "https://ledger.example.test"

QWEN = ModelSpec(
    canonical_slug="qwen/qwen2.5-7b-instruct",
    display_name="Qwen2.5 7B Instruct",
    provider="Qwen",
    source="openrouter",
    input_cost_per_million_usd=0.04,
    output_cost_per_million_usd=0.10,
    cache_read_cost_per_million_usd=None,
    max_input_tokens=32768,
    max_output_tokens=8192,
    aliases=("qwen-7b",),
)
LLAMA = ModelSpec(
    canonical_slug="meta/llama-3.3-70b-instruct",
    display_name="Llama 3.3 70B Instruct",
    provider="Meta",
    source="litellm",
    input_cost_per_million_usd=0.59,
    output_cost_per_million_usd=0.79,
    cache_read_cost_per_million_usd=0.20,
    max_input_tokens=131072,
    max_output_tokens=4096,
)
UNPRICED = ModelSpec(
    canonical_slug="local/unpriced",
    display_name="Unpriced <Test> & Co",
    provider="Local",
    source="openrouter",
    input_cost_per_million_usd=None,
    output_cost_per_million_usd=None,
    cache_read_cost_per_million_usd=None,
    max_input_tokens=None,
    max_output_tokens=None,
)

ARCHITECTURES = (
    site_builder.ArchitectureProfile(
        "qwen/qwen2.5-7b-instruct",
        7.6,
        vram.ModelArchitecture(
            num_layers=28, hidden_size=3584, num_attention_heads=28,
            num_kv_heads=4, head_dim=128,
        ),
        license="apache-2.0",
    ),
    site_builder.ArchitectureProfile(
        "meta/llama-3.3-70b-instruct",
        70.6,
        vram.ModelArchitecture(
            num_layers=80, hidden_size=8192, num_attention_heads=64,
            num_kv_heads=8, head_dim=128,
        ),
        license="llama-3.3",
    ),
)


def _config(**overrides: object) -> site_builder.SiteBuildConfig:
    values: dict[str, object] = {
        "site_url": SITE_URL,
        "gpu_options": (
            site_builder.GpuOption("rtx-4090", "RTX 4090", 0.35, 24.0),
            site_builder.GpuOption("a100-80", "A100 80GB", 1.20, 80.0),
        ),
        "default_gpu_id": "rtx-4090",
        "architecture_profiles": ARCHITECTURES,
    }
    values.update(overrides)
    return site_builder.SiteBuildConfig(**values)  # type: ignore[arg-type]


def _snapshot(
    models: tuple[ModelSpec, ...] = (QWEN, LLAMA, UNPRICED),
    *,
    as_of_date: str = "2026-12-03",
    snapshot_id: str = "2026-12-03-0f3a2b1c",
) -> DailySnapshot:
    return DailySnapshot(as_of_date=as_of_date, snapshot_id=snapshot_id, models=models)


# --------------------------------------------------------------------------
# Domain gate 1 of 4: generated static HTML calculator with ?model= support
# --------------------------------------------------------------------------


def test_calculator_renders_and_honours_model_query() -> None:
    snapshot = _snapshot()
    config = _config()
    page = site_builder.render_calculator_page(
        snapshot, config, query="?model=meta/llama-3.3-70b-instruct&quant=int8&ctx=16384"
    )
    assert "<!doctype html>" in page
    assert 'id="sim-form"' in page
    assert '<select id="sim-model" name="model">' in page
    assert '<option value="meta/llama-3.3-70b-instruct" selected>' in page
    assert '<option value="int8" selected>' in page
    assert 'id="sim-ctx" name="ctx" type="number" min="1"' in page
    assert 'value="16384"' in page
    assert 'id="sim-data"' in page
    assert "<script>" in page and "URLSearchParams" in page
    # the script rewrites the address bar, so a shared link reproduces a scenario
    assert 'params.set("model", model.slug)' in page
    # server-rendered numbers for the parsed query survive without JavaScript
    assert 'id="out-blended"' in page
    assert 'id="out-breakeven"' in page


def test_calculator_defaults_when_no_query_and_ignores_unknown_keys() -> None:
    snapshot = _snapshot()
    config = _config()
    page = site_builder.render_calculator_page(snapshot, config)
    # the first priced model in canonical order is the default
    assert '<option value="meta/llama-3.3-70b-instruct" selected>' in page
    assert '<option value="rtx-4090" selected>' in page
    noisy = site_builder.render_calculator_page(
        snapshot, config, query="?utm_source=news&model=qwen/qwen2.5-7b-instruct"
    )
    assert "utm_source" not in noisy.split('id="sim-data"')[0]


def test_calculator_query_rejects_bad_values() -> None:
    snapshot = _snapshot()
    config = _config()
    with pytest.raises(SimulatorQueryError, match="unknown model"):
        site_builder.parse_simulator_query("?model=nope/nope", snapshot, config=config)
    with pytest.raises(SimulatorQueryError, match="quantization"):
        site_builder.parse_simulator_query("?quant=fp8", snapshot, config=config)
    with pytest.raises(SimulatorQueryError, match="ctx"):
        site_builder.parse_simulator_query("?ctx=0", snapshot, config=config)
    with pytest.raises(SimulatorQueryError, match="ctx"):
        site_builder.parse_simulator_query("?ctx=abc", snapshot, config=config)
    with pytest.raises(SimulatorQueryError, match="unknown gpu"):
        site_builder.parse_simulator_query("?gpu=tpu", snapshot, config=config)
    with pytest.raises(SimulatorQueryError, match="volume"):
        site_builder.parse_simulator_query("?volume=-5", snapshot, config=config)
    with pytest.raises(SimulatorQueryError, match="price"):
        site_builder.parse_simulator_query(
            "?model=local/unpriced", snapshot, config=config
        )


def test_calculator_free_model_price_is_zero_not_null() -> None:
    free = ModelSpec(
        canonical_slug="openrouter/free",
        display_name="Free Router",
        provider="OpenRouter",
        source="openrouter",
        input_cost_per_million_usd=0.0,
        output_cost_per_million_usd=0.0,
        cache_read_cost_per_million_usd=None,
        max_input_tokens=8192,
        max_output_tokens=1024,
    )
    snapshot = _snapshot((free, UNPRICED))
    page = site_builder.render_calculator_page(snapshot, _config())
    blob = page.split('<script type="application/json" id="sim-data">', 1)[1]
    payload = json.loads(blob.split("</script>", 1)[0])
    by_slug = {model["slug"]: model for model in payload["models"]}
    # a genuine $0 price stays numeric 0 in the data the script reads,
    # so the daily API cost can render $0.00; a missing price stays null
    assert by_slug["openrouter/free"]["input"] == 0.0
    assert by_slug["openrouter/free"]["output"] == 0.0
    assert by_slug["local/unpriced"]["input"] is None
    assert by_slug["local/unpriced"]["output"] is None
    # and the script itself only treats null/undefined as unpriced
    assert "perMillion === null" in page
    assert "break_even_daily_tokens: perMillion > 0" in page


def test_simulator_free_model_reports_zero_api_cost() -> None:
    free_qwen = ModelSpec(
        canonical_slug="qwen/qwen2.5-7b-instruct",
        display_name="Free Qwen",
        provider="Qwen",
        source="openrouter",
        input_cost_per_million_usd=0.0,
        output_cost_per_million_usd=0.0,
        cache_read_cost_per_million_usd=None,
        max_input_tokens=32768,
        max_output_tokens=8192,
    )
    snapshot = _snapshot((free_qwen,))
    result = site_builder.simulate(
        snapshot,
        "qwen/qwen2.5-7b-instruct",
        quantization="int4",
        context_tokens=8192,
        gpu_id="rtx-4090",
        daily_token_volume=100_000_000.0,
        config=_config(),
    )
    assert result.daily_api_cost_usd == 0.0
    assert result.daily_gpu_cost_usd is not None
    assert result.break_even_daily_tokens is None
    assert result.self_host_cheaper is False
    assert result.note is not None and "zero" in result.note


def test_calculator_simulates_cost_vram_kv_and_break_even() -> None:
    snapshot = _snapshot()
    config = _config()
    result = site_builder.simulate(
        snapshot,
        "qwen/qwen2.5-7b-instruct",
        quantization="int4",
        context_tokens=8192,
        gpu_id="rtx-4090",
        daily_token_volume=100_000_000.0,
        config=config,
    )
    # weights: 7.6e9 params * 0.5 bytes in GiB
    assert result.weight_gib == pytest.approx(7.6e9 * 0.5 / vram.GIB, abs=1e-6)
    # KV cache: 2 * 28 layers * 4 kv heads * 128 dim * 8192 ctx * 2 bytes
    expected_kv = 2 * 28 * 4 * 128 * 8192 * 2 / vram.GIB
    assert result.kv_cache_gib == pytest.approx(expected_kv, abs=1e-6)
    assert result.activation_gib is not None and result.activation_gib > 0
    assert result.total_vram_gib == pytest.approx(
        result.weight_gib + result.kv_cache_gib + result.activation_gib, abs=1e-6
    )
    assert result.fits is True
    share = config.simulator.input_token_share
    expected_blended = round(
        share * 0.04 + (1.0 - share) * 0.10, 6
    )
    assert result.blended_per_million_usd == pytest.approx(expected_blended, rel=1e-9)
    per_token = expected_blended / 1e6
    assert result.daily_gpu_cost_usd == pytest.approx(0.35 * 24.0, rel=1e-12)
    assert result.daily_api_cost_usd == pytest.approx(1e8 * per_token, rel=1e-9)
    assert result.break_even_daily_tokens == pytest.approx(8.4 / per_token, rel=1e-9)
    assert result.self_host_cheaper is False
    # KV cache grows linearly with context and scales with batch
    longer = site_builder.simulate(
        snapshot,
        "qwen/qwen2.5-7b-instruct",
        quantization="int4",
        context_tokens=16384,
        gpu_id="rtx-4090",
        daily_token_volume=1.0,
        config=config,
    )
    assert longer.kv_cache_gib == pytest.approx(expected_kv * 2, abs=1e-6)


def test_simulator_without_architecture_profile_reports_memory_unknown() -> None:
    unpriced_free = ModelSpec(
        canonical_slug="free/model",
        display_name="Free Model",
        provider="Free",
        source="openrouter",
        input_cost_per_million_usd=0.0,
        output_cost_per_million_usd=0.0,
        cache_read_cost_per_million_usd=None,
        max_input_tokens=8192,
        max_output_tokens=1024,
    )
    snapshot = _snapshot((unpriced_free,))
    config = _config(architecture_profiles=())
    result = site_builder.simulate(
        snapshot,
        "free/model",
        quantization="fp16",
        context_tokens=4096,
        gpu_id="rtx-4090",
        daily_token_volume=1e6,
        config=config,
    )
    assert result.weight_gib is None
    assert result.kv_cache_gib is None
    assert result.total_vram_gib is None
    assert result.fits is None
    # a zero price has no finite break-even volume; that is recorded, not hidden
    assert result.break_even_daily_tokens is None
    assert result.note is not None and "break-even" in result.note


def test_calculator_break_even_verdict_flips_with_gpu_rate() -> None:
    cheap_gpu = site_builder.GpuOption("cheap", "Cheap GPU", 0.01, 24.0)
    snapshot = _snapshot()
    config = _config(
        gpu_options=(cheap_gpu,),
        default_gpu_id="cheap",
    )
    result = site_builder.simulate(
        snapshot,
        "meta/llama-3.3-70b-instruct",
        quantization="int4",
        context_tokens=8192,
        gpu_id="cheap",
        daily_token_volume=1e9,
        config=config,
    )
    # int4 weights plus the KV cache exceed 24 GiB, so the comparison rents
    # the smallest fitting count: 2 GPUs at $0.01/h held 24 h/day.
    assert result.gpu_count == 2
    assert result.daily_gpu_cost_usd == pytest.approx(0.48)
    assert result.self_host_cheaper is True


# --------------------------------------------------------------------------
# Domain gate 2 of 4: api/v1/latest.json
# --------------------------------------------------------------------------


def test_latest_api_is_deterministic_and_complete() -> None:
    snapshot = _snapshot()
    config = _config()
    first = site_builder.render_latest_api(snapshot, config)
    second = site_builder.render_latest_api(snapshot, config)
    assert first == second
    payload = json.loads(first)
    assert payload["schema_version"] == site_builder.API_SCHEMA_VERSION
    assert payload["snapshot"] == {
        "snapshot_id": "2026-12-03-0f3a2b1c",
        "as_of_date": "2026-12-03",
        "model_count": 3,
        "quarantined_model_count": 0,
        "quarantined_models": [],
    }
    assert [model["canonical_slug"] for model in payload["models"]] == [
        "local/unpriced",
        "meta/llama-3.3-70b-instruct",
        "qwen/qwen2.5-7b-instruct",
    ]
    qwen = next(
        model for model in payload["models"] if model["canonical_slug"] == QWEN.canonical_slug
    )
    assert qwen["pricing"]["input_per_million_usd"] == 0.04
    assert qwen["context"]["max_input_tokens"] == 32768
    assert qwen["open_weights"]["parameters_billions"] == 7.6
    assert qwen["urls"]["json"] == "/api/v1/models/qwen-qwen2.5-7b-instruct.json"
    assert payload["endpoints"]["latest"] == "/api/v1/latest.json"
    assert [gpu["id"] for gpu in payload["gpus"]] == ["rtx-4090", "a100-80"]


def test_latest_api_reports_changes_between_snapshots() -> None:
    before = _snapshot()
    cheaper = ModelSpec(
        canonical_slug=QWEN.canonical_slug,
        display_name=QWEN.display_name,
        provider=QWEN.provider,
        source=QWEN.source,
        input_cost_per_million_usd=0.03,
        output_cost_per_million_usd=0.10,
        cache_read_cost_per_million_usd=None,
        max_input_tokens=32768,
        max_output_tokens=8192,
    )
    after = _snapshot(
        (cheaper, LLAMA, UNPRICED),
        as_of_date="2026-12-04",
        snapshot_id="2026-12-04-77aa11bb",
    )
    diff = site_builder.diff_snapshots(before, after)
    payload = json.loads(site_builder.render_latest_api(after, _config(), diff=diff))
    changes = payload["changes"]
    assert changes["empty"] is False
    assert changes["price_changes"][0]["canonical_slug"] == QWEN.canonical_slug
    assert changes["price_changes"][0]["change_ratio"] == pytest.approx(-0.25)


# --------------------------------------------------------------------------
# Domain gate 3 of 4: feed.xml
# --------------------------------------------------------------------------


def test_feed_is_valid_rss_with_rfc822_dates() -> None:
    snapshot = _snapshot()
    feed = site_builder.render_rss_feed(snapshot, _config())
    root = ElementTree.fromstring(feed)
    assert root.tag == "rss"
    channel = root.find("channel")
    assert channel is not None
    assert channel.findtext("link") == SITE_URL + "/changelog/"
    item = channel.find("item")
    assert item is not None
    assert item.findtext("guid") == "snapshot:2026-12-03-0f3a2b1c"
    assert item.findtext("pubDate").endswith("GMT")
    assert "2026" in item.findtext("pubDate")
    self_link = channel.find("{http://www.w3.org/2005/Atom}link")
    assert self_link is not None
    assert self_link.get("href") == SITE_URL + "/feed.xml"


def test_feed_counts_tracked_and_fully_priced_models() -> None:
    # the default snapshot holds two priced models and one unpriced one:
    # the feed must not claim all three are priced
    snapshot = _snapshot()
    feed = site_builder.render_rss_feed(snapshot, _config())
    assert "3 models tracked (2 fully priced)" in feed
    assert "3 models priced" not in feed


def test_feed_escapes_markup_in_titles() -> None:
    snapshot = _snapshot()
    feed = site_builder.render_rss_feed(
        snapshot, _config(site_title="llm & ledger <beta>")
    )
    assert "llm &amp; ledger &lt;beta&gt;" in feed
    parsed = ElementTree.fromstring(feed)
    assert parsed.findtext("channel/title") == "llm & ledger <beta> changelog"
    description = parsed.find("channel/item/description")
    assert description is not None
    assert description.text == "First snapshot in the series."


def test_feed_rejects_non_iso_snapshot_date() -> None:
    snapshot = _snapshot(as_of_date="3 December 2026")
    with pytest.raises(SiteBuildError, match="as_of_date"):
        site_builder.render_rss_feed(snapshot, _config())


# --------------------------------------------------------------------------
# Domain gate 4 of 4: badges/<slug>.svg
# --------------------------------------------------------------------------


def test_badges_are_well_formed_svg_and_saved_under_badges() -> None:
    snapshot = _snapshot()
    badges = site_builder.render_badges(snapshot, _config())
    assert set(badges) == {
        "/badges/qwen-qwen2.5-7b-instruct.svg",
        "/badges/qwen-qwen2.5-7b-instruct-context.svg",
        "/badges/qwen-qwen2.5-7b-instruct-sync.svg",
        "/badges/meta-llama-3.3-70b-instruct.svg",
        "/badges/meta-llama-3.3-70b-instruct-context.svg",
        "/badges/meta-llama-3.3-70b-instruct-sync.svg",
        "/badges/local-unpriced.svg",
        "/badges/local-unpriced-context.svg",
        "/badges/local-unpriced-sync.svg",
    }
    for svg in badges.values():
        root = ElementTree.fromstring(svg)
        assert root.tag.endswith("svg")
        assert root.get("role") == "img"
        assert root.get("aria-label")


def test_price_badge_colour_tracks_price_band_and_escapes_text() -> None:
    cheap = svg_badges.render_price_badge(QWEN)
    assert svg_badges.CHEAP_COLOR in cheap
    assert "$0.04 in" in cheap
    mid = svg_badges.render_price_badge(
        ModelSpec(
            "mid/tier", "Mid tier", "P", "litellm", 3.0, 9.0, 0.3, 8192, 1024
        )
    )
    assert svg_badges.MID_COLOR in mid
    expensive = svg_badges.render_price_badge(
        ModelSpec(
            "top/tier", "Top tier", "P", "litellm", 15.0, 75.0, 1.5, 8192, 1024
        )
    )
    assert svg_badges.EXPENSIVE_COLOR in expensive
    unknown = svg_badges.render_price_badge(UNPRICED)
    assert svg_badges.UNKNOWN_COLOR in unknown
    assert "n/a" in unknown
    escaped = svg_badges.render_badge("<b>&</b>", "a\"b")
    assert "&lt;b&gt;&amp;&lt;/b&gt;" in escaped
    assert "&quot;" in escaped


def test_context_and_sync_badges_carry_the_expected_values() -> None:
    context = svg_badges.render_context_badge(LLAMA)
    assert ">131K<" in context
    none = svg_badges.render_context_badge(UNPRICED)
    assert "n/a" in none
    sync = svg_badges.render_sync_badge(_snapshot())
    assert "2026-12-03" in sync


def test_badge_inputs_are_validated() -> None:
    with pytest.raises(BadgeError, match="control characters"):
        svg_badges.render_badge("label\x00", "value")
    with pytest.raises(BadgeError, match="non-empty"):
        svg_badges.render_badge("  ", "value")
    with pytest.raises(BadgeError, match="color"):
        svg_badges.render_badge("label", "value", color="red")
    with pytest.raises(BadgeError, match="slug"):
        svg_badges.slug_segment("///")
    with pytest.raises(BadgeError, match="parent path"):
        svg_badges.slug_segment("../etc")
    with pytest.raises(BadgeError, match="tokens"):
        svg_badges.humanize_tokens(-1)


def test_humanize_tokens_boundaries() -> None:
    assert svg_badges.humanize_tokens(512) == "512"
    assert svg_badges.humanize_tokens(8192) == "8K"
    assert svg_badges.humanize_tokens(1500) == "1.5K"
    assert svg_badges.humanize_tokens(128000) == "128K"
    assert svg_badges.humanize_tokens(1000000) == "1M"
    assert svg_badges.humanize_tokens(131072) == "131K"


def test_badge_rendering_is_deterministic_and_sized_from_text() -> None:
    first = svg_badges.render_badge("context", "128K")
    second = svg_badges.render_badge("context", "128K")
    assert first == second
    narrow = svg_badges.render_badge("price", "1")
    wide = svg_badges.render_badge("price", "1000000")
    assert svg_badges.text_width("1000000") > svg_badges.text_width("1")
    assert 'width="' in narrow and 'width="' in wide


# --------------------------------------------------------------------------
# Whole-site build: files, sitemap, robots, SEO, atomic writes
# --------------------------------------------------------------------------


def test_build_site_writes_every_domain_gate_artifact(tmp_path: Path) -> None:
    snapshot = _snapshot()
    written = site_builder.build_site(snapshot, _config(), tmp_path / "out")
    root = tmp_path / "out"
    expected = {
        "index.html",
        "calculator/index.html",
        "changelog/index.html",
        "drift/index.html",
        "assets/site.css",
        "api/v1/latest.json",
        "api/models.json",
        "api/v1/models/qwen-qwen2.5-7b-instruct.json",
        "models/qwen-qwen2.5-7b-instruct.html",
        "models/meta-llama-3.3-70b-instruct.html",
        "badges/qwen-qwen2.5-7b-instruct.svg",
        "feed.xml",
        "rss.xml",
        "sitemap.xml",
        "robots.txt",
    }
    assert expected <= set(written)
    for relative in written:
        assert (root / relative).is_file(), relative
    latest = json.loads((root / "api/v1/latest.json").read_text(encoding="utf-8"))
    assert latest["snapshot"]["model_count"] == 3
    ElementTree.fromstring((root / "feed.xml").read_text(encoding="utf-8"))
    ElementTree.fromstring((root / "badges" / "local-unpriced.svg").read_text())
    ElementTree.fromstring((root / "sitemap.xml").read_text(encoding="utf-8"))


def test_build_site_emits_changelog_json(tmp_path: Path) -> None:
    snapshot = _snapshot()
    root = tmp_path / "out"
    site_builder.build_site(snapshot, _config(), root)
    raw = (root / "api/v1/changelog.json").read_bytes()
    payload = json.loads(raw)
    assert payload["snapshot"]["snapshot_id"] == snapshot.snapshot_id
    assert payload["snapshot"]["model_count"] == len(snapshot.models)
    assert "changes" in payload
    second = tmp_path / "out2"
    site_builder.build_site(snapshot, _config(), second)
    assert (second / "api/v1/changelog.json").read_bytes() == raw


def test_build_site_is_idempotent_and_leaves_no_temp_files(tmp_path: Path) -> None:
    snapshot = _snapshot()
    config = _config()
    root = tmp_path / "out"
    site_builder.build_site(snapshot, config, root)
    first = {
        path.relative_to(root): path.read_bytes()
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }
    site_builder.build_site(snapshot, config, root)
    second = {
        path.relative_to(root): path.read_bytes()
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }
    assert first == second
    assert not [path for path in root.rglob("*") if path.name.endswith(".tmp")]


def test_render_failure_writes_nothing(tmp_path: Path) -> None:
    unsafe = DailySnapshot(
        "2026-12-03",
        "sid",
        (
            ModelSpec("a/../b", "One", "P", "openrouter", 1.0, 1.0, None, 1024, 128),
        ),
    )
    root = tmp_path / "out"
    with pytest.raises(SiteBuildError, match="parent path"):
        site_builder.build_site(unsafe, _config(), root)
    assert not root.exists()


def test_build_refuses_a_file_as_output_root(tmp_path: Path) -> None:
    blocker = tmp_path / "out"
    blocker.write_text("not a directory", encoding="utf-8")
    with pytest.raises(SiteBuildError, match="not a directory"):
        site_builder.build_site(_snapshot(), _config(), blocker)


def test_index_page_seo_metadata_and_json_ld() -> None:
    page = site_builder.render_index_page(_snapshot(), _config())
    assert "<title>LLM API prices per 1M tokens and GPU break-even | llmcostledger</title>" in page
    assert f'<link rel="canonical" href="{SITE_URL}/">' in page
    assert '<meta property="og:title"' in page
    assert '<meta name="twitter:card" content="summary_large_image">' in page
    assert '<link rel="alternate" type="application/rss+xml"' in page
    assert '"@type":"WebSite"' in page
    # every model is linked and the table shows prices with tabular figures
    assert "/models/qwen-qwen2.5-7b-instruct.html" in page
    assert "$0.04" in page and "$0.59" in page


def test_model_page_escapes_hostile_display_name() -> None:
    page = site_builder.render_model_page(_snapshot(), "local/unpriced", _config())
    assert "Unpriced &lt;Test&gt; &amp; Co" in page
    assert "<Test>" not in page.split("<main")[1]
    assert f'{SITE_URL}/models/local-unpriced.html' in page


def test_sitemap_and_robots_reference_the_public_origin() -> None:
    snapshot = _snapshot()
    config = _config()
    sitemap = ElementTree.fromstring(
        site_builder.render_sitemap(snapshot, config)
    )
    namespace = "{http://www.sitemaps.org/schemas/sitemap/0.9}"
    locations = [node.text for node in sitemap.iter(namespace + "loc")]
    assert SITE_URL + "/" in locations
    assert SITE_URL + "/calculator/" in locations
    assert SITE_URL + "/models/qwen-qwen2.5-7b-instruct.html" in locations
    assert len(locations) == 7
    for node in sitemap.iter(namespace + "lastmod"):
        assert node.text == "2026-12-03"
    robots = site_builder.render_robots(config)
    assert "Sitemap: " + SITE_URL + "/sitemap.xml" in robots
    assert "Disallow: /api/v1/snapshots/" in robots


def test_build_from_snapshots_populates_changelog(tmp_path: Path) -> None:
    before = _snapshot(snapshot_id="2026-12-02-1111")
    cheaper = ModelSpec(
        canonical_slug=QWEN.canonical_slug,
        display_name=QWEN.display_name,
        provider=QWEN.provider,
        source=QWEN.source,
        input_cost_per_million_usd=0.02,
        output_cost_per_million_usd=0.10,
        cache_read_cost_per_million_usd=None,
        max_input_tokens=65536,
        max_output_tokens=8192,
    )
    after = _snapshot(
        (cheaper, LLAMA, UNPRICED),
        as_of_date="2026-12-04",
        snapshot_id="2026-12-04-2222",
    )
    root = tmp_path / "out"
    site_builder.build_site_from_snapshots(before, after, _config(), root)
    changelog = (root / "changelog/index.html").read_text(encoding="utf-8")
    assert "2026-12-02-1111" in changelog and "2026-12-04-2222" in changelog
    assert "-50.0%" in changelog
    feed = (root / "feed.xml").read_text(encoding="utf-8")
    assert "qwen/qwen2.5-7b-instruct" in feed


def test_slugs_that_collide_are_disambiguated() -> None:
    one = ModelSpec(
        "a/b", "One", "P", "openrouter", 1.0, 1.0, None, 1024, 128
    )
    two = ModelSpec(
        "a-b", "Two", "P", "openrouter", 2.0, 2.0, None, 1024, 128
    )
    snapshot = DailySnapshot("2026-12-03", "sid", (one, two))
    segments = site_builder.model_segments(snapshot)
    assert segments["a-b"] == "a-b"
    assert segments["a/b"] != "a-b"
    assert segments["a/b"].startswith("a-b-")
    assert len(set(segments.values())) == 2
    # the mapping is deterministic across calls
    assert site_builder.model_segments(snapshot) == segments


def test_bedrock_mantle_slug_collision_builds_a_site(tmp_path: Path) -> None:
    one = ModelSpec(
        "bedrock-mantle/anthropic.claude-fable-5",
        "Claude Fable 5 (mantle)",
        "P",
        "litellm",
        1.0,
        2.0,
        None,
        200000,
        8192,
    )
    two = ModelSpec(
        "bedrock/mantle/anthropic.claude-fable-5",
        "Claude Fable 5 (bedrock)",
        "P",
        "litellm",
        1.0,
        2.0,
        None,
        200000,
        8192,
    )
    snapshot = DailySnapshot("2026-12-03", "sid", (one, two))
    segments = site_builder.model_segments(snapshot)
    assert segments["bedrock-mantle/anthropic.claude-fable-5"] == (
        "bedrock-mantle-anthropic.claude-fable-5"
    )
    other = segments["bedrock/mantle/anthropic.claude-fable-5"]
    assert other.startswith("bedrock-mantle-anthropic.claude-fable-5-")
    root = tmp_path / "out"
    written = site_builder.build_site(snapshot, _config(), root)
    assert f"models/{segments['bedrock-mantle/anthropic.claude-fable-5']}.html" in written
    assert f"models/{other}.html" in written
    latest = json.loads((root / "api/v1/latest.json").read_text(encoding="utf-8"))
    by_slug = {record["canonical_slug"]: record for record in latest["models"]}
    assert by_slug["bedrock/mantle/anthropic.claude-fable-5"]["urls"]["json"].endswith(
        f"/models/{other}.json"
    )


def _fable_spec(slug: str, name: str) -> ModelSpec:
    return ModelSpec(
        slug, name, "P", "litellm", 1.0, 2.0, None, 200000, 8192
    )


def test_bedrock_mantle_collision_badges_exist_and_match_links(
    tmp_path: Path,
) -> None:
    one = _fable_spec(
        "bedrock-mantle/anthropic.claude-fable-5", "Claude Fable 5 (mantle)"
    )
    two = _fable_spec(
        "bedrock/mantle/anthropic.claude-fable-5", "Claude Fable 5 (bedrock)"
    )
    snapshot = DailySnapshot("2026-12-03", "sid", (one, two))
    segments = site_builder.model_segments(snapshot)
    root = tmp_path / "out"
    site_builder.build_site(snapshot, _config(), root)
    badge_files = set(os.listdir(root / "badges"))
    latest = json.loads((root / "api/v1/latest.json").read_text(encoding="utf-8"))
    by_slug = {record["canonical_slug"]: record for record in latest["models"]}
    for slug in (one.canonical_slug, two.canonical_slug):
        segment = segments[slug]
        for key, suffix in (
            ("badge_price", ".svg"),
            ("badge_context", "-context.svg"),
            ("badge_sync", "-sync.svg"),
        ):
            filename = f"{segment}{suffix}"
            # the badge file exists on disk under its exact name
            assert filename in badge_files
            # the latest.json record advertises exactly that file
            assert by_slug[slug]["urls"][key] == f"/badges/{filename}"
        page = (root / f"models/{segment}.html").read_text(encoding="utf-8")
        assert f"/badges/{segment}.svg" in page
        assert f"/badges/{segment}-context.svg" in page
        assert f"/badges/{segment}-sync.svg" in page
    # two colliding slugs produce six distinct badge files, not three
    assert len(badge_files) == 6


def test_snapshot_json_filename_matches_advertised_case(tmp_path: Path) -> None:
    snapshot = _snapshot(snapshot_id="live-20261204T104259Z")
    root = tmp_path / "out"
    site_builder.build_site(snapshot, _config(), root)
    latest = json.loads((root / "api/v1/latest.json").read_text(encoding="utf-8"))
    advertised = latest["endpoints"]["snapshot"]
    assert advertised.startswith("/api/v1/snapshots/")
    filename = advertised.rsplit("/", 1)[-1]
    on_disk = os.listdir(root / "api/v1/snapshots")
    assert filename in on_disk
    assert on_disk == [filename]


def test_architecture_profile_matches_reseller_prefixed_slug() -> None:
    profiles = _config().architecture_profiles
    hit = site_builder.match_architecture_profile(
        profiles, "deepinfra/qwen/qwen2.5-7b-instruct"
    )
    assert hit is not None
    assert hit.canonical_slug == "qwen/qwen2.5-7b-instruct"
    hit = site_builder.match_architecture_profile(
        profiles, "scaleway/meta/llama-3.3-70b-instruct"
    )
    assert hit is not None
    assert hit.canonical_slug == "meta/llama-3.3-70b-instruct"
    assert (
        site_builder.match_architecture_profile(profiles, "openai/gpt-4o") is None
    )


def test_simulator_payload_attaches_arch_to_reseller_listing() -> None:
    reseller = ModelSpec(
        "deepinfra/qwen/qwen2.5-7b-instruct",
        "Qwen2.5 7B Instruct (DeepInfra)",
        "DeepInfra",
        "litellm",
        0.05,
        0.12,
        None,
        32768,
        8192,
    )
    snapshot = _snapshot(models=(reseller,))
    payload = site_builder.simulator_payload(snapshot, _config())
    (entry,) = payload["models"]  # type: ignore[assignment]
    assert entry["arch"] is not None
    assert entry["params_b"] == pytest.approx(7.6)


def test_calculator_query_resolves_provider_qualified_live_id() -> None:
    abliterated = ModelSpec(
        "abliteration/abliterated-model",
        "Abliterated Model",
        "Abliteration",
        "litellm",
        0.10,
        0.20,
        None,
        8192,
        1024,
    )
    gpt4o = ModelSpec(
        "gpt-4o",
        "GPT-4o",
        "OpenAI",
        "litellm",
        2.5,
        10.0,
        1.25,
        128000,
        16384,
    )
    snapshot = _snapshot(models=(abliterated, gpt4o))
    config = _config()
    parsed = site_builder.parse_simulator_query(
        "?model=openai/gpt-4o", snapshot, config=config
    )
    assert parsed.model_slug == "gpt-4o"
    parsed = site_builder.parse_simulator_query(
        "?model=gpt-4o", snapshot, config=config
    )
    assert parsed.model_slug == "gpt-4o"


def test_simulator_payload_keeps_missing_prices_null() -> None:
    snapshot = _snapshot()
    payload = site_builder.simulator_payload(snapshot, _config())
    entries = {entry["slug"]: entry for entry in payload["models"]}  # type: ignore[attr-defined]
    unpriced = entries["local/unpriced"]
    assert unpriced["input"] is None
    assert unpriced["output"] is None
    page = site_builder.render_calculator_page(snapshot, _config())
    # the inline script must refuse to price an unpriced model (no $0 output)
    assert "blended_per_million: null" in page
    assert "Pricing unavailable" in page
    # and must resolve a provider-qualified ?model= through its tail
    assert 'param.split("/").pop()' in page


def test_config_rejects_insecure_or_inconsistent_values() -> None:
    with pytest.raises(SiteBuildError, match="https"):
        _config(site_url="http://ledger.example.test")
    with pytest.raises(SiteBuildError, match="default_gpu_id"):
        _config(default_gpu_id="h100")
    with pytest.raises(SiteBuildError, match="repeat"):
        _config(
            gpu_options=(
                site_builder.GpuOption("x1", "X1", 1.0, 24.0),
                site_builder.GpuOption("x1", "X1", 1.0, 24.0),
            ),
            default_gpu_id="x1",
        )
    with pytest.raises(SiteBuildError, match="greater than"):
        site_builder.GpuOption("x1", "X1", 0.0, 24.0)
    with pytest.raises(SiteBuildError, match="at most 24"):
        site_builder.SimulatorDefaults(gpu_hours_per_day=25.0)
    with pytest.raises(SiteBuildError, match="not offered"):
        site_builder.SimulatorDefaults(default_quantization="int2")


def test_drift_page_renders_feed_and_failure_state() -> None:
    from llmcostledger.drift_bridge import DriftEntry, DriftFeed

    snapshot = _snapshot()
    config = _config()
    feed = DriftFeed(
        source_url="https://huggingface.co/spaces/example/drift/raw/main/drift_feed.json",
        generated_at_utc="2026-12-03T00:00:00Z",
        entries=(
            DriftEntry("qwen/qwen2.5-7b-instruct", True, "2026-11-30", "7B refresh"),
            DriftEntry("new/unpriced-9b", True, None, None),
        ),
        feed_hash="0123456789abcdef",
    )
    page = site_builder.render_drift_page(snapshot, config, drift=feed)
    assert "in ledger" in page and "not priced" in page
    assert "2 models in the drift feed, 1 of them priced" in page
    failure = site_builder.render_drift_page(
        snapshot, config, drift=None, drift_error="BoundedIOError: timeout"
    )
    assert "not available" in failure
    assert "BoundedIOError: timeout" in failure


def test_simulator_payload_matches_python_engine_inputs() -> None:
    payload = site_builder.simulator_payload(_snapshot(), _config())
    assert payload["gib"] == vram.GIB
    assert payload["quant_bytes"] == {"fp16": 2.0, "int8": 1.0, "int4": 0.5}
    qwen = next(model for model in payload["models"] if model["slug"] == QWEN.canonical_slug)
    assert qwen["params_b"] == 7.6
    assert qwen["arch"]["kv_heads"] == 4
    assert qwen["arch"]["head_dim"] == 128
    defaults = payload["defaults"]
    config = _config()
    assert defaults["gpu"] == config.default_gpu_id
    assert defaults["quant"] == config.simulator.default_quantization
    assert payload["models"][0]["slug"] == "local/unpriced"


def test_output_paths_reject_traversal() -> None:
    with pytest.raises(SiteBuildError, match="unsafe segment"):
        site_builder._validate_relative_path("../escape.html")
    with pytest.raises(SiteBuildError, match="relative"):
        site_builder._validate_relative_path("/absolute.html")
    with pytest.raises(SiteBuildError, match="atomic writer"):
        site_builder._validate_relative_path("page.html.tmp")


def test_css_defines_every_variable_it_uses() -> None:
    import re

    used = set(re.findall(r"var\((--[a-z0-9-]+)", templates.SITE_CSS))
    defined = set(re.findall(r"(--[a-z0-9-]+)\s*:", templates.SITE_CSS))
    assert used
    assert used <= defined, sorted(used - defined)


class _TagBalance(html.parser.HTMLParser):
    """Collects unclosed or stray tags in an HTML document."""

    _VOID: ClassVar[frozenset[str]] = frozenset({
        "area", "base", "br", "col", "embed", "hr", "img", "input", "link",
        "meta", "param", "source", "track", "wbr",
    })

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.stack: list[str] = []
        self.problems: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag not in self._VOID:
            self.stack.append(tag)

    def handle_endtag(self, tag: str) -> None:
        if tag in self._VOID:
            return
        if not self.stack:
            self.problems.append(f"stray </{tag}>")
            return
        if self.stack[-1] != tag:
            self.problems.append(f"</{tag}> closes <{self.stack[-1]}>")
            return
        self.stack.pop()


def _built_pages(root: Path) -> dict[str, str]:
    return {
        path.relative_to(root).as_posix(): path.read_text(encoding="utf-8")
        for path in sorted(root.rglob("*.html"))
    }


def test_every_page_has_balanced_tags(tmp_path: Path) -> None:
    root = tmp_path / "out"
    site_builder.build_site(_snapshot(), _config(), root)
    pages = _built_pages(root)
    assert pages
    for name, text in pages.items():
        parser = _TagBalance()
        parser.feed(text)
        parser.close()
        assert parser.stack == [], f"{name} leaves tags open: {parser.stack}"
        assert parser.problems == [], f"{name}: {parser.problems}"


def test_every_page_has_one_h1_and_alt_text_on_images(tmp_path: Path) -> None:
    root = tmp_path / "out"
    site_builder.build_site(_snapshot(), _config(), root)
    for name, text in _built_pages(root).items():
        assert text.count("<h1>") == 1, name
        assert text.count("<main") == 1, name
        assert 'lang="en"' in text, name
        for tag in re.findall(r"<img\b[^>]*>", text):
            assert " alt=" in tag and 'alt=""' not in tag, f"{name}: {tag}"


def test_pages_reference_only_assets_that_exist(tmp_path: Path) -> None:
    root = tmp_path / "out"
    written = set(site_builder.build_site(_snapshot(), _config(), root))
    pages = _built_pages(root)
    checked = 0
    for name, text in pages.items():
        for attribute in re.findall(r'(?:src|href)="([^"]+)"', text):
            if attribute.startswith(("http://", "https://", "#", "mailto:", "?")):
                continue
            target = attribute.split("?", 1)[0].split("#", 1)[0].lstrip("/")
            if target == "" or target.endswith("/"):
                target += "index.html"
            assert target in written, f"{name} links to missing asset {attribute}"
            checked += 1
    assert checked > 0
    # the calculator payload is embedded, so the page needs no fetch at run time
    calculator = pages["calculator/index.html"]
    assert '<script type="application/json" id="sim-data">' in calculator


def test_badges_used_by_pages_are_the_rendered_svg(tmp_path: Path) -> None:
    root = tmp_path / "out"
    site_builder.build_site(_snapshot(), _config(), root)
    page = (root / "models" / "meta-llama-3.3-70b-instruct.html").read_text(
        encoding="utf-8"
    )
    badge_srcs = re.findall(r'src="(/badges/[^"]+)"', page)
    assert badge_srcs
    for source in badge_srcs:
        file = root / source.lstrip("/")
        assert file.is_file(), source
        assert file.read_text(encoding="utf-8").startswith("<svg")


def test_glance_table_records_models_it_could_not_simulate() -> None:
    page = site_builder.render_calculator_page(_snapshot(), _config())
    assert 'id="glance-skipped"' in page
    assert "1 model left out of the table above, with the reason:" in page
    assert (
        "<strong>Unpriced &lt;Test&gt; &amp; Co</strong>: "
        "no declared input and output price"
    ) in page
    # the two priced models stay in the table and are not listed as skipped
    skipped = page.split('id="glance-skipped"')[1].split("<h2>")[0]
    assert "Qwen2.5 7B Instruct" not in skipped
    assert "Llama 3.3 70B Instruct" not in skipped


def test_calculator_renders_the_simulation_failure_it_skipped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real_simulate = site_builder.simulate
    target = "qwen/qwen2.5-7b-instruct"

    def failing(snapshot: DailySnapshot, slug: str, **kwargs: object) -> object:
        if slug == target:
            raise site_builder.SimulatorQueryError(f"simulation refused for {slug}")
        return real_simulate(snapshot, slug, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(site_builder, "simulate", failing)
    page = site_builder.render_calculator_page(_snapshot(), _config(), query=f"?model={target}")
    assert f"Simulation failed for {target}" in page
    assert f"simulation refused for {target}" in page
    assert "Choose a model with a declared price." not in page
    assert "<strong>Qwen2.5 7B Instruct</strong>: simulation refused" in page


# ---------------------------------------------------------------------------
# Calculator verdict regressions: closed weights, VRAM overflow, short params
# ---------------------------------------------------------------------------

GPT4O = ModelSpec(
    canonical_slug="openai/gpt-4o",
    display_name="GPT-4o",
    provider="OpenAI",
    source="litellm",
    input_cost_per_million_usd=2.5,
    output_cost_per_million_usd=10.0,
    cache_read_cost_per_million_usd=1.25,
    max_input_tokens=128000,
    max_output_tokens=16384,
)


def test_simulator_closed_weight_model_has_no_self_host_verdict() -> None:
    snapshot = _snapshot((GPT4O, QWEN))
    config = _config()
    result = site_builder.simulate(
        snapshot,
        "openai/gpt-4o",
        quantization="fp16",
        context_tokens=8192,
        gpu_id="rtx-4090",
        daily_token_volume=1e9,
        config=config,
    )
    assert result.fits is None
    assert result.self_host_cheaper is None
    assert result.daily_gpu_cost_usd is None
    assert result.break_even_daily_tokens is None
    assert result.note is not None and "API-only" in result.note
    page = site_builder.render_calculator_page(
        snapshot, config, query="?model=openai/gpt-4o&volume=1000000000"
    )
    verdict = re.search(r'id="out-verdict"[^>]*>([^<]*)<', page)
    assert verdict is not None
    assert "API-only" in verdict.group(1)
    assert "cheaper" not in verdict.group(1)


def test_simulator_vram_overflow_prices_multiple_gpus() -> None:
    snapshot = _snapshot()
    config = _config()
    result = site_builder.simulate(
        snapshot,
        "meta/llama-3.3-70b-instruct",
        quantization="fp16",
        context_tokens=8192,
        gpu_id="rtx-4090",
        daily_token_volume=1e6,
        config=config,
    )
    assert result.total_vram_gib == pytest.approx(134.13, abs=0.5)
    assert result.fits is False
    assert result.gpu_count == 6
    # six RTX 4090 at $0.35/h held 24 h/day, not one
    assert result.daily_gpu_cost_usd == pytest.approx(6 * 0.35 * 24.0)
    page = site_builder.render_calculator_page(
        snapshot,
        config,
        query="?model=meta/llama-3.3-70b-instruct&quant=fp16&ctx=8192&gpu=rtx-4090",
    )
    assert "Does not fit on 1 x RTX 4090" in page
    assert "requires at least 6 x RTX 4090" in page


def test_calculator_query_resolves_short_model_suffix() -> None:
    snapshot = _snapshot((GPT4O, QWEN))
    config = _config()
    parsed = site_builder.parse_simulator_query("?model=gpt-4o", snapshot, config=config)
    assert parsed.model_slug == "openai/gpt-4o"
    page = site_builder.render_calculator_page(snapshot, config, query="?model=gpt-4o")
    assert '<option value="openai/gpt-4o" selected>' in page


def test_calculator_context_input_step_accepts_default_8192() -> None:
    page = site_builder.render_calculator_page(_snapshot(), _config())
    assert 'id="sim-ctx" name="ctx" type="number" min="1" step="1"' in page
    assert 'step="1024"' not in page
    # 8192 is valid under min=1 step=1, and the script carries the fixes
    assert "resolveModel" in page
    assert "API-only: no published architecture profile" in page
    assert "requires at least" in page
