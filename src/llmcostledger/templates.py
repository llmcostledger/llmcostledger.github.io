"""HTML primitives for the static site: design tokens, CSS, document shell,
navigation, tables and the simulator script template.

Everything here is a pure string transform. Values that come from data are
escaped with html.escape before they reach markup, and the CSS and script
bodies are plain constants with no interpolation, so page rendering never
depends on a template engine or a package outside the standard library.

Design direction: technical ledger. Near-black canvas, hairline rules, one
amber accent, monospace display face for numbers, system sans for prose.
"""

from __future__ import annotations

import html
from collections.abc import Iterable, Sequence

SITE_CSS = """
:root{
  --bg:#0b0e13; --surface:#11151c; --surface-2:#171d26; --text:#e4e9f0;
  --muted:#9aa7b8; --border:#232c39; --accent:#f0b429; --accent-ink:#191200;
  --good:#54c39f; --bad:#ef7f92;
  --r1:6px; --r2:12px;
  --s1:4px; --s2:8px; --s3:12px; --s4:16px; --s5:24px; --s6:40px; --s7:64px;
  --t-xs:.75rem; --t-sm:.875rem; --t-md:1rem; --t-lg:1.25rem;
  --t-xl:clamp(1.6rem,1.2rem + 2vw,2.4rem); --t-2xl:clamp(2.2rem,1.3rem + 3.4vw,3.6rem);
  --mono:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;
  --sans:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,Helvetica,Arial,sans-serif;
  color-scheme:dark;
}
*,*::before,*::after{box-sizing:border-box}
html{-webkit-text-size-adjust:100%}
body{margin:0;background:var(--bg);color:var(--text);font-family:var(--sans);
  font-size:var(--t-md);line-height:1.55;
  background-image:linear-gradient(var(--border) 1px,transparent 1px);
  background-size:100% 64px;background-position:0 -1px}
a{color:var(--accent);text-decoration:none;text-underline-offset:.2em}
a:hover{text-decoration:underline}
a:focus-visible,button:focus-visible,select:focus-visible,input:focus-visible{
  outline:2px solid var(--accent);outline-offset:2px;border-radius:var(--r1)}
.skip{position:absolute;left:-999px;top:0;background:var(--accent);color:var(--accent-ink);
  padding:var(--s2) var(--s3);z-index:9}
.skip:focus{left:var(--s3);top:var(--s3)}
.wrap{width:min(72rem,100% - 2 * var(--s4));margin-inline:auto}
.site-header{border-bottom:1px solid var(--border);background:rgba(11,14,19,.86);
  backdrop-filter:blur(6px);position:sticky;top:0;z-index:5}
.site-header .wrap{display:flex;flex-wrap:wrap;align-items:center;gap:var(--s3) var(--s5);
  padding-block:var(--s3)}
.brand{font-family:var(--mono);font-size:var(--t-md);letter-spacing:.02em;
  color:var(--text);font-weight:600}
.brand span{color:var(--accent)}
.site-nav{display:flex;flex-wrap:wrap;gap:var(--s4);font-family:var(--mono);
  font-size:var(--t-sm);margin-left:auto}
.site-nav a{color:var(--muted);min-height:44px;display:inline-flex;align-items:center}
.site-nav a[aria-current="page"]{color:var(--text);border-bottom:2px solid var(--accent)}
main{padding-block:var(--s7) var(--s7);display:block}
.eyebrow{font-family:var(--mono);font-size:var(--t-xs);text-transform:uppercase;
  letter-spacing:.14em;color:var(--muted);margin:0 0 var(--s3)}
h1{font-family:var(--mono);font-size:var(--t-2xl);line-height:1.1;letter-spacing:-.02em;
  margin:0 0 var(--s4);text-wrap:balance;font-weight:600}
h2{font-family:var(--mono);font-size:var(--t-xl);line-height:1.15;letter-spacing:-.01em;
  margin:var(--s7) 0 var(--s4);font-weight:600}
h3{font-size:var(--t-lg);margin:var(--s5) 0 var(--s2);font-weight:600}
p{max-width:68ch;margin:0 0 var(--s4);color:var(--text)}
.lede{font-size:var(--t-lg);color:var(--muted);max-width:62ch}
.hero{display:grid;gap:var(--s5);padding-block:var(--s6) var(--s5);
  border-bottom:1px solid var(--border)}
.hero-actions{display:flex;flex-wrap:wrap;gap:var(--s3);align-items:center}
.button{display:inline-flex;align-items:center;min-height:44px;padding:0 var(--s4);
  border:1px solid var(--border);border-radius:var(--r1);background:var(--surface);
  color:var(--text);font-family:var(--mono);font-size:var(--t-sm)}
.button:hover{background:var(--surface-2);text-decoration:none}
.button.primary{background:var(--accent);color:var(--accent-ink);border-color:var(--accent);
  font-weight:600}
.button.primary:hover{filter:brightness(1.06)}
.stats{display:grid;grid-template-columns:repeat(auto-fit,minmax(11rem,1fr));
  gap:1px;background:var(--border);border:1px solid var(--border);border-radius:var(--r2);
  overflow:hidden}
.stat{background:var(--surface);padding:var(--s4)}
.stat dt{font-family:var(--mono);font-size:var(--t-xs);text-transform:uppercase;
  letter-spacing:.1em;color:var(--muted);margin:0}
.stat dd{margin:var(--s1) 0 0;font-family:var(--mono);font-size:var(--t-xl);
  font-variant-numeric:tabular-nums;letter-spacing:-.01em}
.table-wrap{overflow-x:auto;border:1px solid var(--border);border-radius:var(--r2);
  background:var(--surface)}
.table-hint{display:none;margin:var(--s2) 0 0;font-family:var(--mono);
  font-size:var(--t-xs);color:var(--muted)}
@media (max-width:640px){
  table{min-width:32rem}
  .table-hint{display:block}
}
table{width:100%;border-collapse:collapse;font-size:var(--t-sm)}
caption{caption-side:top;text-align:left;padding:var(--s3) var(--s4);color:var(--muted);
  font-family:var(--mono);font-size:var(--t-xs)}
th,td{padding:var(--s3) var(--s4);text-align:left;border-bottom:1px solid var(--border);
  vertical-align:middle}
th{font-family:var(--mono);font-size:var(--t-xs);text-transform:uppercase;
  letter-spacing:.1em;color:var(--muted);font-weight:600;white-space:nowrap;
  position:sticky;top:0;background:var(--surface)}
tbody tr:last-child td{border-bottom:0}
tbody tr:hover{background:var(--surface-2)}
td.num,th.num{text-align:right;font-family:var(--mono);font-variant-numeric:tabular-nums}
td.model{font-family:var(--mono);font-size:var(--t-sm);white-space:nowrap}
.tag{display:inline-block;font-family:var(--mono);font-size:var(--t-xs);
  padding:2px var(--s2);border:1px solid var(--border);border-radius:999px;color:var(--muted)}
.tag.open{color:var(--good);border-color:rgba(84,195,159,.4)}
.tag.down{color:var(--good)}
.tag.up{color:var(--bad)}
.grid-2{display:grid;gap:var(--s5);grid-template-columns:repeat(auto-fit,minmax(18rem,1fr))}
.card{background:var(--surface);border:1px solid var(--border);border-radius:var(--r2);
  padding:var(--s5)}
.card h3{margin-top:0}
dl.facts{display:grid;grid-template-columns:max-content 1fr;gap:var(--s2) var(--s5);
  margin:0;font-size:var(--t-sm)}
dl.facts dt{color:var(--muted);font-family:var(--mono)}
dl.facts dd{margin:0;font-family:var(--mono);font-variant-numeric:tabular-nums}
.sim{display:grid;gap:var(--s5);grid-template-columns:minmax(15rem,20rem) 1fr;
  align-items:start}
@media (max-width:52rem){.sim{grid-template-columns:1fr}}
.sim-form{display:grid;gap:var(--s4)}
.field{display:grid;gap:var(--s1)}
.field label{font-family:var(--mono);font-size:var(--t-xs);text-transform:uppercase;
  letter-spacing:.1em;color:var(--muted)}
.field select,.field input{min-height:44px;background:var(--bg);color:var(--text);
  border:1px solid var(--border);border-radius:var(--r1);padding:0 var(--s3);
  font-family:var(--mono);font-size:var(--t-sm)}
.out{display:grid;gap:1px;background:var(--border);border:1px solid var(--border);
  border-radius:var(--r2);overflow:hidden}
.out-row{display:flex;justify-content:space-between;gap:var(--s4);
  background:var(--surface);padding:var(--s3) var(--s4);font-family:var(--mono);
  font-size:var(--t-sm);font-variant-numeric:tabular-nums}
.out-row span:first-child{color:var(--muted)}
.out-row strong{font-weight:600}
.status{font-family:var(--mono);font-size:var(--t-sm);padding:var(--s3) var(--s4);
  border:1px solid var(--border);border-radius:var(--r1);background:var(--surface)}
.status.good{color:var(--good);border-color:rgba(84,195,159,.4)}
.status.bad{color:var(--bad);border-color:rgba(239,127,146,.4)}
pre{background:var(--surface);border:1px solid var(--border);border-radius:var(--r1);
  padding:var(--s4);overflow-x:auto;font-size:var(--t-sm);line-height:1.5}
code{font-family:var(--mono)}
.badge-row{display:flex;flex-wrap:wrap;gap:var(--s3);align-items:center}
.badge-row img{display:block;height:20px;width:auto}
.note{color:var(--muted);font-size:var(--t-sm)}
.site-footer{border-top:1px solid var(--border);padding-block:var(--s5);margin-top:var(--s7)}
.site-footer .wrap{display:flex;flex-wrap:wrap;gap:var(--s3) var(--s5);color:var(--muted);
  font-family:var(--mono);font-size:var(--t-xs)}
.site-footer a{color:var(--muted)}
.changes{list-style:none;padding:0;margin:0;display:grid;gap:var(--s2)}
.changes li{border-left:2px solid var(--border);padding-left:var(--s3);
  font-family:var(--mono);font-size:var(--t-sm);color:var(--muted)}
.changes li em{color:var(--text);font-style:normal}
.changes li.down{border-left-color:var(--good)}
.changes li.up{border-left-color:var(--bad)}
@keyframes rule-in{from{transform:scaleX(0)}to{transform:scaleX(1)}}
.hero::after{content:"";display:block;height:2px;background:var(--accent);
  transform-origin:left;animation:rule-in .4s ease-out both}
@media (prefers-reduced-motion:reduce){
  *{animation-duration:.001ms !important;animation-iteration-count:1 !important;
    transition-duration:.001ms !important}
}
@media (max-width:40rem){
  th,td{padding:var(--s2) var(--s3)}
  main{padding-block:var(--s5) var(--s6)}
}
"""

SIMULATOR_SCRIPT = """
(function () {
  "use strict";
  var node = document.getElementById("sim-data");
  if (!node) { return; }
  var DATA = JSON.parse(node.textContent);
  var GIB = DATA.gib;

  function fmt(value, digits) {
    if (value === null || value === undefined || !isFinite(value)) { return "n/a"; }
    return Number(value).toFixed(digits);
  }

  function vram(model, quant, ctx, batch) {
    if (!model.arch) { return null; }
    var arch = model.arch;
    var kvHeads = arch.kv_heads || arch.heads;
    var headDim = arch.head_dim || Math.floor(arch.hidden / arch.heads);
    var weights = model.params_b * 1e9 * DATA.quant_bytes[quant];
    var kv = 2 * arch.layers * kvHeads * headDim * ctx * batch * DATA.kv_bytes.fp16;
    var act = batch * ctx * arch.hidden * DATA.activation_bytes;
    return {
      weight_gib: weights / GIB,
      kv_cache_gib: kv / GIB,
      activation_gib: act / GIB,
      total_gib: (weights + kv + act) / GIB
    };
  }

  function cost(model, cacheHit, retries, inputShare, inputTokens, outputTokens) {
    // An undeclared price is unknown, not zero: report null so the UI can
    // say pricing is unavailable instead of showing a false $0 cost.
    if (model.input === null || model.input === undefined
        || model.output === null || model.output === undefined) {
      return { blended_per_million: null, request_usd: null };
    }
    var cachedPrice = (model.cache === null || model.cache > model.input)
      ? model.input : model.cache;
    var inputAfterCache = (1 - cacheHit) * model.input + cacheHit * cachedPrice;
    var attemptMultiplier = 1 + retries;
    var blended = (inputShare * inputAfterCache
      + (1 - inputShare) * model.output) * attemptMultiplier;
    var requestUsd = (inputTokens * inputAfterCache + outputTokens * model.output)
      / 1e6 * attemptMultiplier;
    return { blended_per_million: blended, request_usd: requestUsd };
  }

  function breakEven(model, gpu, hours, volume, inputShare, cacheHit, retries) {
    var perMillion = cost(model, cacheHit, retries, inputShare, 0, 0).blended_per_million;
    if (perMillion === null || perMillion === undefined) { return null; }
    var perToken = perMillion / 1e6;
    var dailyGpu = gpu.hourly * hours;
    return {
      daily_gpu_usd: dailyGpu,
      daily_api_usd: volume * perToken,
      // A genuine $0 price is priced, not missing: the daily API cost
      // computes to $0.00, and only the break-even volume is undefined
      // because the API side costs $0 at every volume.
      break_even_daily_tokens: perMillion > 0 ? dailyGpu / perToken : null
    };
  }

  function humanizeTokens(value) {
    if (value >= 1e6) { return (value / 1e6) + "M"; }
    if (value >= 1e3) { return (value / 1e3) + "K"; }
    return String(value);
  }

  function readQuery() {
    var params = new URLSearchParams(window.location.search);
    var pick = function (key, fallback) {
      var value = params.get(key);
      return (value === null || value === "") ? fallback : value;
    };
    return {
      model: pick("model", DATA.defaults.model),
      quant: pick("quant", DATA.defaults.quant),
      ctx: parseInt(pick("ctx", String(DATA.defaults.ctx)), 10),
      gpu: pick("gpu", DATA.defaults.gpu),
      volume: parseFloat(pick("volume", String(DATA.defaults.volume)))
    };
  }

  function gpuById(id) {
    for (var i = 0; i < DATA.gpus.length; i += 1) {
      if (DATA.gpus[i].id === id) { return DATA.gpus[i]; }
    }
    return DATA.gpus[0];
  }

  function modelBySlug(slug) {
    for (var i = 0; i < DATA.models.length; i += 1) {
      if (DATA.models[i].slug === slug) { return DATA.models[i]; }
    }
    return DATA.models[0];
  }

  function resolveModel(param) {
    if (!param) { return DATA.defaults.model; }
    var i;
    for (i = 0; i < DATA.models.length; i += 1) {
      if (DATA.models[i].slug === param) { return param; }
    }
    // A provider-qualified value (``openai/gpt-4o``) names the base model
    // the catalog lists under its bare slug (``gpt-4o``): try the model
    // tail as an exact slug before any suffix matching, so the primary
    // record wins instead of an ambiguous multi-match fallback.
    var tail = param.split("/").pop();
    if (tail !== param) {
      for (i = 0; i < DATA.models.length; i += 1) {
        if (DATA.models[i].slug === tail) { return tail; }
      }
    }
    var matches = [];
    for (i = 0; i < DATA.models.length; i += 1) {
      var slug = DATA.models[i].slug;
      if (slug.endsWith("/" + param) || slug.split("/").pop() === param) {
        matches.push(slug);
      }
    }
    if (matches.length === 1) { return matches[0]; }
    return DATA.defaults.model;
  }

  function payAttentionToErrors(message) {
    var error = document.getElementById("sim-error");
    if (!error) { return; }
    error.textContent = message || "";
    error.hidden = !message;
  }

  function update() {
    var modelSelect = document.getElementById("sim-model");
    var quantSelect = document.getElementById("sim-quant");
    var ctxInput = document.getElementById("sim-ctx");
    var gpuSelect = document.getElementById("sim-gpu");
    var volumeInput = document.getElementById("sim-volume");
    var model = modelBySlug(modelSelect.value);
    var gpu = gpuById(gpuSelect.value);
    var quant = quantSelect.value;
    var ctx = parseInt(ctxInput.value, 10);
    var volume = parseFloat(volumeInput.value);

    if (!isFinite(ctx) || ctx < 1) {
      payAttentionToErrors("Context must be a positive integer.");
      return;
    }
    if (!isFinite(volume) || volume < 0) {
      payAttentionToErrors("Daily token volume must be zero or more.");
      return;
    }
    payAttentionToErrors("");

    var memory = vram(model, quant, ctx, DATA.defaults.batch);
    var prices = cost(model, DATA.defaults.cache_hit, DATA.defaults.retry,
      DATA.defaults.input_share, DATA.defaults.request_input_tokens,
      DATA.defaults.request_output_tokens);
    var economics = breakEven(model, gpu, DATA.defaults.gpu_hours, volume,
      DATA.defaults.input_share, DATA.defaults.cache_hit, DATA.defaults.retry);
    // A model that does not fit on one GPU is priced on the smallest whole
    // GPU count that holds it; a model with no architecture profile is
    // API-only and gets no GPU-side figures at all.
    var gpuCount = memory
      ? Math.max(1, Math.ceil(memory.total_gib / gpu.vram_gib))
      : 1;
    var gpuDayTotal = (economics && memory)
      ? economics.daily_gpu_usd * gpuCount
      : null;
    var breakEvenTotal = (economics && memory
        && economics.break_even_daily_tokens !== null)
      ? economics.break_even_daily_tokens * gpuCount
      : null;

    var set = function (id, text) {
      var el = document.getElementById(id);
      if (el) { el.textContent = text; }
    };
    set("out-weight", memory ? fmt(memory.weight_gib, 2) + " GiB" : "n/a");
    set("out-kv", memory ? fmt(memory.kv_cache_gib, 2) + " GiB" : "n/a");
    set("out-act", memory ? fmt(memory.activation_gib, 2) + " GiB" : "n/a");
    set("out-total", memory ? fmt(memory.total_gib, 2) + " GiB" : "n/a");
    set("out-blended", fmt(prices.blended_per_million, 4));
    set("out-request", prices.request_usd === null
      ? "n/a" : "$" + fmt(prices.request_usd, 6));
    set("out-gpu-day", gpuDayTotal !== null ? "$" + fmt(gpuDayTotal, 2) : "n/a");
    set("out-api-day", economics ? "$" + fmt(economics.daily_api_usd, 2) : "n/a");
    set("out-breakeven", breakEvenTotal !== null
      ? humanizeTokens(Math.round(breakEvenTotal)) + " tokens/day"
      : "n/a");
    set("out-vram-hours", gpu.vram_gib + " GiB");

    var verdict = document.getElementById("out-verdict");
    if (verdict) {
      var priced = model.input !== null && model.input !== undefined
        && model.output !== null && model.output !== undefined;
      if (!priced) {
        verdict.textContent = "Pricing unavailable: no published API price "
          + "for this model, so no cost comparison can be made.";
        verdict.className = "status";
      } else if (!model.arch) {
        verdict.textContent = "API-only: no published architecture profile "
          + "for this model, so self-hosting cannot be evaluated.";
        verdict.className = "status";
      } else if (economics) {
        var cheaper = gpuDayTotal < economics.daily_api_usd;
        verdict.textContent = cheaper
          ? (gpuCount > 1
            ? "Self-hosting on " + gpuCount + " x " + gpu.name
              + " is cheaper at this volume."
            : "Self-hosting is cheaper at this volume.")
          : "The hosted API is cheaper at this volume.";
        verdict.className = "status " + (cheaper ? "good" : "bad");
      }
    }

    var fit = document.getElementById("out-fit");
    if (fit) {
      if (!memory) {
        fit.textContent = "No published architecture profile for this model; "
          + "it is available through the hosted API only.";
        fit.className = "status";
      } else if (memory.total_gib <= gpu.vram_gib) {
        fit.textContent = "Fits in " + gpu.name + " (" + gpu.vram_gib + " GiB).";
        fit.className = "status good";
      } else {
        fit.textContent = "Does not fit on 1 x " + gpu.name + " ("
          + gpu.vram_gib + " GiB): needs " + fmt(memory.total_gib, 2)
          + " GiB, so it requires at least " + gpuCount + " x " + gpu.name + ".";
        fit.className = "status bad";
      }
    }

    var params = new URLSearchParams();
    params.set("model", model.slug);
    params.set("quant", quant);
    params.set("ctx", String(ctx));
    params.set("gpu", gpu.id);
    params.set("volume", String(volume));
    window.history.replaceState(null, "", "?" + params.toString());
  }

  var form = document.getElementById("sim-form");
  if (!form) { return; }
  var initial = readQuery();
  document.getElementById("sim-model").value = resolveModel(initial.model);
  document.getElementById("sim-quant").value = initial.quant;
  document.getElementById("sim-ctx").value = initial.ctx;
  document.getElementById("sim-gpu").value = initial.gpu;
  document.getElementById("sim-volume").value = initial.volume;
  form.addEventListener("input", update);
  form.addEventListener("submit", function (event) {
    event.preventDefault();
    update();
  });
  update();
}());
"""


def escape(text: object) -> str:
    """Escape a value for HTML text and attribute contexts."""
    return html.escape(str(text), quote=True)


def render_attributes(attributes: dict[str, str]) -> str:
    """Render an attribute dict, skipping empty values, in sorted key order."""
    parts = [f' {key}="{escape(value)}"' for key, value in sorted(attributes.items()) if value]
    return "".join(parts)


def render_document(
    *,
    title: str,
    description: str,
    canonical_url: str,
    site_title: str,
    css_href: str,
    body: str,
    nav_items: Sequence[tuple[str, str]],
    current_path: str,
    og_type: str = "website",
    og_image: str | None = None,
    json_ld: str | None = None,
    head_extra: str = "",
    footer_html: str = "",
) -> str:
    """Render a complete HTML document with SEO, Open Graph and Twitter tags."""
    nav_parts = []
    for href, label in nav_items:
        current = ' aria-current="page"' if href == current_path else ""
        nav_parts.append(f'<a href="{escape(href)}"{current}>{escape(label)}</a>')
    nav = "".join(nav_parts)
    og_image_tags = ""
    if og_image:
        og_image_tags = (
            f'<meta property="og:image" content="{escape(og_image)}">\n'
            f'<meta name="twitter:image" content="{escape(og_image)}">\n'
        )
    json_ld_tag = ""
    if json_ld:
        json_ld_tag = (
            '<script type="application/ld+json">' + json_ld.replace("</", "<\\/")
            + "</script>\n"
        )
    return (
        "<!doctype html>\n"
        '<html lang="en">\n<head>\n'
        '<meta charset="utf-8">\n'
        '<meta name="viewport" content="width=device-width, initial-scale=1">\n'
        f"<title>{escape(title)}</title>\n"
        f'<meta name="description" content="{escape(description)}">\n'
        f'<link rel="canonical" href="{escape(canonical_url)}">\n'
        '<link rel="alternate" type="application/rss+xml" title="'
        + escape(site_title)
        + ' changelog" href="/feed.xml">\n'
        f'<meta property="og:type" content="{escape(og_type)}">\n'
        f'<meta property="og:site_name" content="{escape(site_title)}">\n'
        f'<meta property="og:title" content="{escape(title)}">\n'
        f'<meta property="og:description" content="{escape(description)}">\n'
        f'<meta property="og:url" content="{escape(canonical_url)}">\n'
        "<meta name=\"twitter:card\" content=\"summary_large_image\">\n"
        f"{og_image_tags}"
        f'<link rel="stylesheet" href="{escape(css_href)}">\n'
        f"{json_ld_tag}{head_extra}"
        "</head>\n<body>\n"
        '<a class="skip" href="#main">Skip to content</a>\n'
        '<header class="site-header"><div class="wrap">'
        f'<a class="brand" href="/">llmcost<span>ledger</span></a>'
        f'<nav class="site-nav" aria-label="Primary">{nav}</nav>'
        "</div></header>\n"
        f'<main id="main" class="wrap">\n{body}\n</main>\n'
        f"{footer_html}"
        "</body>\n</html>\n"
    )


def render_footer(site_title: str, *, snapshot_id: str, as_of_date: str) -> str:
    """Render the site footer with provenance for the data on the page."""
    return (
        '<footer class="site-footer"><div class="wrap">'
        f"<span>{escape(site_title)}</span>"
        f"<span>snapshot {escape(snapshot_id)} | as of {escape(as_of_date)}</span>"
        '<span><a href="/api/v1/latest.json">JSON API</a></span>'
        '<span><a href="/feed.xml">RSS</a></span>'
        '<span><a href="/sitemap.xml">Sitemap</a></span>'
        "</div></footer>"
    )


def render_table(
    *,
    caption: str,
    columns: Sequence[tuple[str, str]],
    rows: Sequence[Sequence[str]],
    numeric_columns: Iterable[int] = (),
) -> str:
    """Render a data table. Cell content is treated as already-escaped markup."""
    numeric = set(numeric_columns)
    head = "".join(
        f'<th scope="col"{render_attributes({"class": "num" if index in numeric else ""})}>'
        f"{escape(label)}</th>"
        for index, (_, label) in enumerate(columns)
    )
    body_rows = []
    for row in rows:
        cells = []
        for index, cell in enumerate(row):
            css = "num" if index in numeric else ""
            cells.append(f'<td{render_attributes({"class": css})}>{cell}</td>')
        body_rows.append("<tr>" + "".join(cells) + "</tr>")
    return (
        '<div class="table-wrap"><table>'
        f"<caption>{escape(caption)}</caption>"
        f'<thead><tr>{head}</tr></thead>'
        "<tbody>" + "".join(body_rows) + "</tbody></table></div>"
        '<p class="table-hint">Swipe the table sideways to see every column.</p>'
    )


def render_stat_list(items: Sequence[tuple[str, str]]) -> str:
    """Render a definition list of headline numbers."""
    terms = "".join(
        f"<div class=\"stat\"><dt>{escape(label)}</dt><dd>{escape(value)}</dd></div>"
        for label, value in items
    )
    return f'<dl class="stats">{terms}</dl>'


__all__ = [
    "SIMULATOR_SCRIPT",
    "SITE_CSS",
    "escape",
    "render_attributes",
    "render_document",
    "render_footer",
    "render_stat_list",
    "render_table",
]
