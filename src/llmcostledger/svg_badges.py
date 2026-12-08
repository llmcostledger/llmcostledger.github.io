"""Deterministic SVG badges for the static site.

Each badge is a flat, self-contained SVG in the shape of a shields-style
label, sized from a fixed character-width table so the same inputs always
produce the same bytes. Labels and values are escaped for XML, control
characters are rejected, and there is no embedded font, script or external
reference, so a badge renders identically inside a GitHub README, an HTML
page or an image viewer.

Colors encode the price band: a model at or below one dollar per million
input tokens is green, up to five dollars is amber, above that is red, and
an unknown price is grey.
"""

from __future__ import annotations

import re
import unicodedata

from .errors import BadgeError
from .models import DailySnapshot, ModelSpec

FONT_SIZE = 11
BADGE_HEIGHT = 20
PADDING = 10
MIN_SEGMENT_WIDTH = 30

LABEL_BACKGROUND = "#555b66"
UNKNOWN_COLOR = "#6b7280"
CHEAP_COLOR = "#2f855a"
MID_COLOR = "#a16207"
EXPENSIVE_COLOR = "#b91c1c"

# Advance widths in pixels for 11px Verdana-style text. Anything not listed
# falls back to the average width, which keeps the box from clipping while
# staying deterministic.
_CHAR_WIDTHS = {
    "i": 4, "l": 4, "j": 4, "t": 5, "f": 5, "r": 6, "I": 4, " ": 4,
    "m": 11, "w": 10, "M": 10, "W": 11, "0": 7, "1": 7, "2": 7, "3": 7,
    "4": 7, "5": 7, "6": 7, "7": 7, "8": 7, "9": 7, ".": 4, ",": 4,
    "-": 5, "/": 5, "$": 7, "K": 8, "G": 9, "B": 8, "L": 7,
}
_DEFAULT_CHAR_WIDTH = 7

_CONTROL_CHARACTERS = re.compile(r"[\x00-\x1f\x7f]")


def escape_xml(text: object) -> str:
    """Escape text for an XML attribute or text node."""
    value = str(text)
    return (
        value.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
        .replace("'", "&apos;")
    )


def _clean_segment(text: str, name: str) -> str:
    if not isinstance(text, str):
        raise BadgeError(f"{name} must be a string, got {type(text).__name__}")
    if _CONTROL_CHARACTERS.search(text):
        raise BadgeError(f"{name} contains control characters")
    stripped = " ".join(text.split())
    if not stripped:
        raise BadgeError(f"{name} must be non-empty")
    for character in stripped:
        if unicodedata.category(character).startswith("C"):
            raise BadgeError(f"{name} contains a non-printable character")
    return stripped


def text_width(text: str) -> int:
    """Approximate rendered width of text at the badge font size."""
    return sum(_CHAR_WIDTHS.get(character, _DEFAULT_CHAR_WIDTH) for character in text)


def _segment_width(text: str) -> int:
    return max(MIN_SEGMENT_WIDTH, text_width(text) + 2 * PADDING)


def humanize_tokens(tokens: int) -> str:
    """Format a token count the way a context badge reads: 128K, 1M, 8192.

    A scaled value within three percent of a whole number is shown whole, so
    8192 reads 8K and 131072 reads 131K, while 1500 keeps its 1.5K.
    """
    if isinstance(tokens, bool) or not isinstance(tokens, int):
        raise BadgeError(f"tokens must be an integer, got {type(tokens).__name__}")
    if tokens < 0:
        raise BadgeError(f"tokens must be non-negative, got {tokens}")
    for base, suffix in ((1_000_000, "M"), (1_000, "K")):
        if tokens >= base:
            scaled = tokens / base
            if abs(scaled - round(scaled)) / scaled < 0.03:
                return f"{round(scaled)}{suffix}"
            return f"{scaled:.1f}{suffix}"
    return str(tokens)


def render_badge(label: str, value: str, *, color: str = UNKNOWN_COLOR) -> str:
    """Render one flat badge as a standalone SVG document."""
    clean_label = _clean_segment(label, "label")
    clean_value = _clean_segment(value, "value")
    if not re.fullmatch(r"#[0-9a-fA-F]{6}", color):
        raise BadgeError(f"color must be a #rrggbb hex value, got {color!r}")
    label_width = _segment_width(clean_label)
    value_width = _segment_width(clean_value)
    total_width = label_width + value_width
    label_x = label_width / 2.0
    value_x = label_width + value_width / 2.0
    accessible = escape_xml(f"{clean_label}: {clean_value}")
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{total_width}" '
        f'height="{BADGE_HEIGHT}" viewBox="0 0 {total_width} {BADGE_HEIGHT}" '
        f'role="img" aria-label="{accessible}">\n'
        f"  <title>{accessible}</title>\n"
        f'  <clipPath id="r"><rect width="{total_width}" height="{BADGE_HEIGHT}" '
        'rx="3"/></clipPath>\n'
        f'  <g clip-path="url(#r)">\n'
        f'    <rect width="{label_width}" height="{BADGE_HEIGHT}" '
        f'fill="{LABEL_BACKGROUND}"/>\n'
        f'    <rect x="{label_width}" width="{value_width}" height="{BADGE_HEIGHT}" '
        f'fill="{color}"/>\n'
        "  </g>\n"
        f'  <g fill="#ffffff" font-family="Verdana,Geneva,DejaVu Sans,sans-serif" '
        f'font-size="{FONT_SIZE}" text-anchor="middle">\n'
        f'    <text x="{label_x:g}" y="14">{escape_xml(clean_label)}</text>\n'
        f'    <text x="{value_x:g}" y="14">{escape_xml(clean_value)}</text>\n'
        "  </g>\n"
        "</svg>\n"
    )


def price_band_color(price: float | None) -> str:
    """Map an input price per million tokens onto a badge color."""
    if price is None:
        return UNKNOWN_COLOR
    if price <= 1.0:
        return CHEAP_COLOR
    if price <= 5.0:
        return MID_COLOR
    return EXPENSIVE_COLOR


def format_price(price: float | None) -> str:
    """Format a per-million price for a badge value."""
    if price is None:
        return "n/a"
    if price == 0.0:
        return "$0.00"
    if price < 0.01:
        return f"${price:.4f}"
    if price < 1.0:
        return f"${price:.2f}"
    return f"${price:.2f}"


def render_price_badge(spec: ModelSpec, *, price_status: str = "accepted") -> str:
    """Input price per million tokens with a band color.

    A stale_quarantined price is the last accepted value, not a current
    feed price. The badge says so and drops the band color, because a
    badge is normally embedded (a README, another site) where the model
    page's stale note is not visible.
    """
    price = spec.input_cost_per_million_usd
    if price_status == "stale_quarantined":
        return render_badge(
            "price / 1M",
            format_price(price) + " in (stale)",
            color=UNKNOWN_COLOR,
        )
    return render_badge(
        "price / 1M",
        format_price(price) + " in",
        color=price_band_color(price),
    )


def render_context_badge(spec: ModelSpec) -> str:
    """Context window badge, grey when the source declares no window."""
    tokens = spec.max_input_tokens
    if tokens is None:
        return render_badge("context", "n/a", color=UNKNOWN_COLOR)
    return render_badge("context", humanize_tokens(tokens), color="#245e7a")


def render_sync_badge(snapshot: DailySnapshot) -> str:
    """Last-sync badge carrying the snapshot date."""
    return render_badge("last sync", snapshot.as_of_date, color="#3f5d2f")


def badge_filename(canonical_slug: str) -> str:
    """File name for a model badge, validated as a safe path segment."""
    return slug_segment(canonical_slug) + ".svg"


def slug_segment(canonical_slug: str) -> str:
    """Convert a canonical slug into a safe, collision-resistant path segment."""
    if not isinstance(canonical_slug, str) or not canonical_slug.strip():
        raise BadgeError("canonical slug must be a non-empty string")
    raw_segments = re.split(r"[/\\]+", canonical_slug.strip())
    if any(segment.strip(".") == "" and segment for segment in raw_segments):
        raise BadgeError(f"slug {canonical_slug!r} resolves to a parent path")
    segment = re.sub(r"[^a-z0-9._-]+", "-", canonical_slug.strip().lower())
    segment = segment.strip("-.")
    if not segment:
        raise BadgeError(f"slug {canonical_slug!r} has no usable characters")
    if ".." in segment:
        raise BadgeError(f"slug {canonical_slug!r} resolves to a parent path")
    return segment


__all__ = [
    "BADGE_HEIGHT",
    "CHEAP_COLOR",
    "EXPENSIVE_COLOR",
    "MID_COLOR",
    "UNKNOWN_COLOR",
    "badge_filename",
    "escape_xml",
    "format_price",
    "humanize_tokens",
    "price_band_color",
    "render_badge",
    "render_context_badge",
    "render_price_badge",
    "render_sync_badge",
    "slug_segment",
    "text_width",
]
