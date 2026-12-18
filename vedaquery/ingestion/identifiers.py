"""Canonical Vedic textual identifier utilities with strict round-trip validation."""

from __future__ import annotations

import re

from vedaquery.core.exceptions import VedaQueryError

_RV_COMPACT_RE = re.compile(
    r"^(?:RV|ṚV|Rigveda)?\s*0*(\d{1,2})[._,\s]+0*(\d{1,3})[._,\s]+0*(\d{1,3})$",
    re.IGNORECASE,
)
_VEDAWEB_STANZA_RE = re.compile(r"^b0*(\d{1,2})_h0*(\d{1,3})_0*(\d{1,3})$")
_PADDED_RE = re.compile(r"^0*(\d{1,2})\.0*(\d{1,3})\.0*(\d{1,3})$")


def format_canonical_id(
    mandala: int,
    sukta: int,
    mantra: int,
    corpus_prefix: str = "RV",
) -> str:
    """Format canonical human/citation identifier such as 'RV 1.1.1'."""
    validate_rv_coordinates(mandala, sukta, mantra)
    return f"{corpus_prefix.upper()} {mandala}.{sukta}.{mantra}"


def format_padded_id(mandala: int, sukta: int, mantra: int) -> str:
    """Format VedaWeb-compatible zero-padded coordinate such as '01.001.01'."""
    validate_rv_coordinates(mandala, sukta, mantra)
    return f"{mandala:02d}.{sukta:03d}.{mantra:02d}"


def validate_rv_coordinates(mandala: int, sukta: int, mantra: int) -> None:
    """Validate basic bounds for Rigveda Mandala, Sukta, and Mantra coordinates."""
    if not (1 <= mandala <= 10):
        raise VedaQueryError(f"Invalid Rigveda Mandala {mandala}; expected 1..10.")
    if sukta < 1:
        raise VedaQueryError(f"Invalid Sukta {sukta}; expected >= 1.")
    if mantra < 1:
        raise VedaQueryError(f"Invalid Mantra {mantra}; expected >= 1.")


def parse_rv_reference(ref: str) -> tuple[int, int, int]:
    """Parse 'RV 1.1.1', '01.001.01', or 'b01_h001_01' into (mandala, sukta, mantra)."""
    cleaned = ref.strip()
    m = _VEDAWEB_STANZA_RE.match(cleaned)
    if m:
        coords = (int(m.group(1)), int(m.group(2)), int(m.group(3)))
        validate_rv_coordinates(*coords)
        return coords

    m = _PADDED_RE.match(cleaned)
    if m:
        coords = (int(m.group(1)), int(m.group(2)), int(m.group(3)))
        validate_rv_coordinates(*coords)
        return coords

    m = _RV_COMPACT_RE.match(cleaned)
    if m:
        coords = (int(m.group(1)), int(m.group(2)), int(m.group(3)))
        validate_rv_coordinates(*coords)
        return coords

    raise VedaQueryError(f"Unrecognized Rigveda reference format: {ref!r}")

