"""Sanskrit-aware normalization and transliteration preserving immutable original texts."""

from __future__ import annotations

import re
import unicodedata

from indic_transliteration import sanscript
from indic_transliteration.sanscript import transliterate

from vedaquery.core.schema import MantraTextVariants

# Devanagari Vedic svara / pitch accent codepoints (Udātta, Anudātta, Vedic Extensions)
_DEVANAGARI_ACCENT_RE = re.compile(r"[\u0951-\u0954\u1CD0-\u1CFF]")
_DEVANAGARI_PUNCT_DIGITS_RE = re.compile(r"[।॥०-९0-9]+")

# Pitch accent combining marks that appear on vowels/sonorants in accented IAST / ISO-15919
# (grave U+0300, acute U+0301, circumflex U+0302, diaeresis U+0308, vertical line above U+030D)
_LATIN_PITCH_ACCENT_MARKS = {
    "\u0300",  # combining grave
    "\u0301",  # combining acute
    "\u0302",  # combining circumflex
    "\u0308",  # combining diaeresis
    "\u030D",  # combining vertical line above
}

# ISO-15919 -> standard IAST normalization replacements (applied after NFC)
_ISO_TO_IAST_MAP = (
    ("r̥̄", "ṝ"),
    ("R̥̄", "Ṝ"),
    ("r̥", "ṛ"),
    ("R̥", "Ṛ"),
    ("l̥̄", "ḹ"),
    ("L̥̄", "Ḹ"),
    ("l̥", "ḷ"),
    ("L̥", "Ḷ"),
    ("ṁ", "ṃ"),
    ("Ṁ", "Ṃ"),
)

# ASCII folding for diacritic-free search
_IAST_ASCII_TRANSLATION = str.maketrans(
    {
        "ā": "a",
        "Ā": "A",
        "ī": "i",
        "Ī": "I",
        "ū": "u",
        "Ū": "U",
        "ṛ": "r",
        "Ṛ": "R",
        "ṝ": "r",
        "Ṝ": "R",
        "ḷ": "l",
        "Ḷ": "L",
        "ḹ": "l",
        "Ḹ": "L",
        "ḻ": "l",
        "Ḻ": "L",
        "ṅ": "n",
        "Ṅ": "N",
        "ñ": "n",
        "Ñ": "N",
        "ṇ": "n",
        "Ṇ": "N",
        "ṭ": "t",
        "Ṭ": "T",
        "ḍ": "d",
        "Ḍ": "D",
        "ś": "s",
        "Ś": "S",
        "ṣ": "s",
        "Ṣ": "S",
        "ṃ": "m",
        "Ṃ": "M",
        "ṁ": "m",
        "Ṁ": "M",
        "ḥ": "h",
        "Ḥ": "H",
        "’": "'",
        "‘": "'",
    }
)

_WHITESPACE_RE = re.compile(r"\s+")
_SEARCH_PUNCT_RE = re.compile(r"[।॥|,;:.!?\"'()\[\]{}]+")


def strip_vedic_accents_devanagari(text: str) -> str:
    """Return a NEW search-friendly Devanagari string with Vedic svaras removed.

    Never mutates the caller's original text. Preserves anusvāra, visarga,
    candrabindu, and virāma intact.
    """
    if not text:
        return ""
    cleaned = _DEVANAGARI_ACCENT_RE.sub("", text)
    cleaned = _DEVANAGARI_PUNCT_DIGITS_RE.sub(" ", cleaned)
    return _WHITESPACE_RE.sub(" ", cleaned).strip()


def normalize_iso15919_and_strip_accents(text: str) -> str:
    """Convert VedaWeb ISO-15919 + pitch accents into clean accent-free canonical IAST."""
    if not text:
        return ""
    # Decompose so combining pitch accents (acute/grave) detach cleanly from macrons/dots
    nfd = unicodedata.normalize("NFD", text)
    no_pitch = "".join(ch for ch in nfd if ch not in _LATIN_PITCH_ACCENT_MARKS)
    nfc = unicodedata.normalize("NFC", no_pitch)
    for src, dst in _ISO_TO_IAST_MAP:
        nfc = nfc.replace(src, dst)
    # Remove Padapāṭha/Lubotsky metrical link symbols (`-_`, `ऽ`, etc.) for search
    nfc = nfc.replace("-_", " ").replace("ǀ", " ").replace("ǁ", " ")
    nfc = _SEARCH_PUNCT_RE.sub(" ", nfc)
    return _WHITESPACE_RE.sub(" ", nfc).strip()


def fold_iast_to_ascii(text: str) -> str:
    """Fold accented/diacritic IAST/ISO-15919 text into lowercase ASCII for forgiving search."""
    if not text:
        return ""
    iast = normalize_iso15919_and_strip_accents(text)
    folded = iast.translate(_IAST_ASCII_TRANSLATION)
    # Strip any lingering combining marks after folding
    nfd = unicodedata.normalize("NFD", folded)
    ascii_only = "".join(ch for ch in nfd if unicodedata.category(ch) != "Mn")
    return _WHITESPACE_RE.sub(" ", ascii_only).strip().lower()


def transliterate_sanskrit(
    text: str,
    source_scheme: str,
    target_scheme: str,
    strip_accents_first: bool = True,
) -> str:
    """Transliterate Sanskrit between Devanagari, IAST, SLP1, HK, and ITRANS."""
    if not text:
        return ""
    scheme_map = {
        "devanagari": sanscript.DEVANAGARI,
        "iast": sanscript.IAST,
        "slp1": sanscript.SLP1,
        "hk": sanscript.HK,
        "itrans": sanscript.ITRANS,
    }
    src = scheme_map[source_scheme.lower()]
    dst = scheme_map[target_scheme.lower()]

    prepared = text
    if strip_accents_first:
        if src == sanscript.DEVANAGARI:
            prepared = _DEVANAGARI_ACCENT_RE.sub("", prepared)
        elif src == sanscript.IAST:
            prepared = normalize_iso15919_and_strip_accents(prepared)
    return transliterate(prepared, src, dst)


def normalize_query_variants(query: str) -> dict[str, str]:
    """Generate Devanagari, IAST, and ASCII-folded search variants for a user query."""
    raw = query.strip()
    if not raw:
        return {"raw": "", "iast": "", "ascii": "", "devanagari": ""}

    has_devanagari = any("\u0900" <= ch <= "\u097F" for ch in raw)
    if has_devanagari:
        dev_norm = strip_vedic_accents_devanagari(raw)
        iast_norm = transliterate_sanskrit(dev_norm, "devanagari", "iast", strip_accents_first=False)
        ascii_norm = fold_iast_to_ascii(iast_norm)
    else:
        iast_norm = normalize_iso15919_and_strip_accents(raw)
        ascii_norm = fold_iast_to_ascii(raw)
        dev_norm = ""

    return {
        "raw": raw,
        "iast": iast_norm,
        "ascii": ascii_norm,
        "devanagari": dev_norm,
    }


def build_mantra_text_variants(
    original_devanagari: str | None,
    original_iast: str | None,
    original_padapatha: str | None,
) -> MantraTextVariants:
    """Create an immutable MantraTextVariants storing originals untouched alongside search forms."""
    search_dev = (
        strip_vedic_accents_devanagari(original_devanagari)
        if original_devanagari
        else None
    )

    # Combine Saṃhitā IAST and Padapāṭha (if present) for search normalization
    iast_basis = original_iast or ""
    search_iast = normalize_iso15919_and_strip_accents(iast_basis) if iast_basis else None

    if not search_iast and search_dev:
        search_iast = transliterate_sanskrit(
            search_dev, "devanagari", "iast", strip_accents_first=False
        )

    pada_norm = (
        normalize_iso15919_and_strip_accents(original_padapatha)
        if original_padapatha
        else None
    )
    ascii_parts = [p for p in (search_iast, pada_norm) if p]
    ascii_folded = fold_iast_to_ascii(" ".join(ascii_parts)) if ascii_parts else None

    slp1 = (
        transliterate_sanskrit(search_iast, "iast", "slp1", strip_accents_first=False)
        if search_iast
        else None
    )

    return MantraTextVariants(
        original_devanagari=original_devanagari,
        original_iast=original_iast,
        original_padapatha=original_padapatha,
        slp1_transliteration=slp1,
        search_normalized_devanagari=search_dev,
        search_normalized_iast=search_iast,
        ascii_folded=ascii_folded,
    )

