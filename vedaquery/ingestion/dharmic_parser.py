"""Parser for bhavykhatri/DharmicData Rigveda JSON (ODbL v1.0) for Devanagari cross-validation."""

from __future__ import annotations

import json
from pathlib import Path
import re

from vedaquery.core.logging_utils import get_logger
from vedaquery.ingestion.identifiers import format_canonical_id

logger = get_logger(__name__)

_DEVANAGARI_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")
# Matches trailing mantra index markers such as '॥१॥' or '॥ १२ ॥'
_MANTRA_END_RE = re.compile(r"॥\s*([०-९0-9]+)\s*॥?")


def parse_dharmic_rigveda(dharmic_rigveda_dir: Path) -> tuple[dict[str, str], list[str]]:
    """Parse rigveda_mandala_1..10.json into {canonical_id: accented_devanagari_text}."""
    verses: dict[str, str] = {}
    warnings: list[str] = []

    for mandala in range(1, 11):
        fpath = dharmic_rigveda_dir / f"rigveda_mandala_{mandala}.json"
        if not fpath.exists():
            warnings.append(f"Missing DharmicData file: {fpath.name}")
            continue

        data = json.loads(fpath.read_text(encoding="utf-8"))
        for entry in data:
            m_num = int(entry["mandala"])
            s_num = int(entry["sukta"])
            raw_text = entry.get("text", "")
            lines = [ln.strip() for ln in raw_text.splitlines() if ln.strip()]
            if not lines:
                continue

            # Split mantra blocks ending with '॥<digits>॥' while skipping Anukramaṇī header lines
            # before the first verse marker.
            body_lines = _strip_leading_anukramani(lines)
            body = "\n".join(body_lines)
            segments = _split_numbered_verses(body)
            for v_num, verse_text in segments:
                cid = format_canonical_id(m_num, s_num, v_num)
                if cid in verses:
                    warnings.append(f"Duplicate DharmicData mantra {cid}")
                    continue
                verses[cid] = verse_text

    logger.info("Parsed DharmicData Rigveda Devanagari verses: %d (warnings: %d)", len(verses), len(warnings))
    return verses, warnings


def _strip_leading_anukramani(lines: list[str]) -> list[str]:
    """Skip leading Anukramaṇī prose line(s) until the first verse content line."""
    if not lines:
        return []
    # In DharmicData, line 0 (and sometimes line 1 if wrapped) summarizes count/Rishi/Devata/Chandas
    # ending with a single danda '।' or meter name, before verses ending in '॥१॥'.
    for idx, ln in enumerate(lines):
        if "॥" in ln:
            # Find start of verse 1: usually immediately after the last header line prior to first '॥'
            start = 1 if idx >= 1 else 0
            # If line 1 was wrapped header (no danda or has Devata range like '१०-१२'), skip up to idx
            if idx >= 2 and ("।" in lines[idx - 1] or "-" in lines[idx - 1]) and "।" not in lines[idx]:
                start = idx
            elif idx >= 2 and "॥" not in lines[idx - 1] and lines[idx - 1].endswith("।"):
                start = idx
            return lines[start:]
    return lines[1:]


def _split_numbered_verses(body: str) -> list[tuple[int, str]]:
    """Extract (verse_number, verse_text) pairs ending at Devanagari verse numbers."""
    results: list[tuple[int, str]] = []
    last_idx = 0
    for match in _MANTRA_END_RE.finditer(body):
        verse_num_str = match.group(1).translate(_DEVANAGARI_DIGITS)
        verse_num = int(verse_num_str)
        chunk = body[last_idx : match.end()].strip()
        if chunk:
            results.append((verse_num, chunk))
        last_idx = match.end()
    return results

