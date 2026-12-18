"""Parser for the WSC2023 Apache-2.0 Digital Rigvedic Index (Anukramaṇī)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re

from vedaquery.core.logging_utils import get_logger
from vedaquery.ingestion.identifiers import format_canonical_id

logger = get_logger(__name__)

_RANGE_SEGMENT_RE = re.compile(r"^\(([^)]+)\)\s*(.+)$")


@dataclass(frozen=True)
class AnukramaniEntry:
    canonical_id: str
    rishi: list[str]
    devata: list[str]
    chandas: str | None


def _expand_verse_spec(spec: str, total_verses: int) -> dict[int, list[str]]:
    """Expand Anukramaṇī strings like '(1-3)aśvinau,(4-6)indraḥ' into per-verse label lists."""
    spec = spec.strip()
    per_verse: dict[int, list[str]] = {v: [] for v in range(1, total_verses + 1)}
    if not spec:
        return per_verse

    # Check if range prefixes like '(1-3)...' exist anywhere in the field
    if "(" not in spec:
        for v in range(1, total_verses + 1):
            per_verse[v].append(spec)
        return per_verse

    # Split only on commas outside parentheses
    chunks: list[str] = []
    depth = 0
    start = 0
    for idx, ch in enumerate(spec):
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth = max(0, depth - 1)
        elif ch == "," and depth == 0:
            chunks.append(spec[start:idx].strip())
            start = idx + 1
    chunks.append(spec[start:].strip())

    for chunk in chunks:
        if not chunk:
            continue
        m = _RANGE_SEGMENT_RE.match(chunk)
        if not m:
            # Fallback for unparenthesized trailing segment
            for v in range(1, total_verses + 1):
                if chunk not in per_verse[v]:
                    per_verse[v].append(chunk)
            continue

        range_part, label = m.group(1), m.group(2).strip()
        for part in range_part.split(","):
            part = part.strip()
            if not part:
                continue
            if "-" in part:
                bounds = part.split("-", 1)
                lo, hi = int(bounds[0].strip()), int(bounds[1].strip())
                for v in range(max(1, lo), min(total_verses, hi) + 1):
                    if label not in per_verse[v]:
                        per_verse[v].append(label)
            else:
                v = int(part)
                if 1 <= v <= total_verses and label not in per_verse[v]:
                    per_verse[v].append(label)

    return per_verse


def parse_wsc2023_anukramani(wsc_root: Path) -> dict[str, AnukramaniEntry]:
    """Parse Anukramani/Mandala_1..10.txt into per-mantra Rishi, Devata, and Chandas entries."""
    anuk_dir = wsc_root / "Anukramani"
    entries: dict[str, AnukramaniEntry] = {}

    for mandala in range(1, 11):
        fpath = anuk_dir / f"Mandala_{mandala}.txt"
        if not fpath.exists():
            raise FileNotFoundError(f"Missing Anukramaṇī file: {fpath}")

        lines = fpath.read_text(encoding="utf-8").splitlines()
        for line in lines[1:]:  # Skip header: hymn.verses.seer.divinity.meter
            line = line.strip()
            if not line:
                continue
            parts = line.split(".", 4)
            if len(parts) == 4:
                # Handle WSC2023 Mandala 8.31 where '.' between seer & divinity is omitted
                sukta = int(parts[0].strip())
                verses = int(parts[1].strip())
                meter_map = _expand_verse_spec(parts[3], verses)
                for mantra in range(1, verses + 1):
                    cid = format_canonical_id(mandala, sukta, mantra)
                    meters = meter_map.get(mantra, [])
                    entries[cid] = AnukramaniEntry(
                        canonical_id=cid,
                        rishi=[],
                        devata=[],
                        chandas=", ".join(meters) if meters else None,
                    )
                logger.warning(
                    "Anukramaṇī line in Mandala %d Sukta %d lacked seer/divinity separator; preserved meter only.",
                    mandala,
                    sukta,
                )
                continue
            if len(parts) != 5:
                logger.warning("Skipping malformed Anukramaṇī line in Mandala %d: %r", mandala, line)
                continue

            sukta = int(parts[0].strip())
            verses = int(parts[1].strip())
            seer_spec, devata_spec, meter_spec = parts[2], parts[3], parts[4]

            rishi_map = _expand_verse_spec(seer_spec, verses)
            devata_map = _expand_verse_spec(devata_spec, verses)
            meter_map = _expand_verse_spec(meter_spec, verses)

            for mantra in range(1, verses + 1):
                cid = format_canonical_id(mandala, sukta, mantra)
                meters = meter_map.get(mantra, [])
                entries[cid] = AnukramaniEntry(
                    canonical_id=cid,
                    rishi=rishi_map.get(mantra, []),
                    devata=devata_map.get(mantra, []),
                    chandas=", ".join(meters) if meters else None,
                )

    logger.info("Parsed WSC2023 Anukramaṇī entries: %d mantras.", len(entries))
    return entries
