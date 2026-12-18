"""Conservative parser for Public-Domain H.H. Wilson Rigveda translations (Internet Archive)."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import re

from vedaquery.core.logging_utils import get_logger
from vedaquery.core.schema import ProvenanceRecord, TranslationEntry
from vedaquery.ingestion.identifiers import format_canonical_id

logger = get_logger(__name__)

_ROMAN_VALUES = {"I": 1, "V": 5, "X": 10, "L": 50, "C": 100, "D": 500, "M": 1000}
_MANDALA_MAX_SUKTA = {
    1: 191,
    2: 43,
    3: 62,
    4: 58,
    5: 87,
    6: 75,
    7: 104,
    8: 103,
    9: 114,
    10: 191,
}

# Volume coverage boundaries across the 6-volume Wilson Trübner / Princeton edition
_VOL_SPECS: list[tuple[str, tuple[int, int], tuple[int, int]]] = [
    ("vol1_1866.txt", (1, 1), (1, 121)),
    ("vol2_princeton.txt", (1, 122), (3, 6)),
    ("vol3_1857.txt", (3, 7), (6, 61)),
    ("vol4_princeton.txt", (6, 62), (8, 20)),
    ("vol5_princeton.txt", (8, 21), (9, 114)),
    ("vol6_1888.txt", (10, 1), (10, 191)),
]

_PAREN_SUKTA_RE = re.compile(
    r"^\s*(?:[A-Za-z0-9^*.,]{2,15}\s+)?[IVXLCDMYivxlcdmy0-9.,]*\s*\(([IVXLCDMYT]+)[.,]?\)[.,]?\s*$"
)
_SIMPLE_SUKTA_123_RE = re.compile(
    r"^\s*S[uüv][kK]TA\s+(I|II|III)\.?(?:\s+MANDALA\s+I\.?)?\s*$",
    re.I,
)
_REPRINT_SUKTA_RE = re.compile(r"^\s*([IVX]{1,4})\.\s*(\d{1,3})\.\s*1\.\s*$")
_VERSE_START_RE = re.compile(
    r"^\s*(?:[,.'`]\s*)?(?:Varga\s+[IVXLCDMY]+\.?\s+)?(\d{1,3})[.,]\s+([A-Za-z\"'(\[].+)"
)
_PAGE_HDR_RE = re.compile(
    r"^(?:\d+\s+RIG-?VEDA|RIG-?VEDA\s+SANHITA|RIG-?VEDA\s+TRANSLATION|Varga\s+[IVXLCDM]+\.?$|"
    r"ASHTAKA\s+[IVX]+|ADHYAYA\s+[IVX]+|MANDALA\s+[IVX]+|\d{1,4}$|\[[IVX]+\.\s*\d+\.\s*\d+)",
    re.I,
)
_FOOTNOTE_START_RE = re.compile(
    r"^(?:\*|\"|\u201c|[0-9]{1,2}\s+[A-Z][a-z]|[a-z]\)\s|\^[a-z0-9]|Cf\.\s|See\s|S[aā]ya[nṇ]a\s+explains)",
)
_INLINE_VARGA_RE = re.compile(r"\b[VY]arga\s+[ivxlcdm]+\.?", re.I)
_WS_RE = re.compile(r"\s+")


@dataclass
class WilsonParseResult:
    translations_by_mantra: dict[str, TranslationEntry]
    suktas_exact_count: int
    suktas_partial_count: int
    suktas_unparsed_or_rejected: list[str] = field(default_factory=list)


def _roman_to_int(raw: str) -> int | None:
    cleaned = raw.strip().upper().replace("Y", "V").replace("T", "I")
    cleaned = re.sub(r"[^IVXLCDM]", "", cleaned)
    if not cleaned:
        return None
    total = 0
    prev = 0
    for ch in reversed(cleaned):
        val = _ROMAN_VALUES[ch]
        total = total - val if val < prev else total + val
        prev = val
    return total if 1 <= total <= 200 else None


def _clean_ocr_prose(lines: list[str]) -> str:
    joined = ""
    for ln in lines:
        part = _INLINE_VARGA_RE.sub("", ln).strip()
        if not part:
            continue
        if joined.endswith(("¬", "-")):
            joined = joined[:-1] + part
        else:
            joined = f"{joined} {part}" if joined else part
    joined = joined.replace("¬", "")
    return _WS_RE.sub(" ", joined).strip()


def _extract_sukta_verses(
    block: list[str],
    expected_count: int,
) -> dict[int, str]:
    """Conservatively extract strictly ascending numbered stanzas 1..expected_count."""
    verses_lines: dict[int, list[str]] = {}
    cur_v: int | None = None
    in_footnote = False

    for raw_ln in block:
        s_ln = raw_ln.strip()
        if not s_ln:
            # Blank line can end a footnote block before resumed main verse text
            in_footnote = False
            continue
        if _PAGE_HDR_RE.match(s_ln):
            continue

        vm = _VERSE_START_RE.match(s_ln)
        if vm:
            v_num = int(vm.group(1))
            body_start = vm.group(2).strip()
            # Reject likely footnote lines like "1. Cf. RV..." or "2. See note..."
            if re.match(r"^(?:Cf\.|See\s|Vol\.|Page\s|p\.\s|\d+\s+S[aā]ya)", body_start):
                in_footnote = True
                cur_v = None
                continue
            if 1 <= v_num <= expected_count and (
                (cur_v is None and v_num <= 2)
                or (cur_v is not None and v_num > cur_v and v_num - cur_v <= 6)
            ):
                cur_v = v_num
                in_footnote = False
                verses_lines.setdefault(cur_v, []).append(body_start)
                continue

        if _FOOTNOTE_START_RE.match(s_ln):
            in_footnote = True
            continue

        if cur_v is not None and not in_footnote:
            verses_lines[cur_v].append(s_ln)

    cleaned: dict[int, str] = {}
    for v_num, ln_list in sorted(verses_lines.items()):
        prose = _clean_ocr_prose(ln_list)
        if len(prose) >= 12:
            cleaned[v_num] = prose
    return cleaned


def parse_wilson_archive(
    wilson_dir: Path,
    expected_counts: dict[tuple[int, int], int],
    provenance: ProvenanceRecord,
) -> WilsonParseResult:
    """Parse public-domain H.H. Wilson OCR files with strict per-Sukta count validation."""
    translations: dict[str, TranslationEntry] = {}
    exact_suktas = 0
    partial_suktas = 0
    rejected_or_missing: list[str] = []

    parsed_by_sukta: dict[tuple[int, int], dict[int, str]] = {}

    for fname, (start_m, start_s), (end_m, end_s) in _VOL_SPECS:
        fpath = wilson_dir / fname
        if not fpath.exists():
            logger.warning("Missing Wilson archive file: %s", fpath)
            continue

        lines = fpath.read_text(encoding="utf-8", errors="replace").splitlines()
        cur_m = start_m
        cur_s = start_s - 1
        boundaries: list[tuple[int, int, int]] = []

        for idx, ln in enumerate(lines):
            s_line = ln.strip()
            if fname == "vol1_1866.txt" and cur_m == 1 and cur_s < 3:
                sm = _SIMPLE_SUKTA_123_RE.match(s_line)
                if sm:
                    val = _roman_to_int(sm.group(1))
                    if val and val == cur_s + 1:
                        cur_s = val
                        boundaries.append((cur_m, cur_s, idx))
                        continue

            pm = _PAREN_SUKTA_RE.match(s_line)
            if not pm:
                continue
            prefix = s_line[: s_line.find("(")].strip()
            if not prefix or len(prefix) > 30:
                continue
            val = _roman_to_int(pm.group(1))
            if val is None:
                continue

            if cur_m < end_m and cur_s >= _MANDALA_MAX_SUKTA[cur_m] - 8 and 1 <= val <= 8:
                cur_m += 1
                cur_s = val
                boundaries.append((cur_m, cur_s, idx))
            elif cur_s < val <= min(_MANDALA_MAX_SUKTA[cur_m], cur_s + 15):
                if (cur_m, val) <= (end_m, end_s):
                    cur_s = val
                    boundaries.append((cur_m, cur_s, idx))

        for b_idx, (m_num, s_num, start_line) in enumerate(boundaries):
            stop_line = boundaries[b_idx + 1][2] if b_idx + 1 < len(boundaries) else len(lines)
            exp_n = expected_counts.get((m_num, s_num))
            if not exp_n:
                continue
            verses = _extract_sukta_verses(lines[start_line + 1 : stop_line], exp_n)
            if verses:
                parsed_by_sukta[(m_num, s_num)] = verses

    # Supplement Mandala 6-7 from cleaner 1927 Ashtekar reprint where Princeton Vol 4 missed Suktas
    reprint_path = wilson_dir / "vol4_1866_reprint1927.txt"
    if reprint_path.exists():
        r_lines = reprint_path.read_text(encoding="utf-8", errors="replace").splitlines()
        r_bounds: list[tuple[int, int, int]] = []
        for idx, ln in enumerate(r_lines):
            rm = _REPRINT_SUKTA_RE.match(ln.strip())
            if not rm:
                continue
            m_val = _roman_to_int(rm.group(1))
            s_val = int(rm.group(2))
            if m_val in {6, 7} and (m_val, s_val) in expected_counts:
                if not r_bounds or (m_val, s_val) > (r_bounds[-1][0], r_bounds[-1][1]):
                    r_bounds.append((m_val, s_val, idx))
        for b_idx, (m_num, s_num, start_line) in enumerate(r_bounds):
            stop_line = r_bounds[b_idx + 1][2] if b_idx + 1 < len(r_bounds) else len(r_lines)
            exp_n = expected_counts[(m_num, s_num)]
            verses = _extract_sukta_verses(r_lines[start_line + 1 : stop_line], exp_n)
            existing = parsed_by_sukta.get((m_num, s_num), {})
            if len(verses) > len(existing):
                parsed_by_sukta[(m_num, s_num)] = verses

    # Record results and explicitly track missing/incomplete Suktas
    for (m_num, s_num), exp_n in sorted(expected_counts.items()):
        verses = parsed_by_sukta.get((m_num, s_num))
        if not verses:
            rejected_or_missing.append(f"RV {m_num}.{s_num} (0/{exp_n} verses parsed)")
            continue
        is_exact = len(verses) == exp_n
        if is_exact:
            exact_suktas += 1
        else:
            partial_suktas += 1
            rejected_or_missing.append(f"RV {m_num}.{s_num} (partial {len(verses)}/{exp_n} verses)")

        conf = "exact" if is_exact else "verified_range"
        for v_num, text in verses.items():
            cid = format_canonical_id(m_num, s_num, v_num)
            translations[cid] = TranslationEntry(
                translator="Horace Hayman Wilson",
                language="en",
                tradition="Traditional Sāyaṇācārya commentary-informed prose (1850–1888)",
                text=text,
                alignment_confidence=conf,
                provenance=provenance,
            )

    logger.info(
        "Parsed Wilson archive: %d mantras across %d exact + %d partial Suktas (%d unparsed/partial notices).",
        len(translations),
        exact_suktas,
        partial_suktas,
        len(rejected_or_missing),
    )
    return WilsonParseResult(
        translations_by_mantra=translations,
        suktas_exact_count=exact_suktas,
        suktas_partial_count=partial_suktas,
        suktas_unparsed_or_rejected=rejected_or_missing,
    )

