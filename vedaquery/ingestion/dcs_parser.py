"""Parser and exact stanza aligner for DCS Rigveda CoNLL-U + LREC 2018 morpho-lexical data."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
import re

from vedaquery.core.logging_utils import get_logger
from vedaquery.core.schema import MorphToken
from vedaquery.ingestion.identifiers import format_canonical_id

logger = get_logger(__name__)

_OCC_ID_RE = re.compile(r"OccId=(\d+)")
_UNSANDHIED_RE = re.compile(r"Unsandhied=([^|\s]+)")
_CHAPTER_RE = re.compile(r"^##\s*chapter:\s*ṚV,\s*(\d+),\s*(\d+)")
_LEADING_INT_RE = re.compile(r"^\s*(\d+)")


def _parse_leading_int(value: str) -> int | None:
    m = _LEADING_INT_RE.match(value or "")
    return int(m.group(1)) if m else None


@dataclass
class DcsParseResult:
    tokens_by_mantra: dict[str, list[MorphToken]]
    aligned_sentences: int
    unaligned_sentences: int
    total_tokens: int


def _load_id_tea_to_mantra(rigveda_csv_path: Path) -> tuple[dict[str, str], dict[str, str]]:
    """Map DCS id_tea -> canonical_id ('RV M.S.V') and semantic synset notes."""
    id_to_mantra: dict[str, str] = {}
    id_to_synsets: dict[str, str] = {}

    with rigveda_csv_path.open("r", encoding="utf-8") as handle:
        reader = csv.DictReader(handle, delimiter="#")
        for row in reader:
            id_tea = (row.get("id_tea") or "").strip()
            if not id_tea:
                continue
            book = _parse_leading_int(row["book"])
            chapter = _parse_leading_int(row["chapter"])
            strophe = _parse_leading_int(row["strophe"])
            if book is None or chapter is None or strophe is None:
                continue
            id_to_mantra[id_tea] = format_canonical_id(book, chapter, strophe)
            syn = (row.get("synsets") or "").strip()
            if syn:
                # Keep top 3 gloss terms cleanly for readable lexical context
                gloss_terms = [part.split("~", 1)[0] for part in syn.split("+")[:3] if "~" in part]
                if gloss_terms:
                    id_to_synsets[id_tea] = ", ".join(gloss_terms)

    logger.info("Loaded %d exact OccId/id_tea -> RV mantra mappings from LREC morpho-lexical CSV.", len(id_to_mantra))
    return id_to_mantra, id_to_synsets


def parse_dcs_rigveda(
    dcs_conllu_dir: Path,
    rigveda_csv_path: Path,
    provenance_id: str = "dcs_conllu",
) -> DcsParseResult:
    """Parse all 1,028 DCS Rigveda CoNLL-U files aligned deterministically to canonical mantras."""
    id_to_mantra, id_to_synsets = _load_id_tea_to_mantra(rigveda_csv_path)

    tokens_by_mantra: dict[str, list[MorphToken]] = {}
    position_counters: dict[str, int] = {}
    aligned_sentences = 0
    unaligned_sentences = 0
    total_tokens = 0

    conllu_files = sorted(dcs_conllu_dir.glob("*.conllu"))
    if not conllu_files:
        raise FileNotFoundError(f"No .conllu files found under {dcs_conllu_dir}")

    for conllu_file in conllu_files:
        current_chap: tuple[int, int] | None = None
        sentence_rows: list[list[str]] = []

        def flush_sentence() -> None:
            nonlocal aligned_sentences, unaligned_sentences, total_tokens
            if not sentence_rows:
                return

            matched_cids: list[str] = []
            for cols in sentence_rows:
                misc = cols[9]
                m = _OCC_ID_RE.search(misc)
                if m:
                    cid = id_to_mantra.get(m.group(1))
                    if cid:
                        matched_cids.append(cid)

            if not matched_cids:
                unaligned_sentences += 1
                sentence_rows.clear()
                return

            # Ensure all matched OccIds in the sentence agree on the same Sukta;
            # if a sentence spans tokens, assign each token its exact id_tea stanza or sentence mode.
            default_cid = max(set(matched_cids), key=matched_cids.count)
            aligned_sentences += 1

            for cols in sentence_rows:
                misc = cols[9]
                occ_match = _OCC_ID_RE.search(misc)
                occ_id = occ_match.group(1) if occ_match else None
                cid = id_to_mantra.get(occ_id, default_cid) if occ_id else default_cid

                if current_chap is not None:
                    chap_prefix = f"RV {current_chap[0]}.{current_chap[1]}."
                    if not cid.startswith(chap_prefix):
                        continue

                pos = position_counters.get(cid, 0) + 1
                position_counters[cid] = pos

                feats_dict: dict[str, str] = {}
                if cols[5] != "_":
                    for item in cols[5].split("|"):
                        if "=" in item:
                            k, v = item.split("=", 1)
                            feats_dict[k] = v

                unsandhied_match = _UNSANDHIED_RE.search(misc)
                unsandhied = unsandhied_match.group(1) if unsandhied_match else None
                if occ_id and occ_id in id_to_synsets:
                    feats_dict["gloss_hints"] = id_to_synsets[occ_id]

                token = MorphToken(
                    position=pos,
                    surface_form=cols[1],
                    padapatha_form=unsandhied,
                    lemma=cols[2] if cols[2] != "_" else None,
                    upos=cols[3] if cols[3] != "_" else None,
                    xpos=cols[4] if cols[4] != "_" else None,
                    features=feats_dict,
                    provenance_id=provenance_id,
                )
                tokens_by_mantra.setdefault(cid, []).append(token)
                total_tokens += 1

            sentence_rows.clear()

        with conllu_file.open("r", encoding="utf-8") as handle:
            for raw_line in handle:
                line = raw_line.rstrip("\r\n")
                if not line:
                    flush_sentence()
                    continue
                if line.startswith("##"):
                    m_ch = _CHAPTER_RE.match(line)
                    if m_ch:
                        current_chap = (int(m_ch.group(1)), int(m_ch.group(2)))
                    continue
                if line.startswith("#"):
                    continue
                cols = line.split("\t")
                if len(cols) == 10 and "-" not in cols[0] and "." not in cols[0]:
                    sentence_rows.append(cols)

            flush_sentence()

    logger.info(
        "Parsed DCS CoNLL-U: %d mantras covered, %d tokens (%d aligned sentences, %d unaligned).",
        len(tokens_by_mantra),
        total_tokens,
        aligned_sentences,
        unaligned_sentences,
    )
    return DcsParseResult(
        tokens_by_mantra=tokens_by_mantra,
        aligned_sentences=aligned_sentences,
        unaligned_sentences=unaligned_sentences,
        total_tokens=total_tokens,
    )
