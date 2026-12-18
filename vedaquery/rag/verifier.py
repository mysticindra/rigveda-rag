"""Strict citation, quote, and corpus-grounding verification against SQLite evidence."""

from __future__ import annotations

from pathlib import Path
import re
import sqlite3
from typing import Iterable, Sequence

from vedaquery.core.schema import MantraRecord
from vedaquery.evaluation.metrics_schema import (
    CitationCorrectnessMetrics,
    CitationExistenceMetrics,
)
from vedaquery.rag.schema import CitationVerificationReport
from vedaquery.sanskrit.normalizer import (
    fold_iast_to_ascii,
    normalize_query_variants,
    strip_vedic_accents_devanagari,
)

# Match RV / Rigveda / VedWeb / Mandala-Sukta-Mantra / standalone M.S.V references (including out-of-range Mandalas for rejection)
_CITATION_PATTERN = re.compile(
    r"(?:"
    r"(?P<prefix>RV|ṚV|Rigveda|Rgveda)\s*0*(?P<m1>\d{1,3})\.0*(?P<s1>\d{1,3})\.0*(?P<v1>\d{1,3})"
    r"|b0*(?P<m2>\d{1,3})_h0*(?P<s2>\d{1,3})_0*(?P<v2>\d{1,3})"
    r"|Mandala\s+0*(?P<m4>\d{1,3})[,\s]+Sukta\s+0*(?P<s4>\d{1,3})[,\s]+(?:Mantra|Verse)\s+0*(?P<v4>\d{1,3})"
    r"|(?<![.\d])(?P<m3>\d{1,2})\.(?P<s3>\d{1,3})\.(?P<v3>\d{1,3})(?![.\d])"
    r")",
    re.IGNORECASE,
)

def _extract_quoted_spans(text: str) -> list[str]:
    """Extract properly paired double-quoted spans line-by-line without crossing closing quotes."""
    spans: list[str] = []
    for line in (text or "").splitlines():
        normalized_line = line.replace("“", '"').replace("”", '"')
        parts = normalized_line.split('"')
        # Only even/odd pairs form complete quoted substrings (parts[1], parts[3], ...)
        for idx in range(1, len(parts) - 1, 2):
            q = parts[idx].strip()
            if 16 <= len(q) <= 240:
                spans.append(q)
    return spans


def _normalize_match_text(text: str) -> str:
    if not text:
        return ""
    if any("\u0900" <= ch <= "\u097F" for ch in text):
        dev = strip_vedic_accents_devanagari(text)
        ascii_via_dev = normalize_query_variants(dev).get("ascii", "")
        return re.sub(r"\s+", " ", f"{dev} {ascii_via_dev}").strip().lower()
    return re.sub(r"[^a-z0-9\s]+", " ", fold_iast_to_ascii(text)).strip().lower()


def extract_citations_with_spans(text: str) -> list[tuple[str, str]]:
    """Extract (raw_match_text, normalized_canonical_id) pairs in appearance order."""
    if not text:
        return []
    extracted: list[tuple[str, str]] = []
    for m in _CITATION_PATTERN.finditer(text):
        if m.group("m1") is not None:
            mandala, sukta, mantra = int(m.group("m1")), int(m.group("s1")), int(m.group("v1"))
        elif m.group("m2") is not None:
            mandala, sukta, mantra = int(m.group("m2")), int(m.group("s2")), int(m.group("v2"))
        elif m.group("m4") is not None:
            mandala, sukta, mantra = int(m.group("m4")), int(m.group("s4")), int(m.group("v4"))
        else:
            mandala, sukta, mantra = int(m.group("m3")), int(m.group("s3")), int(m.group("v3"))
        canonical = f"RV {mandala}.{sukta}.{mantra}"
        extracted.append((m.group(0), canonical))
    return extracted


class CitationVerifier:
    """Validates every generated citation and quotation against the read-only Rigveda DB."""

    def __init__(self, corpus_db_path: Path) -> None:
        self.corpus_db_path = Path(corpus_db_path)
        self._valid_corpus_ids = self._load_valid_ids()

    def _load_valid_ids(self) -> set[str]:
        conn = sqlite3.connect(
            f"file:{self.corpus_db_path.resolve().as_posix()}?mode=ro",
            uri=True,
        )
        try:
            rows = conn.execute("SELECT canonical_id FROM mantras").fetchall()
            return {str(r[0]) for r in rows}
        finally:
            conn.close()

    def is_valid_corpus_id(self, canonical_id: str) -> bool:
        return canonical_id in self._valid_corpus_ids

    def verify(
        self,
        llm_text: str,
        retrieved_records: Sequence[MantraRecord],
        expected_references: Iterable[str] | None = None,
    ) -> CitationVerificationReport:
        """Verify cited canonical IDs and quoted text against DB + retrieved evidence."""
        spans = extract_citations_with_spans(llm_text)
        extracted_unique = list(dict.fromkeys(cid for _, cid in spans))
        retrieved_ids = {rec.canonical_id for rec in retrieved_records}

        valid_in_db: list[str] = []
        nonexistent: list[str] = []
        verified: list[str] = []
        unretrieved_valid: list[str] = []

        for cid in extracted_unique:
            if cid in self._valid_corpus_ids:
                valid_in_db.append(cid)
                if cid in retrieved_ids:
                    verified.append(cid)
                else:
                    unretrieved_valid.append(cid)
            else:
                nonexistent.append(cid)

        rejected = list(dict.fromkeys(nonexistent + unretrieved_valid))
        rejected_set = set(rejected)

        # Build sanitized explanation stripping/flagging unverified or hallucinated IDs
        sanitized = llm_text
        if rejected_set and spans:
            for raw_span, cid in spans:
                if cid in rejected_set:
                    if f"[{raw_span}]" in sanitized:
                        sanitized = sanitized.replace(
                            f"[{raw_span}]", f"[UNVERIFIED CITATION REMOVED: {cid}]"
                        )
                    else:
                        sanitized = sanitized.replace(
                            raw_span, f"[UNVERIFIED CITATION REMOVED: {cid}]"
                        )

        # Verify substantial quoted spans against retrieved evidence corpus
        evidence_bag_parts: list[str] = []
        for rec in retrieved_records:
            tv = rec.texts
            for piece in (
                tv.original_devanagari,
                tv.search_normalized_devanagari,
                tv.original_iast,
                tv.search_normalized_iast,
                tv.ascii_folded,
                tv.original_padapatha,
            ):
                if piece:
                    evidence_bag_parts.append(_normalize_match_text(piece))
            for tr in rec.translations:
                if tr.text:
                    evidence_bag_parts.append(_normalize_match_text(tr.text))
        combined_evidence_norm = " \n ".join(p for p in evidence_bag_parts if p)
        combined_evidence_tokens = set(combined_evidence_norm.split())

        quote_warnings: list[str] = []
        for quote in _extract_quoted_spans(llm_text):
            norm_q = _normalize_match_text(quote)
            q_words = [w for w in norm_q.split() if len(w) >= 3]
            if len(q_words) < 4:
                continue
            if norm_q in combined_evidence_norm:
                continue
            hits = sum(1 for w in q_words if w in combined_evidence_tokens)
            overlap_ratio = hits / len(q_words)
            if overlap_ratio < 0.7:
                quote_warnings.append(
                    f"Quoted text not verified in retrieved sources ({overlap_ratio:.0%} token match): {quote[:80]}"
                )

        # Compute Citation Existence (Dimension 1) & Citation Correctness (Dimension 2)
        n_extracted = len(extracted_unique)
        existence_rate = round(len(valid_in_db) / n_extracted, 4) if n_extracted else 0.0
        grounded_rate = round(len(verified) / n_extracted, 4) if n_extracted else 0.0

        exp_list = list(dict.fromkeys(expected_references or []))
        if exp_list:
            exp_set = set(exp_list)
            ver_set = set(verified)
            tp = len(ver_set & exp_set)
            precision = round(tp / len(ver_set), 4) if ver_set else 0.0
            recall = round(tp / len(exp_set), 4)
        else:
            precision = 0.0
            recall = 0.0

        existence_metrics = CitationExistenceMetrics(
            has_any_citation=bool(extracted_unique),
            cited_ids=extracted_unique,
            valid_corpus_ids=valid_in_db,
            nonexistent_ids=nonexistent,
            existence_rate=existence_rate,
        )
        correctness_metrics = CitationCorrectnessMetrics(
            grounded_in_retrieved_rate=grounded_rate,
            precision_vs_expected=precision,
            recall_vs_expected=recall,
            unsupported_citations=rejected,
        )

        return CitationVerificationReport(
            extracted_raw_citations=extracted_unique,
            verified_citations=verified,
            unretrieved_valid_citations=unretrieved_valid,
            nonexistent_citations=nonexistent,
            rejected_citations=rejected,
            unverified_quote_warnings=quote_warnings,
            existence_metrics=existence_metrics,
            correctness_metrics=correctness_metrics,
            sanitized_ai_explanation=sanitized.strip(),
        )

