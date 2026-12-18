"""Multi-signal evidence-based abstention for grounded Rigveda RAG."""

from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Any, Sequence

from vedaquery.retrieval.metadata_router import (
    MetadataRouteResult,
    _normalize_query_ascii,
    _phonetic_sanskrit_stem,
)
from vedaquery.retrieval.reranker import RerankedChunk
from vedaquery.sanskrit.normalizer import fold_iast_to_ascii

_QUERY_STOPWORDS = {
    # English function / question / corpus-meta words
    "a", "an", "and", "are", "as", "at", "be", "between", "by", "can", "could",
    "did", "do", "does", "explain", "find", "for", "from", "give", "had", "has",
    "have", "he", "her", "his", "how", "i", "in", "into", "is", "it", "its",
    "locate", "made", "many", "mention", "mentioned", "name", "not", "of", "on",
    "or", "our", "out", "rather", "say", "says", "she", "should", "show",
    "single", "state", "states", "tell", "than", "that", "the", "their", "them",
    "there", "these", "they", "this", "those", "three", "through", "to", "two",
    "was", "we", "were", "what", "when", "where", "which", "who", "whom",
    "whose", "why", "will", "with", "within", "without", "would",
    # Generic Vedic / linguistic query scaffold terms (not content discriminators on their own)
    "rigveda", "rgveda", "veda", "vedic", "mantra", "mantras", "sukta", "suktas",
    "hymn", "hymns", "verse", "verses", "mandala", "book", "rishi", "rsi", "seer",
    "devata", "deity", "god", "chandas", "chanda", "meter", "metre",
    "teach", "teaches", "describe", "describes", "describing", "according",
    "composed", "seen", "attributed", "addressed", "contains", "opening",
    "opens", "instead", "exclusively", "uniquely", "assigned", "constitution",
    "constitute", "anukramani", "rare", "woman", "male", "female",
    "translate", "translation", "english", "sanskrit", "iast", "devanagari",
    "padapatha", "meaning", "mean", "word", "words", "summary", "summarize",
    # Hindi / Devanagari ASCII-transliterated question scaffolds
    "kya", "kaun", "kauna", "kis", "kisa", "kahan", "ke", "ka", "ki", "ko",
    "mein", "men", "me", "mem", "se", "par", "hai", "hain", "haim", "yah", "yaha",
    "ve", "dwara", "dvara", "sthit", "kaha", "varnan", "milta", "milti",
    "diya", "gaya", "drsta", "drishta", "racit", "rachit", "rgved", "rigved",
    "rishi", "wala", "vala", "aura", "aur", "kie", "jane", "stuti", "ekamatr",
    "ekamatra", "samagra", "jina", "jinamem",
}


def extract_query_content_stems(query: str) -> list[str]:
    """Extract normalized, deduplicated content stems from English/IAST/Devanagari queries."""
    ascii_text = _normalize_query_ascii(query)
    raw_tokens = re.findall(r"[a-z]{3,}", ascii_text)
    seen: set[str] = set()
    stems: list[str] = []
    for tok in raw_tokens:
        if tok in _QUERY_STOPWORDS:
            continue
        stem = _phonetic_sanskrit_stem(tok)
        if not stem or len(stem) < 3 or stem in _QUERY_STOPWORDS:
            continue
        if stem not in seen:
            seen.add(stem)
            stems.append(stem)
    return stems


def _chunk_normalized_bag(reranked: RerankedChunk) -> str:
    """Build normalized searchable string for a candidate chunk."""
    c = reranked.retrieved.chunk
    pieces = [
        c.primary_canonical_id.lower(),
        fold_iast_to_ascii(c.search_text or ""),
        fold_iast_to_ascii(c.lexical_text or ""),
        fold_iast_to_ascii(c.display_snippet or ""),
        " ".join(fold_iast_to_ascii(x) for x in c.devata),
        " ".join(fold_iast_to_ascii(x) for x in c.rishi),
        fold_iast_to_ascii(c.chandas or ""),
    ]
    combined = " ".join(p for p in pieces if p)
    if any("\u0900" <= ch <= "\u097F" for ch in combined):
        combined = f"{combined} {_normalize_query_ascii(combined)}"
    return combined.lower()


def compute_lexical_overlap_metrics(
    query_stems: Sequence[str],
    candidates: Sequence[RerankedChunk],
) -> tuple[float, float, int]:
    """Return (best_chunk_overlap, combined_top_k_overlap, max_matched_stem_count)."""
    if not query_stems or not candidates:
        return 0.0, 0.0, 0

    best_overlap = 0.0
    max_matched_count = 0
    combined_hits: set[str] = set()

    for cand in candidates:
        bag = _chunk_normalized_bag(cand)
        bag_compact = re.sub(r"[^a-z]+", "", bag)
        bag_tokens = set(re.findall(r"[a-z]{3,}", bag))
        bag_stems = {_phonetic_sanskrit_stem(t) for t in bag_tokens}

        matched = 0
        for stem in query_stems:
            if stem in bag_stems or stem in bag_tokens:
                matched += 1
                combined_hits.add(stem)
            elif len(stem) >= 4 and (stem in bag_compact or any(stem in bs for bs in bag_stems)):
                matched += 1
                combined_hits.add(stem)

        ratio = matched / len(query_stems)
        if ratio > best_overlap:
            best_overlap = ratio
        if matched > max_matched_count:
            max_matched_count = matched

    combined_overlap = len(combined_hits) / len(query_stems)
    return round(best_overlap, 4), round(combined_overlap, 4), max_matched_count


@dataclass(frozen=True)
class AbstentionThresholds:
    min_rerank_score: float = 0.25
    strong_rerank_score: float = 0.70
    min_best_lexical_overlap: float = 0.20
    min_combined_lexical_overlap: float = 0.25
    min_bm25_score_without_metadata: float = 4.0
    min_matched_content_terms: int = 1
    min_terms_for_multi_entity_check: int = 4
    min_matched_terms_when_multi_entity: int = 2
    max_combined_overlap_for_single_hit_abstain: float = 0.40


@dataclass(frozen=True)
class AbstentionDecision:
    should_abstain: bool
    confidence: float
    reason: str
    triggered_checks: list[str] = field(default_factory=list)
    signals: dict[str, Any] = field(default_factory=dict)


class EvidenceAbstentionAssessor:
    """Evaluates whether retrieved evidence is sufficient and corpus-consistent to answer."""

    def __init__(self, thresholds: AbstentionThresholds | None = None) -> None:
        self.thresholds = thresholds or AbstentionThresholds()

    def assess(
        self,
        query: str,
        route: MetadataRouteResult,
        reranked_candidates: Sequence[RerankedChunk],
    ) -> AbstentionDecision:
        t = self.thresholds

        # 1. Hard metadata / scope gates
        if route.out_of_corpus_detected:
            return AbstentionDecision(
                should_abstain=True,
                confidence=0.99,
                reason=(
                    "Query asks about non-Rigveda source(s) "
                    f"({', '.join(route.out_of_corpus_signals)}), which are outside the "
                    "currently indexed Rigveda Samhita corpus."
                ),
                triggered_checks=["out_of_corpus_gate"],
                signals={
                    "out_of_corpus_signals": route.out_of_corpus_signals,
                    "routing_strategy": route.routing_strategy,
                },
            )

        if route.zero_match_on_explicit_constraint:
            return AbstentionDecision(
                should_abstain=True,
                confidence=0.99,
                reason=(
                    "Explicit Rigveda coordinate or metadata constraint did not match any "
                    "verified mantra in the corpus database."
                ),
                triggered_checks=["invalid_coordinate_gate"],
                signals={
                    "invalid_canonical_refs": route.invalid_canonical_refs,
                    "invalid_mandala": route.invalid_mandala,
                    "invalid_sukta": route.invalid_sukta,
                    "routing_strategy": route.routing_strategy,
                },
            )

        if not reranked_candidates:
            return AbstentionDecision(
                should_abstain=True,
                confidence=0.95,
                reason="No candidate passages were retrieved for this query.",
                triggered_checks=["empty_candidates"],
                signals={"candidate_count": 0},
            )

        # 2. Compute multi-signal evidence statistics
        top1 = reranked_candidates[0]
        top_rerank_score = float(top1.rerank_score)
        top_rerank_logit = float(top1.rerank_logit)
        second_rerank_score = (
            float(reranked_candidates[1].rerank_score)
            if len(reranked_candidates) > 1
            else 0.0
        )
        top_hybrid_score = float(top1.retrieved.score or 0.0)
        best_bm25 = max(
            float(c.retrieved.bm25_score or 0.0) for c in reranked_candidates
        )
        best_semantic = max(
            float(c.retrieved.semantic_score or 0.0) for c in reranked_candidates
        )
        dual_method_hits = sum(
            1
            for c in reranked_candidates
            if c.retrieved.semantic_rank is not None and c.retrieved.bm25_rank is not None
        )

        # Check metadata alignment & textual completeness (evidence coverage)
        routed_set = set(route.routed_canonical_ids)
        metadata_verified_hit = any(
            c.retrieved.chunk.primary_canonical_id in routed_set
            for c in reranked_candidates
        )
        evidence_with_text = sum(
            1
            for c in reranked_candidates
            if bool(c.retrieved.chunk.display_snippet or c.retrieved.chunk.search_text or c.retrieved.chunk.lexical_text)
        )

        query_stems = extract_query_content_stems(query)
        best_lex, combined_lex, max_term_hits = compute_lexical_overlap_metrics(
            query_stems, reranked_candidates
        )

        signals: dict[str, Any] = {
            "routing_strategy": route.routing_strategy,
            "metadata_verified_hit": metadata_verified_hit,
            "routed_canonical_count": len(routed_set),
            "top_rerank_score": round(top_rerank_score, 4),
            "top_rerank_logit": round(top_rerank_logit, 4),
            "rerank_margin_top1_top2": round(top_rerank_score - second_rerank_score, 4),
            "top_hybrid_score": round(top_hybrid_score, 5),
            "best_bm25_score": round(best_bm25, 3),
            "best_semantic_score": round(best_semantic, 4),
            "dual_method_hits": dual_method_hits,
            "evidence_with_text": evidence_with_text,
            "query_content_stems": query_stems,
            "best_chunk_lexical_overlap": best_lex,
            "combined_lexical_overlap": combined_lex,
            "max_matched_content_terms": max_term_hits,
        }

        if evidence_with_text == 0:
            return AbstentionDecision(
                should_abstain=True,
                confidence=0.92,
                reason="Retrieved passages lack verifiable Sanskrit text or published translations.",
                triggered_checks=["insufficient_text_coverage"],
                signals=signals,
            )

        multi_entity_weak = (
            len(query_stems) >= t.min_terms_for_multi_entity_check
            and combined_lex < t.max_combined_overlap_for_single_hit_abstain
            and (
                max_term_hits < t.min_matched_terms_when_multi_entity
                or route.routing_strategy not in ("canonical_lookup", "metadata_kg_filter")
            )
        )
        signals["multi_entity_weak"] = multi_entity_weak

        # If metadata router verified exact mantra/entity hits and text coverage is present,
        # bypass open-text thresholds UNLESS a multi-entity query relies on only a single keyword coincidence.
        if (
            metadata_verified_hit
            and not multi_entity_weak
            and route.routing_strategy in ("canonical_lookup", "metadata_kg_filter")
        ):
            return AbstentionDecision(
                should_abstain=False,
                confidence=0.95,
                reason="Verified canonical ID or Anukramani metadata match found in corpus.",
                triggered_checks=[],
                signals=signals,
            )

        # 3. Evidence fusion check for non-metadata / open queries (and weak multi-entity queries)
        triggered: list[str] = []
        if multi_entity_weak:
            triggered.append("single_keyword_multi_entity_overlap")
        if top_rerank_score < t.min_rerank_score:
            triggered.append("low_rerank_score")
        if query_stems:
            if max_term_hits < t.min_matched_content_terms:
                triggered.append("zero_content_term_overlap")
            elif (
                best_lex < t.min_best_lexical_overlap
                and combined_lex < t.min_combined_lexical_overlap
            ):
                triggered.append("low_lexical_overlap")
        if best_bm25 < t.min_bm25_score_without_metadata and not metadata_verified_hit:
            triggered.append("low_bm25_support")

        # Require convergent weak evidence before abstaining unless lexical anchor is completely absent,
        # only 1 keyword matched a multi-entity query, or reranker is very low alongside another weak signal.
        should_abstain = False
        if "single_keyword_multi_entity_overlap" in triggered:
            should_abstain = True
        elif "zero_content_term_overlap" in triggered and not metadata_verified_hit:
            should_abstain = True
        elif "low_rerank_score" in triggered and (
            "low_lexical_overlap" in triggered
            or "low_bm25_support" in triggered
            or top_rerank_score < (t.min_rerank_score * 0.6)
        ):
            should_abstain = True
        elif (
            "low_lexical_overlap" in triggered
            and "low_bm25_support" in triggered
            and top_rerank_score < t.strong_rerank_score
        ):
            should_abstain = True

        if should_abstain:
            return AbstentionDecision(
                should_abstain=True,
                confidence=round(min(0.95, 0.65 + 0.1 * len(triggered)), 3),
                reason=(
                    "Insufficient grounded Rigveda evidence across multiple verification signals "
                    f"({', '.join(triggered)})."
                ),
                triggered_checks=triggered,
                signals=signals,
            )

        support_conf = min(
            0.98,
            max(
                0.55,
                0.5 * top_rerank_score + 0.35 * best_lex + (0.15 if dual_method_hits > 0 else 0.0),
            ),
        )
        return AbstentionDecision(
            should_abstain=False,
            confidence=round(support_conf, 3),
            reason="Sufficient grounded evidence across reranker, lexical overlap, and corpus coverage.",
            triggered_checks=triggered,
            signals=signals,
        )
