"""Phase 3 end-to-end RAG evaluation harness (retrieval, reranking, abstention & 4D grounding)."""

from __future__ import annotations

from dataclasses import dataclass, field
import re
from statistics import mean
from typing import Any, Sequence

from vedaquery.evaluation.metrics_schema import (
    AnswerFaithfulnessMetrics,
    FactualCorrectnessMetrics,
)
from vedaquery.evaluation.retrieval_metrics import (
    compute_ndcg_at_k,
    compute_recall_at_k,
    compute_reciprocal_rank,
)
from vedaquery.evaluation.retrieval_schema import RetrievalEvalItem
from vedaquery.rag.schema import RAGResearchAnswer, SourcePassageCitation
from vedaquery.retrieval.abstention import extract_query_content_stems
from vedaquery.retrieval.metadata_router import _normalize_query_ascii, _phonetic_sanskrit_stem
from vedaquery.sanskrit.normalizer import fold_iast_to_ascii

_EXPLANATION_STOPWORDS = {
    "the", "and", "for", "that", "this", "with", "from", "which", "are", "was",
    "were", "has", "have", "been", "into", "also", "only", "both", "such",
    "according", "rigveda", "mantra", "mantras", "hymn", "verse", "verses",
    "passage", "passages", "provided", "translation", "translations",
    "griffith", "wilson", "rishi", "devata", "chandas", "mandala", "sukta",
    "states", "stated", "describes", "described", "mentions", "mentioned",
    "attributed", "addressed", "composed", "identified", "based", "text",
    "ralph", "horace", "hayman", "insufficient", "evidence",
}


def _extract_explanation_stems(text: str) -> list[str]:
    ascii_txt = _normalize_query_ascii(text)
    toks = re.findall(r"[a-z]{4,}", ascii_txt)
    stems: list[str] = []
    seen: set[str] = set()
    for tok in toks:
        if tok in _EXPLANATION_STOPWORDS:
            continue
        stem = _phonetic_sanskrit_stem(tok)
        if not stem or len(stem) < 4 or stem in _EXPLANATION_STOPWORDS:
            continue
        if stem not in seen:
            seen.add(stem)
            stems.append(stem)
    return stems


def _build_citation_evidence_bag(citations: Sequence[SourcePassageCitation]) -> str:
    parts: list[str] = []
    for src in citations:
        parts.append(src.canonical_id.lower())
        parts.append(f"{src.mandala}.{src.sukta}.{src.mantra}")
        if src.original_iast:
            parts.append(fold_iast_to_ascii(src.original_iast))
        if src.original_devanagari:
            parts.append(_normalize_query_ascii(src.original_devanagari))
        if src.padapatha:
            parts.append(fold_iast_to_ascii(src.padapatha))
        if src.anukramani:
            parts.extend(fold_iast_to_ascii(r) for r in src.anukramani.rishi)
            parts.extend(fold_iast_to_ascii(d) for d in src.anukramani.devata)
            if src.anukramani.chandas:
                parts.append(fold_iast_to_ascii(src.anukramani.chandas))
        for tr in src.translations:
            parts.append(fold_iast_to_ascii(tr.text))
            parts.append(fold_iast_to_ascii(tr.translator))
    return " \n ".join(p for p in parts if p).lower()


_KNOWN_CHANDAS_TOKENS = (
    "mahabrhati",
    "prastarapankti",
    "pipilikamadhya",
    "atisakvari",
    "atijagati",
    "vardhamana",
    "tanusira",
    "anustubh",
    "anustup",
    "tristubh",
    "tristup",
    "gayatri",
    "brhati",
    "jagati",
    "pankti",
    "usnik",
    "dvipada",
    "viraj",
    "atyasti",
    "sakvari",
    "atidhrti",
    "prakrti",
    "akrti",
    "dhrti",
    "krti",
    "asti",
)

_METRIC_NON_HUMAN_CAVEAT = (
    "Lexical overlap, citation-grounding, and deterministic Anukramani relationship checks measure "
    "text/metadata grounding only; they do NOT establish human-level scholarly or philosophical accuracy."
)


def evaluate_relationship_consistency(answer: RAGResearchAnswer) -> dict[str, Any]:
    """Check cited-sentence Chandas, Rishi, and Devata assertions against verified cited metadata."""
    if answer.abstained or not answer.ai_explanation:
        return {"relationship_consistent": True, "conflicts": []}

    from vedaquery.rag.verifier import extract_citations_with_spans

    by_cid = {src.canonical_id: src for src in answer.cited_sources}
    conflicts: list[str] = []
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", answer.ai_explanation) if s.strip()]

    for sent in sentences:
        sent_norm = _normalize_query_ascii(sent).lower()
        spans = extract_citations_with_spans(sent)
        cids = [cid for _, cid in spans if cid in by_cid]
        if not cids:
            continue

        # 1. Explicit Chandas assertion check using longest-first normalized meter tokens
        if any(k in sent_norm for k in ("chandas", "chanda", "meter", "metre")):
            compact_sent = re.sub(r"[^a-z]+", "", sent_norm)
            matched_meters: list[str] = []
            for mtok in _KNOWN_CHANDAS_TOKENS:
                if mtok in sent_norm or (len(mtok) >= 7 and mtok in compact_sent):
                    # Longest-first subsumption guard (e.g. mahabrhati subsumes brhati)
                    if not any(mtok != prev and mtok in prev for prev in matched_meters):
                        matched_meters.append(mtok)

            for mtok in matched_meters:
                known_chandas_vals = []
                matched_any = False
                for cid in cids:
                    src = by_cid[cid]
                    ch = (src.anukramani.chandas if src.anukramani else None) or ""
                    if not ch:
                        continue
                    known_chandas_vals.append(ch)
                    ch_ascii = re.sub(r"[^a-z]+", "", _normalize_query_ascii(ch).lower())
                    stem_m = mtok[:5] if len(mtok) >= 5 else mtok
                    if mtok in ch_ascii or (stem_m in ch_ascii and ("maha" in mtok) == ("maha" in ch_ascii)):
                        matched_any = True
                if known_chandas_vals and not matched_any:
                    conflicts.append(
                        f"Chandas mismatch for {', '.join(cids)}: answer mentions '{mtok}', "
                        f"verified Anukramani has {known_chandas_vals}."
                    )

        # 2. Explicit Rishi/Devata attribution check when sentence states 'Rishi is X' / 'Devata is X'
        rishi_claim = re.search(r"\b(?:rishi|seer)\s*(?:is|are|:)\s*([a-z]{4,}(?:\s+[a-z]{3,})?)", sent_norm)
        if rishi_claim:
            claimed = _phonetic_sanskrit_stem(rishi_claim.group(1).split()[0])
            verified_rishis = [
                _normalize_query_ascii(" ".join(by_cid[c].anukramani.rishi)).lower()
                for c in cids
                if by_cid[c].anukramani and by_cid[c].anukramani.rishi
            ]
            if verified_rishis and claimed and claimed not in {"unknown", "unavailable", "rigveda"}:
                if not any(claimed in vr or claimed[:4] in re.sub(r"[^a-z]+", "", vr) for vr in verified_rishis):
                    conflicts.append(
                        f"Rishi attribution conflict for {', '.join(cids)}: claimed '{rishi_claim.group(1)}', "
                        f"verified {verified_rishis}."
                    )

        devata_claim = re.search(r"\b(?:devata|deity)\s*(?:is|are|:)\s*([a-z]{4,})", sent_norm)
        if devata_claim:
            claimed_d = _phonetic_sanskrit_stem(devata_claim.group(1))
            verified_devatas = [
                _normalize_query_ascii(" ".join(by_cid[c].anukramani.devata)).lower()
                for c in cids
                if by_cid[c].anukramani and by_cid[c].anukramani.devata
            ]
            if verified_devatas and claimed_d and claimed_d not in {"unknown", "unavailable", "rigveda"}:
                if not any(claimed_d in vd or claimed_d[:4] in re.sub(r"[^a-z]+", "", vd) for vd in verified_devatas):
                    conflicts.append(
                        f"Devata attribution conflict for {', '.join(cids)}: claimed '{devata_claim.group(1)}', "
                        f"verified {verified_devatas}."
                    )

    unique_conflicts = list(dict.fromkeys(conflicts))
    return {
        "relationship_consistent": len(unique_conflicts) == 0,
        "conflicts": unique_conflicts,
    }


def evaluate_answer_faithfulness(answer: RAGResearchAnswer) -> AnswerFaithfulnessMetrics:
    """Deterministic Dimension 3 faithfulness check against retrieved & verified evidence."""
    if answer.abstained:
        return AnswerFaithfulnessMetrics(
            faithfulness_score=1.0,
            unsupported_claims=[],
            evaluation_method="deterministic_overlap",
        )

    stems = _extract_explanation_stems(answer.ai_explanation)
    evidence_bag = _build_citation_evidence_bag(answer.cited_sources)
    evidence_tokens = set(re.findall(r"[a-z]{3,}", evidence_bag))
    evidence_stems = {_phonetic_sanskrit_stem(t) for t in evidence_tokens}
    evidence_compact = re.sub(r"[^a-z]+", "", evidence_bag)

    unsupported_terms: list[str] = []
    grounded_count = 0
    for st in stems:
        if (
            st in evidence_stems
            or st in evidence_tokens
            or (len(st) >= 5 and st in evidence_compact)
            or any(st[:5] == es[:5] for es in evidence_stems if len(es) >= 5 and len(st) >= 5)
        ):
            grounded_count += 1
        else:
            unsupported_terms.append(st)

    term_grounding = (grounded_count / len(stems)) if stems else 0.0
    ver = answer.citation_verification
    cit_penalty = 0.25 * len(ver.rejected_citations) + 0.15 * len(ver.unverified_quote_warnings)
    score = max(0.0, min(1.0, term_grounding - cit_penalty))

    warnings = list(ver.unverified_quote_warnings)
    if ver.rejected_citations:
        warnings.append(f"Rejected ungrounded citations: {', '.join(ver.rejected_citations)}")
    if unsupported_terms:
        warnings.append(f"Unmatched content stems: {', '.join(unsupported_terms[:8])}")

    return AnswerFaithfulnessMetrics(
        faithfulness_score=round(score, 4),
        unsupported_claims=warnings,
        evaluation_method="deterministic_overlap",
    )


def evaluate_factual_correctness(
    item: RetrievalEvalItem,
    answer: RAGResearchAnswer,
) -> FactualCorrectnessMetrics:
    """Deterministic Dimension 4 check combining abstention correctness and verified reference support."""
    if item.should_abstain:
        ok = bool(answer.abstained)
        return FactualCorrectnessMetrics(
            factual_score=1.0 if ok else 0.0,
            abstention_correct=ok,
            evaluation_method="lexical_semantic",
        )

    if answer.abstained:
        return FactualCorrectnessMetrics(
            factual_score=0.0,
            abstention_correct=False,
            evaluation_method="lexical_semantic",
        )

    expected = set(item.expected_references)
    verified_cited = set(answer.citation_verification.verified_citations)
    final_sources = {s.canonical_id for s in answer.cited_sources}

    llm_hit_ratio = len(expected & verified_cited) / len(expected) if expected else 0.0
    source_hit_ratio = len(expected & final_sources) / len(expected) if expected else 0.0

    # Check if AI answer addresses key content stems from the query & verified answer context
    q_stems = extract_query_content_stems(item.query)
    ans_ascii = _normalize_query_ascii(answer.ai_explanation)
    ans_tokens = set(re.findall(r"[a-z]{3,}", ans_ascii))
    q_hits = sum(1 for s in q_stems if s in ans_tokens or s in ans_ascii)
    topic_alignment = (q_hits / len(q_stems)) if q_stems else 1.0

    # Weighted factual signal: verified reference alignment + concise topic adherence (no hallucinated penalty)
    penalty = 0.2 * len(answer.citation_verification.rejected_citations)
    raw_score = 0.50 * source_hit_ratio + 0.35 * llm_hit_ratio + 0.15 * topic_alignment - penalty
    return FactualCorrectnessMetrics(
        factual_score=round(max(0.0, min(1.0, raw_score)), 4),
        abstention_correct=True,
        evaluation_method="lexical_semantic",
    )


@dataclass
class Phase3QueryEvalRecord:
    query_id: str
    split: str
    language: str
    category: str
    should_abstain: bool
    expected_references: list[str]
    routing_strategy: str
    abstained: bool
    abstention_correct: bool
    abstention_reason: str | None
    pre_rerank_ids_top10: list[str]
    post_rerank_ids_top5: list[str]
    recall_at_5: float | None
    recall_at_10: float | None
    mrr_top5: float | None
    ndcg_at_5: float | None
    citation_existence_rate: float
    grounded_in_retrieved_rate: float
    llm_precision_vs_expected: float
    llm_recall_vs_expected: float
    final_source_recall_at_5: float | None
    rejected_citations: list[str]
    unverified_quote_warnings: list[str]
    faithfulness_score: float
    factual_score: float
    research_view_count: int
    comparative_translators_count: int
    routing_ms: float
    retrieval_ms: float
    rerank_ms: float
    generation_ms: float
    total_ms: float
    relationship_consistent: bool = True
    relationship_conflicts: list[str] = field(default_factory=list)
    unsupported_claims: list[str] = field(default_factory=list)
    first_pass_cited: bool = False
    llm_post_retry_cited: bool = False
    citation_compliance_enforced: bool = False
    metadata_total_matched: int | None = None
    metadata_returned_count: int | None = None


def build_query_eval_record(
    item: RetrievalEvalItem,
    answer: RAGResearchAnswer,
    pre_rerank_cids: Sequence[str],
    post_rerank_cids: Sequence[str],
) -> Phase3QueryEvalRecord:
    """Compute retrieval, abstention, and 4D generation metrics for one benchmark query."""
    faith = evaluate_answer_faithfulness(answer)
    factual = evaluate_factual_correctness(item, answer)
    rel_check = evaluate_relationship_consistency(answer)
    ver = answer.citation_verification
    cit_comp = answer.memory_telemetry.get("citation_compliance", {}) if answer.memory_telemetry else {}

    recall_5: float | None = None
    recall_10: float | None = None
    mrr_5: float | None = None
    ndcg_5: float | None = None
    src_recall: float | None = None

    if not item.should_abstain and item.expected_references:
        post_groups = [[cid] for cid in post_rerank_cids]
        pre_groups = [[cid] for cid in pre_rerank_cids]
        if post_groups:
            recall_5 = round(compute_recall_at_k(post_groups, item.expected_references, 5), 4)
            mrr_5 = round(compute_reciprocal_rank(post_groups, item.expected_references, 5), 4)
            ndcg_5 = round(compute_ndcg_at_k(post_groups, item.expected_references, 5), 4)
        else:
            recall_5 = 0.0
            mrr_5 = 0.0
            ndcg_5 = 0.0
        # Top-10 covers post-rerank top 5 + pre-rerank pool up to 10 unique
        merged_10 = list(dict.fromkeys(list(post_rerank_cids) + list(pre_rerank_cids)))[:10]
        merged_groups = [[cid] for cid in merged_10]
        recall_10 = round(compute_recall_at_k(merged_groups, item.expected_references, 10), 4) if merged_groups else 0.0

        exp_set = set(item.expected_references)
        final_cids = {s.canonical_id for s in answer.cited_sources}
        src_recall = round(len(exp_set & final_cids) / len(exp_set), 4)

    translator_counts = [
        len({t.translator for t in s.translations})
        for s in answer.cited_sources
    ]

    return Phase3QueryEvalRecord(
        query_id=item.query_id,
        split=item.split,
        language=item.language,
        category=item.category,
        should_abstain=item.should_abstain,
        expected_references=list(item.expected_references),
        routing_strategy=answer.routing_strategy,
        abstained=answer.abstained,
        abstention_correct=bool(factual.abstention_correct),
        abstention_reason=answer.abstention_reason,
        pre_rerank_ids_top10=list(pre_rerank_cids[:10]),
        post_rerank_ids_top5=list(post_rerank_cids[:5]),
        recall_at_5=recall_5,
        recall_at_10=recall_10,
        mrr_top5=mrr_5,
        ndcg_at_5=ndcg_5,
        citation_existence_rate=ver.existence_metrics.existence_rate,
        grounded_in_retrieved_rate=ver.correctness_metrics.grounded_in_retrieved_rate,
        llm_precision_vs_expected=ver.correctness_metrics.precision_vs_expected,
        llm_recall_vs_expected=ver.correctness_metrics.recall_vs_expected,
        final_source_recall_at_5=src_recall,
        rejected_citations=list(ver.rejected_citations),
        unverified_quote_warnings=list(ver.unverified_quote_warnings),
        faithfulness_score=faith.faithfulness_score,
        factual_score=factual.factual_score,
        research_view_count=len(answer.research_views),
        comparative_translators_count=max(translator_counts) if translator_counts else 0,
        routing_ms=answer.latency_breakdown.routing_ms,
        retrieval_ms=answer.latency_breakdown.retrieval_ms,
        rerank_ms=answer.latency_breakdown.rerank_ms,
        generation_ms=answer.latency_breakdown.generation_ms,
        total_ms=answer.latency_breakdown.total_ms,
        relationship_consistent=bool(rel_check["relationship_consistent"]),
        relationship_conflicts=list(rel_check["conflicts"]),
        unsupported_claims=list(faith.unsupported_claims),
        first_pass_cited=bool(cit_comp.get("first_pass_cited", bool(ver.verified_citations))),
        llm_post_retry_cited=bool(cit_comp.get("post_retry_cited", bool(ver.verified_citations))),
        citation_compliance_enforced=bool(answer.citation_compliance_enforced),
        metadata_total_matched=(
            answer.metadata_pagination.total_matched_count
            if answer.metadata_pagination is not None
            else None
        ),
        metadata_returned_count=(
            answer.metadata_pagination.returned_count
            if answer.metadata_pagination is not None
            else None
        ),
    )


def summarize_phase3_records(records: Sequence[Phase3QueryEvalRecord]) -> dict[str, Any]:
    """Aggregate Phase 3 metrics cleanly without hiding failures or distorting abstention."""
    ans_recs = [r for r in records if not r.should_abstain]
    abs_recs = [r for r in records if r.should_abstain]

    non_abstained_ans = [r for r in ans_recs if not r.abstained]
    with_llm_cit = [r for r in non_abstained_ans if r.citation_existence_rate > 0 or r.rejected_citations]
    with_first_pass = [r for r in non_abstained_ans if r.first_pass_cited]
    with_post_retry = [r for r in non_abstained_ans if r.llm_post_retry_cited]
    with_rel_ok = [r for r in non_abstained_ans if r.relationship_consistent]

    tp_abs = sum(1 for r in abs_recs if r.abstained)
    fn_abs = sum(1 for r in abs_recs if not r.abstained)
    fp_abs = sum(1 for r in ans_recs if r.abstained)
    tn_abs = sum(1 for r in ans_recs if not r.abstained)

    prec_abs = tp_abs / (tp_abs + fp_abs) if (tp_abs + fp_abs) else 0.0
    rec_abs = tp_abs / (tp_abs + fn_abs) if (tp_abs + fn_abs) else 0.0
    f1_abs = (2 * prec_abs * rec_abs / (prec_abs + rec_abs)) if (prec_abs + rec_abs) else 0.0

    def _avg(vals: list[float]) -> float:
        return round(mean(vals), 4) if vals else 0.0

    return {
        "total_queries": len(records),
        "answerable_queries": len(ans_recs),
        "abstention_queries": len(abs_recs),
        "retrieval": {
            "recall_at_5": _avg([r.recall_at_5 for r in ans_recs if r.recall_at_5 is not None]),
            "recall_at_10": _avg([r.recall_at_10 for r in ans_recs if r.recall_at_10 is not None]),
            "mrr_top5": _avg([r.mrr_top5 for r in ans_recs if r.mrr_top5 is not None]),
            "ndcg_at_5": _avg([r.ndcg_at_5 for r in ans_recs if r.ndcg_at_5 is not None]),
        },
        "abstention": {
            "overall_accuracy": _avg([1.0 if r.abstention_correct else 0.0 for r in records]),
            "true_abstains": tp_abs,
            "missed_abstains": fn_abs,
            "false_abstains": fp_abs,
            "true_answers": tn_abs,
            "precision_abstain": round(prec_abs, 4),
            "recall_abstain": round(rec_abs, 4),
            "f1_abstain": round(f1_abs, 4),
        },
        "generation_4d": {
            "non_abstained_answerable_count": len(non_abstained_ans),
            "first_pass_citation_presence_rate": round(len(with_first_pass) / len(non_abstained_ans), 4) if non_abstained_ans else 0.0,
            "citation_presence_rate": round(len(with_llm_cit) / len(non_abstained_ans), 4) if non_abstained_ans else 0.0,
            "llm_post_retry_citation_presence_rate": round(len(with_post_retry) / len(non_abstained_ans), 4) if non_abstained_ans else 0.0,
            "compliance_retried_count": sum(1 for r in non_abstained_ans if r.citation_compliance_enforced),
            "mean_citation_existence_rate": _avg([r.citation_existence_rate for r in non_abstained_ans]),
            "mean_grounded_in_retrieved_rate": _avg([r.grounded_in_retrieved_rate for r in non_abstained_ans]),
            "mean_llm_precision_vs_expected": _avg([r.llm_precision_vs_expected for r in non_abstained_ans]),
            "mean_llm_recall_vs_expected": _avg([r.llm_recall_vs_expected for r in non_abstained_ans]),
            "mean_final_source_recall_at_5": _avg([r.final_source_recall_at_5 for r in non_abstained_ans if r.final_source_recall_at_5 is not None]),
            "total_rejected_citations": sum(len(r.rejected_citations) for r in non_abstained_ans),
            "total_unverified_quote_warnings": sum(len(r.unverified_quote_warnings) for r in non_abstained_ans),
            "relationship_consistent_rate": round(len(with_rel_ok) / len(non_abstained_ans), 4) if non_abstained_ans else 1.0,
            "total_relationship_conflicts": sum(len(r.relationship_conflicts) for r in non_abstained_ans),
            "mean_faithfulness_score": _avg([r.faithfulness_score for r in records]),
            "mean_factual_score": _avg([r.factual_score for r in records]),
            "mean_factual_score_answerable": _avg([r.factual_score for r in ans_recs]),
            "evaluation_caveat": _METRIC_NON_HUMAN_CAVEAT,
        },
        "latency_ms": {
            "mean_routing_ms": _avg([r.routing_ms for r in records]),
            "mean_retrieval_ms": _avg([r.retrieval_ms for r in records]),
            "mean_rerank_ms": _avg([r.rerank_ms for r in records]),
            "mean_generation_ms": _avg([r.generation_ms for r in non_abstained_ans]),
            "mean_total_ms": _avg([r.total_ms for r in records]),
        },
    }
