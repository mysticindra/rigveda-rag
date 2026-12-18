"""End-to-end grounded RAG pipeline with metadata routing, reranking, abstention, and citation verification."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sqlite3
import time
from typing import Any, Iterable, Sequence

from vedaquery.core.config import VedaQueryConfig
from vedaquery.core.schema import MantraRecord
from vedaquery.evaluation.metrics_schema import (
    CitationCorrectnessMetrics,
    CitationExistenceMetrics,
)
from vedaquery.generation.base import (
    LLMGenerationRequest,
    LLMProvider,
    create_llm_provider,
)
from vedaquery.ingestion.sqlite_store import SQLiteCorpusStore
from vedaquery.rag.research_mode import (
    build_research_view,
    build_source_passage_citation,
    collect_record_licenses,
    partition_comparative_translations,
)
from vedaquery.rag.schema import (
    CitationVerificationReport,
    MetadataPaginationInfo,
    RAGResearchAnswer,
    StageLatencyBreakdown,
)
from vedaquery.rag.verifier import CitationVerifier
from vedaquery.retrieval.abstention import (
    AbstentionDecision,
    AbstentionThresholds,
    EvidenceAbstentionAssessor,
)
from vedaquery.retrieval.hybrid import HybridRetriever, RetrievedChunk
from vedaquery.retrieval.metadata_router import MetadataQueryRouter, MetadataRouteResult
from vedaquery.retrieval.reranker import RerankedChunk, SequentialCrossEncoderReranker

_SYSTEM_PROMPT = (
    "You are VedaQuery, a strict Sanskrit & Rigveda textual research assistant.\n"
    "RULES (mandatory):\n"
    "1. Answer ONLY using facts explicitly written in the VERIFIED RIGVEDA PASSAGES below.\n"
    "2. Every substantive sentence MUST cite at least one exact allowed canonical ID in brackets, e.g. [RV 1.1.1] or [RV 10.129.1].\n"
    "3. NEVER invent mantra IDs, Sanskrit words, translations, Rishis, Devatas, Chandas, or outside facts not written in the passages.\n"
    "4. Check Rishi, Devata, and Chandas headers carefully; never attribute one mantra's metadata or translator to another mantra.\n"
    "5. Keep translators strictly attributed (e.g., Griffith vs. Wilson) without merging or paraphrasing as quotes.\n"
    "6. If any entity or claim asked about is absent from the passages, explicitly state that evidence is insufficient for that entity/claim.\n"
    "7. Respond concisely in 2 to 5 complete sentences without copying long Devanagari passages verbatim."
)

_INSUFFICIENT_PHRASES = (
    "insufficient evidence",
    "passages do not provide",
    "passages do not contain",
    "passages do not mention",
    "not mentioned in the provided",
    "cannot be determined from the provided",
    "do not answer the question",
    "not present in the provided",
)


def _states_insufficient_evidence(text: str) -> bool:
    low = (text or "").lower()
    return any(p in low for p in _INSUFFICIENT_PHRASES)


def _format_passage_for_llm(
    record: MantraRecord,
    max_dev_chars: int = 240,
    max_trans_chars: int = 320,
) -> str:
    """Format a verified MantraRecord concisely with distinct Sanskrit, Anukramani, and translators."""
    tv = record.texts
    anu = record.anukramani
    lines = [f"[{record.canonical_id}]"]
    rishi_txt = ", ".join(anu.rishi) if anu.rishi else "unavailable"
    devata_txt = ", ".join(anu.devata) if anu.devata else "unavailable"
    chandas_txt = anu.chandas or "unavailable"
    lines.append(f"Metadata: Rishi={rishi_txt} | Devata={devata_txt} | Chandas={chandas_txt}")

    if tv.original_devanagari:
        lines.append(f"Sanskrit (Devanagari): {tv.original_devanagari[:max_dev_chars]}")
    if tv.original_iast:
        lines.append(f"Sanskrit (IAST): {tv.original_iast[:max_dev_chars]}")

    griffith, wilson, additional = partition_comparative_translations(record.translations)
    if griffith:
        lines.append(f"Translation (Ralph T.H. Griffith): {griffith.text[:max_trans_chars]}")
    if wilson:
        lines.append(f"Translation (H.H. Wilson): {wilson.text[:max_trans_chars]}")
    if not griffith and not wilson and additional:
        first = additional[0]
        lines.append(f"Translation ({first.translator}, {first.language}): {first.text[:max_trans_chars]}")

    return "\n".join(lines)


@dataclass
class RetrievalAndRerankBundle:
    query: str
    route: MetadataRouteResult
    candidates: list[RetrievedChunk]
    reranked: list[RerankedChunk]
    abstention: AbstentionDecision
    routing_ms: float
    retrieval_ms: float
    rerank_ms: float
    abstention_ms: float
    memory_telemetry: dict[str, Any]
    metadata_pagination: MetadataPaginationInfo | None = None


class VedaQueryRAGPipeline:
    """Grounded Rigveda RAG + Research Mode pipeline enforcing sequential model execution."""

    def __init__(
        self,
        config: VedaQueryConfig,
        retriever: HybridRetriever,
        reranker: SequentialCrossEncoderReranker | None = None,
        llm_provider: LLMProvider | None = None,
        metadata_router: MetadataQueryRouter | None = None,
        abstention_assessor: EvidenceAbstentionAssessor | None = None,
        corpus_store: SQLiteCorpusStore | None = None,
        citation_verifier: CitationVerifier | None = None,
    ) -> None:
        self.config = config
        paths = config.paths.resolve()
        corpus_db = paths["sqlite_db_path"]
        kg_db = paths["kg_db_path"]

        self.retriever = retriever
        self.corpus_store = corpus_store or SQLiteCorpusStore(corpus_db)
        self.metadata_router = metadata_router or MetadataQueryRouter(corpus_db, kg_db)
        self.citation_verifier = citation_verifier or CitationVerifier(corpus_db)

        self.reranker = reranker or SequentialCrossEncoderReranker(
            model_name=config.reranker.default_model,
            device_preference=config.hardware.interactive_reranker_device,
            models_dir=paths["models_dir"],
            allow_download=False,
        )
        self.llm_provider = llm_provider

        if abstention_assessor is not None:
            self.abstention_assessor = abstention_assessor
        else:
            self.abstention_assessor = EvidenceAbstentionAssessor(
                AbstentionThresholds(
                    min_rerank_score=config.retrieval.abstention_min_rerank_score,
                )
            )

        self.chunks_db_path = Path(self.retriever.index_dir) / "chunks.db"

    def _get_or_init_llm(self) -> LLMProvider:
        if self.llm_provider is None:
            self.llm_provider = create_llm_provider(self.config)
        return self.llm_provider

    def _fetch_chunks_by_canonical_ids(
        self, canonical_ids: Sequence[str], limit: int = 20
    ) -> list[RetrievedChunk]:
        """Load indexed Chunk objects directly for verified metadata-routed canonical IDs."""
        if not canonical_ids or not self.chunks_db_path.exists():
            return []
        target_ids = list(canonical_ids[:limit])
        placeholders = ",".join("?" for _ in target_ids)
        conn = sqlite3.connect(
            f"file:{self.chunks_db_path.resolve().as_posix()}?mode=ro",
            uri=True,
        )
        try:
            rows = conn.execute(
                f"""
                SELECT faiss_id, primary_canonical_id
                FROM chunks
                WHERE primary_canonical_id IN ({placeholders})
                ORDER BY mandala, sukta, mantra, COALESCE(pada_index, 0)
                """,
                target_ids,
            ).fetchall()
        finally:
            conn.close()

        # One representative chunk per primary canonical_id (prefer earliest/complete mantra chunk)
        seen_cids: set[str] = set()
        selected_fids: list[int] = []
        for fid, cid in rows:
            cid_s = str(cid)
            if cid_s in seen_cids:
                continue
            seen_cids.add(cid_s)
            selected_fids.append(int(fid))

        chunk_map = self.retriever.chunk_store.get_by_faiss_ids(
            selected_fids, include_full_layers=True
        )
        chunks_out: list[RetrievedChunk] = []
        for fid in selected_fids:
            ch = chunk_map.get(fid)
            if ch is None:
                continue
            chunks_out.append(
                RetrievedChunk(
                    chunk=ch,
                    score=1.0,
                    semantic_score=None,
                    bm25_score=None,
                    semantic_rank=None,
                    bm25_rank=None,
                    retrieval_mode="hybrid",
                )
            )
        return chunks_out

    def _merge_routed_and_hybrid_candidates(
        self,
        route: MetadataRouteResult,
        hybrid_candidates: list[RetrievedChunk],
        routed_chunks: list[RetrievedChunk],
        top_n: int,
    ) -> list[RetrievedChunk]:
        """Combine metadata-verified candidates with hybrid hits cleanly without duplicates."""
        merged: list[RetrievedChunk] = []
        seen_cids: set[str] = set()
        hybrid_by_cid = {
            c.chunk.primary_canonical_id: c for c in hybrid_candidates
        }

        # Always keep verified metadata-routed hits in the candidate pool (preserving their hybrid stats if also found)
        for rc in routed_chunks:
            cid = rc.chunk.primary_canonical_id
            if cid in seen_cids:
                continue
            seen_cids.add(cid)
            if cid in hybrid_by_cid:
                merged.append(hybrid_by_cid[cid])
            else:
                merged.append(rc)

        for hc in hybrid_candidates:
            cid = hc.chunk.primary_canonical_id
            if cid in seen_cids:
                continue
            seen_cids.add(cid)
            merged.append(hc)
            if len(merged) >= top_n:
                break

        return merged[:top_n]

    def _apply_metadata_priority(
        self,
        route: MetadataRouteResult,
        reranked: list[RerankedChunk],
        top_k: int,
        page_routed_ids: Sequence[str] | None = None,
    ) -> list[RerankedChunk]:
        """Ensure verified coordinate/KG matches aren't crowded out of top-K by lexical noise."""
        if not reranked:
            return []
        if route.routing_strategy not in ("canonical_lookup", "metadata_kg_filter"):
            return reranked[:top_k]

        active_ids = list(page_routed_ids) if page_routed_ids is not None else list(route.routed_canonical_ids)
        routed_set = set(active_ids)
        if not routed_set:
            return reranked[:top_k]

        verified_hits = [
            rc for rc in reranked if rc.retrieved.chunk.primary_canonical_id in routed_set
        ]
        other_hits = [
            rc for rc in reranked if rc.retrieved.chunk.primary_canonical_id not in routed_set
        ]

        # Keep canonical or page order when explicit coordinate / small / paginated metadata slice
        if route.routing_strategy == "canonical_lookup":
            order_idx = {cid: idx for idx, cid in enumerate(route.canonical_id_matches)}
            verified_hits.sort(
                key=lambda x: order_idx.get(x.retrieved.chunk.primary_canonical_id, 999)
            )
        elif page_routed_ids is not None or len(routed_set) <= 8:
            verified_hits.sort(
                key=lambda x: tuple(
                    int(p)
                    for p in x.retrieved.chunk.primary_canonical_id.replace("RV ", "").split(".")
                )
            )

        reordered = (verified_hits + other_hits)[:top_k]
        return [
            RerankedChunk(
                retrieved=rc.retrieved,
                rerank_logit=rc.rerank_logit,
                rerank_score=rc.rerank_score,
                pre_rerank_rank=rc.pre_rerank_rank,
                post_rerank_rank=idx,
            )
            for idx, rc in enumerate(reordered, start=1)
        ]

    def retrieve_and_rerank(
        self,
        query: str,
        *,
        mode: str = "hybrid",
        top_n_candidates: int | None = None,
        final_top_k: int | None = None,
        metadata_offset: int = 0,
        metadata_page_size: int | None = None,
        unload_after: bool = False,
        expected_references: Iterable[str] | None = None,
    ) -> RetrievalAndRerankBundle:
        """Execute Stage 1-4: Metadata routing -> Hybrid retrieval -> Cross-encoder rerank -> Abstention."""
        top_n = top_n_candidates or self.config.reranker.top_n_candidates
        top_k = final_top_k or self.config.reranker.final_top_k
        offset = max(0, int(metadata_offset))
        effective_page_size = (
            max(1, int(metadata_page_size))
            if metadata_page_size is not None
            else top_k
        )
        effective_top_k = effective_page_size if metadata_page_size is not None else top_k

        # Stage 1: Metadata Routing
        t0 = time.perf_counter()
        route = self.metadata_router.route(query)
        routing_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        # Short-circuit external corpus or invalid coordinate before heavy model inference
        if route.out_of_corpus_detected or route.zero_match_on_explicit_constraint:
            t_ab = time.perf_counter()
            abstention = self.abstention_assessor.assess(query, route, [])
            abstention_ms = round((time.perf_counter() - t_ab) * 1000.0, 2)
            return RetrievalAndRerankBundle(
                query=query,
                route=route,
                candidates=[],
                reranked=[],
                abstention=abstention,
                routing_ms=routing_ms,
                retrieval_ms=0.0,
                rerank_ms=0.0,
                abstention_ms=abstention_ms,
                memory_telemetry={},
                metadata_pagination=None,
            )

        # Paginate high-cardinality metadata slices cleanly without silent truncation
        all_routed_ids = list(route.routed_canonical_ids)
        total_matched = max(int(route.total_matched_count or 0), len(all_routed_ids))
        page_routed_ids = (
            all_routed_ids[offset : offset + max(effective_page_size, 16)]
            if all_routed_ids
            else []
        )

        # Stage 2: Hybrid Retrieval (+ Metadata-routed candidate injection)
        t_ret = time.perf_counter()
        retrieval_resp = self.retriever.retrieve(
            query=query,
            mode=mode,  # type: ignore[arg-type]
            top_k=max(top_n, effective_top_k),
            candidate_k=max(top_n * 2, 40),
            deduplicate_mantras=True,
        )
        routed_chunks = self._fetch_chunks_by_canonical_ids(
            page_routed_ids, limit=max(len(page_routed_ids), 1)
        )
        candidates = self._merge_routed_and_hybrid_candidates(
            route,
            retrieval_resp.results,
            routed_chunks,
            top_n=max(top_n, len(routed_chunks)),
        )
        retrieval_ms = round((time.perf_counter() - t_ret) * 1000.0, 2)
        if unload_after:
            self.retriever.embedder.unload()

        # Stage 3: Cross-Encoder Reranking
        rerank_res = self.reranker.rerank(query, candidates, top_k=len(candidates))
        if unload_after:
            self.reranker.unload()
        final_reranked = self._apply_metadata_priority(
            route,
            rerank_res.results,
            top_k=effective_top_k,
            page_routed_ids=(
                all_routed_ids[offset : offset + effective_page_size]
                if (all_routed_ids and (offset > 0 or metadata_page_size is not None))
                else None
            ),
        )

        # Compute explicit pagination / count info for metadata queries
        pagination: MetadataPaginationInfo | None = None
        if route.routing_strategy in ("metadata_kg_filter", "canonical_lookup") and total_matched > 0:
            routed_full_set = set(all_routed_ids)
            shown_routed_count = sum(
                1 for rc in final_reranked if rc.retrieved.chunk.primary_canonical_id in routed_full_set
            )
            returned_cnt = shown_routed_count if shown_routed_count > 0 else len(page_routed_ids)
            remaining_cnt = max(0, total_matched - (offset + returned_cnt))
            pagination = MetadataPaginationInfo(
                total_matched_count=total_matched,
                returned_count=returned_cnt,
                offset=offset,
                page_size=effective_page_size,
                has_more=remaining_cnt > 0,
                remaining_count=remaining_cnt,
                all_matched_canonical_ids=all_routed_ids,
            )

        # Stage 4: Evidence-Based Abstention Assessment
        t_ab = time.perf_counter()
        abstention = self.abstention_assessor.assess(query, route, final_reranked)
        abstention_ms = round((time.perf_counter() - t_ab) * 1000.0, 2)

        mem_tel = {
            "reranker_device": rerank_res.device_used,
            "reranker_load_seconds": rerank_res.load_seconds,
            "reranker_peak_ram_mb": rerank_res.peak_ram_mb,
            "reranker_peak_vram_mb": rerank_res.peak_vram_mb,
            "embedder_device": getattr(self.retriever.embedder, "device_used", None),
        }

        return RetrievalAndRerankBundle(
            query=query,
            route=route,
            candidates=candidates,
            reranked=final_reranked,
            abstention=abstention,
            routing_ms=routing_ms,
            retrieval_ms=retrieval_ms,
            rerank_ms=rerank_res.rerank_latency_ms,
            abstention_ms=abstention_ms,
            memory_telemetry=mem_tel,
            metadata_pagination=pagination,
        )

    def generate_and_verify(
        self,
        bundle: RetrievalAndRerankBundle,
        *,
        unload_llm_after: bool = False,
        expected_references: Iterable[str] | None = None,
        max_tokens: int | None = None,
        temperature: float = 0.0,
    ) -> RAGResearchAnswer:
        """Execute Stage 5-6: Grounded generation (unless abstaining), verification & Research Mode."""
        provider = self._get_or_init_llm()

        # Abstention short-circuit: never call generator to fabricate an answer
        if bundle.abstention.should_abstain:
            empty_ver = CitationVerificationReport(
                extracted_raw_citations=[],
                verified_citations=[],
                unretrieved_valid_citations=[],
                nonexistent_citations=[],
                rejected_citations=[],
                unverified_quote_warnings=[],
                existence_metrics=CitationExistenceMetrics(has_any_citation=False),
                correctness_metrics=CitationCorrectnessMetrics(),
                sanitized_ai_explanation=bundle.abstention.reason,
            )
            total_ms = round(
                bundle.routing_ms
                + bundle.retrieval_ms
                + bundle.rerank_ms
                + bundle.abstention_ms,
                2,
            )
            return RAGResearchAnswer(
                query=bundle.query,
                abstained=True,
                abstention_reason=bundle.abstention.reason,
                abstention_signals=bundle.abstention.signals,
                routing_strategy=bundle.route.routing_strategy,
                routed_canonical_ids=bundle.route.routed_canonical_ids,
                ai_explanation=bundle.abstention.reason,
                raw_ai_explanation="",
                cited_sources=[],
                research_views=[],
                citation_verification=empty_ver,
                provider_name=provider.provider_name,
                model_name=provider.model_name,
                latency_breakdown=StageLatencyBreakdown(
                    routing_ms=bundle.routing_ms,
                    retrieval_ms=bundle.retrieval_ms,
                    rerank_ms=bundle.rerank_ms,
                    abstention_ms=bundle.abstention_ms,
                    generation_ms=0.0,
                    verification_ms=0.0,
                    total_ms=total_ms,
                ),
                memory_telemetry=dict(bundle.memory_telemetry),
                local_only_licenses_present=False,
            )

        # Fetch complete immutable MantraRecord entries from SQLite for top reranked chunks
        records_by_cid: dict[str, MantraRecord] = {}
        ordered_records: list[MantraRecord] = []
        rerank_by_cid: dict[str, RerankedChunk] = {}
        for rc in bundle.reranked:
            cid = rc.retrieved.chunk.primary_canonical_id
            if cid in records_by_cid:
                continue
            rec = self.corpus_store.get_mantra(cid)
            if rec is None:
                continue
            records_by_cid[cid] = rec
            ordered_records.append(rec)
            rerank_by_cid[cid] = rc

        passage_blocks = [_format_passage_for_llm(rec) for rec in ordered_records]
        context_str = "\n\n---\n\n".join(passage_blocks)
        allowed_ids_str = ", ".join(f"[{rec.canonical_id}]" for rec in ordered_records)
        pagination = bundle.metadata_pagination
        pagination_prompt_note = ""
        if pagination is not None and pagination.total_matched_count > 1:
            pagination_prompt_note = (
                f"\nVERIFIED METADATA COUNT: {pagination.total_matched_count} total matching mantras in the corpus; "
                f"displaying {pagination.returned_count} starting at offset {pagination.offset}"
                f" ({pagination.remaining_count} additional matches not expanded below). "
                "Explicitly mention this total corpus match count in your response.\n"
            )

        user_prompt = (
            f"RESEARCH QUESTION:\n{bundle.query}\n"
            f"{pagination_prompt_note}\n"
            f"ALLOWED CITATION IDs (use exact brackets): {allowed_ids_str}\n\n"
            f"VERIFIED RIGVEDA PASSAGES:\n{context_str}\n\n"
            "Write a concise, evidence-grounded answer using ONLY facts in the passages above, "
            "citing exact allowed [RV M.S.V] IDs in every factual sentence."
        )

        effective_max_tokens = (
            max_tokens
            if max_tokens is not None
            else (
                self.config.llm.providers.huggingface_local.max_new_tokens
                if provider.provider_name == "huggingface_local"
                else self.config.llm.providers.ollama.max_tokens
            )
        )

        t_gen = time.perf_counter()
        llm_res = provider.generate(
            LLMGenerationRequest(
                system_prompt=_SYSTEM_PROMPT,
                user_prompt=user_prompt,
                temperature=temperature,
                max_tokens=effective_max_tokens,
                do_sample=False if temperature <= 0.1 else True,
            )
        )
        first_pass_text = llm_res.text

        # Verify first pass and perform at most one targeted compliance retry if substantive answer omits [RV ...]
        t_ver = time.perf_counter()
        verification = self.citation_verifier.verify(
            llm_text=first_pass_text,
            retrieved_records=ordered_records,
            expected_references=expected_references,
        )
        first_pass_cited = bool(verification.verified_citations)
        compliance_retried = False

        if (
            ordered_records
            and not first_pass_cited
            and not _states_insufficient_evidence(first_pass_text)
        ):
            compliance_retried = True
            retry_prompt = (
                f"RESEARCH QUESTION: {bundle.query}\n"
                f"YOUR PREVIOUS DRAFT: {first_pass_text}\n\n"
                f"ALLOWED CITATION IDs: {allowed_ids_str}\n\n"
                f"VERIFIED PASSAGES:\n{context_str}\n\n"
                "Rewrite your previous draft concisely (2-4 sentences) so EVERY factual claim explicitly cites "
                "an exact bracketed ID from ALLOWED CITATION IDs (for example [RV 1.1.1]), OR state "
                "'Insufficient evidence in the provided passages.' if the passages do not support the claim."
            )
            retry_res = provider.generate(
                LLMGenerationRequest(
                    system_prompt=_SYSTEM_PROMPT,
                    user_prompt=retry_prompt,
                    temperature=0.0,
                    max_tokens=effective_max_tokens,
                    do_sample=False,
                )
            )
            retry_verification = self.citation_verifier.verify(
                llm_text=retry_res.text,
                retrieved_records=ordered_records,
                expected_references=expected_references,
            )
            if (
                retry_verification.verified_citations
                or _states_insufficient_evidence(retry_res.text)
            ):
                llm_res = retry_res
                verification = retry_verification

        generation_ms = round((time.perf_counter() - t_gen) * 1000.0, 2)
        if unload_llm_after:
            provider.unload()

        # Re-check deterministic platform attribution/pagination notices for display without forging LLM metrics
        sanitized_display = verification.sanitized_ai_explanation
        guardrail_fallback_applied = False
        if (
            ordered_records
            and not verification.verified_citations
            and not _states_insufficient_evidence(llm_res.text)
        ):
            guardrail_fallback_applied = True
            top_ids = ", ".join(f"[{rec.canonical_id}]" for rec in ordered_records[:3])
            sanitized_display = (
                f"{sanitized_display}\n\n"
                f"[Citation Compliance Notice: Model omitted inline references; top verified retrieved source(s): {top_ids}.]"
            ).strip()

        if pagination is not None and pagination.has_more:
            count_token = str(pagination.total_matched_count)
            if count_token not in sanitized_display:
                sanitized_display = (
                    f"{sanitized_display}\n\n"
                    f"[Metadata Result Count: Showing {pagination.returned_count} of {pagination.total_matched_count} "
                    f"verified corpus matches (offset={pagination.offset}, {pagination.remaining_count} remaining).]"
                ).strip()

        # Build verified SourcePassageCitation + ResearchView panels
        verified_llm_set = set(verification.verified_citations)
        selected_for_display = [
            rec for rec in ordered_records if rec.canonical_id in verified_llm_set
        ]
        # Attach top retrieved supporting sources when LLM answer omits explicit [RV ...] IDs
        if not selected_for_display:
            selected_for_display = ordered_records[: min(3, len(ordered_records))]

        cited_sources = []
        research_views = []
        has_nc_sa = False

        for rec in selected_for_display:
            rc = rerank_by_cid.get(rec.canonical_id)
            if any("nc-sa" in lic.lower() for lic in collect_record_licenses(rec)):
                has_nc_sa = True
            cited_sources.append(
                build_source_passage_citation(
                    rec,
                    rerank_score=rc.rerank_score if rc else None,
                    retrieval_score=rc.retrieved.score if rc else None,
                    cited_by_llm=(rec.canonical_id in verified_llm_set),
                )
            )
            research_views.append(
                build_research_view(
                    rec,
                    ai_interpretation=sanitized_display,
                    ai_model_used=f"{llm_res.provider_name}:{llm_res.model_name}",
                    ai_citations_verified=list(verification.verified_citations),
                    abstained=False,
                    abstention_reason=None,
                )
            )

        verification_ms = round((time.perf_counter() - t_ver) * 1000.0, 2)
        total_ms = round(
            bundle.routing_ms
            + bundle.retrieval_ms
            + bundle.rerank_ms
            + bundle.abstention_ms
            + generation_ms
            + verification_ms,
            2,
        )

        mem_tel = dict(bundle.memory_telemetry)
        mem_tel["llm_raw_usage"] = llm_res.raw_usage
        mem_tel["citation_compliance"] = {
            "first_pass_cited": first_pass_cited,
            "compliance_retried": compliance_retried,
            "post_retry_cited": bool(verification.verified_citations),
            "guardrail_fallback_applied": guardrail_fallback_applied,
        }

        return RAGResearchAnswer(
            query=bundle.query,
            abstained=False,
            abstention_reason=None,
            abstention_signals=bundle.abstention.signals,
            routing_strategy=bundle.route.routing_strategy,
            routed_canonical_ids=bundle.route.routed_canonical_ids,
            metadata_pagination=pagination,
            ai_explanation=sanitized_display,
            raw_ai_explanation=llm_res.text,
            cited_sources=cited_sources,
            research_views=research_views,
            citation_verification=verification,
            citation_compliance_enforced=(compliance_retried or guardrail_fallback_applied),
            provider_name=llm_res.provider_name,
            model_name=llm_res.model_name,
            latency_breakdown=StageLatencyBreakdown(
                routing_ms=bundle.routing_ms,
                retrieval_ms=bundle.retrieval_ms,
                rerank_ms=bundle.rerank_ms,
                abstention_ms=bundle.abstention_ms,
                generation_ms=generation_ms,
                verification_ms=verification_ms,
                total_ms=total_ms,
            ),
            memory_telemetry=mem_tel,
            local_only_licenses_present=has_nc_sa,
        )

    def query(
        self,
        query: str,
        *,
        mode: str = "hybrid",
        top_n_candidates: int | None = None,
        final_top_k: int | None = None,
        metadata_offset: int = 0,
        metadata_page_size: int | None = None,
        sequential_unload: bool = True,
        expected_references: Iterable[str] | None = None,
        max_tokens: int | None = None,
        temperature: float = 0.0,
    ) -> RAGResearchAnswer:
        """Full sequential Phase 3 RAG + Research Mode query execution."""
        bundle = self.retrieve_and_rerank(
            query,
            mode=mode,
            top_n_candidates=top_n_candidates,
            final_top_k=final_top_k,
            metadata_offset=metadata_offset,
            metadata_page_size=metadata_page_size,
            unload_after=sequential_unload,
            expected_references=expected_references,
        )
        return self.generate_and_verify(
            bundle,
            unload_llm_after=sequential_unload,
            expected_references=expected_references,
            max_tokens=max_tokens,
            temperature=temperature,
        )
