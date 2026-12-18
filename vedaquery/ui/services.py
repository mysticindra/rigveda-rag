"""Reusable backend adapters & strictly read-only query services for VedaQuery UI."""

from __future__ import annotations

from dataclasses import dataclass, field
import gc
import json
from pathlib import Path
import threading
from typing import Any, Literal

import psutil

import vedaquery  # noqa: F401 - keeps NumPy/FAISS DLL load order safe on Windows
from vedaquery.core.config import VedaQueryConfig, load_config
from vedaquery.core.schema import (
    AnukramaniMetadata,
    CommentaryEntry,
    MantraRecord,
    MantraTextVariants,
    MorphToken,
    ProvenanceRecord,
    TranslationEntry,
)
from vedaquery.evaluation.phase3_evaluator import evaluate_relationship_consistency
from vedaquery.generation.base import (
    HuggingFaceLocalProvider,
    LLMProvider,
    OllamaProvider,
)
from vedaquery.indexing.chunker import open_readonly_sqlite
from vedaquery.indexing.embedder import SequentialEmbedder, resolve_local_model_source
from vedaquery.rag.pipeline import RetrievalAndRerankBundle, VedaQueryRAGPipeline
from vedaquery.rag.research_mode import (
    build_research_view,
    collect_record_licenses,
    partition_comparative_translations,
)
from vedaquery.rag.schema import RAGResearchAnswer
from vedaquery.retrieval.abstention import AbstentionThresholds, EvidenceAbstentionAssessor
from vedaquery.retrieval.hybrid import HybridRetriever
from vedaquery.retrieval.reranker import SequentialCrossEncoderReranker
from vedaquery.utils.hardware import HardwareSnapshot, inspect_hardware

PREFERRED_MODEL_ID = "unsloth/Qwen3-4B-Instruct-2507-bnb-4bit"
FALLBACK_MODEL_ID = "Qwen/Qwen2-1.5B-Instruct"


@dataclass(frozen=True)
class LocalModelOption:
    """Selectable generation model entry shown in the Research Assistant UI."""

    model_id: str
    display_label: str
    role: Literal["preferred", "fallback", "ollama_optional"]
    provider_type: Literal["huggingface_local", "ollama"]
    precision: str
    license_name: str
    available_locally: bool
    status_detail: str
    resolved_path: str | None = None


@dataclass
class ResearchQueryOutcome:
    """Combined retrieved bundle + grounded RAG response + Anukramani relationship audit."""

    bundle: RetrievalAndRerankBundle
    answer: RAGResearchAnswer
    relationship_audit: dict[str, Any]
    retrieved_records: dict[str, MantraRecord] = field(default_factory=dict)


def get_process_memory_snapshot() -> dict[str, Any]:
    """Return live process RSS RAM plus PyTorch CUDA allocated/reserved/free telemetry."""
    rss_mb = round(psutil.Process().memory_info().rss / (1024 * 1024), 1)
    hw: HardwareSnapshot = inspect_hardware()
    cuda_alloc_mb: float | None = None
    cuda_peak_mb: float | None = None
    try:
        import torch

        if torch.cuda.is_available():
            cuda_alloc_mb = round(torch.cuda.memory_allocated(0) / (1024 * 1024), 1)
            cuda_peak_mb = round(torch.cuda.max_memory_allocated(0) / (1024 * 1024), 1)
    except Exception:
        pass
    return {
        "process_rss_mb": rss_mb,
        "ram_total_gb": hw.ram_total_gb,
        "ram_available_gb": hw.ram_available_gb,
        "cuda_available": hw.cuda_available,
        "gpu_name": hw.gpu_name,
        "gpu_total_vram_gb": hw.gpu_total_vram_gb,
        "gpu_free_vram_gb": hw.gpu_free_vram_gb,
        "cuda_allocated_mb": cuda_alloc_mb,
        "cuda_peak_mb": cuda_peak_mb,
    }


def list_model_options(cfg: VedaQueryConfig | None = None) -> list[LocalModelOption]:
    """Detect local HuggingFace weights cleanly offline without initiating downloads."""
    config = cfg or load_config()
    paths = config.paths.resolve()
    models_dir = paths["models_dir"]

    specs = [
        (
            PREFERRED_MODEL_ID,
            "Qwen3-4B (4-bit NF4 · Preferred)",
            "preferred",
            "bnb-4bit-nf4",
            "Apache-2.0",
        ),
        (
            FALLBACK_MODEL_ID,
            "Qwen2-1.5B-Instruct (FP16 · Fallback)",
            "fallback",
            "float16 / float32",
            "Apache-2.0",
        ),
    ]
    options: list[LocalModelOption] = []
    for model_id, label, role, precision, lic in specs:
        try:
            resolved, is_local = resolve_local_model_source(
                model_id, models_dir=models_dir, allow_download=False
            )
            detail = (
                f"Local snapshot verified ({Path(resolved).name})"
                if is_local
                else "Cached HF snapshot"
            )
            options.append(
                LocalModelOption(
                    model_id=model_id,
                    display_label=label,
                    role=role,  # type: ignore[arg-type]
                    provider_type="huggingface_local",
                    precision=precision,
                    license_name=lic,
                    available_locally=True,
                    status_detail=detail,
                    resolved_path=resolved,
                )
            )
        except Exception as exc:
            options.append(
                LocalModelOption(
                    model_id=model_id,
                    display_label=label,
                    role=role,  # type: ignore[arg-type]
                    provider_type="huggingface_local",
                    precision=precision,
                    license_name=lic,
                    available_locally=False,
                    status_detail=f"Not cached locally: {exc}",
                    resolved_path=None,
                )
            )

    # Check whether an optional local Ollama daemon already serves qwen3:4b (read-only ping)
    try:
        ollama_cfg = config.llm.providers.ollama
        ollama = OllamaProvider(
            base_url=ollama_cfg.base_url,
            model_name=ollama_cfg.model_name,
            timeout_seconds=1.5,
        )
        ok, msg = ollama.is_available()
        if ok:
            options.append(
                LocalModelOption(
                    model_id=ollama_cfg.model_name,
                    display_label=f"Ollama Local ({ollama_cfg.model_name})",
                    role="ollama_optional",
                    provider_type="ollama",
                    precision="Ollama local runtime",
                    license_name="Apache-2.0",
                    available_locally=True,
                    status_detail=msg,
                )
            )
    except Exception:
        pass
    return options


class ReadOnlyCorpusRepository:
    """Strictly read-only SQLite accessor over vedaquery.db for RAG evidence retrieval."""

    def __init__(self, cfg: VedaQueryConfig | None = None) -> None:
        self.config = cfg or load_config()
        self.paths = self.config.paths.resolve()
        self.db_path = Path(self.paths["sqlite_db_path"])

    def _ro_conn(self):
        return open_readonly_sqlite(self.db_path)

    def get_source_map(self) -> dict[str, ProvenanceRecord]:
        with self._ro_conn() as conn:
            rows = conn.execute("SELECT * FROM sources ORDER BY source_id").fetchall()
        return {
            row["source_id"]: ProvenanceRecord(
                source_id=row["source_id"],
                source_name=row["source_name"],
                edition=row["edition"],
                translator_or_editor=row["translator_or_editor"],
                license_name=row["license_name"],
                license_url=row["license_url"],
                attribution_text=row["attribution_text"],
                source_url=row["source_url"],
                notes=row["notes"],
            )
            for row in rows
        }

    def get_corpus_summary(self) -> dict[str, Any]:
        with self._ro_conn() as conn:
            total_mantras = conn.execute("SELECT COUNT(*) FROM mantras").fetchone()[0]
            total_suktas = conn.execute(
                "SELECT COUNT(DISTINCT mandala || '.' || sukta) FROM mantras"
            ).fetchone()[0]
            total_mandalas = conn.execute(
                "SELECT COUNT(DISTINCT mandala) FROM mantras"
            ).fetchone()[0]
            total_morph = conn.execute("SELECT COUNT(*) FROM morphology_tokens").fetchone()[0]
            trans_counts = {
                r["translator"]: int(r["cnt"])
                for r in conn.execute(
                    "SELECT translator, COUNT(*) AS cnt FROM translations GROUP BY translator ORDER BY cnt DESC"
                ).fetchall()
            }
        return {
            "total_mandalas": int(total_mandalas),
            "total_suktas": int(total_suktas),
            "total_mantras": int(total_mantras),
            "total_morphology_tokens": int(total_morph),
            "translations_by_translator": trans_counts,
        }

    def get_mantra(self, canonical_id: str) -> MantraRecord | None:
        """Load one full MantraRecord strictly read-only without touching DB files."""
        sources = self.get_source_map()
        with self._ro_conn() as conn:
            row = conn.execute(
                "SELECT * FROM mantras WHERE canonical_id = ?", (canonical_id,)
            ).fetchone()
            if not row:
                return None
            t_rows = conn.execute(
                "SELECT * FROM translations WHERE canonical_id = ? ORDER BY id",
                (canonical_id,),
            ).fetchall()
            c_rows = conn.execute(
                "SELECT * FROM commentaries WHERE canonical_id = ? ORDER BY id",
                (canonical_id,),
            ).fetchall()
            m_rows = conn.execute(
                "SELECT * FROM morphology_tokens WHERE canonical_id = ? ORDER BY source_id, position",
                (canonical_id,),
            ).fetchall()

        translations = [
            TranslationEntry(
                translator=tr["translator"],
                language=tr["language"],
                tradition=tr["tradition"],
                text=tr["text"],
                alignment_confidence=tr["alignment_confidence"],
                provenance=sources[tr["source_id"]],
            )
            for tr in t_rows
        ]
        commentaries = [
            CommentaryEntry(
                author=cr["author"],
                language=cr["language"],
                text=cr["text"],
                provenance=sources[cr["source_id"]],
            )
            for cr in c_rows
        ]
        morphology = [
            MorphToken(
                position=mr["position"],
                surface_form=mr["surface_form"],
                padapatha_form=mr["padapatha_form"],
                lemma=mr["lemma"],
                upos=mr["upos"],
                xpos=mr["xpos"],
                features=json.loads(mr["features_json"]),
                provenance_id=mr["source_id"],
            )
            for mr in m_rows
        ]
        return MantraRecord(
            canonical_id=row["canonical_id"],
            corpus_id=row["corpus_id"],
            recension=row["recension"],
            mandala=row["mandala"],
            sukta=row["sukta"],
            mantra=row["mantra"],
            texts=MantraTextVariants(
                original_devanagari=row["original_devanagari"],
                original_iast=row["original_iast"],
                original_padapatha=row["original_padapatha"],
                slp1_transliteration=row["slp1_transliteration"],
                search_normalized_devanagari=row["search_normalized_devanagari"],
                search_normalized_iast=row["search_normalized_iast"],
                ascii_folded=row["ascii_folded"],
            ),
            anukramani=AnukramaniMetadata(
                rishi=json.loads(row["rishi_json"]),
                devata=json.loads(row["devata_json"]),
                chandas=row["chandas"],
                provenance_id=row["anukramani_source_id"],
            ),
            morphology=morphology,
            translations=translations,
            commentaries=commentaries,
            provenance=sources[row["primary_source_id"]],
        )


class InteractiveRAGRunner:
    """Lazy, memory-safe wrapper around the existing VedaQueryRAGPipeline."""

    def __init__(self, cfg: VedaQueryConfig | None = None) -> None:
        self.config = cfg or load_config()
        self.paths = self.config.paths.resolve()
        self.corpus_repo = ReadOnlyCorpusRepository(self.config)
        self._embedder: SequentialEmbedder | None = None
        self._reranker: SequentialCrossEncoderReranker | None = None
        self._retriever: HybridRetriever | None = None
        self._pipeline: VedaQueryRAGPipeline | None = None
        self._active_llm_id: str | None = None
        self._active_provider_type: str | None = None
        self._active_provider: LLMProvider | None = None
        self._query_lock = threading.RLock()
        self._warmup_lock = threading.Lock()
        self._warmup_started = False
        self._warmed_up = False

    @property
    def active_model_label(self) -> str:
        if self._active_llm_id:
            return f"{self._active_provider_type}:{self._active_llm_id}"
        return "None loaded (lazy)"

    def _ensure_retrieval_stack(self) -> VedaQueryRAGPipeline:
        if self._pipeline is None:
            models_dir = self.paths["models_dir"]
            self._embedder = SequentialEmbedder(
                model_name=self.config.embeddings.baseline_model,
                device_preference=self.config.hardware.interactive_embedding_device,
                models_dir=models_dir,
                allow_download=False,
            )
            self._reranker = SequentialCrossEncoderReranker(
                model_name=self.config.reranker.default_model,
                device_preference=self.config.hardware.interactive_reranker_device,
                models_dir=models_dir,
                allow_download=False,
            )
            self._retriever = HybridRetriever(
                index_dir=self.paths["indices_dir"] / "mantra_atomic",
                embedder=self._embedder,
                rrf_k=self.config.retrieval.rrf_k,
                semantic_weight=self.config.retrieval.semantic_weight,
                bm25_weight=self.config.retrieval.bm25_weight,
            )
            assessor = EvidenceAbstentionAssessor(
                AbstentionThresholds(
                    min_rerank_score=self.config.retrieval.abstention_min_rerank_score
                )
            )
            self._pipeline = VedaQueryRAGPipeline(
                config=self.config,
                retriever=self._retriever,
                reranker=self._reranker,
                llm_provider=None,
                abstention_assessor=assessor,
            )
        return self._pipeline

    def _select_provider(
        self,
        model_id: str,
        provider_type: Literal["huggingface_local", "ollama"] = "huggingface_local",
    ) -> LLMProvider:
        if (
            self._active_provider is not None
            and self._active_llm_id == model_id
            and self._active_provider_type == provider_type
        ):
            return self._active_provider

        self.unload_active_llm()
        if provider_type == "ollama":
            ollama_cfg = self.config.llm.providers.ollama
            provider: LLMProvider = OllamaProvider(
                base_url=ollama_cfg.base_url,
                model_name=model_id,
                timeout_seconds=ollama_cfg.timeout_seconds,
                keep_alive=ollama_cfg.keep_alive,
            )
        else:
            provider = HuggingFaceLocalProvider(
                model_name=model_id,
                device_preference=self.config.llm.providers.huggingface_local.device,
                local_files_only=True,
                models_dir=self.paths["models_dir"],
            )
        self._active_provider = provider
        self._active_llm_id = model_id
        self._active_provider_type = provider_type
        return provider

    def unload_active_llm(self) -> None:
        """Unload currently loaded generation model cleanly to free CUDA VRAM."""
        with self._query_lock:
            if self._active_provider is not None:
                try:
                    self._active_provider.unload()
                except Exception:
                    pass
            if self._pipeline is not None:
                self._pipeline.llm_provider = None
            self._active_provider = None
            self._active_llm_id = None
            self._active_provider_type = None
            gc.collect()
            try:
                import torch

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass

    def unload_all(self) -> None:
        """Unload LLM, embedder, and reranker completely."""
        with self._query_lock:
            self.unload_active_llm()
            if self._reranker is not None:
                try:
                    self._reranker.unload()
                except Exception:
                    pass
            if self._embedder is not None:
                try:
                    self._embedder.unload()
                except Exception:
                    pass

    def warmup_retrieval_stack(self) -> None:
        """Pre-load embedder/reranker and run one dummy query encode to eliminate cold-start JIT lag."""
        with self._query_lock:
            if self._warmed_up:
                return
            pipeline = self._ensure_retrieval_stack()
            try:
                pipeline.retriever.embedder.encode_queries(["agni"])
                pipeline.reranker.load()
            except Exception:
                pass
            self._warmed_up = True

    def start_background_warmup(self) -> None:
        """Warm retrieval models once in a background daemon thread without blocking initial UI paint."""
        with self._warmup_lock:
            if self._warmup_started or self._warmed_up:
                return
            self._warmup_started = True
        t = threading.Thread(target=self.warmup_retrieval_stack, daemon=True, name="vedaquery-warmup")
        t.start()

    def run_query(
        self,
        query: str,
        *,
        model_id: str = PREFERRED_MODEL_ID,
        provider_type: Literal["huggingface_local", "ollama"] = "huggingface_local",
        retrieval_mode: Literal["hybrid", "semantic", "bm25"] = "hybrid",
        top_k: int = 5,
        metadata_offset: int = 0,
        sequential_unload_after: bool = False,
        max_tokens: int = 160,
        custom_pipeline: VedaQueryRAGPipeline | None = None,
    ) -> ResearchQueryOutcome:
        """Execute existing VedaQueryRAGPipeline without duplicating retrieval/generation logic."""
        with self._query_lock:
            pipeline = custom_pipeline or self._ensure_retrieval_stack()
            if custom_pipeline is None:
                pipeline.llm_provider = self._select_provider(model_id, provider_type)

            candidate_n = max(8, int(top_k) * 2)
            bundle = pipeline.retrieve_and_rerank(
                query,
                mode=retrieval_mode,
                top_n_candidates=candidate_n,
                final_top_k=top_k,
                metadata_offset=metadata_offset,
                metadata_page_size=top_k,
                unload_after=False,
            )
            answer = pipeline.generate_and_verify(
                bundle,
                unload_llm_after=sequential_unload_after,
                max_tokens=max_tokens,
                temperature=0.0,
            )
            if sequential_unload_after and custom_pipeline is None:
                self._active_llm_id = self._active_llm_id  # keep metadata handle; weights unloaded cleanly

            rel_audit = evaluate_relationship_consistency(answer)

            # Fetch full immutable MantraRecord for every retrieved candidate so users can inspect all passages
            retrieved_records: dict[str, MantraRecord] = {}
            for rc in bundle.reranked:
                cid = rc.retrieved.chunk.primary_canonical_id
                if cid not in retrieved_records:
                    rec = self.corpus_repo.get_mantra(cid)
                    if rec is not None:
                        retrieved_records[cid] = rec

            return ResearchQueryOutcome(
                bundle=bundle,
                answer=answer,
                relationship_audit=rel_audit,
                retrieved_records=retrieved_records,
            )


def summarize_research_layers(record: MantraRecord) -> dict[str, Any]:
    """Reuse existing research_mode helpers cleanly for Explorer & Comparison views."""
    rv = build_research_view(record)
    griffith, wilson, additional = partition_comparative_translations(record.translations)
    return {
        "research_view": rv,
        "griffith": griffith,
        "wilson": wilson,
        "additional": additional,
        "licenses": collect_record_licenses(record),
    }


def build_sample_demo_outcome(repo: ReadOnlyCorpusRepository) -> ResearchQueryOutcome:
    """Construct a verified sample outcome for RV 1.1.1 to demonstrate full UI fidelity."""
    from vedaquery.evaluation.metrics_schema import (
        CitationCorrectnessMetrics,
        CitationExistenceMetrics,
    )
    from vedaquery.indexing.schema import CorpusChunk
    from vedaquery.rag.schema import (
        CitationVerificationReport,
        SourcePassageCitation,
        StageLatencyBreakdown,
    )
    from vedaquery.retrieval.abstention import AbstentionDecision
    from vedaquery.retrieval.hybrid import RetrievedChunk
    from vedaquery.retrieval.reranker import RerankedChunk

    rec = repo.get_mantra("RV 1.1.1")
    rv = build_research_view(rec)
    chunk = CorpusChunk(
        chunk_id="chunk_mantra_RV_1_1_1",
        strategy="mantra_atomic",
        mandala=1,
        sukta=1,
        mantra=1,
        start_mantra=1,
        end_mantra=1,
        primary_canonical_id="RV 1.1.1",
        canonical_ids=["RV 1.1.1"],
        source_reference="RV 1.1.1",
        rishi=rec.anukramani.rishi,
        devata=rec.anukramani.devata,
        chandas=rec.anukramani.chandas,
        search_text=rec.texts.original_devanagari or "agnim īḷe puróhitam",
        lexical_text="agnim ile purohitam",
        display_snippet=rec.texts.original_devanagari or "agnim īḷe puróhitam",
    )
    retrieved = RetrievedChunk(
        chunk=chunk,
        score=0.0328,
        semantic_score=0.884,
        bm25_score=14.2,
        rank=1,
        retrieval_mode="hybrid",
    )
    reranked = RerankedChunk(
        retrieved=retrieved,
        rerank_logit=1.84,
        rerank_score=0.942,
        pre_rerank_rank=1,
        post_rerank_rank=1,
    )
    from vedaquery.retrieval.metadata_router import MetadataRouteResult
    route = MetadataRouteResult(
        query="Who is invoked as purohita and hotṛ in RV 1.1.1, and what is its R̥ṣi and Chandas?",
        routing_strategy="metadata_canonical_id",
        canonical_id_matches=["RV 1.1.1"],
    )
    bundle = RetrievalAndRerankBundle(
        query="Who is invoked as purohita and hotṛ in RV 1.1.1, and what is its R̥ṣi and Chandas?",
        route=route,
        candidates=[retrieved],
        reranked=[reranked],
        abstention=AbstentionDecision(should_abstain=False, confidence=1.0, reason="", triggered_checks=[], signals={}),
        routing_ms=8.0,
        retrieval_ms=38.0,
        rerank_ms=62.0,
        abstention_ms=4.0,
        memory_telemetry={},
    )
    cv = CitationVerificationReport(
        extracted_raw_citations=["RV 1.1.1"],
        verified_citations=["RV 1.1.1"],
        unretrieved_valid_citations=[],
        nonexistent_citations=[],
        rejected_citations=[],
        unverified_quote_warnings=[],
        metadata_mismatch_warnings=[],
        existence_metrics=CitationExistenceMetrics(
            has_any_citation=True,
            cited_ids=["RV 1.1.1"],
            valid_corpus_ids=["RV 1.1.1"],
            nonexistent_ids=[],
            existence_rate=1.0,
        ),
        correctness_metrics=CitationCorrectnessMetrics(
            grounded_in_retrieved_rate=1.0,
            precision_vs_expected=1.0,
            recall_vs_expected=1.0,
            unsupported_citations=[],
        ),
        sanitized_ai_explanation=(
            "In [RV 1.1.1], Agni is explicitly invoked as the purohita (chosen family priest) "
            "and hotṛ (chief oblation-bearing invoker of the sacrifice). The mantra is composed "
            "by the R̥ṣi vaiśvāmitro madhucchandāḥ in the gāyatrī meter, praising Agni as the "
            "divine minister of sacrifice (devám ṛtvíjam) and the bestower of sacred treasures (ratnadhā́tamam)."
        ),
    )
    answer = RAGResearchAnswer(
        query="Who is invoked as purohita and hotṛ in RV 1.1.1, and what is its R̥ṣi and Chandas?",
        abstained=False,
        routing_strategy="metadata_canonical_id",
        routed_canonical_ids=["RV 1.1.1"],
        ai_explanation=cv.sanitized_ai_explanation,
        raw_ai_explanation=cv.sanitized_ai_explanation,
        cited_sources=[
            SourcePassageCitation(
                canonical_id="RV 1.1.1",
                mandala=1,
                sukta=1,
                mantra=1,
                original_devanagari=rec.texts.original_devanagari,
                original_iast=rec.texts.original_iast,
                padapatha=rec.texts.original_padapatha,
                anukramani=rec.anukramani,
                translations=rec.translations,
                commentaries=rec.commentaries,
                primary_provenance=rec.provenance,
                source_licenses=collect_record_licenses(rec),
                rerank_score=0.942,
                retrieval_score=0.0328,
                cited_by_llm=True,
                verified_against_db=True,
                grounded_in_retrieved=True,
            )
        ],
        research_views=[rv],
        citation_verification=cv,
        citation_compliance_enforced=True,
        provider_name="huggingface_local",
        model_name="unsloth/Qwen3-4B-Instruct-2507-bnb-4bit",
        latency_breakdown=StageLatencyBreakdown(
            routing_ms=8.0,
            retrieval_ms=38.0,
            rerank_ms=62.0,
            abstention_ms=4.0,
            generation_ms=245.0,
            verification_ms=16.0,
            total_ms=373.0,
        ),
        memory_telemetry={"citation_compliance": {"first_pass_cited": True}},
    )
    return ResearchQueryOutcome(
        bundle=bundle,
        answer=answer,
        relationship_audit={"relationship_consistent": True, "conflicts": []},
        retrieved_records={"RV 1.1.1": rec},
    )

