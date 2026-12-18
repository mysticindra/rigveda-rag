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
from vedaquery.kg.store import KnowledgeGraphStore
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
from vedaquery.sanskrit.normalizer import fold_iast_to_ascii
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
    """Strictly read-only SQLite accessor over vedaquery.db & vedaquery_kg.db."""

    def __init__(self, cfg: VedaQueryConfig | None = None) -> None:
        self.config = cfg or load_config()
        self.paths = self.config.paths.resolve()
        self.db_path = Path(self.paths["sqlite_db_path"])
        self.kg_db_path = Path(self.paths["kg_db_path"])
        self.kg_store = KnowledgeGraphStore(self.kg_db_path)

    def _ro_conn(self):
        return open_readonly_sqlite(self.db_path)

    def _ro_kg_conn(self):
        return open_readonly_sqlite(self.kg_db_path)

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

    def list_mandalas(self) -> list[dict[str, int]]:
        with self._ro_conn() as conn:
            rows = conn.execute(
                """
                SELECT mandala, COUNT(DISTINCT sukta) AS sukta_count, COUNT(*) AS mantra_count
                FROM mantras
                WHERE corpus_id = 'rigveda'
                GROUP BY mandala
                ORDER BY mandala
                """
            ).fetchall()
        return [
            {
                "mandala": int(r["mandala"]),
                "sukta_count": int(r["sukta_count"]),
                "mantra_count": int(r["mantra_count"]),
            }
            for r in rows
        ]

    def list_suktas(self, mandala: int) -> list[dict[str, Any]]:
        with self._ro_conn() as conn:
            rows = conn.execute(
                """
                SELECT sukta, COUNT(*) AS mantra_count,
                       MIN(rishi_json) AS sample_rishi,
                       MIN(devata_json) AS sample_devata,
                       MIN(chandas) AS sample_chandas
                FROM mantras
                WHERE corpus_id = 'rigveda' AND mandala = ?
                GROUP BY sukta
                ORDER BY sukta
                """,
                (mandala,),
            ).fetchall()
        out: list[dict[str, Any]] = []
        for r in rows:
            rishis = json.loads(r["sample_rishi"]) if r["sample_rishi"] else []
            devatas = json.loads(r["sample_devata"]) if r["sample_devata"] else []
            out.append(
                {
                    "sukta": int(r["sukta"]),
                    "mantra_count": int(r["mantra_count"]),
                    "rishi_preview": ", ".join(rishis[:2]) or "—",
                    "devata_preview": ", ".join(devatas[:2]) or "—",
                    "chandas_preview": r["sample_chandas"] or "—",
                }
            )
        return out

    def list_sukta_mantras(self, mandala: int, sukta: int) -> list[dict[str, Any]]:
        with self._ro_conn() as conn:
            rows = conn.execute(
                """
                SELECT m.canonical_id, m.mantra, m.original_devanagari, m.original_iast, m.chandas,
                       EXISTS(SELECT 1 FROM translations t WHERE t.canonical_id = m.canonical_id AND lower(t.translator) LIKE '%griffith%') AS has_griffith,
                       EXISTS(SELECT 1 FROM translations t WHERE t.canonical_id = m.canonical_id AND lower(t.translator) LIKE '%wilson%') AS has_wilson
                FROM mantras m
                WHERE m.corpus_id = 'rigveda' AND m.mandala = ? AND m.sukta = ?
                ORDER BY m.mantra
                """,
                (mandala, sukta),
            ).fetchall()
        return [
            {
                "canonical_id": r["canonical_id"],
                "mantra": int(r["mantra"]),
                "original_devanagari": r["original_devanagari"] or "",
                "original_iast": r["original_iast"] or "",
                "chandas": r["chandas"] or "—",
                "has_griffith": bool(r["has_griffith"]),
                "has_wilson": bool(r["has_wilson"]),
            }
            for r in rows
        ]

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

    def search_mantras(
        self, query_text: str, *, wilson_filter: Literal["all", "with_wilson", "missing_wilson"] = "all", limit: int = 30
    ) -> list[dict[str, Any]]:
        """Read-only substring search over canonical_id, Devanagari, IAST, ASCII-folded text, or translators."""
        q = (query_text or "").strip()
        q_ascii = fold_iast_to_ascii(q) if q else ""

        where_clauses = ["m.corpus_id = 'rigveda'"]
        params: list[Any] = []
        if wilson_filter == "with_wilson":
            where_clauses.append(
                "EXISTS(SELECT 1 FROM translations tw WHERE tw.canonical_id = m.canonical_id AND lower(tw.translator) LIKE '%wilson%')"
            )
        elif wilson_filter == "missing_wilson":
            where_clauses.append(
                "NOT EXISTS(SELECT 1 FROM translations tw WHERE tw.canonical_id = m.canonical_id AND lower(tw.translator) LIKE '%wilson%')"
            )

        if q:
            like_q = f"%{q}%"
            like_ascii = f"%{q_ascii}%"
            where_clauses.append(
                """(
                    upper(m.canonical_id) LIKE upper(?)
                    OR m.original_devanagari LIKE ?
                    OR m.search_normalized_devanagari LIKE ?
                    OR m.ascii_folded LIKE ?
                    OR EXISTS(SELECT 1 FROM translations t WHERE t.canonical_id = m.canonical_id AND t.text LIKE ?)
                )"""
            )
            params.extend([like_q, like_q, like_q, like_ascii, like_q])

        sql = f"""
            SELECT m.canonical_id, m.mandala, m.sukta, m.mantra, m.original_devanagari, m.chandas,
                   EXISTS(SELECT 1 FROM translations tg WHERE tg.canonical_id = m.canonical_id AND lower(tg.translator) LIKE '%griffith%') AS has_griffith,
                   EXISTS(SELECT 1 FROM translations tw WHERE tw.canonical_id = m.canonical_id AND lower(tw.translator) LIKE '%wilson%') AS has_wilson
            FROM mantras m
            WHERE {' AND '.join(where_clauses)}
            ORDER BY m.mandala, m.sukta, m.mantra
            LIMIT ?
        """
        params.append(int(limit))
        with self._ro_conn() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [dict(r) for r in rows]

    def get_kg_stats_and_sources(self) -> dict[str, Any]:
        stats = self.kg_store.get_stats()
        with self._ro_kg_conn() as conn:
            srcs = [dict(r) for r in conn.execute("SELECT * FROM kg_sources ORDER BY source_id").fetchall()]
            rel_counts = {
                r["rel_type"]: int(r["cnt"])
                for r in conn.execute("SELECT rel_type, COUNT(*) AS cnt FROM kg_edges GROUP BY rel_type").fetchall()
            }
        return {
            "stats": stats.model_dump(),
            "sources": srcs,
            "edges_by_type": rel_counts,
        }

    def list_kg_entities(
        self,
        entity_type: Literal["Rishi", "Devata", "Chandas", "Sukta", "Mantra", "Lemma"],
        filter_text: str = "",
        limit: int = 80,
    ) -> list[dict[str, Any]]:
        q = (filter_text or "").strip().lower()
        q_ascii = fold_iast_to_ascii(q) if q else ""
        with self._ro_kg_conn() as conn:
            if q:
                rows = conn.execute(
                    """
                    SELECT n.node_id, n.node_type, n.label, n.provenance_id, n.license_name,
                           (SELECT COUNT(*) FROM kg_edges e WHERE e.src_id = n.node_id OR e.dst_id = n.node_id) AS degree
                    FROM kg_nodes n
                    WHERE n.node_type = ? AND (lower(n.label) LIKE ? OR n.search_key LIKE ?)
                    ORDER BY degree DESC, n.label
                    LIMIT ?
                    """,
                    (entity_type, f"%{q}%", f"%{q_ascii}%", int(limit)),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT n.node_id, n.node_type, n.label, n.provenance_id, n.license_name,
                           (SELECT COUNT(*) FROM kg_edges e WHERE e.src_id = n.node_id OR e.dst_id = n.node_id) AS degree
                    FROM kg_nodes n
                    WHERE n.node_type = ?
                    ORDER BY degree DESC, n.label
                    LIMIT ?
                    """,
                    (entity_type, int(limit)),
                ).fetchall()
        return [dict(r) for r in rows]

    def get_kg_subgraph(
        self, node_id: str, max_neighbors: int = 40, include_lemmas: bool = False
    ) -> dict[str, Any]:
        """Extract strictly verified incident KG nodes and edges around any selected node."""
        with self._ro_kg_conn() as conn:
            center_row = conn.execute(
                "SELECT * FROM kg_nodes WHERE node_id = ?", (node_id,)
            ).fetchone()
            if not center_row:
                return {"center": None, "nodes": [], "edges": [], "total_incident_edges": 0}

            lemma_clause = "" if include_lemmas else "AND e.rel_type != 'ATTESTS_LEMMA'"
            total_incident = conn.execute(
                f"""
                SELECT COUNT(*) FROM kg_edges e
                WHERE (e.src_id = ? OR e.dst_id = ?) {lemma_clause}
                """,
                (node_id, node_id),
            ).fetchone()[0]

            edge_rows = conn.execute(
                f"""
                SELECT e.src_id, e.dst_id, e.rel_type, e.provenance_id, e.license_name, e.attributes_json
                FROM kg_edges e
                WHERE (e.src_id = ? OR e.dst_id = ?) {lemma_clause}
                ORDER BY e.rel_type, e.src_id, e.dst_id
                LIMIT ?
                """,
                (node_id, node_id, int(max_neighbors)),
            ).fetchall()

            node_ids = {node_id}
            edges = []
            for er in edge_rows:
                node_ids.add(er["src_id"])
                node_ids.add(er["dst_id"])
                edges.append(
                    {
                        "src_id": er["src_id"],
                        "dst_id": er["dst_id"],
                        "rel_type": er["rel_type"],
                        "provenance_id": er["provenance_id"],
                        "license_name": er["license_name"],
                        "attributes": json.loads(er["attributes_json"]),
                    }
                )

            placeholders = ",".join("?" for _ in node_ids)
            node_rows = conn.execute(
                f"SELECT * FROM kg_nodes WHERE node_id IN ({placeholders})",
                list(node_ids),
            ).fetchall()

            nodes = [
                {
                    "node_id": nr["node_id"],
                    "node_type": nr["node_type"],
                    "label": nr["label"],
                    "provenance_id": nr["provenance_id"],
                    "license_name": nr["license_name"],
                    "attributes": json.loads(nr["attributes_json"]),
                    "is_center": nr["node_id"] == node_id,
                }
                for nr in node_rows
            ]

        return {
            "center": {
                "node_id": center_row["node_id"],
                "node_type": center_row["node_type"],
                "label": center_row["label"],
                "provenance_id": center_row["provenance_id"],
                "license_name": center_row["license_name"],
                "attributes": json.loads(center_row["attributes_json"]),
            },
            "nodes": nodes,
            "edges": edges,
            "total_incident_edges": int(total_incident),
            "truncated": int(total_incident) > len(edges),
            "strict_metadata_only": True,
            "inferred_relationships_present": False,
        }


def load_evaluation_reports(reports_dir: Path | str | None = None) -> dict[str, Any]:
    """Load persisted JSON reports directly from disk without fabrication or recomputation."""
    cfg = load_config()
    rdir = Path(reports_dir) if reports_dir is not None else cfg.paths.resolve()["reports_dir"]
    files = {
        "phase1": rdir / "phase1_ingestion_report.json",
        "phase2": rdir / "phase2_indexing_report.json",
        "stage2_5": rdir / "retrieval_eval_report.json",
        "phase3": rdir / "phase3_rag_report.json",
        "phase3_5": rdir / "phase3_5_comparative_report.json",
    }
    loaded: dict[str, Any] = {}
    for key, path in files.items():
        if path.exists():
            loaded[key] = json.loads(path.read_text(encoding="utf-8"))
        else:
            loaded[key] = None
    return loaded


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

