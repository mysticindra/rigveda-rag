"""Automated tests for Phase 3 grounded RAG, metadata routing, reranking, citation verification & abstention."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np  # noqa: F401 - initialize NumPy DLLs before FAISS on Windows
import pytest

import vedaquery  # noqa: F401 - ensures faiss loads before torch on Windows
from vedaquery.core.config import PROJECT_ROOT, load_config
from vedaquery.evaluation.phase3_evaluator import (
    evaluate_answer_faithfulness,
    evaluate_factual_correctness,
)
from vedaquery.evaluation.retrieval_schema import RetrievalEvalItem
from vedaquery.generation.base import (
    HuggingFaceLocalProvider,
    LLMGenerationRequest,
    LLMGenerationResult,
    LLMProvider,
)
from vedaquery.indexing.schema import CorpusChunk
from vedaquery.ingestion.sqlite_store import SQLiteCorpusStore
from vedaquery.rag.pipeline import RetrievalAndRerankBundle, VedaQueryRAGPipeline
from vedaquery.rag.research_mode import (
    build_research_view,
    partition_comparative_translations,
)
from vedaquery.rag.verifier import CitationVerifier
from vedaquery.retrieval.abstention import AbstentionThresholds, EvidenceAbstentionAssessor
from vedaquery.retrieval.hybrid import RetrievedChunk
from vedaquery.retrieval.metadata_router import MetadataQueryRouter
from vedaquery.retrieval.reranker import RerankedChunk, SequentialCrossEncoderReranker


class _ScriptedLLMProvider(LLMProvider):
    """Deterministic test double verifying model-independent LLMProvider swapping."""

    def __init__(self, scripted_text: str, model_name: str = "mock-scholar-llm") -> None:
        self.provider_name = "mock_provider"
        self.model_name = model_name
        self.scripted_text = scripted_text
        self.calls: int = 0
        self.unloaded: bool = False

    def is_available(self) -> tuple[bool, str]:
        return True, "Ready"

    def generate(self, request: LLMGenerationRequest) -> LLMGenerationResult:
        self.calls += 1
        return LLMGenerationResult(
            text=self.scripted_text,
            provider_name=self.provider_name,
            model_name=self.model_name,
            latency_ms=1.0,
            raw_usage={"prompt_tokens": 10, "completion_tokens": 12},
        )

    def unload(self) -> None:
        self.unloaded = True


class _DummyHybridRetriever:
    """Minimal retriever stand-in for deterministic unit tests of VedaQueryRAGPipeline."""

    def __init__(self, cfg) -> None:
        paths = cfg.paths.resolve(PROJECT_ROOT)
        self.index_dir = paths["indices_dir"] / "mantra_atomic"
        from vedaquery.indexing.chunk_store import ChunkSQLiteStore

        self.chunk_store = ChunkSQLiteStore(self.index_dir / "chunks.db")

        class _NoOpEmbedder:
            device_used = "cpu"
            load_seconds = 0.0

            def unload(self) -> None:
                return None

        self.embedder = _NoOpEmbedder()


@pytest.fixture(scope="module")
def corpus_paths() -> dict[str, Path]:
    cfg = load_config()
    return cfg.paths.resolve(PROJECT_ROOT)


def test_metadata_router_coordinates_entities_and_out_of_corpus(corpus_paths: dict[str, Path]) -> None:
    router = MetadataQueryRouter(corpus_paths["sqlite_db_path"], corpus_paths["kg_db_path"])

    r_canon = router.route("Explain RV 1.1.1")
    assert r_canon.routing_strategy == "canonical_lookup"
    assert r_canon.canonical_id_matches == ["RV 1.1.1"]

    r_bad = router.route("What does RV 99.1.1 teach?")
    assert r_bad.routing_strategy == "invalid_coordinate_abstain"
    assert r_bad.zero_match_on_explicit_constraint is True
    assert "RV 99.1.1" in r_bad.invalid_canonical_refs

    r_rishi = router.route("Which two Rigveda mantras are attributed to woman seer Lopamudra?")
    assert r_rishi.routing_strategy == "metadata_kg_filter"
    assert r_rishi.routed_canonical_ids == ["RV 1.179.1", "RV 1.179.2"]

    r_deity_dev = router.route("युद्धकवच (वर्म देवता) की स्तुति वाला ऋग्वेद का एकमात्र मन्त्र कौन सा है?")
    assert r_deity_dev.routing_strategy == "metadata_kg_filter"
    assert "RV 6.75.1" in r_deity_dev.routed_canonical_ids

    r_multi = router.route("Within sukta 10.191, which single mantra is composed in tristup chandas?")
    assert r_multi.routing_strategy == "metadata_kg_filter"
    assert r_multi.routed_canonical_ids == ["RV 10.191.3"]

    r_out = router.route("How does Shankara expound Advaita in his bhashya on Mandukya Upanishad?")
    assert r_out.out_of_corpus_detected is True
    assert r_out.routing_strategy == "out_of_corpus_abstain"


def test_citation_verifier_rejects_hallucinated_and_unretrieved_ids(corpus_paths: dict[str, Path]) -> None:
    store = SQLiteCorpusStore(corpus_paths["sqlite_db_path"])
    verifier = CitationVerifier(corpus_paths["sqlite_db_path"])
    rv_1_1_1 = store.get_mantra("RV 1.1.1")
    assert rv_1_1_1 is not None

    # Mix one valid retrieved ID (RV 1.1.1), one valid-but-unretrieved ID (RV 2.1.1),
    # one nonexistent ID (RV 99.1.1), and an ungrounded verbatim quote.
    llm_output = (
        'Agni is praised as purohita in [RV 1.1.1], echoed later in [RV 2.1.1] '
        'and falsely claimed in [RV 99.1.1]. '
        '"This completely fabricated quotation does not appear in any Rigveda translation."'
    )
    report = verifier.verify(
        llm_text=llm_output,
        retrieved_records=[rv_1_1_1],
        expected_references=["RV 1.1.1"],
    )

    assert report.verified_citations == ["RV 1.1.1"]
    assert report.unretrieved_valid_citations == ["RV 2.1.1"]
    assert report.nonexistent_citations == ["RV 99.1.1"]
    assert set(report.rejected_citations) == {"RV 2.1.1", "RV 99.1.1"}
    assert "[UNVERIFIED CITATION REMOVED: RV 99.1.1]" in report.sanitized_ai_explanation
    assert "[UNVERIFIED CITATION REMOVED: RV 2.1.1]" in report.sanitized_ai_explanation
    assert "[RV 1.1.1]" in report.sanitized_ai_explanation
    assert len(report.unverified_quote_warnings) == 1
    assert report.existence_metrics.existence_rate == pytest.approx(2 / 3, abs=1e-3)
    assert report.correctness_metrics.grounded_in_retrieved_rate == pytest.approx(1 / 3, abs=1e-3)


def test_abstention_ignores_high_cosine_when_other_signals_fail(corpus_paths: dict[str, Path]) -> None:
    router = MetadataQueryRouter(corpus_paths["sqlite_db_path"], corpus_paths["kg_db_path"])
    assessor = EvidenceAbstentionAssessor(AbstentionThresholds())

    # Simulate e5-small false-high cosine (0.89) on unrelated chunk with low reranker + 0 lexical overlap
    dummy_chunk = CorpusChunk(
        chunk_id="mantra_atomic:RV_1.1.1",
        strategy="mantra_atomic",
        mandala=1,
        sukta=1,
        mantra=1,
        start_mantra=1,
        end_mantra=1,
        primary_canonical_id="RV 1.1.1",
        canonical_ids=["RV 1.1.1"],
        source_reference="RV 1.1.1",
        search_text="agnim ile purohitam I laud Agni, the chosen Priest, God, minister of sacrifice.",
        lexical_text="अग्निमीळे पुरोहितं agnim ile purohitam I laud Agni, the chosen Priest.",
        display_snippet="I laud Agni, the chosen Priest, God, minister of sacrifice.",
    )
    weak_reranked = [
        RerankedChunk(
            retrieved=RetrievedChunk(
                chunk=dummy_chunk,
                score=0.011,
                semantic_score=0.89,  # misleadingly high semantic cosine!
                bm25_score=1.2,
                semantic_rank=1,
                bm25_rank=None,
                retrieval_mode="hybrid",
            ),
            rerank_logit=-3.2,
            rerank_score=0.039,
            pre_rerank_rank=1,
            post_rerank_rank=1,
        )
    ]

    route = router.route("What quantum chromodynamics equations govern gluon confinement?")
    dec = assessor.assess("What quantum chromodynamics equations govern gluon confinement?", route, weak_reranked)
    assert dec.should_abstain is True
    assert "zero_content_term_overlap" in dec.triggered_checks


def test_research_mode_comparative_translations_and_sanskrit_immutability(
    corpus_paths: dict[str, Path],
) -> None:
    store = SQLiteCorpusStore(corpus_paths["sqlite_db_path"])
    rec = store.get_mantra("RV 1.1.1")
    assert rec is not None

    rv = build_research_view(
        rec,
        ai_interpretation="Isolated AI note mentioning [RV 1.1.1].",
        ai_model_used="mock:test",
        ai_citations_verified=["RV 1.1.1"],
    )
    # Original Devanagari retains Vedic svaras (e.g. Udātta/Anudātta U+0951/U+0952) untouched
    assert rv.original_sanskrit_devanagari == rec.texts.original_devanagari
    assert rv.original_sanskrit_devanagari is not None
    assert any("\u0951" <= ch <= "\u0954" for ch in rv.original_sanskrit_devanagari)
    assert rv.original_sanskrit_iast == rec.texts.original_iast
    assert rv.padapatha == rec.texts.original_padapatha

    # Comparative translations remain strictly separated by translator and never merged
    assert rv.griffith_translation is not None
    assert "Griffith" in rv.griffith_translation.translator
    assert rv.wilson_translation is not None
    assert "Wilson" in rv.wilson_translation.translator
    assert rv.griffith_translation.text != rv.wilson_translation.text
    assert rv.ai_interpretation == "Isolated AI note mentioning [RV 1.1.1]."
    assert rv.ai_interpretation not in rv.griffith_translation.text
    assert rv.ai_interpretation not in rv.wilson_translation.text

    g, w, add = partition_comparative_translations(rec.translations)
    assert g is not None and w is not None and len(add) >= 1


def test_pipeline_model_swap_and_abstention_short_circuit(corpus_paths: dict[str, Path]) -> None:
    cfg = load_config()
    dummy_ret = _DummyHybridRetriever(cfg)
    mock_llm = _ScriptedLLMProvider("Grounded answer citing [RV 1.1.1] and fake [RV 88.88.88].")
    reranker = SequentialCrossEncoderReranker(models_dir=corpus_paths["models_dir"])

    pipeline = VedaQueryRAGPipeline(
        config=cfg,
        retriever=dummy_ret,  # type: ignore[arg-type]
        reranker=reranker,
        llm_provider=mock_llm,
    )

    # 1. Verify out-of-corpus query short-circuits LLM generation completely
    ab_route = pipeline.metadata_router.route("Teachings of Bhagavad Gita on Arjuna")
    ab_dec = pipeline.abstention_assessor.assess("Teachings of Bhagavad Gita on Arjuna", ab_route, [])
    ab_ans = pipeline.generate_and_verify(
        RetrievalAndRerankBundle(
            query="Teachings of Bhagavad Gita on Arjuna",
            route=ab_route,
            candidates=[],
            reranked=[],
            abstention=ab_dec,
            routing_ms=1.0,
            retrieval_ms=0.0,
            rerank_ms=0.0,
            abstention_ms=0.5,
            memory_telemetry={},
        )
    )
    assert ab_ans.abstained is True
    assert mock_llm.calls == 0
    assert ab_ans.cited_sources == []

    # 2. Verify model-independent generation + citation sanitization on valid passage
    chunks = pipeline._fetch_chunks_by_canonical_ids(["RV 1.1.1"], limit=1)
    assert len(chunks) == 1
    rr = [RerankedChunk(retrieved=chunks[0], rerank_logit=3.5, rerank_score=0.97, pre_rerank_rank=1, post_rerank_rank=1)]
    ok_route = pipeline.metadata_router.route("Explain RV 1.1.1")
    ok_dec = pipeline.abstention_assessor.assess("Explain RV 1.1.1", ok_route, rr)
    ok_ans = pipeline.generate_and_verify(
        RetrievalAndRerankBundle(
            query="Explain RV 1.1.1",
            route=ok_route,
            candidates=chunks,
            reranked=rr,
            abstention=ok_dec,
            routing_ms=1.0,
            retrieval_ms=1.0,
            rerank_ms=1.0,
            abstention_ms=0.5,
            memory_telemetry={},
        ),
        unload_llm_after=True,
        expected_references=["RV 1.1.1"],
    )
    assert mock_llm.calls == 1
    assert mock_llm.unloaded is True
    assert ok_ans.abstained is False
    assert ok_ans.provider_name == "mock_provider"
    assert ok_ans.citation_verification.verified_citations == ["RV 1.1.1"]
    assert ok_ans.citation_verification.rejected_citations == ["RV 88.88.88"]
    assert [s.canonical_id for s in ok_ans.cited_sources] == ["RV 1.1.1"]
    assert len(ok_ans.research_views) == 1

    # Check deterministic 4D evaluation helpers on this answer
    eval_item = RetrievalEvalItem(
        query_id="unit_1",
        split="dev",
        language="english",
        category="specific_mantra",
        query="Explain RV 1.1.1",
        expected_references=["RV 1.1.1"],
        should_abstain=False,
        verification={
            "verification_method": "corpus_db_verified",
            "evidence_summary": "Verified RV 1.1.1 in SQLite.",
            "attribution_summary": "VedaWeb TEI + Griffith (PD).",
        },
    )
    faith = evaluate_answer_faithfulness(ok_ans)
    fact = evaluate_factual_correctness(eval_item, ok_ans)
    assert faith.faithfulness_score < 1.0  # penalized because RV 88.88.88 was rejected
    assert fact.abstention_correct is True


def test_cross_encoder_reranker_ranks_relevant_passage_higher(corpus_paths: dict[str, Path]) -> None:
    reranker = SequentialCrossEncoderReranker(
        device_preference="cpu",
        models_dir=corpus_paths["models_dir"],
        allow_download=False,
    )
    scores = reranker.score_pairs(
        [
            (
                "Which Rigveda mantra invokes Agni as purohita and hotar?",
                "RV 1.1.1 | Devata: agnih | I laud Agni, the chosen Priest, God, minister of sacrifice, the hotar.",
            ),
            (
                "Which Rigveda mantra invokes Agni as purohita and hotar?",
                "RV 10.34.13 | Play not with dice: no, cultivate thy corn-land. Enjoy the gain.",
            ),
        ]
    )
    reranker.unload()
    assert len(scores) == 2
    assert scores[0] > scores[1]


def test_hf_local_provider_availability_offline() -> None:
    cfg = load_config()
    hf = HuggingFaceLocalProvider(
        model_name=cfg.llm.providers.huggingface_local.model_name,
        local_files_only=True,
    )
    ok, msg = hf.is_available()
    assert ok is True, msg


def test_phase3_report_and_protected_checksums_if_present(corpus_paths: dict[str, Path]) -> None:
    report_path = corpus_paths["reports_dir"] / "phase3_rag_report.json"
    if not report_path.exists():
        pytest.skip("Phase 3 benchmark report not generated yet.")
    payload = json.loads(report_path.read_text(encoding="utf-8"))
    assert payload["integrity_verified"] is True
    assert payload["protected_sha256_before"] == payload["protected_sha256_after"]
    assert payload["splits"]["dev"]["total_queries"] == 32
    assert payload["splits"]["test"]["total_queries"] == 32
    assert payload["overall"]["generation_4d"]["total_rejected_citations"] >= 0
