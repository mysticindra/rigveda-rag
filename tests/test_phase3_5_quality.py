"""Automated Phase 3.5 tests: citation compliance, multi-entity abstention, Chandas longest-match, pagination, 4-bit loader & relationship audit."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np  # noqa: F401 - initialize NumPy DLLs before FAISS on Windows
import pytest

import vedaquery  # noqa: F401 - ensures faiss loads before torch on Windows
from vedaquery.core.config import PROJECT_ROOT, load_config
from vedaquery.evaluation.phase3_evaluator import (
    evaluate_relationship_consistency,
    summarize_phase3_records,
    build_query_eval_record,
)
from vedaquery.evaluation.retrieval_schema import RetrievalEvalItem
from vedaquery.generation.base import (
    HuggingFaceLocalProvider,
    LLMGenerationRequest,
    LLMGenerationResult,
    LLMProvider,
    _detect_bnb_4bit,
)
from vedaquery.indexing.chunk_store import ChunkSQLiteStore
from vedaquery.indexing.schema import CorpusChunk
from vedaquery.rag.pipeline import VedaQueryRAGPipeline
from vedaquery.rag.verifier import _extract_quoted_spans, extract_citations_with_spans
from vedaquery.retrieval.abstention import AbstentionThresholds, EvidenceAbstentionAssessor
from vedaquery.retrieval.hybrid import RetrievedChunk
from vedaquery.retrieval.metadata_router import MetadataQueryRouter
from vedaquery.retrieval.reranker import RerankedChunk, SequentialCrossEncoderReranker


class _TwoStepLLMProvider(LLMProvider):
    """Test double simulating first-pass citation omission followed by compliant retry."""

    def __init__(self, responses: list[str], model_name: str = "mock-two-step") -> None:
        self.provider_name = "mock_provider"
        self.model_name = model_name
        self._responses = list(responses)
        self.calls: int = 0
        self.requests: list[LLMGenerationRequest] = []

    def is_available(self) -> tuple[bool, str]:
        return True, "Ready"

    def generate(self, request: LLMGenerationRequest) -> LLMGenerationResult:
        self.requests.append(request)
        idx = min(self.calls, len(self._responses) - 1)
        self.calls += 1
        return LLMGenerationResult(
            text=self._responses[idx],
            provider_name=self.provider_name,
            model_name=self.model_name,
            latency_ms=1.0,
            raw_usage={"prompt_tokens": 20, "completion_tokens": 15},
        )


class _FastStubHybridRetriever:
    """Zero-model stub retriever for testing pagination & metadata routing deterministically."""

    def __init__(self, cfg) -> None:
        paths = cfg.paths.resolve(PROJECT_ROOT)
        self.index_dir = paths["indices_dir"] / "mantra_atomic"
        self.chunk_store = ChunkSQLiteStore(self.index_dir / "chunks.db")

        class _NoOpEmbedder:
            device_used = "cpu"
            load_seconds = 0.0

            def unload(self) -> None:
                return None

        self.embedder = _NoOpEmbedder()

    def retrieve(self, query: str, **kwargs):
        return SimpleNamespace(results=[])


class _FixedReranker(SequentialCrossEncoderReranker):
    """Fast deterministic reranker stand-in without loading transformer weights."""

    def __init__(self, models_dir: Path) -> None:
        super().__init__(device_preference="cpu", models_dir=models_dir, allow_download=False)

    def rerank(self, query: str, candidates, top_k=None):
        ranked = [
            RerankedChunk(
                retrieved=cand,
                rerank_logit=1.5 - 0.01 * i,
                rerank_score=round(max(0.1, 0.85 - 0.01 * i), 4),
                pre_rerank_rank=i + 1,
                post_rerank_rank=i + 1,
            )
            for i, cand in enumerate(candidates)
        ]
        if top_k is not None:
            ranked = ranked[:top_k]
        return SimpleNamespace(
            results=ranked,
            device_used="cpu",
            load_seconds=0.0,
            rerank_latency_ms=0.5,
            peak_ram_mb=100.0,
            peak_vram_mb=None,
        )


@pytest.fixture(scope="module")
def corpus_paths() -> dict[str, Path]:
    cfg = load_config()
    return cfg.paths.resolve(PROJECT_ROOT)


def test_longest_match_chandas_mahabrhati_vs_brhati(corpus_paths: dict[str, Path]) -> None:
    router = MetadataQueryRouter(corpus_paths["sqlite_db_path"], corpus_paths["kg_db_path"])

    r_maha = router.route("Which Rigveda mantras are composed in Mahabṛhatī chandas?")
    assert r_maha.routing_strategy == "metadata_kg_filter"
    maha_labels = [m.label.lower() for m in r_maha.matched_chandas]
    assert any("mahābṛhatī" in lbl for lbl in maha_labels)
    assert not any(lbl == "bṛhatī" for lbl in maha_labels)
    assert r_maha.total_matched_count == len(r_maha.routed_canonical_ids) >= 1

    r_brh = router.route("Find mantras composed in Bṛhatī meter")
    assert r_brh.routing_strategy == "metadata_kg_filter"
    brh_labels = [m.label.lower() for m in r_brh.matched_chandas]
    assert any(lbl == "bṛhatī" for lbl in brh_labels)
    assert not any("mahābṛhatī" in lbl for lbl in brh_labels)


def test_multi_entity_single_keyword_abstention(corpus_paths: dict[str, Path]) -> None:
    router = MetadataQueryRouter(corpus_paths["sqlite_db_path"], corpus_paths["kg_db_path"])
    assessor = EvidenceAbstentionAssessor(AbstentionThresholds())

    indra_chunk = CorpusChunk(
        chunk_id="mantra_atomic:RV_1.32.1",
        strategy="mantra_atomic",
        mandala=1,
        sukta=32,
        mantra=1,
        start_mantra=1,
        end_mantra=1,
        primary_canonical_id="RV 1.32.1",
        canonical_ids=["RV 1.32.1"],
        source_reference="RV 1.32.1",
        devata=["indraḥ"],
        rishi=["hiraṇyastūpaḥ āṅgirasaḥ"],
        chandas="triṣṭup",
        search_text="indrasya nu viryani pravocam I declare the manly deeds of Indra.",
        lexical_text="indrasya nu viryani I declare the manly deeds of Indra.",
        display_snippet="I declare the manly deeds of Indra.",
    )
    high_rr = [
        RerankedChunk(
            retrieved=RetrievedChunk(
                chunk=indra_chunk,
                score=0.02,
                semantic_score=0.84,
                bm25_score=5.5,
                semantic_rank=1,
                bm25_rank=1,
                retrieval_mode="hybrid",
            ),
            rerank_logit=1.1,
            rerank_score=0.75,  # High single-keyword rerank score!
            pre_rerank_rank=1,
            post_rerank_rank=1,
        )
    ]

    q = "How did Alexander the Great and Aristotle debate Indra about democracy?"
    route = router.route(q)
    dec = assessor.assess(q, route, high_rr)
    assert dec.should_abstain is True
    assert "single_keyword_multi_entity_overlap" in dec.triggered_checks


def test_high_cardinality_metadata_pagination_and_count_reporting(
    corpus_paths: dict[str, Path],
) -> None:
    cfg = load_config()
    stub_ret = _FastStubHybridRetriever(cfg)
    stub_rr = _FixedReranker(corpus_paths["models_dir"])
    llm = _TwoStepLLMProvider(["Gāyatrī meter appears in these corpus passages [RV 1.1.1], [RV 1.1.2]."])
    pipe = VedaQueryRAGPipeline(cfg, stub_ret, reranker=stub_rr, llm_provider=llm)  # type: ignore[arg-type]

    ans_p1 = pipe.query(
        "Which Rigveda mantras use Gayatri chandas?",
        metadata_offset=0,
        metadata_page_size=4,
    )
    ans_p2 = pipe.query(
        "Which Rigveda mantras use Gayatri chandas?",
        metadata_offset=4,
        metadata_page_size=4,
    )
    assert ans_p1.metadata_pagination is not None
    assert ans_p2.metadata_pagination is not None
    assert ans_p1.metadata_pagination.total_matched_count > 100
    assert ans_p1.metadata_pagination.returned_count == 4
    assert ans_p1.metadata_pagination.has_more is True
    assert ans_p2.metadata_pagination.offset == 4
    assert str(ans_p1.metadata_pagination.total_matched_count) in ans_p1.ai_explanation


def test_citation_compliance_retry_and_non_forging_guardrail(
    corpus_paths: dict[str, Path],
) -> None:
    cfg = load_config()
    stub_ret = _FastStubHybridRetriever(cfg)
    stub_rr = _FixedReranker(corpus_paths["models_dir"])

    # Case A: First pass omits [RV 1.1.1], retry emits it properly
    llm_retry = _TwoStepLLMProvider(
        [
            "Agni is praised as the household priest and invoker at sacrifice.",
            "Agni is praised as purohita and hotṛ in [RV 1.1.1].",
        ]
    )
    pipe_a = VedaQueryRAGPipeline(cfg, stub_ret, reranker=stub_rr, llm_provider=llm_retry)  # type: ignore[arg-type]
    ans_a = pipe_a.query("Explain RV 1.1.1")
    assert llm_retry.calls == 2
    assert ans_a.citation_compliance_enforced is True
    assert ans_a.citation_verification.verified_citations == ["RV 1.1.1"]
    assert ans_a.memory_telemetry["citation_compliance"]["first_pass_cited"] is False
    assert ans_a.memory_telemetry["citation_compliance"]["post_retry_cited"] is True

    # Case B: Both passes omit [RV 1.1.1] -> verifier metrics NOT forged, display adds notice
    llm_stubborn = _TwoStepLLMProvider(
        [
            "Agni is invoked as the minister of sacrifice.",
            "Agni is invoked as the chosen priest of sacrifice.",
        ]
    )
    pipe_b = VedaQueryRAGPipeline(cfg, stub_ret, reranker=stub_rr, llm_provider=llm_stubborn)  # type: ignore[arg-type]
    ans_b = pipe_b.query("Explain RV 1.1.1")
    assert ans_b.citation_verification.verified_citations == []
    assert ans_b.memory_telemetry["citation_compliance"]["guardrail_fallback_applied"] is True
    assert "[Citation Compliance Notice:" in ans_b.ai_explanation

    # Case C: Prose Mandala/Sukta/Mantra format is extracted and verified cleanly
    spans = extract_citations_with_spans(
        "See Mandala 1, Sukta 1, Mantra 1 and invalid Mandala 99, Sukta 1, Mantra 1."
    )
    assert [cid for _, cid in spans] == ["RV 1.1.1", "RV 99.1.1"]

    # Case D: Multiple double-quoted spans on one line do not merge across quotes
    multi_quote_line = (
        'It states: "What God shall we adore with our oblation?" [RV 10.121.1] '
        'and calls him "Ka" before saying "To what God shall we offer?" [RV 10.121.2].'
    )
    assert _extract_quoted_spans(multi_quote_line) == [
        "What God shall we adore with our oblation?",
        "To what God shall we offer?",
    ]


def test_anukramani_relationship_consistency_audit(corpus_paths: dict[str, Path]) -> None:
    cfg = load_config()
    stub_ret = _FastStubHybridRetriever(cfg)
    stub_rr = _FixedReranker(corpus_paths["models_dir"])

    # Contradict RV 1.1.1 Anukramani: claim Tristup instead of Gayatri, and Rudra as Devata
    bad_llm = _TwoStepLLMProvider(
        ["[RV 1.1.1] is composed in tristubh chandas and its devata is Rudra."]
    )
    pipe = VedaQueryRAGPipeline(cfg, stub_ret, reranker=stub_rr, llm_provider=bad_llm)  # type: ignore[arg-type]
    ans = pipe.query("Explain RV 1.1.1")
    audit = evaluate_relationship_consistency(ans)
    assert audit["relationship_consistent"] is False
    assert len(audit["conflicts"]) >= 2

    ev_item = RetrievalEvalItem(
        query_id="rel_check",
        split="dev",
        language="english",
        category="specific_mantra",
        query="Explain RV 1.1.1",
        expected_references=["RV 1.1.1"],
        should_abstain=False,
        verification={
            "verification_method": "corpus_db_verified",
            "evidence_summary": "Verified RV 1.1.1.",
            "attribution_summary": "VedaWeb TEI.",
        },
    )
    rec = build_query_eval_record(ev_item, ans, ["RV 1.1.1"], ["RV 1.1.1"])
    assert rec.relationship_consistent is False
    summary = summarize_phase3_records([rec])
    assert summary["generation_4d"]["relationship_consistent_rate"] == 0.0
    assert "do NOT establish human-level" in summary["generation_4d"]["evaluation_caveat"]


def test_bnb_4bit_detection_and_local_snapshot_if_cached(corpus_paths: dict[str, Path]) -> None:
    assert _detect_bnb_4bit(SimpleNamespace(quantization_config={"quant_method": "bitsandbytes"})) is True
    assert _detect_bnb_4bit(SimpleNamespace(quantization_config=SimpleNamespace(load_in_4bit=True))) is True
    assert _detect_bnb_4bit(SimpleNamespace(quantization_config=None)) is False

    qwen3_dir = corpus_paths["models_dir"] / "unsloth--Qwen3-4B-Instruct-2507-bnb-4bit"
    if not (qwen3_dir / "model.safetensors").exists():
        pytest.skip("Qwen3-4B 4-bit weights not finished downloading yet.")
    hf3 = HuggingFaceLocalProvider(
        model_name="unsloth/Qwen3-4B-Instruct-2507-bnb-4bit",
        local_files_only=True,
        models_dir=corpus_paths["models_dir"],
    )
    ok, msg = hf3.is_available()
    assert ok is True, msg


def test_phase3_5_comparative_report_and_integrity_if_present(
    corpus_paths: dict[str, Path],
) -> None:
    rep_path = corpus_paths["reports_dir"] / "phase3_5_comparative_report.json"
    if not rep_path.exists():
        pytest.skip("Phase 3.5 comparative report not generated yet.")
    data = json.loads(rep_path.read_text(encoding="utf-8"))
    assert data["integrity_verified"] is True
    assert data["protected_sha256_before"] == data["protected_sha256_after"]
    for m in ("Qwen/Qwen2-1.5B-Instruct", "unsloth/Qwen3-4B-Instruct-2507-bnb-4bit"):
        assert data["models"][m]["splits"]["dev"]["total_queries"] == 32
        assert data["models"][m]["splits"]["test"]["total_queries"] == 32
    assert data["edge_case_regression"]["mahabrhati_vs_brhati"]["passed"] is True
    assert data["edge_case_regression"]["multi_entity_abstention_probes"]["all_abstained"] is True
    assert data["edge_case_regression"]["high_cardinality_pagination"]["disjoint_pages"] is True
