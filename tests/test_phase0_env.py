"""Phase 0 verification tests for environment isolation, schemas, and abstractions."""

from __future__ import annotations

import importlib
import sys

import pytest
from pydantic import ValidationError

from vedaquery.core.config import load_config
from vedaquery.core.schema import (
    AnukramaniMetadata,
    MantraRecord,
    MantraTextVariants,
    MorphToken,
    ProvenanceRecord,
    ResearchView,
    TranslationEntry,
)
from vedaquery.evaluation.metrics_schema import (
    AnswerFaithfulnessMetrics,
    CitationCorrectnessMetrics,
    CitationExistenceMetrics,
    EvalDatasetItem,
    FactualCorrectnessMetrics,
    SingleQueryEvaluationReport,
)
from vedaquery.generation.base import (
    HuggingFaceLocalProvider,
    LLMGenerationRequest,
    LLMGenerationResult,
    LLMProvider,
    OllamaProvider,
)
from vedaquery.utils.hardware import check_model_feasibility, inspect_hardware, select_compute_device


def test_running_in_isolated_python314_venv() -> None:
    assert sys.prefix != sys.base_prefix, "Tests must execute inside the isolated .venv."
    assert sys.version_info[:2] == (3, 14)


def test_core_dependencies_importable() -> None:
    import vedaquery  # noqa: F401 - initializes Windows OpenMP compatibility guard

    required = [
        "faiss",
        "torch",
        "transformers",
        "sentence_transformers",
        "rank_bm25",
        "streamlit",
        "plotly",
        "lxml",
        "indic_transliteration",
        "pymupdf",
        "fastapi",
        "networkx",
        "pandas",
        "pydantic",
        "yaml",
        "psutil",
    ]
    for name in required:
        assert importlib.import_module(name) is not None


def test_config_loads_with_baseline_and_sequential_embeddings() -> None:
    cfg = load_config()
    assert cfg.project.name == "VedaQuery"
    assert cfg.embeddings.baseline_model == "intfloat/multilingual-e5-small"
    candidate_names = [c.name for c in cfg.embeddings.sequential_lab_candidates]
    assert "intfloat/multilingual-e5-small" in candidate_names
    assert "Qwen/Qwen3-Embedding-0.6B" in candidate_names
    assert "BAAI/bge-m3" in candidate_names
    assert cfg.llm.primary_provider == "ollama"
    assert cfg.llm.providers.ollama.model_name == "qwen3:4b"
    assert cfg.llm.fallback_provider == "huggingface_local"
    assert cfg.llm.providers.huggingface_local.model_name == "Qwen/Qwen2-1.5B-Instruct"


def test_hardware_inspection_and_cpu_fallback() -> None:
    snap = inspect_hardware()
    assert snap.ram_total_gb > 0
    assert snap.disk_free_gb > 0
    assert select_compute_device("cpu", required_ram_gb=0.1) == "cpu"
    assert select_compute_device("auto", required_vram_gb=0.1, required_ram_gb=0.1) in {"cuda", "cpu"}
    feasible, reason, dev = check_model_feasibility(approx_ram_gb=0.5, approx_vram_gb=0.5)
    assert isinstance(feasible, bool)
    assert reason
    assert dev in {"cuda", "cpu"}


def test_original_sanskrit_text_is_immutable() -> None:
    accented_dev = "अ॒ग्निमी॑ळे पु॒रोहि॑तं य॒ज्ञस्य॑ दे॒वमृ॒त्विज॑म्।"
    accented_iast = "agním īḷe puróhitaṃ yajñásya devám ṛtvíjam"
    variants = MantraTextVariants(
        original_devanagari=accented_dev,
        original_iast=accented_iast,
        original_padapatha="अ॒ग्निम् । ई॒ळे॒ । पु॒रःऽहि॑तम् । य॒ज्ञस्य॑ । दे॒वम् । ऋ॒त्विज॑म् ।",
        search_normalized_devanagari="अग्निमीळे पुरोहितं यज्ञस्य देवमृत्विजम्",
        search_normalized_iast="agnim ile purohitam yajnasya devam rtvijam",
        ascii_folded="agnim ile purohitam yajnasya devam rtvijam",
    )
    with pytest.raises(ValidationError):
        variants.original_devanagari = "mutated"  # type: ignore[misc]
    assert variants.original_devanagari == accented_dev
    assert variants.original_iast == accented_iast
    assert variants.search_normalized_iast != variants.original_iast


def test_research_mode_and_provenance_schema() -> None:
    prov = ProvenanceRecord(
        source_id="vedaweb_rv",
        source_name="VedaWeb Project",
        edition="Shakala Samhita (van Nooten & Holland / Lubotsky)",
        translator_or_editor="Ralph T.H. Griffith",
        license_name="CC BY-NC-SA 4.0",
        attribution_text="Cologne C-SALT VedaWeb Project",
    )
    griffith = TranslationEntry(
        translator="Ralph T.H. Griffith",
        language="en",
        tradition="19th-century philological",
        text="I laud Agni, the chosen Priest...",
        provenance=prov,
    )
    record = MantraRecord(
        canonical_id="RV 1.1.1",
        mandala=1,
        sukta=1,
        mantra=1,
        texts=MantraTextVariants(original_devanagari="अ॒ग्निमी॑ळे", original_iast="agním īḷe"),
        anukramani=AnukramaniMetadata(rishi=["Madhucchandas Vaiśvāmitra"], devata=["Agni"], chandas="Gāyatrī"),
        morphology=[MorphToken(position=1, surface_form="agnim", lemma="agni", upos="NOUN", provenance_id="dcs")],
        translations=[griffith],
        provenance=prov,
    )
    view = ResearchView(
        canonical_id=record.canonical_id,
        original_sanskrit_devanagari=record.texts.original_devanagari,
        original_sanskrit_iast=record.texts.original_iast,
        padapatha=record.texts.original_padapatha,
        transliterations={"IAST": record.texts.original_iast or ""},
        morphology_tokens=record.morphology,
        griffith_translation=griffith,
        wilson_translation=None,
        anukramani=record.anukramani,
        primary_provenance=record.provenance,
        ai_interpretation=None,
    )
    assert view.canonical_id == "RV 1.1.1"
    assert view.primary_provenance.license_name == "CC BY-NC-SA 4.0"


def test_llm_provider_abstraction_is_model_independent() -> None:
    class DummyProvider(LLMProvider):
        provider_name = "dummy"
        model_name = "dummy-1b"

        def is_available(self) -> tuple[bool, str]:
            return True, "ok"

        def generate(self, request: LLMGenerationRequest) -> LLMGenerationResult:
            return LLMGenerationResult(
                text=f"echo: {request.user_prompt}",
                provider_name=self.provider_name,
                model_name=self.model_name,
                latency_ms=1.0,
            )

    dummy = DummyProvider()
    res = dummy.generate(LLMGenerationRequest(system_prompt="sys", user_prompt="test"))
    assert res.text == "echo: test"
    assert isinstance(OllamaProvider(), LLMProvider)
    assert isinstance(HuggingFaceLocalProvider(), LLMProvider)


def test_evaluation_schema_separates_four_dimensions_and_provenance() -> None:
    item = EvalDatasetItem(
        query_id="rv_q001",
        query="Who is invoked in Rigveda 1.1.1?",
        query_category="factual_lookup",
        expected_references=["RV 1.1.1"],
        verified_answer="Agni is invoked in RV 1.1.1 by Rishi Madhucchandas.",
        annotation_provenance="manually_curated",
        source_basis="VedaWeb TEI + Griffith (1896)",
    )
    report = SingleQueryEvaluationReport(
        query_id=item.query_id,
        retrieval_mode="hybrid_rerank",
        embedding_model="intfloat/multilingual-e5-small",
        chunking_strategy="mantra_atomic",
        top_k=5,
        recall_at_k=1.0,
        mrr=1.0,
        context_relevance=1.0,
        retrieval_latency_ms=12.5,
        end_to_end_latency_ms=420.0,
        citation_existence=CitationExistenceMetrics(
            has_any_citation=True,
            cited_ids=["RV 1.1.1"],
            valid_corpus_ids=["RV 1.1.1"],
            existence_rate=1.0,
        ),
        citation_correctness=CitationCorrectnessMetrics(
            grounded_in_retrieved_rate=1.0,
            precision_vs_expected=1.0,
            recall_vs_expected=1.0,
        ),
        answer_faithfulness=AnswerFaithfulnessMetrics(faithfulness_score=1.0),
        factual_correctness=FactualCorrectnessMetrics(factual_score=1.0),
    )
    assert item.annotation_provenance == "manually_curated"
    assert report.citation_existence.existence_rate == 1.0
    assert report.citation_correctness.precision_vs_expected == 1.0
    assert report.answer_faithfulness.faithfulness_score == 1.0
    assert report.factual_correctness.factual_score == 1.0

