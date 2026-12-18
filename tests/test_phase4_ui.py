"""Automated Phase 4 UI, backend integration, citation rendering, and safety tests."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np  # noqa: F401 - initialize NumPy DLLs before FAISS on Windows
import vedaquery  # noqa: F401 - ensures faiss loads before torch/streamlit on Windows
import pytest
from streamlit.testing.v1 import AppTest
from vedaquery.core.config import PROJECT_ROOT, load_config
from vedaquery.generation.base import LLMGenerationRequest, LLMGenerationResult, LLMProvider
from vedaquery.indexing.chunk_store import ChunkSQLiteStore
from vedaquery.rag.pipeline import VedaQueryRAGPipeline
from vedaquery.retrieval.reranker import RerankedChunk, SequentialCrossEncoderReranker
from vedaquery.ui.services import (
    FALLBACK_MODEL_ID,
    PREFERRED_MODEL_ID,
    ReadOnlyCorpusRepository,
    list_model_options,
    summarize_research_layers,
)
from vedaquery.ui.theme import format_citations_as_html
from scripts.run_phase3_eval import collect_protected_checksums


class _MockLLMProvider(LLMProvider):
    def __init__(self, response_text: str) -> None:
        self.provider_name = "mock_ui_provider"
        self.model_name = PREFERRED_MODEL_ID
        self._response_text = response_text

    def is_available(self) -> tuple[bool, str]:
        return True, "Ready"

    def generate(self, request: LLMGenerationRequest) -> LLMGenerationResult:
        return LLMGenerationResult(
            text=self._response_text,
            provider_name=self.provider_name,
            model_name=self.model_name,
            latency_ms=4.0,
            raw_usage={"prompt_tokens": 25, "completion_tokens": 20},
        )


class _StubRetriever:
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
    def __init__(self, models_dir: Path) -> None:
        super().__init__(device_preference="cpu", models_dir=models_dir, allow_download=False)

    def rerank(self, query: str, candidates, top_k=None):
        ranked = [
            RerankedChunk(
                retrieved=c,
                rerank_logit=1.5 - 0.01 * i,
                rerank_score=round(max(0.1, 0.92 - 0.01 * i), 4),
                pre_rerank_rank=i + 1,
                post_rerank_rank=i + 1,
            )
            for i, c in enumerate(candidates)
        ]
        if top_k is not None:
            ranked = ranked[:top_k]
        return SimpleNamespace(
            results=ranked,
            rerank_latency_ms=1.0,
            device_used="cpu",
            load_seconds=0.0,
            peak_ram_mb=100.0,
            peak_vram_mb=None,
        )


def test_ui_readonly_corpus_accent_and_layer_separation() -> None:
    cfg = load_config()
    repo = ReadOnlyCorpusRepository(cfg)

    summary = repo.get_corpus_summary()
    assert summary["total_mandalas"] == 10
    assert summary["total_suktas"] == 1028
    assert summary["total_mantras"] == 10552

    rec = repo.get_mantra("RV 1.1.1")
    assert rec is not None
    # Preserve Vedic pitch accents (e.g., U+0951 udatta / U+0952 anudatta)
    assert any(ord(ch) in (0x0951, 0x0952) for ch in (rec.texts.original_devanagari or ""))
    assert rec.texts.original_iast
    assert rec.texts.original_padapatha
    assert len(rec.morphology) > 0

    layers = summarize_research_layers(rec)
    assert layers["griffith"] is not None
    assert layers["wilson"] is not None
    assert layers["griffith"].translator != layers["wilson"].translator

    # Verify missing Wilson translation remains None (never fabricated)
    missing_rec = repo.get_mantra("RV 1.2.6")
    assert missing_rec is not None
    missing_layers = summarize_research_layers(missing_rec)
    assert missing_layers["wilson"] is None


def test_ui_citation_rendering_and_model_options() -> None:
    rendered = format_citations_as_html(
        "Agni is invoked in [RV 1.1.1], while <script>alert(1)</script> and [RV 99.9.9] fail.",
        verified_ids=["RV 1.1.1"],
    )
    assert '<span class="vq-cite-inline">[RV 1.1.1]</span>' in rendered
    assert '<span class="vq-badge vq-badge-rejected">[RV 99.9.9 ?]</span>' in rendered
    assert "<script>" not in rendered

    opts = list_model_options(load_config())
    ids = {o.model_id: o for o in opts}
    assert PREFERRED_MODEL_ID in ids
    assert FALLBACK_MODEL_ID in ids
    assert ids[PREFERRED_MODEL_ID].role == "preferred"
    assert ids[PREFERRED_MODEL_ID].available_locally is True
    assert ids[FALLBACK_MODEL_ID].role == "fallback"
    assert ids[FALLBACK_MODEL_ID].available_locally is True


def test_streamlit_apptest_dedicated_rag_workflow() -> None:
    cfg = load_config()
    paths = cfg.paths.resolve(PROJECT_ROOT)
    stub_pipe = VedaQueryRAGPipeline(
        cfg,
        _StubRetriever(cfg),  # type: ignore[arg-type]
        reranker=_FixedReranker(paths["models_dir"]),
        llm_provider=_MockLLMProvider(
            "Agni is praised as purohita and hotṛ in [RV 1.1.1], composed by vaiśvāmitro madhucchandāḥ in gāyatrī."
        ),
    )

    app_path = PROJECT_ROOT / "vedaquery" / "ui" / "app.py"
    at = AppTest.from_file(str(app_path), default_timeout=25)
    at.session_state["custom_pipeline"] = stub_pipe
    at.run()
    assert not at.exception

    # 1. Dedicated RAG Assistant initial render: brand header, model controls, prompt buttons
    markdown_initial = "\n".join(m.value for m in at.markdown)
    assert "Rigveda RAG Research Assistant" in markdown_initial
    assert "Quick Research Prompts:" in markdown_initial

    # 2. Research Assistant: submit canonical RV 1.1.1 query and check verified citation & retrieved passage rendering
    at.text_area[0].set_value("Explain RV 1.1.1")
    next(b for b in at.button if "Run Research Query" in (b.label or "")).click()
    at.run()
    assert not at.exception
    markdown_blob = "\n".join(m.value for m in at.markdown)
    assert "AI-Generated Research Synthesis" in markdown_blob
    assert "[RV 1.1.1]" in markdown_blob
    assert "Retrieved Passages & Supporting Evidence" in markdown_blob
    assert len(at.expander) >= 2

    # 3. Submit out-of-corpus query -> abstention UI card rendered
    at.text_area[0].set_value("How did Alexander the Great debate Plato and Aristotle about constitutional law?")
    next(b for b in at.button if "Run Research Query" in (b.label or "")).click()
    at.run()
    assert not at.exception
    abstain_blob = "\n".join(m.value for m in at.markdown)
    assert "Evidence Gate Triggered" in abstain_blob or "Abstained" in abstain_blob


def test_phase4_protected_artifacts_unchanged() -> None:
    cfg = load_config()
    paths = cfg.paths.resolve(PROJECT_ROOT)
    before_rep = json.loads(
        (paths["reports_dir"] / "phase3_5_comparative_report.json").read_text(encoding="utf-8")
    )
    current = collect_protected_checksums(paths)
    assert current == before_rep["protected_sha256_after"]
