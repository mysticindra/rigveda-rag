# VedaQuery

**VedaQuery** is a dedicated local Retrieval-Augmented Generation (RAG) research assistant for the *Ṛgveda Saṃhitā* (*Śākala Śākhā*), built for verified source grounding, multi-script Sanskrit retrieval, and evidence-gated abstention.

---

## Core Capabilities

- **End-to-End Grounded RAG Pipeline:**
  1. **Metadata Routing (`vedaquery/retrieval/metadata_router.py`):** Resolves canonical references (`RV M.S.V`), *Maṇḍala* / *Sūkta* coordinates, *Ṛṣi*, *Devatā*, longest-match *Chandas* (e.g., *Mahābṛhatī* vs. *Bṛhatī*), and detects out-of-corpus texts before generation.
  2. **Hybrid Retrieval (`vedaquery/retrieval/hybrid.py`):** Combines dense cosine search (`faiss-cpu` with `intfloat/multilingual-e5-small`) and Sanskrit-aware `BM25Okapi` lexical scoring (with Devanagari, IAST, and ASCII-folded query expansion) using weighted Reciprocal Rank Fusion (RRF).
  3. **Cross-Encoder Reranking (`vedaquery/retrieval/reranker.py`):** Reranks top candidate passages using `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` with metadata priority and pagination support for high-cardinality queries.
  4. **Evidence-Based Abstention (`vedaquery/retrieval/abstention.py`):** Gates generation across out-of-corpus signals, explicit metadata misses, rerank/lexical overlap thresholds, and multi-entity overlap checks.
  5. **Model-Independent Generation (`vedaquery/generation/base.py`):** Supports local quantized `unsloth/Qwen3-4B-Instruct-2507-bnb-4bit` (NF4 4-bit CUDA), `Qwen/Qwen2-1.5B-Instruct` (`float16`), and local `OllamaProvider` (`qwen3:4b`) behind a unified `LLMProvider` interface.
  6. **Citation & Grounding Verification (`vedaquery/rag/verifier.py`):** Validates every `[RV M.S.V]` reference and quoted span against the read-only SQLite corpus and flags or strips unverified citations.
- **Immutable Primary Sanskrit & Provenance:** Preserves original Devanagari (with Vedic *svaras* `U+0951–U+0954`, `U+1CD0–U+1CFF`), IAST, and *Padapāṭha* untouched alongside separate search-normalized representations, DCS morphological tokens, *Anukramaṇī* metadata, attributed translations, and per-layer source licensing (`10,552` mantras across `1,028` *sūktas*).
- **Focused Streamlit RAG Interface (`vedaquery/ui/app.py`):** Single-workflow UI supporting English, Hindi, Devanagari, IAST, and canonical queries, displaying the grounded synthesis (or abstention notice), citation verification audit, and expandable retrieved passages with Sanskrit text, attributions, morphology, and retrieval scores.

---

## Repository Structure

```text
├── configs/default.yaml              # Hardware, LLM, embedding, reranker, retrieval & KG config
├── .streamlit/config.toml            # Streamlit theme and server settings
├── data/
│   └── eval/rigveda_retrieval_eval.json  # 64-query corpus-verified retrieval evaluation dataset (32 dev / 32 test)
├── docs/ARCHITECTURE.md              # Architecture specification
├── reports/                          # Ingestion, indexing, retrieval & comparative RAG benchmark reports
├── scripts/                          # Environment check, ingestion, indexing, tuning & evaluation CLIs
├── tests/                            # Pytest suite covering environment, ingestion, indexing, RAG & UI
├── vedaquery/
│   ├── core/                         # Pydantic config, schemas, logging, exceptions
│   ├── utils/                        # Live CPU, RAM, disk, and CUDA VRAM checks
│   ├── sanskrit/                     # Accent-preserving normalizer & transliteration (Devanagari/IAST/SLP1/ASCII)
│   ├── ingestion/                    # TEI-XML, CoNLL-U, JSON, Anukramaṇī, Wilson parsers & SQLite store
│   ├── indexing/                     # Multi-strategy chunking, FAISS, BM25, embedder & chunk sidecar store
│   ├── kg/                           # Verified metadata-only Knowledge Graph store (`vedaquery_kg.db`)
│   ├── retrieval/                    # Metadata router, hybrid RRF retriever, cross-encoder reranker, abstention
│   ├── generation/                   # `LLMProvider` abstraction, HuggingFace local (4-bit/FP16) & Ollama providers
│   ├── rag/                          # End-to-end `VedaQueryRAGPipeline`, `CitationVerifier` & schemas
│   ├── evaluation/                   # Retrieval & 4-dimension RAG grounding/citation evaluation harness
│   └── ui/                           # Dedicated Streamlit RAG app (`app.py`), `services.py`, `theme.py`
├── pyproject.toml
└── requirements.txt
```

> **Note:** Raw corpora (`data/raw/`), processed SQLite/KG databases (`data/processed/`), vector/BM25 indices (`data/indices/`), and local model snapshots (`models/`) are excluded by `.gitignore`.

---

## Setup & Running Locally (Windows / Python 3.11+)

Invoke tools via `.venv\Scripts\python.exe -m ...` on Windows to avoid conflicts with global Python/Streamlit installations or `.exe` wrapper blocks.

### 1. Install Dependencies
```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --extra-index-url https://download.pytorch.org/whl/cu130 torch==2.14.1+cu130 -r requirements.txt -e .
.\.venv\Scripts\python.exe scripts/check_env.py
```

### 2. Build Corpus, Indices & Knowledge Graph (if not already present locally)
Requires raw sources in `data/raw/` and cached local weights in `models/` (`intfloat--multilingual-e5-small`, `cross-encoder--mmarco-mMiniLMv2-L12-H384-v1`, and `unsloth--Qwen3-4B-Instruct-2507-bnb-4bit` or an active Ollama daemon serving `qwen3:4b`):

```powershell
.\.venv\Scripts\python.exe scripts/run_ingestion.py
.\.venv\Scripts\python.exe scripts/run_phase2_indexing.py
```

### 3. Launch the RAG Application
```powershell
.\.venv\Scripts\python.exe -m streamlit run vedaquery/ui/app.py
```

For faster GGUF CUDA inference than Windows `bitsandbytes` NF4, run Ollama locally alongside the app (`ollama serve` with `ollama pull qwen3:4b`) and select **Ollama Local (`qwen3:4b`)** in the sidebar.

---

## Evaluation & Verification

- **Corpus & Indexing Metrics:** [reports/phase1_ingestion_report.md](reports/phase1_ingestion_report.md), [reports/phase2_indexing_report.md](reports/phase2_indexing_report.md)
- **Retrieval Benchmark (`64` queries across 3 chunking strategies):** [reports/retrieval_eval_report.md](reports/retrieval_eval_report.md)
- **Grounded RAG & Model Comparison (`Qwen3-4B` 4-bit vs. `Qwen2-1.5B`):** [reports/phase3_rag_report.md](reports/phase3_rag_report.md), [reports/phase3_5_comparative_report.md](reports/phase3_5_comparative_report.md)
- **Run targeted UI & integrity checks:**
  ```powershell
  .\.venv\Scripts\python.exe -m pytest -p no:faulthandler tests/test_phase4_ui.py -v
  ```

---

## Licensing & Attribution

VedaQuery preserves per-layer provenance across all ingested and indexed data:
- **VedaWeb primary Sanskrit & scholarly layers:** `CC BY-NC-SA 4.0` / `CC BY 4.0` (non-commercial, attribution, share-alike)
- **Digital Corpus of Sanskrit (DCS CoNLL-U / LREC 2018):** `CC BY 4.0 / CC BY 3.0`
- **WSC2023 Anukramaṇī Index & Qwen Models:** `Apache-2.0`
- **DharmicData Rigveda JSON:** `ODbL v1.0`
- **H.H. Wilson Edition:** Public Domain

Because `CC BY-NC-SA 4.0` layers are embedded in `data/processed/vedaquery.db` and derived `mantra_atomic` / `sukta_context` indices, any hosted or redistributed instance using those artifacts must remain non-commercial and retain full attribution.
