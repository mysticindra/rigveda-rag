# VedaQuery

**VedaQuery** is an applied AI digital humanities research and retrieval platform for ancient Indian Vedic literature, starting with the *Ṛgveda Saṃhitā*.

## Core Capabilities (Target Architecture)
- **Immutable Original Sanskrit Storage:** Preserves original Devanagari and IAST texts including all Vedic pitch accents (*svaras*) and diacritics permanently, paired with separate search-normalized representations.
- **Dedicated Research Mode:** Displays original Sanskrit, *Padapāṭha*, transliterations, word-level morphology & lemmas, Griffith & Wilson translations, *Ṛṣi / Devatā / Chandas* metadata, and an isolated AI-generated interpretation.
- **Model-Independent Generation:** Abstract `LLMProvider` interface supporting quantized local `Qwen3-4B` (`unsloth/Qwen3-4B-Instruct-2507-bnb-4bit`, Apache-2.0, NF4 4-bit) and `Qwen/Qwen2-1.5B-Instruct` (`float16` lightweight baseline) via Hugging Face Transformers, plus Ollama integration.
- **Independent Experimental RAG Lab:** Compares Semantic, BM25, Hybrid RRF, and Cross-Encoder Reranked retrieval, plus sequential evaluation of `intfloat/multilingual-e5-small` (baseline), `Qwen/Qwen3-Embedding-0.6B`, and `BAAI/bge-m3`, tracking `citation_existence`, `citation_correctness`, `answer_faithfulness`, and `factual_correctness`.
- **Full Provenance & Licensing:** Preserves edition, attribution, and license metadata across all ingested texts and curated/model-assisted evaluation items.

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the complete architecture specification.

## Environment Setup (Windows / Python 3.14)

> Note: Invoke Python module tools directly via `python -m ...` (e.g., `python -m pip`, `python -m pytest`, `python -m streamlit`) to avoid Windows Application Control blocks on `.exe` wrapper shims.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --extra-index-url https://download.pytorch.org/whl/cu130 torch==2.14.1+cu130 -r requirements.txt -e .
.\.venv\Scripts\python.exe scripts/check_env.py
.\.venv\Scripts\python.exe scripts/run_ingestion.py
.\.venv\Scripts\python.exe scripts/run_phase2_indexing.py
.\.venv\Scripts\python.exe scripts/build_retrieval_eval_dataset.py
.\.venv\Scripts\python.exe scripts/run_retrieval_eval.py
.\.venv\Scripts\python.exe -m pytest -v
```

## Current Pipeline Status
- **Phase 0:** Isolated Python 3.14.7 `.venv`, CUDA PyTorch (`torch 2.14.1+cu130`), and hardware/schema tests verified.
- **Phase 1:** *Ṛgveda Saṃhitā* corpus ingested (`10,552` mantras, `1,028` sūktas) into `data/processed/vedaquery.db` with immutable accented Devanagari/IAST/Padapāṭha, DCS/UZH morphology, Anukramaṇī metadata, Griffith & Wilson translations, and explicit per-layer licensing.
- **Phase 2:** Multi-strategy chunking (`mantra_atomic`, `pada_granular`, `sukta_context`), baseline `intfloat/multilingual-e5-small` FAISS + Sanskrit-aware BM25 indices (`data/indices/`), hybrid RRF retrieval preparation (`vedaquery/retrieval/hybrid.py`), and verified metadata-only Knowledge Graph (`data/processed/vedaquery_kg.db`) built and benchmarked (see [reports/phase2_indexing_report.md](reports/phase2_indexing_report.md)).
- **Stage 2.5 (Retrieval Evaluation Prep):** Built and corpus-verified 64 stratified queries (`32 dev`, `32 held-out test`) in [data/eval/rigveda_retrieval_eval.json](data/eval/rigveda_retrieval_eval.json) across `english`, `devanagari`, `iast`, and `sanskrit_oriented`, evaluated FAISS Semantic, BM25, and Hybrid RRF across all three chunking strategies with unchanged corpus/index SHA-256 verification (see [reports/retrieval_eval_report.md](reports/retrieval_eval_report.md)).
- **Phase 3 (Grounded RAG, Reranking, Citation Verification & Abstention):** Implemented `MetadataQueryRouter` over SQLite + Knowledge Graph entities, sequential `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` reranking, multi-signal `EvidenceAbstentionAssessor`, strict `CitationVerifier` against `vedaquery.db`, `ResearchView` + comparative translation separation, and sequential `Qwen/Qwen2-1.5B-Instruct` baseline evaluation across `dev` and held-out `test` splits with unchanged protected SHA-256 verification (see [reports/phase3_rag_report.md](reports/phase3_rag_report.md)).
- **Phase 3.5 (Generation Quality Improvement & Comparative Evaluation):** Added longest-match Chandas resolution (`Mahābṛhatī` vs `Bṛhatī`), multi-entity single-keyword abstention gating, paginated high-cardinality metadata routing (`total_matched_count`), targeted citation-compliance retry + non-forging fallback notice, Anukramaṇī relationship consistency auditing, and 4-bit `bitsandbytes` NF4 local CUDA loading for `unsloth/Qwen3-4B-Instruct-2507-bnb-4bit` (`3103.85 MB` peak VRAM vs `3217.64 MB` for `Qwen2-1.5B` `float16`). Across identical 64 queries (`32 dev`, `32 held-out test`), `Qwen3-4B (4-bit)` achieved `1.0000` abstention accuracy, `1.0000` first-pass citation compliance, `1.0000` grounded-in-retrieved rate, `0.9821` Anukramaṇī relationship consistency, and `0.8923` reference/topic alignment (vs `0.7338` for `Qwen2-1.5B-Instruct`) with zero protected SHA-256 changes (see [reports/phase3_5_comparative_report.md](reports/phase3_5_comparative_report.md)).



