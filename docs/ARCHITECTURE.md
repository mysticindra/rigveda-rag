# VedaQuery Architecture Specification

**Version:** 1.0 (Revised & Approved)  
**Target Domain:** Specialized Digital Humanities RAG & Textual Research Platform for Vedic Literature (Initial Scope: *Ṛgveda Saṃhitā*)

---

## 1. Design Principles & Architectural Guarantees

1. **Textual Integrity & Immutability (Modification #3)**
   - Original Sanskrit texts—including all Vedic pitch accents (*udātta*, *anudātta*, *svarita*, combining marks `U+0951`, `U+0952`, `U+1CD0–U+1CFF`, and accented IAST diacritics)—are stored **permanently and immutably**.
   - Separate derived normalization fields (`search_normalized_devanagari`, `search_normalized_iast`, `ascii_folded`) are stored alongside original text solely for retrieval, matching, and BM25 indexing. Original textual fields are never overwritten.
2. **Unbreakable Provenance & Licensing (Modification #6)**
   - Every mantra, translation, morphological token, commentary, and imported document retains its canonical reference (`RV Mandala.Sukta.Mantra`, e.g., `RV 1.1.1`) and explicit `ProvenanceRecord` (`source_id`, `source_name`, `edition`, `translator_or_editor`, `license`, `attribution`, `source_url`).
   - Mixed-license repositories (e.g., `VedaWebProject/vedaweb-data`) parse per-layer `<teiHeader>` licensing blocks dynamically. Copyrighted/restricted portals (e.g., `vedicheritage.gov.in`, Jamison & Brereton 2014) are excluded from automated scraping.
3. **Model-Independent Generation Backend (Modification #1)**
   - Generation is decoupled behind an abstract `LLMProvider` interface (`vedaquery/generation/base.py`).
   - **Primary Local Provider:** `OllamaProvider` targeting `qwen3:4b` (`Q4_K_M`, ~2.5 GB weights, ~3.8–4.2 GB VRAM at `num_ctx <= 8192`).
   - **Lightweight Fallback Provider:** `HuggingFaceLocalProvider` targeting `Qwen/Qwen2-1.5B-Instruct` (or compatible local causal LMs) for CPU/low-VRAM fallback or environments where Ollama is unavailable.
   - Any compatible provider (Ollama, HuggingFace local, OpenAI-compatible local server) can be swapped via configuration without altering retrieval, verification, or UI layers.
4. **Hardware-Constrained Memory Orchestration (`6 GB` VRAM / `16 GB` RAM)**
   - **Offline / Batch Stage (Indexing & Evaluation):** Ollama is unloaded (`keep_alive=0`). Embedding and reranking models execute sequentially on CUDA (with automatic CPU fallback if VRAM or RAM thresholds are tight).
   - **Interactive Stage (Querying):** Query-time embeddings (`intfloat/multilingual-e5-small`) and lightweight reranking (`cross-encoder/mmarco-mMiniLMv2-L12-H384-v1`) can run on CPU or lightweight FP16 so the RTX 3050 6 GB VRAM remains dedicated to the quantized generation LLM (`~4 GB` including KV cache).
   - **Pre-Flight Memory Guard:** `vedaquery/utils/hardware.py` checks `psutil` available system RAM and CUDA free VRAM before downloading or loading any model.

---

## 2. Corpus & Extensible Multi-Text Schema

### Initial Rigveda Corpus Stack
| Layer | Source | License | Role |
| :--- | :--- | :--- | :--- |
| **Core Structure & TEI** | VedaWeb (`VedaWebProject/vedaweb-data`, `vedawebcorpus.tei`) | Per-layer CC licenses in `<teiHeader>` | Stanza-aligned *Saṃhitāpāṭha*, *Padapāṭha*, *Rishi/Devata/Chandas*, Griffith (EN), Geldner/Grassmann (DE), Oldenberg notes, UZH morphology |
| **Morpho-Lexical Layer** | Digital Corpus of Sanskrit (`OliverHellwig/sanskrit`, `sanskrit-texts/rigveda`) | CC BY 3.0 / CC BY 4.0 | CoNLL-U token `LEMMA`, `UPOS`, `XPOS`, morphological `FEATS` |
| **Accented Devanagari & Index** | `vedicscriptures/rigveda` + WSC2023 Anukramaṇī cross-check | MIT License | Accented Devanagari *Śākala Saṃhitā* + verified `Rishi`, `Devata`, `Chandas` |
| **Comparative English Layer** | H.H. Wilson (*Rig-Veda-Sanhitā*, 1850–1888) & A.A. Macdonell (1917) | Public Domain | Sāyaṇa-tradition English prose comparison alongside Griffith (missing entries flagged, never synthesized) |

### Extensibility to Future Corpora
Every ingested record implements `CorpusTextRecord` with `corpus_id` (`rigveda`, `samaveda`, `yajurveda`, `atharvaveda`, `brahmana`, `aranyaka`, `upanishad`), `recension` (e.g., `Śākala`), and generic `hierarchy` (`level_1..level_4`, formatted into canonical `reference_id`).

---

## 3. Dedicated Research Mode (Modification #5)

Research Mode provides an explicit, structured scholarly view distinct from casual chat:

1. **Original Sanskrit** (Immutable accented Devanagari + canonical IAST *Saṃhitāpāṭha*)
2. **Padapāṭha** (Word-segmented sandhi-resolved Vedic text)
3. **Transliteration** (IAST, Devanagari, SLP1, ASCII-folded toggle)
4. **Word-Level Morphology & Lemmas** (Token table: surface form, lemma, UPOS, grammatical features such as case/number/gender/tense/mood, where available from DCS/UZH)
5. **Griffith Translation** (with edition/provenance badge)
6. **Wilson Translation** (where available, tagged with Sāyaṇa tradition & alignment status; plus optional German scholarly translations/Oldenberg notes where present)
7. **Anukramaṇī Metadata** (`Ṛṣi`, `Devatā`, `Chandas` with source attribution)
8. **Separate AI-Generated Interpretation** (Visually & structurally isolated synthesis card with inline verified citations `[RV M.S.V]` and explicit abstention when supporting evidence is insufficient)

---

## 4. Embedding & Retrieval Evaluation Design (Modifications #2 & #4 & #7)

### Sequential Embedding Benchmark Policy (Modification #2)
- `intfloat/multilingual-e5-small` (`118M` params, `384` dims) is treated strictly as the **lightweight baseline**, **not** an assumed optimal model.
- The Experimental RAG Lab benchmarks embeddings **sequentially** (unloading each model and freeing CUDA/CPU memory before loading the next, gated by live `psutil` + CUDA memory checks):
  1. **Baseline:** `intfloat/multilingual-e5-small`
  2. **Candidate A:** `Qwen/Qwen3-Embedding-0.6B` (if system RAM/VRAM pre-flight passes)
  3. **Candidate B:** `BAAI/bge-m3` (if system RAM/VRAM pre-flight passes)

### Distinct Evaluation Dimensions (Modification #4)
The evaluation module computes and reports four strictly separated answer/grounding metrics alongside retrieval metrics (`Recall@K`, `MRR`, `Context Relevance`, `Retrieval Latency`, `End-to-End Latency`, `Abstention Accuracy`):

1. **Citation Existence:** Does the generated answer include valid canonical citation markers (`RV M.S.V`) that exist in the canonical Rigveda corpus?
2. **Citation Correctness:** Do the cited references (`RV M.S.V`) actually belong to the retrieved evidence set AND match the verified supporting passages for the claim?
3. **Answer Faithfulness:** Are all claims in the AI synthesis supported strictly by the retrieved passages without external extrapolation or hallucinated Vedic/Puranic conflations?
4. **Factual Correctness:** Does the generated answer accurately match the curated ground-truth factual answer?

### Evaluation Dataset Provenance (Modification #7)
Every entry in `data/eval/*.json` records:
- `query_id`, `query`, `query_category` (`factual_lookup`, `deity_concept`, `sanskrit_lemma`, `comparative_translation`, `unanswerable_abstain`)
- `expected_references`: Verified canonical `RV M.S.V` IDs
- `verified_answer`: Ground-truth answer grounded in the cited passages
- `annotation_provenance`: Explicitly tagged as `"manually_curated"` or `"model_assisted_verified"` along with `verifier_notes` and `source_basis`.

---

## 5. Package Layout

```text
vedaquery/
├── configs/default.yaml              # Hardware, model, chunking, retrieval & eval defaults
├── docs/ARCHITECTURE.md              # This living specification
├── scripts/check_env.py              # Hardware, CUDA, RAM, Ollama & package diagnostics
├── tests/                            # Pytest suite
├── vedaquery/
│   ├── core/                         # Config, exceptions, logging, immutable schemas
│   ├── utils/                        # Hardware/RAM/VRAM pre-flight checks
│   ├── sanskrit/                     # Normalizer, transliteration, accent preservation
│   ├── ingestion/                    # TEI-XML, CoNLL-U, JSON, PDF (PyMuPDF) & SQLite store
│   ├── indexing/                     # Chunkers, FAISS, field-weighted BM25
│   ├── retrieval/                    # Hybrid RRF, cross-encoder reranker, abstention gate
│   ├── generation/                   # Model-independent LLMProvider + Ollama/HF + Citation Verifier
│   ├── kg/                           # Verified metadata-only Knowledge Graph (NetworkX + SQLite)
│   ├── evaluation/                   # Independent RAG Lab, 4-dim metrics, Plotly reports
│   ├── api/                          # Optional FastAPI backend
│   └── ui/                           # Streamlit scholarly workspace & Research Mode
└── pyproject.toml / requirements.txt
```

