# VedaQuery Phase 2 Indexing, Retrieval Prep & Knowledge Graph Report

- **Generated (UTC):** 2026-11-12T06:00:05.320763+00:00
- **Total Pipeline Duration:** 307.32 s
- **Original SQLite Corpus Unmodified (SHA-256 Verified):** `697947fab5fa8c1f0f200e5bbd934a9788135136039d5d3a45aea6d9ae0fca81`

## 1. Live Hardware & Model Footprint
- **CPU:** 8 physical / 12 logical cores
- **GPU:** NVIDIA GeForce RTX 3050 6GB Laptop GPU (CUDA 13.0, Total VRAM 6.44 GB)
- **RAM Available (Before -> After):** 5.42 GB -> 4.06 GB (of 16.8 GB)
- **VRAM Free (Before -> After):** 5.41 GB -> 5.36 GB
- **Disk Free (Before -> After):** 223.02 GB -> 222.71 GB
- **Baseline Embedding Model:** `intfloat/multilingual-e5-small` (493.29 MB on disk at `C:\Users\amogh\Desktop\Projects\RAG\models\intfloat--multilingual-e5-small`)

## 2. Multi-Strategy Index Statistics

| Strategy | Chunks | FAISS Vectors | BM25 Docs | Device | Batch | Chunk (s) | Embed (s) | FAISS (s) | BM25 (s) | Peak RAM (MB) | Peak VRAM (MB) | Contains CC BY-NC-SA |
|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---|
| `mantra_atomic` | 10,552 | 10,552 | 10,552 | cuda | 32 | 9.88 | 97.73 | 0.03 | 5.00 | 2067.4 | 790.09 | True |
| `pada_granular` | 39,832 | 39,832 | 39,832 | cuda | 32 | 15.58 | 64.67 | 0.09 | 4.32 | 2149.9 | 532.58 | False |
| `sukta_context` | 4,997 | 4,997 | 4,997 | cuda | 32 | 2.81 | 45.99 | 0.01 | 2.23 | 2122.5 | 787.54 | True |

### Index Disk Artifacts

| Strategy | chunks.db (MB) | faiss.index (MB) | bm25_index.pkl (MB) | Redistribution Policy |
|---|---:|---:|---:|---|
| `mantra_atomic` | 48.78 | 16.21 | 19.21 | `local_only_nc_sa` |
| `pada_granular` | 39.72 | 61.18 | 17.08 | `attributable_open` |
| `sukta_context` | 36.54 | 7.68 | 22.34 | `local_only_nc_sa` |

## 3. Verified Metadata-Only Knowledge Graph
- **KG Database:** `C:\Users\amogh\Desktop\Projects\RAG\data\processed\vedaquery_kg.db` (56.98 MB, built in 6.97 s)
- **Total Nodes:** 20,974
- **Total Edges:** 201,628
- **Inferred Relationships Present:** `False`

| Node Type | Count |
|---|---:|
| `Chandas` | 40 |
| `Corpus` | 1 |
| `Devata` | 213 |
| `Lemma` | 8,763 |
| `Mandala` | 10 |
| `Mantra` | 10,552 |
| `Rishi` | 367 |
| `Sukta` | 1,028 |

| Edge Type | Count |
|---|---:|
| `ADDRESSED_TO_DEVATA` | 10,558 |
| `ATTESTS_LEMMA` | 158,405 |
| `COMPOSED_BY_RISHI` | 10,557 |
| `CONTAINS_MANTRA` | 10,552 |
| `HAS_MANDALA` | 10 |
| `HAS_SUKTA` | 1,028 |
| `IN_CHANDAS` | 10,518 |

## 4. Retrieval Latency Benchmark (Query-Time Interactive CPU Embedder, 8 Verified Probes)

| Strategy | Mode | Mean (ms) | p95 (ms) | Min (ms) | Max (ms) | Mean Sem (ms) | Mean BM25 (ms) | Smoke Recall@10 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `mantra_atomic` | `semantic` | 84.07 | 128.82 | 63.52 | 151.44 | 66.25 | 0.00 | 0.500 |
| `mantra_atomic` | `bm25` | 106.85 | 177.17 | 62.57 | 194.83 | 0.00 | 87.19 | 0.750 |
| `mantra_atomic` | `hybrid` | 146.90 | 211.59 | 87.86 | 230.57 | 66.80 | 67.68 | 0.875 |
| `pada_granular` | `semantic` | 99.69 | 173.41 | 68.42 | 215.73 | 86.35 | 0.00 | 0.250 |
| `pada_granular` | `bm25` | 171.69 | 270.78 | 92.50 | 302.72 | 0.00 | 162.47 | 0.250 |
| `pada_granular` | `hybrid` | 256.34 | 372.98 | 139.91 | 378.06 | 79.55 | 165.31 | 0.375 |
| `sukta_context` | `semantic` | 97.02 | 171.40 | 67.33 | 214.56 | 69.29 | 0.00 | 0.625 |
| `sukta_context` | `bm25` | 62.12 | 105.30 | 30.83 | 117.00 | 0.00 | 35.78 | 0.750 |
| `sukta_context` | `hybrid` | 105.02 | 160.00 | 71.22 | 183.82 | 57.12 | 34.35 | 0.875 |
