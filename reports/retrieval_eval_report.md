# VedaQuery — Rigveda Retrieval Evaluation Report (Pre-Phase 3)

- **Generated (UTC)**: `2026-11-12T06:22:23.450036+00:00`
- **Dataset**: `vedaquery_rigveda_retrieval_eval_v1` (`v1.0.0`)
- **Queries**: `64` total (`56` answerable + `8` insufficient-evidence)
- **Embedding Model**: `intfloat/multilingual-e5-small` (no alternative models downloaded)
- **Hybrid RRF Config**: `rrf_k=60`, `semantic_weight=0.5`, `bm25_weight=0.5`, `candidate_k=50`, `top_k=10`
- **Contains CC BY-NC-SA 4.0 Content**: `True`
- **Original Corpus & Index Artifacts Unchanged (SHA-256 Verified)**: `True`

> [!NOTE]
> Contains canonical references verified against local Rigveda corpus sources including CC BY-NC-SA 4.0 layers (VedaWeb / DCS). NonCommercial ShareAlike attribution must be retained; source corpus tables remain stored strictly locally.

## 1. Overall Retrieval Performance Matrix (Answerable Queries Only, n=56)

| Strategy | Mode | Recall@5 | Recall@10 | MRR | nDCG@5 | nDCG@10 | Hit@10 | Mean Latency (ms) | P95 Latency (ms) | Prov Preserved |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `mantra_atomic` | `semantic` | 0.4157 | 0.4504 | 0.4029 | 0.3773 | 0.3892 | 0.5357 | 89.70 | 109.86 | 100.0% |
| `mantra_atomic` | `bm25` | 0.7261 | 0.8000 | 0.7719 | 0.7155 | 0.7314 | 0.8929 | 264.06 | 544.33 | 100.0% |
| `mantra_atomic` | `hybrid` | 0.6601 | 0.7805 | 0.6602 | 0.6070 | 0.6502 | 0.9286 | 306.49 | 654.34 | 100.0% |
| `pada_granular` | `semantic` | 0.1708 | 0.1882 | 0.1381 | 0.1319 | 0.1320 | 0.2321 | 97.19 | 120.60 | 100.0% |
| `pada_granular` | `bm25` | 0.4534 | 0.5449 | 0.5031 | 0.4645 | 0.4840 | 0.6250 | 631.63 | 1544.46 | 100.0% |
| `pada_granular` | `hybrid` | 0.4207 | 0.4777 | 0.3892 | 0.3826 | 0.3920 | 0.5536 | 723.76 | 1565.30 | 100.0% |
| `sukta_context` | `semantic` | 0.3393 | 0.3988 | 0.3173 | 0.2825 | 0.2952 | 0.4107 | 89.34 | 123.75 | 100.0% |
| `sukta_context` | `bm25` | 0.8310 | 0.8642 | 0.7973 | 0.7109 | 0.6990 | 0.8929 | 146.08 | 298.60 | 100.0% |
| `sukta_context` | `hybrid` | 0.7615 | 0.8315 | 0.6396 | 0.5740 | 0.5854 | 0.8750 | 207.90 | 361.57 | 100.0% |

## 2. Development vs. Held-Out Test Split Breakdown (n=28 Answerable per Split)

| Strategy | Mode | Split | R@5 | R@10 | MRR | nDCG@5 | nDCG@10 |
|---|---|---|---:|---:|---:|---:|---:|
| `mantra_atomic` | `semantic` | `dev` | 0.4821 | 0.5179 | 0.4444 | 0.4292 | 0.4428 |
| `mantra_atomic` | `semantic` | `test` | 0.3492 | 0.3829 | 0.3613 | 0.3254 | 0.3357 |
| `mantra_atomic` | `bm25` | `dev` | 0.8350 | 0.8690 | 0.7929 | 0.7957 | 0.8026 |
| `mantra_atomic` | `bm25` | `test` | 0.6172 | 0.7310 | 0.7510 | 0.6354 | 0.6602 |
| `mantra_atomic` | `hybrid` | `dev` | 0.7426 | 0.8501 | 0.7194 | 0.6904 | 0.7367 |
| `mantra_atomic` | `hybrid` | `test` | 0.5777 | 0.7109 | 0.6009 | 0.5236 | 0.5638 |
| `pada_granular` | `semantic` | `dev` | 0.1677 | 0.1728 | 0.1173 | 0.1245 | 0.1201 |
| `pada_granular` | `semantic` | `test` | 0.1738 | 0.2036 | 0.1589 | 0.1393 | 0.1438 |
| `pada_granular` | `bm25` | `dev` | 0.5100 | 0.6184 | 0.5222 | 0.4970 | 0.5291 |
| `pada_granular` | `bm25` | `test` | 0.3968 | 0.4713 | 0.4841 | 0.4319 | 0.4388 |
| `pada_granular` | `hybrid` | `dev` | 0.4573 | 0.5121 | 0.4052 | 0.4063 | 0.4205 |
| `pada_granular` | `hybrid` | `test` | 0.3841 | 0.4433 | 0.3732 | 0.3590 | 0.3635 |
| `sukta_context` | `semantic` | `dev` | 0.3155 | 0.3512 | 0.3095 | 0.2803 | 0.2909 |
| `sukta_context` | `semantic` | `test` | 0.3631 | 0.4464 | 0.3250 | 0.2846 | 0.2996 |
| `sukta_context` | `bm25` | `dev` | 0.8438 | 0.8571 | 0.7946 | 0.7297 | 0.7263 |
| `sukta_context` | `bm25` | `test` | 0.8183 | 0.8713 | 0.8000 | 0.6921 | 0.6717 |
| `sukta_context` | `hybrid` | `dev` | 0.7634 | 0.8482 | 0.6143 | 0.5655 | 0.5845 |
| `sukta_context` | `hybrid` | `test` | 0.7596 | 0.8147 | 0.6649 | 0.5826 | 0.5864 |

## 3. Breakdown by Query Language (Answerable Queries)

### `mantra_atomic` — `semantic`

| Language | n | Recall@5 | Recall@10 | MRR | nDCG@5 | nDCG@10 | Mean ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| `english` | 14 | 0.5476 | 0.5833 | 0.6151 | 0.5652 | 0.5714 | 95.60 |
| `devanagari` | 14 | 0.2500 | 0.2857 | 0.2286 | 0.2143 | 0.2299 | 86.91 |
| `iast` | 14 | 0.4603 | 0.5040 | 0.3690 | 0.3717 | 0.3871 | 88.20 |
| `sanskrit_oriented` | 14 | 0.4048 | 0.4286 | 0.3988 | 0.3580 | 0.3686 | 88.11 |

### `mantra_atomic` — `bm25`

| Language | n | Recall@5 | Recall@10 | MRR | nDCG@5 | nDCG@10 | Mean ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| `english` | 14 | 0.7143 | 0.7381 | 0.7167 | 0.6683 | 0.6671 | 213.93 |
| `devanagari` | 14 | 0.5531 | 0.6490 | 0.6032 | 0.5133 | 0.5377 | 440.83 |
| `iast` | 14 | 0.9121 | 1.0000 | 0.9464 | 0.9250 | 0.9406 | 215.08 |
| `sanskrit_oriented` | 14 | 0.7250 | 0.8131 | 0.8214 | 0.7555 | 0.7801 | 186.39 |

### `mantra_atomic` — `hybrid`

| Language | n | Recall@5 | Recall@10 | MRR | nDCG@5 | nDCG@10 | Mean ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| `english` | 14 | 0.6310 | 0.7500 | 0.6984 | 0.6286 | 0.6702 | 238.04 |
| `devanagari` | 14 | 0.5531 | 0.6959 | 0.4940 | 0.4616 | 0.5145 | 484.23 |
| `iast` | 14 | 0.7500 | 0.9195 | 0.7411 | 0.6900 | 0.7476 | 279.28 |
| `sanskrit_oriented` | 14 | 0.7065 | 0.7565 | 0.7071 | 0.6478 | 0.6687 | 224.40 |

### `pada_granular` — `semantic`

| Language | n | Recall@5 | Recall@10 | MRR | nDCG@5 | nDCG@10 | Mean ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| `english` | 14 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 99.33 |
| `devanagari` | 14 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 100.19 |
| `iast` | 14 | 0.4813 | 0.5153 | 0.3893 | 0.3901 | 0.3939 | 91.28 |
| `sanskrit_oriented` | 14 | 0.2018 | 0.2375 | 0.1631 | 0.1377 | 0.1339 | 97.97 |

### `pada_granular` — `bm25`

| Language | n | Recall@5 | Recall@10 | MRR | nDCG@5 | nDCG@10 | Mean ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| `english` | 14 | 0.0833 | 0.2738 | 0.1111 | 0.0840 | 0.1436 | 482.23 |
| `devanagari` | 14 | 0.4071 | 0.4276 | 0.3556 | 0.3484 | 0.3461 | 1142.50 |
| `iast` | 14 | 0.7868 | 0.9025 | 0.8673 | 0.8346 | 0.8547 | 477.78 |
| `sanskrit_oriented` | 14 | 0.5363 | 0.5756 | 0.6786 | 0.5909 | 0.5915 | 424.02 |

### `pada_granular` — `hybrid`

| Language | n | Recall@5 | Recall@10 | MRR | nDCG@5 | nDCG@10 | Mean ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| `english` | 14 | 0.0595 | 0.0833 | 0.0381 | 0.0384 | 0.0498 | 602.30 |
| `devanagari` | 14 | 0.3000 | 0.4071 | 0.2508 | 0.2475 | 0.2775 | 1207.92 |
| `iast` | 14 | 0.7965 | 0.8328 | 0.7560 | 0.7331 | 0.7365 | 553.10 |
| `sanskrit_oriented` | 14 | 0.5268 | 0.5875 | 0.5119 | 0.5114 | 0.5042 | 531.72 |

### `sukta_context` — `semantic`

| Language | n | Recall@5 | Recall@10 | MRR | nDCG@5 | nDCG@10 | Mean ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| `english` | 14 | 0.6071 | 0.7024 | 0.6190 | 0.5642 | 0.5801 | 103.82 |
| `devanagari` | 14 | 0.0714 | 0.0714 | 0.0714 | 0.0714 | 0.0714 | 90.65 |
| `iast` | 14 | 0.2857 | 0.3571 | 0.2571 | 0.2317 | 0.2414 | 83.55 |
| `sanskrit_oriented` | 14 | 0.3929 | 0.4643 | 0.3214 | 0.2626 | 0.2881 | 79.33 |

### `sukta_context` — `bm25`

| Language | n | Recall@5 | Recall@10 | MRR | nDCG@5 | nDCG@10 | Mean ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| `english` | 14 | 0.7143 | 0.7857 | 0.5976 | 0.5432 | 0.5496 | 116.72 |
| `devanagari` | 14 | 0.7735 | 0.8082 | 0.7524 | 0.6683 | 0.6610 | 240.28 |
| `iast` | 14 | 1.0000 | 1.0000 | 1.0000 | 0.8988 | 0.8700 | 124.78 |
| `sanskrit_oriented` | 14 | 0.8363 | 0.8631 | 0.8393 | 0.7332 | 0.7155 | 102.53 |

### `sukta_context` — `hybrid`

| Language | n | Recall@5 | Recall@10 | MRR | nDCG@5 | nDCG@10 | Mean ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| `english` | 14 | 0.7143 | 0.7143 | 0.6786 | 0.6281 | 0.6173 | 195.12 |
| `devanagari` | 14 | 0.7378 | 0.7735 | 0.4726 | 0.4921 | 0.4933 | 285.77 |
| `iast` | 14 | 0.8968 | 1.0000 | 0.7381 | 0.6412 | 0.6597 | 187.99 |
| `sanskrit_oriented` | 14 | 0.6970 | 0.8381 | 0.6690 | 0.5347 | 0.5714 | 162.72 |

## 4. Breakdown by Query Category (Answerable Queries)

### `mantra_atomic` — `semantic`

| Category | n | Recall@5 | Recall@10 | MRR | nDCG@5 | nDCG@10 |
|---|---:|---:|---:|---:|---:|---:|
| `factual` | 12 | 0.9167 | 0.9167 | 0.8083 | 0.8348 | 0.8348 |
| `deity` | 10 | 0.5167 | 0.5500 | 0.5000 | 0.4432 | 0.4505 |
| `rishi` | 8 | 0.0139 | 0.0903 | 0.0556 | 0.0212 | 0.0470 |
| `chandas` | 8 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| `specific_mantra` | 10 | 0.4000 | 0.4000 | 0.4000 | 0.4000 | 0.4000 |
| `multi_mantra` | 8 | 0.3750 | 0.5000 | 0.4271 | 0.3137 | 0.3623 |

### `mantra_atomic` — `bm25`

| Category | n | Recall@5 | Recall@10 | MRR | nDCG@5 | nDCG@10 |
|---|---:|---:|---:|---:|---:|---:|
| `factual` | 12 | 0.8333 | 0.9167 | 0.7593 | 0.7718 | 0.7969 |
| `deity` | 10 | 0.6350 | 0.6883 | 0.9000 | 0.6974 | 0.7047 |
| `rishi` | 8 | 0.3308 | 0.5732 | 0.6250 | 0.5212 | 0.5542 |
| `chandas` | 8 | 0.6875 | 0.6875 | 0.4104 | 0.4593 | 0.4593 |
| `specific_mantra` | 10 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| `multi_mantra` | 8 | 0.7708 | 0.8542 | 0.8542 | 0.7489 | 0.7799 |

### `mantra_atomic` — `hybrid`

| Category | n | Recall@5 | Recall@10 | MRR | nDCG@5 | nDCG@10 |
|---|---:|---:|---:|---:|---:|---:|
| `factual` | 12 | 1.0000 | 1.0000 | 0.8958 | 0.9218 | 0.9218 |
| `deity` | 10 | 0.5933 | 0.6683 | 0.7500 | 0.6423 | 0.6689 |
| `rishi` | 8 | 0.1710 | 0.3155 | 0.4625 | 0.2425 | 0.2815 |
| `chandas` | 8 | 0.3125 | 0.6875 | 0.2170 | 0.1922 | 0.3239 |
| `specific_mantra` | 10 | 1.0000 | 1.0000 | 0.7283 | 0.7948 | 0.7948 |
| `multi_mantra` | 8 | 0.6458 | 0.8750 | 0.7500 | 0.6351 | 0.7339 |

### `pada_granular` — `semantic`

| Category | n | Recall@5 | Recall@10 | MRR | nDCG@5 | nDCG@10 |
|---|---:|---:|---:|---:|---:|---:|
| `factual` | 12 | 0.1667 | 0.1667 | 0.0375 | 0.0681 | 0.0681 |
| `deity` | 10 | 0.2667 | 0.3000 | 0.2000 | 0.2162 | 0.2297 |
| `rishi` | 8 | 0.1121 | 0.1299 | 0.2917 | 0.1989 | 0.1590 |
| `chandas` | 8 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| `specific_mantra` | 10 | 0.3000 | 0.3000 | 0.1450 | 0.1818 | 0.1818 |
| `multi_mantra` | 8 | 0.1250 | 0.1875 | 0.1875 | 0.1250 | 0.1481 |

### `pada_granular` — `bm25`

| Category | n | Recall@5 | Recall@10 | MRR | nDCG@5 | nDCG@10 |
|---|---:|---:|---:|---:|---:|---:|
| `factual` | 12 | 0.4167 | 0.4167 | 0.4167 | 0.4167 | 0.4167 |
| `deity` | 10 | 0.3200 | 0.4200 | 0.4143 | 0.3500 | 0.3639 |
| `rishi` | 8 | 0.3572 | 0.6224 | 0.6181 | 0.5129 | 0.5568 |
| `chandas` | 8 | 0.5000 | 0.7500 | 0.3611 | 0.3859 | 0.4612 |
| `specific_mantra` | 10 | 0.8000 | 0.8000 | 0.8000 | 0.8000 | 0.8000 |
| `multi_mantra` | 8 | 0.2917 | 0.2917 | 0.4000 | 0.2900 | 0.2900 |

### `pada_granular` — `hybrid`

| Category | n | Recall@5 | Recall@10 | MRR | nDCG@5 | nDCG@10 |
|---|---:|---:|---:|---:|---:|---:|
| `factual` | 12 | 0.4167 | 0.4167 | 0.3194 | 0.3442 | 0.3442 |
| `deity` | 10 | 0.4200 | 0.4200 | 0.4500 | 0.4328 | 0.4201 |
| `rishi` | 8 | 0.2949 | 0.4438 | 0.5667 | 0.4336 | 0.4226 |
| `chandas` | 8 | 0.3750 | 0.5000 | 0.1542 | 0.2085 | 0.2537 |
| `specific_mantra` | 10 | 0.8000 | 0.8000 | 0.7000 | 0.7262 | 0.7262 |
| `multi_mantra` | 8 | 0.1250 | 0.2500 | 0.0868 | 0.0713 | 0.1186 |

### `sukta_context` — `semantic`

| Category | n | Recall@5 | Recall@10 | MRR | nDCG@5 | nDCG@10 |
|---|---:|---:|---:|---:|---:|---:|
| `factual` | 12 | 0.7500 | 0.8333 | 0.7222 | 0.7192 | 0.7489 |
| `deity` | 10 | 0.2167 | 0.3500 | 0.2600 | 0.1982 | 0.2181 |
| `rishi` | 8 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| `chandas` | 8 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| `specific_mantra` | 10 | 0.4000 | 0.4000 | 0.2833 | 0.3131 | 0.3131 |
| `multi_mantra` | 8 | 0.4792 | 0.6042 | 0.4583 | 0.2594 | 0.2793 |

### `sukta_context` — `bm25`

| Category | n | Recall@5 | Recall@10 | MRR | nDCG@5 | nDCG@10 |
|---|---:|---:|---:|---:|---:|---:|
| `factual` | 12 | 1.0000 | 1.0000 | 0.8917 | 0.9181 | 0.9181 |
| `deity` | 10 | 0.7483 | 0.7683 | 0.9000 | 0.7146 | 0.6965 |
| `rishi` | 8 | 0.5067 | 0.7143 | 0.5521 | 0.4010 | 0.3480 |
| `chandas` | 8 | 0.6250 | 0.6250 | 0.4792 | 0.5118 | 0.5118 |
| `specific_mantra` | 10 | 1.0000 | 1.0000 | 0.9500 | 0.9631 | 0.9631 |
| `multi_mantra` | 8 | 1.0000 | 1.0000 | 0.9000 | 0.5890 | 0.5816 |

### `sukta_context` — `hybrid`

| Category | n | Recall@5 | Recall@10 | MRR | nDCG@5 | nDCG@10 |
|---|---:|---:|---:|---:|---:|---:|
| `factual` | 12 | 1.0000 | 1.0000 | 0.9583 | 0.9692 | 0.9692 |
| `deity` | 10 | 0.6483 | 0.7483 | 0.5700 | 0.4540 | 0.4692 |
| `rishi` | 8 | 0.3324 | 0.5098 | 0.4062 | 0.2124 | 0.2147 |
| `chandas` | 8 | 0.5625 | 0.6250 | 0.3063 | 0.3500 | 0.3731 |
| `specific_mantra` | 10 | 0.9000 | 1.0000 | 0.6833 | 0.7262 | 0.7618 |
| `multi_mantra` | 8 | 1.0000 | 1.0000 | 0.7604 | 0.5268 | 0.5176 |

## 5. Insufficient-Evidence Score Distributions (Abstention Calibration, n=8)

*(Evaluated separately from answerable Recall/MRR/nDCG so non-Rigveda abstain queries do not distort ranking metrics.)*

| Strategy | Mode | Mean Top-1 | Median Top-1 | Max Top-1 | Min Top-1 | Mean Top-1 Sem | Max Top-1 Sem | Threshold | Above Threshold |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `mantra_atomic` | `semantic` | 0.83835 | 0.83754 | 0.87294 | 0.79673 | 0.8383 | 0.8729 | 0.1500 | 8/8 |
| `mantra_atomic` | `bm25` | 24.34680 | 20.94078 | 36.04763 | 16.68664 | — | — | — | 0/8 |
| `mantra_atomic` | `hybrid` | 0.01086 | 0.01222 | 0.01270 | 0.00820 | 0.8333 | 0.8729 | 0.0120 | 5/8 |
| `pada_granular` | `semantic` | 0.81760 | 0.81237 | 0.85901 | 0.78423 | 0.8176 | 0.8590 | 0.1500 | 8/8 |
| `pada_granular` | `bm25` | 20.59367 | 18.05934 | 31.56600 | 10.88797 | — | — | — | 0/8 |
| `pada_granular` | `hybrid` | 0.01129 | 0.01046 | 0.01566 | 0.00820 | 0.8178 | 0.8590 | 0.0120 | 4/8 |
| `sukta_context` | `semantic` | 0.83093 | 0.83219 | 0.87101 | 0.78495 | 0.8309 | 0.8710 | 0.1500 | 8/8 |
| `sukta_context` | `bm25` | 25.75538 | 21.09379 | 39.08632 | 16.33599 | — | — | — | 0/8 |
| `sukta_context` | `hybrid` | 0.01133 | 0.01196 | 0.01589 | 0.00820 | 0.8258 | 0.8710 | 0.0120 | 3/8 |

## 6. Representative Retrieval Failures & Diagnostic Causes

### 1. `dev_dei_02` (`dev` | `devanagari` | `deity` | `mantra_atomic/hybrid`)

- **Query**: युद्धकवच (वर्म देवता) की स्तुति वाला ऋग्वेद का एकमात्र मन्त्र कौन सा है?
- **Expected**: `['RV 6.75.1']`
- **Top-5 Retrieved**: `['RV 7.31.6', 'RV 8.45.21', 'RV 1.22.5', 'RV 1.76.1', 'RV 1.111.5']` (top1 score=`0.01186`)
- **Metrics**: `Recall@10=0.0000`, `MRR=0.0000`, `FailureType=complete_miss_top10`
- **Likely Cause**: Structured deity constraint spans rare Sanskrit entity labels or multiple verses; unfiltered hybrid retrieval ranked topically overlapping chunks (['RV 7.31.6', 'RV 8.45.21', 'RV 1.22.5']) higher.

### 2. `dev_ris_02` (`dev` | `devanagari` | `rishi` | `mantra_atomic/hybrid`)

- **Query**: आङ्गिरस संवनन ऋषि द्वारा दृष्ट ऋग्वेद के समग्र चार मन्त्र कौन से हैं?
- **Expected**: `['RV 10.191.1', 'RV 10.191.2', 'RV 10.191.3', 'RV 10.191.4']`
- **Top-5 Retrieved**: `['RV 1.50.4', 'RV 9.10.6', 'RV 7.35.4', 'RV 8.63.1', 'RV 1.154.4']` (top1 score=`0.00820`)
- **Metrics**: `Recall@10=0.0000`, `MRR=0.0000`, `FailureType=complete_miss_top10`
- **Likely Cause**: Structured rishi constraint spans rare Sanskrit entity labels or multiple verses; unfiltered hybrid retrieval ranked topically overlapping chunks (['RV 1.50.4', 'RV 9.10.6', 'RV 7.35.4']) higher.

### 3. `test_cha_01` (`test` | `english` | `chandas` | `mantra_atomic/hybrid`)

- **Query**: Which single Rigveda mantra is composed in the rare mahabrhati meter?
- **Expected**: `['RV 8.35.23']`
- **Top-5 Retrieved**: `['RV 7.99.6', 'RV 1.168.10', 'RV 1.31.13', 'RV 7.96.1', 'RV 1.133.2']` (top1 score=`0.01639`)
- **Metrics**: `Recall@10=0.0000`, `MRR=0.0000`, `FailureType=complete_miss_top10`
- **Likely Cause**: Structured chandas constraint spans rare Sanskrit entity labels or multiple verses; unfiltered hybrid retrieval ranked topically overlapping chunks (['RV 7.99.6', 'RV 1.168.10', 'RV 1.31.13']) higher.

### 4. `test_cha_04` (`test` | `sanskrit_oriented` | `chandas` | `mantra_atomic/hybrid`)

- **Query**: In the Purusha hymn (Mandala 10 Sukta 90), which single final mantra shifts from anustup to tristup chandas?
- **Expected**: `['RV 10.90.16']`
- **Top-5 Retrieved**: `['RV 10.89.18', 'RV 10.135.3', 'RV 10.90.15', 'RV 10.90.2', 'RV 10.95.1']` (top1 score=`0.01613`)
- **Metrics**: `Recall@10=0.0000`, `MRR=0.0000`, `FailureType=complete_miss_top10`
- **Likely Cause**: Structured chandas constraint spans rare Sanskrit entity labels or multiple verses; unfiltered hybrid retrieval ranked topically overlapping chunks (['RV 10.89.18', 'RV 10.135.3', 'RV 10.90.15']) higher.

### 5. `dev_cha_01` (`dev` | `english` | `chandas` | `mantra_atomic/semantic`)

- **Query**: Which single Rigveda mantra is composed in the rare tanusira meter?
- **Expected**: `['RV 1.120.5']`
- **Top-5 Retrieved**: `['RV 1.168.10', 'RV 7.99.6', 'RV 3.55.22', 'RV 10.97.10', 'RV 8.46.19']` (top1 score=`0.83881`)
- **Metrics**: `Recall@10=0.0000`, `MRR=0.0000`, `FailureType=complete_miss_top10`
- **Likely Cause**: Dense e5-small embeddings prioritize topical hymn prose over structured Anukramani metadata (chandas) without explicit KG/SQLite metadata pre-filtering; top hits were ['RV 1.168.10', 'RV 7.99.6', 'RV 3.55.22'].

### 6. `dev_cha_02` (`dev` | `devanagari` | `chandas` | `mantra_atomic/semantic`)

- **Query**: ऋग्वेद में वर्धमाना छन्द (vardhamānā chandas) में रचित दो मन्त्र कौन से हैं?
- **Expected**: `['RV 6.16.1', 'RV 6.16.6']`
- **Top-5 Retrieved**: `['RV 6.38.4', 'RV 1.95.11', 'RV 10.65.5', 'RV 5.64.1', 'RV 7.61.4']` (top1 score=`0.83498`)
- **Metrics**: `Recall@10=0.0000`, `MRR=0.0000`, `FailureType=complete_miss_top10`
- **Likely Cause**: Dense e5-small embeddings prioritize topical hymn prose over structured Anukramani metadata (chandas) without explicit KG/SQLite metadata pre-filtering; top hits were ['RV 6.38.4', 'RV 1.95.11', 'RV 10.65.5'].

### 7. `dev_cha_03` (`dev` | `iast` | `chandas` | `mantra_atomic/semantic`)

- **Query**: Which two Rigveda mantras are composed in pipīlikamadhyā chandas?
- **Expected**: `['RV 10.105.2', 'RV 10.105.7']`
- **Top-5 Retrieved**: `['RV 7.57.2', 'RV 3.51.9', 'RV 8.7.19', 'RV 10.88.15', 'RV 2.31.5']` (top1 score=`0.84795`)
- **Metrics**: `Recall@10=0.0000`, `MRR=0.0000`, `FailureType=complete_miss_top10`
- **Likely Cause**: Dense e5-small embeddings prioritize topical hymn prose over structured Anukramani metadata (chandas) without explicit KG/SQLite metadata pre-filtering; top hits were ['RV 7.57.2', 'RV 3.51.9', 'RV 8.7.19'].

### 8. `dev_cha_04` (`dev` | `sanskrit_oriented` | `chandas` | `mantra_atomic/semantic`)

- **Query**: Within sukta 10.191 (sañjñāna), which single mantra is composed in tristup chandas rather than anustup?
- **Expected**: `['RV 10.191.3']`
- **Top-5 Retrieved**: `['RV 8.13.18', 'RV 8.92.21', 'RV 6.49.1', 'RV 10.132.2', 'RV 1.171.1']` (top1 score=`0.85564`)
- **Metrics**: `Recall@10=0.0000`, `MRR=0.0000`, `FailureType=complete_miss_top10`
- **Likely Cause**: Dense e5-small embeddings prioritize topical hymn prose over structured Anukramani metadata (chandas) without explicit KG/SQLite metadata pre-filtering; top hits were ['RV 8.13.18', 'RV 8.92.21', 'RV 6.49.1'].

### 9. `dev_dei_02` (`dev` | `devanagari` | `deity` | `mantra_atomic/semantic`)

- **Query**: युद्धकवच (वर्म देवता) की स्तुति वाला ऋग्वेद का एकमात्र मन्त्र कौन सा है?
- **Expected**: `['RV 6.75.1']`
- **Top-5 Retrieved**: `['RV 8.45.21', 'RV 1.111.5', 'RV 8.6.31', 'RV 10.128.2', 'RV 8.96.7']` (top1 score=`0.82541`)
- **Metrics**: `Recall@10=0.0000`, `MRR=0.0000`, `FailureType=complete_miss_top10`
- **Likely Cause**: Dense e5-small embeddings prioritize topical hymn prose over structured Anukramani metadata (deity) without explicit KG/SQLite metadata pre-filtering; top hits were ['RV 8.45.21', 'RV 1.111.5', 'RV 8.6.31'].

### 10. `dev_dei_02` (`dev` | `devanagari` | `deity` | `mantra_atomic/bm25`)

- **Query**: युद्धकवच (वर्म देवता) की स्तुति वाला ऋग्वेद का एकमात्र मन्त्र कौन सा है?
- **Expected**: `['RV 6.75.1']`
- **Top-5 Retrieved**: `['RV 1.22.5', 'RV 1.76.1', 'RV 4.24.1', 'RV 1.120.1', 'RV 10.108.3']` (top1 score=`28.58954`)
- **Metrics**: `Recall@10=0.0000`, `MRR=0.0000`, `FailureType=complete_miss_top10`
- **Likely Cause**: Structured deity constraint spans rare Sanskrit entity labels or multiple verses; unfiltered bm25 retrieval ranked topically overlapping chunks (['RV 1.22.5', 'RV 1.76.1', 'RV 4.24.1']) higher.

### 11. `dev_ris_01` (`dev` | `english` | `rishi` | `mantra_atomic/bm25`)

- **Query**: Which two Rigveda mantras are attributed by the Anukramani exclusively to the woman seer Lopamudra?
- **Expected**: `['RV 1.179.1', 'RV 1.179.2']`
- **Top-5 Retrieved**: `['RV 1.179.4', 'RV 1.131.3', 'RV 1.28.2', 'RV 10.50.7', 'RV 1.33.12']` (top1 score=`24.11390`)
- **Metrics**: `Recall@10=0.0000`, `MRR=0.0000`, `FailureType=complete_miss_top10`
- **Likely Cause**: Structured rishi constraint spans rare Sanskrit entity labels or multiple verses; unfiltered bm25 retrieval ranked topically overlapping chunks (['RV 1.179.4', 'RV 1.131.3', 'RV 1.28.2']) higher.

### 12. `dev_ris_02` (`dev` | `devanagari` | `rishi` | `mantra_atomic/semantic`)

- **Query**: आङ्गिरस संवनन ऋषि द्वारा दृष्ट ऋग्वेद के समग्र चार मन्त्र कौन से हैं?
- **Expected**: `['RV 10.191.1', 'RV 10.191.2', 'RV 10.191.3', 'RV 10.191.4']`
- **Top-5 Retrieved**: `['RV 1.50.4', 'RV 7.35.4', 'RV 1.154.4', 'RV 4.12.3', 'RV 1.95.11']` (top1 score=`0.83862`)
- **Metrics**: `Recall@10=0.0000`, `MRR=0.0000`, `FailureType=complete_miss_top10`
- **Likely Cause**: Dense e5-small embeddings prioritize topical hymn prose over structured Anukramani metadata (rishi) without explicit KG/SQLite metadata pre-filtering; top hits were ['RV 1.50.4', 'RV 7.35.4', 'RV 1.154.4'].

### 13. `dev_ris_02` (`dev` | `devanagari` | `rishi` | `mantra_atomic/bm25`)

- **Query**: आङ्गिरस संवनन ऋषि द्वारा दृष्ट ऋग्वेद के समग्र चार मन्त्र कौन से हैं?
- **Expected**: `['RV 10.191.1', 'RV 10.191.2', 'RV 10.191.3', 'RV 10.191.4']`
- **Top-5 Retrieved**: `['RV 9.10.6', 'RV 8.63.1', 'RV 3.5.1', 'RV 5.12.4', 'RV 10.50.3']` (top1 score=`36.77327`)
- **Metrics**: `Recall@10=0.0000`, `MRR=0.0000`, `FailureType=complete_miss_top10`
- **Likely Cause**: Structured rishi constraint spans rare Sanskrit entity labels or multiple verses; unfiltered bm25 retrieval ranked topically overlapping chunks (['RV 9.10.6', 'RV 8.63.1', 'RV 3.5.1']) higher.

### 14. `dev_ris_03` (`dev` | `iast` | `rishi` | `mantra_atomic/semantic`)

- **Query**: Which seven mantras of Rigveda Mandala 10 were seen by Rishi parameṣṭhī prajāpatiḥ?
- **Expected**: `['RV 10.129.1', 'RV 10.129.2', 'RV 10.129.3', 'RV 10.129.4', 'RV 10.129.5', 'RV 10.129.6', 'RV 10.129.7']`
- **Top-5 Retrieved**: `['RV 10.47.6', 'RV 10.164.1', 'RV 10.130.7', 'RV 9.92.4', 'RV 10.66.15']` (top1 score=`0.85743`)
- **Metrics**: `Recall@10=0.0000`, `MRR=0.0000`, `FailureType=complete_miss_top10`
- **Likely Cause**: Dense e5-small embeddings prioritize topical hymn prose over structured Anukramani metadata (rishi) without explicit KG/SQLite metadata pre-filtering; top hits were ['RV 10.47.6', 'RV 10.164.1', 'RV 10.130.7'].

### 15. `dev_ris_04` (`dev` | `sanskrit_oriented` | `rishi` | `mantra_atomic/semantic`)

- **Query**: Which eight Rigveda mantras have rishi ambhrni vak?
- **Expected**: `['RV 10.125.1', 'RV 10.125.2', 'RV 10.125.3', 'RV 10.125.4', 'RV 10.125.5', 'RV 10.125.6', 'RV 10.125.7', 'RV 10.125.8']`
- **Top-5 Retrieved**: `['RV 8.99.6', 'RV 8.96.1', 'RV 6.7.6', 'RV 10.60.12', 'RV 8.71.11']` (top1 score=`0.85123`)
- **Metrics**: `Recall@10=0.0000`, `MRR=0.0000`, `FailureType=complete_miss_top10`
- **Likely Cause**: Dense e5-small embeddings prioritize topical hymn prose over structured Anukramani metadata (rishi) without explicit KG/SQLite metadata pre-filtering; top hits were ['RV 8.99.6', 'RV 8.96.1', 'RV 6.7.6'].

## 7. Source Attribution, Edition & Licensing Metadata

| Source ID | Source Name | Edition | License | Attribution |
|---|---|---|---|---|
| `dcs_conllu` | Digital Corpus of Sanskrit (DCS) — Ṛgveda CoNLL-U | OliverHellwig/sanskrit (dcs/data/conllu/files/Ṛgveda) + sanskrit-texts/rigveda (LREC 2018) | CC BY 4.0 / CC BY 3.0 | Oliver Hellwig & Heinrich Hettrich (2018), Digital Corpus of Sanskrit / Multi-layer Annotation of the Ṛgveda (CC BY 4.0 / CC BY 3.0). |
| `dharmic_data_rv` | DharmicData — Rigveda Devanagari JSON | bhavykhatri/DharmicData Rigveda | ODbL v1.0 | bhavykhatri/DharmicData Rigveda JSON corpus (ODC Open Database License v1.0). |
| `vedaweb_addressees` | VedaWeb (addressees) | Rigveda - Addressees (VedaWeb edition 2020) | CC BY 4.0 | Cologne Center for eHumanities (CCeH), VedaWeb Project — Rigveda - Addressees [Karl Friedrich Geldner, Prof. Dr. Daniel Kölligan] (CC BY 4.0) |
| `vedaweb_aufrecht` | VedaWeb (aufrecht) | Ṛgveda-Saṃhitā (VedaWeb edition 2020, 2023) | CC BY-NC-SA 4.0 | Cologne Center for eHumanities (CCeH), VedaWeb Project — Ṛgveda-Saṃhitā [Dr. Dieter Gunkel, Prof. Dr. Kevin M. Ryan] (CC BY-NC-SA 4.0) |
| `vedaweb_eichler` | VedaWeb (eichler) | Ṛgveda-Saṁhitā (VedaWeb edition 2020, 2023, 2024) | CC BY-NC-SA 4.0 | Cologne Center for eHumanities (CCeH), VedaWeb Project — Ṛgveda-Saṁhitā [Prof. Dr. Daniel Kölligan, Detlef Eichler] (CC BY-NC-SA 4.0) |
| `vedaweb_elizarenkova` | VedaWeb (elizarenkova) | Rigveda : Ṛgvēdasaṃhitā (VedaWeb edition 2020, 2023) | CC BY-NC-SA 4.0 | Cologne Center for eHumanities (CCeH), VedaWeb Project — Rigveda : Ṛgvēdasaṃhitā [Tatyana Yakovlevna Elizarenkova, Jakob Halfmann] (CC BY-NC-SA 4.0) |
| `vedaweb_geldner` | VedaWeb (geldner) | Der Rig-Veda, Part 1-3: Aus dem Sanskrit ins Deutsche Übersetzt und mit einem laufenden Kommentar versehen von Karl Friedrich Geldner (VedaWeb edition 2020, 2023) | CC BY-NC-SA 4.0 | Cologne Center for eHumanities (CCeH), VedaWeb Project — Der Rig-Veda, Part 1-3: Aus dem Sanskrit ins Deutsche Übersetzt und mit einem laufenden Kommentar versehen von Karl Friedrich Geldner [Karl Friedrich Geldner, Prof. Dr. Daniel Kölligan, Jakob Halfmann, Natalie Korobzow] (CC BY-NC-SA 4.0) |
| `vedaweb_grassmann` | VedaWeb (grassmann) | Rig-Veda (VedaWeb edition 2020, 2023) | CC BY-NC-SA 4.0 | Cologne Center for eHumanities (CCeH), VedaWeb Project — Rig-Veda [Herrmann Grassmann, Prof. Dr. Daniel Kölligan, Jakob Halfmann, Natalie Korobzow] (CC BY-NC-SA 4.0) |
| `vedaweb_griffith` | VedaWeb (griffith) | The Hymns of the Rigveda — Translated with a popular commentary by (VedaWeb edition 2020, 2023) | CC BY-NC-SA 4.0 | Cologne Center for eHumanities (CCeH), VedaWeb Project — The Hymns of the Rigveda — Translated with a popular commentary by [Ralph T. Griffith, Jakob Halfmann] (CC BY-NC-SA 4.0) |
| `vedaweb_lubotsky` | VedaWeb (lubotsky) | A Rgvedic word concordance (VedaWeb edition 2020) | CC BY-NC-SA 4.0 | Cologne Center for eHumanities (CCeH), VedaWeb Project — A Rgvedic word concordance [Dr. Dieter Gunkel, Prof. Dr. Kevin M. Ryan] (CC BY-NC-SA 4.0) |
| `vedaweb_macdonell` | VedaWeb (macdonell) | Hymns from the Rigveda — Selected and Metrically Translated (VedaWeb edition 2020, 2023) | CC BY-NC-SA 4.0 | Cologne Center for eHumanities (CCeH), VedaWeb Project — Hymns from the Rigveda — Selected and Metrically Translated [Arthur A. Macdonell, Prof. Dr. Daniel Kölligan, Jakob Halfmann, Natalie Korobzow] (CC BY-NC-SA 4.0) |
| `vedaweb_mueller` | VedaWeb (mueller) | Vedic Hymns — Part 1. Hymns to the Maruts, Rudra, Vâyu and Vâta. (VedaWeb edition 2020, 2023) | CC BY-NC-SA 4.0 | Cologne Center for eHumanities (CCeH), VedaWeb Project — Vedic Hymns — Part 1. Hymns to the Maruts, Rudra, Vâyu and Vâta. [Max Müller, Prof. Dr. Daniel Kölligan, Jakob Halfmann, Natalie Korobzow] (CC BY-NC-SA 4.0) |
| `vedaweb_oldenberg` | VedaWeb (oldenberg) | Vedic Hymns — Part 2. Hymns to Agni (Mandalas I-V) (VedaWeb edition 2020, 2023) | CC BY-NC-SA 4.0 | Cologne Center for eHumanities (CCeH), VedaWeb Project — Vedic Hymns — Part 2. Hymns to Agni (Mandalas I-V) [Hermann Oldenberg, Prof. Dr. Daniel Kölligan, Jakob Halfmann, Natalie Korobzow] (CC BY-NC-SA 4.0) |
| `vedaweb_otto` | VedaWeb (otto) | Varuna-Hymnen des Rig-Veda — Übersetzt von (VedaWeb edition 2020, 2023) | CC BY-NC-SA 4.0 | Cologne Center for eHumanities (CCeH), VedaWeb Project — Varuna-Hymnen des Rig-Veda — Übersetzt von [Rudolf Otto, Prof. Dr. Daniel Kölligan, Jakob Halfmann, Natalie Korobzow] (CC BY-NC-SA 4.0) |
| `vedaweb_padapatha` | VedaWeb (padapatha) | Ṛgvedasaṃhitā, Padapāṭha (VedaWeb edition 2020) | CC BY-NC-SA 4.0 | Cologne Center for eHumanities (CCeH), VedaWeb Project — Ṛgvedasaṃhitā, Padapāṭha [Dr. Dieter Gunkel, Prof. Dr. Kevin M. Ryan] (CC BY-NC-SA 4.0) |
| `vedaweb_renou` | VedaWeb (renou) | Études védiques et pāṇinéennes (VedaWeb edition 2020, 2023) | CC BY-NC-SA 4.0 | Cologne Center for eHumanities (CCeH), VedaWeb Project — Études védiques et pāṇinéennes [Louis Renou, Prof. Dr. Daniel Kölligan, Jakob Halfmann, Natalie Korobzow] (CC BY-NC-SA 4.0) |
| `vedaweb_stanza_properties` | VedaWeb (stanza_properties) | Rigveda - Stanza Properties (VedaWeb edition 2020) | CC BY 4.0 | Cologne Center for eHumanities (CCeH), VedaWeb Project — Rigveda - Stanza Properties [Hermann Grassmann, Hermann Oldenberg, Walther Wüst, Dr. Dieter Gunkel, Dr. Salvatore Scarlata] (CC BY 4.0) |
| `vedaweb_strata` | VedaWeb (strata) | Rigveda - Strata Information (VedaWeb edition 2020) | CC BY 4.0 | Cologne Center for eHumanities (CCeH), VedaWeb Project — Rigveda - Strata Information [Edward Vernon Arnold, Dr. Dieter Gunkel, Prof. Dr. Kevin M. Ryan] (CC BY 4.0) |
| `vedaweb_vnh` | VedaWeb (vnh) | The Rigveda - Metrically Restored Text (VedaWeb edition 2020) | CC BY-NC-SA 4.0 | Cologne Center for eHumanities (CCeH), VedaWeb Project — The Rigveda - Metrically Restored Text [Dr. Dieter Gunkel, Prof. Dr. Kevin M. Ryan] (CC BY-NC-SA 4.0) |
| `vedaweb_zurich` | VedaWeb (zurich) | Rigveda - University of Zurich (VedaWeb edition 2020, 2023, 2024) | CC BY 4.0 | Cologne Center for eHumanities (CCeH), VedaWeb Project — Rigveda - University of Zurich [Jakob Halfmann, Natalie Korobzow, Antje Casaretto, Anna Fischer, Pascal Coenen] (CC BY 4.0) |
| `wilson_archive` | Rig-Veda-Sanhitā (H.H. Wilson Public-Domain Scans) | Trübner & Co. / Wm. H. Allen / Ashtekar Poona 1854–1888 (Vols. 1–6) | Public Domain | Horace Hayman Wilson (1850–1888), Rig-Veda-Sanhitá: A Collection of Ancient Hindu Hymns (following Sāyaṇācārya), Internet Archive Public Domain scans. |
| `wsc2023_anukramani` | WSC2023 Digital Rig Vedic Index (Anukramaṇī) | WSC 2023 Computational Sanskrit & Digital Humanities | Apache-2.0 | Akavarapu & Bhattacharya (2023), Creation of a Digital Rig Vedic Index (Anukramani), WSC 2023 (Apache-2.0). |

### Artifact Integrity (SHA-256 Verified Before vs. After)

| Artifact | SHA-256 (Before == After) |
|---|---|
| `vedaquery.db` | `697947fab5fa8c1f0f200e5bbd934a9788135136039d5d3a45aea6d9ae0fca81` |
| `vedaquery_kg.db` | `f85fbf616b1033f2ed5be31a9f312457a37ad2c44f36fcccd831d4ca97909573` |
| `indices/mantra_atomic/faiss.index` | `60d5b50af3bd55c2732d0d0ec5d3a269ddd3d909f65277d06076f168948a483e` |
| `indices/mantra_atomic/chunks.db` | `d3ec8c0e19483348bcc9dc02bcb044e71599a0a6b34c02b8dff235ba7b858700` |
| `indices/mantra_atomic/bm25_index.pkl` | `4040c268fee4eff4e132d40205c29c1a8fdfb1ed2a4aa460d46100ba34ccac3c` |
| `indices/mantra_atomic/manifest.json` | `64861586d861d583244937e2bb8610d56984dcc12721573e593b4797bc9ad743` |
| `indices/pada_granular/faiss.index` | `bb00d16184d9ebffe8d75a479e12c16755124e0a64320c4c0e1fc882bd04d01d` |
| `indices/pada_granular/chunks.db` | `cd1d3c1bc3d4381ba009dfcec638a6af3c4a3c14f9307af166a79d8b168bb390` |
| `indices/pada_granular/bm25_index.pkl` | `42fd0f6d7cbfcb7f7bfacc678ca17b4b9c314da6a743ad66d1045f458c69dee4` |
| `indices/pada_granular/manifest.json` | `64d50d871ede0641064f0740e1be7f4d4dbf5ab11f243555e424e8b70c94fc33` |
| `indices/sukta_context/faiss.index` | `000b39856b811f10e2af9adeb01df9a1be9a8e0870859154e437eca85f9d8233` |
| `indices/sukta_context/chunks.db` | `f33f7f41dbd370b26e45de64b9472677a3deb0056749f5a480e0c506e1748d1f` |
| `indices/sukta_context/bm25_index.pkl` | `b2672a4ea4e624e2ce434fa63c7e658e0c04e6d09987adf8ff02d1bb749a236b` |
| `indices/sukta_context/manifest.json` | `10a41a999d53e24983b99bfbf99215b7fb12db442963a86d9ed2dc22d9c16f0d` |

## 8. Limitations

- Baseline embedding sensitivity: dense semantic retrieval with intfloat/multilingual-e5-small on mantra_atomic achieved MRR 0.403 vs BM25 0.772 and Hybrid RRF 0.660, showing that equal 0.5/0.5 RRF weights allow noisy cross-script e5-small ranks to dilute strong lexical BM25 hits.
- Anukramani metadata queries (Rishi, Devata, Chandas) were evaluated purely via vector+BM25 retrieval without KG/SQLite pre-filtering, so rare meters (e.g. dhṛtiḥ, vardhamānā) or full multi-mantra Rishi hymns (4-10 verses) are underrepresented in pure text retrieval.
- Abstention calibration gap: current config threshold abstention_min_rrf_score=0.012 was triggered by insufficient-evidence queries on mantra_atomic/hybrid (5/8 scored above threshold, max_top1=0.01270), because RRF scores depend only on ranks (1/(k+rank)), not absolute semantic similarity.
- Binary first-coverage chunk nDCG@K treats each sukta_context window as a single relevant unit even when one 3-mantra window covers multiple expected verses simultaneously, making Recall@5/10 more informative than chunk-level nDCG@K for sukta_context multi-mantra sets.
- Dataset size (64 stratified queries: 32 dev, 32 test) provides strong diagnostic coverage across all 4 scripts/languages and 7 categories, but remains a curated baseline slice of the 10,552-mantra Rigveda.

## 9. Recommendations for Phase 3

- Use `mantra_atomic` + `hybrid` (RRF) as the primary Phase 3 dense+lexical baseline (overall R@10=0.780, MRR=0.660, nDCG@10=0.650), supplemented by `sukta_context` only for multi-verse synthesis.
- Integrate Knowledge Graph + SQLite MetadataFilter routing into the Phase 3 query planner BEFORE hybrid scoring whenever Rishi, Devata, or Chandas constraints are detected in the query.
- Replace raw RRF score thresholding for Phase 3 abstention with a dual gate using underlying dense cosine similarity (mean abstain top1 semantic on mantra_atomic=0.8383, max=0.8729) AND BM25 lexical hit confirmation (or cross-encoder reranker).
- In Phase 3 / embedding comparison stage, sequentially benchmark Qwen3-Embedding-0.6B and BGE-M3 against the fixed held-out `test` split (n=32) using identical metrics to measure gains on Devanagari and Sanskrit-oriented queries without modifying dev tuning.
