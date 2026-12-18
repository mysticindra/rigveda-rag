# VedaQuery Phase 3: Grounded RAG, Reranking, Citation Verification & Abstention Report

- **Generated (UTC):** 2026-11-12T07:10:06.358964+00:00
- **Index Strategy:** `mantra_atomic` (hybrid semantic=0.35, bm25=0.65)
- **Reranker:** `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` (top_n=20 -> top_k=5)
- **LLM Baseline:** `huggingface_local:Qwen/Qwen2-1.5B-Instruct` (deterministic greedy, `max_new_tokens=180`)
- **Pre/Post Artifact Integrity:** `VERIFIED UNCHANGED` (12 files verified)

## 1. Hardware & Sequential Memory Telemetry

| Metric | Measured Value |
|---|---|
| GPU | NVIDIA GeForce RTX 3050 6GB Laptop GPU (6.44 GB VRAM total / 5.41 GB free) |
| System RAM | 16.8 GB total / 6.8 GB free |
| Stage 1 Embedder (`intfloat/multilingual-e5-small`) | device=`cpu`, load=6.371s, batch_total=50.86s |
| Stage 2 Reranker (`cross-encoder/mmarco-mMiniLMv2-L12-H384-v1`) | device=`cuda`, load=5.664s, peak_ram=1790.2 MB, peak_vram=558.24 MB, batch_total=26.68s |
| Stage 3 Generator (`Qwen/Qwen2-1.5B-Instruct`) | device=`cuda`, load=10.253s, peak_ram=5057.34 MB, peak_vram=3216.74 MB, batch_total=803.72s |

## 2. Dev vs. Held-Out Test Performance Summary

| Metric Dimension | Dev Split (n=32) | Held-Out Test Split (n=32) | Combined (n=64) |
|---|---|---|---|
| Retrieval Recall@5 | 0.9407 | 0.7834 | 0.8621 |
| Retrieval Recall@10 | 0.9821 | 0.8571 | 0.9196 |
| Retrieval MRR@5 | 0.9464 | 0.8155 | 0.8810 |
| Retrieval nDCG@5 | 0.9325 | 0.8261 | 0.8793 |
| Abstention Accuracy | 1.0000 (TP=4, FP=0, FN=0) | 0.9688 (TP=3, FP=0, FN=1) | 0.9844 |
| Abstention Precision / Recall / F1 | 1.0000 / 1.0000 / 1.0000 | 1.0000 / 0.7500 / 0.8571 | 1.0000 / 0.8750 / 0.9333 |
| Citation Presence Rate (LLM output) | 0.6786 | 0.7857 | 0.7321 |
| Dim 1: Citation Existence Rate | 0.6786 | 0.7857 | 0.7321 |
| Dim 2: Citation Grounded-in-Retrieved Rate | 0.6786 | 0.7857 | 0.7321 |
| Dim 2: Final Verified Source Recall@5 | 0.8085 | 0.5328 | 0.6706 |
| Dim 3: Answer Faithfulness (deterministic overlap) | 0.5490 | 0.4605 | 0.5048 |
| Dim 4: Factual Score (all / answerable) | 0.7263 / 0.6872 | 0.5392 / 0.5091 | 0.6327 / 0.5981 |
| Rejected Hallucinated / Ungrounded Citations Stripped | 0 | 0 | 0 |
| Unverified Quote Warnings | 1 | 2 | 3 |
| Mean Per-Query Latency (Rerank / Gen ms) | 354.6 / 13403.6 | 168.0 / 14079.2 | 261.3 / 13741.4 |

## 3. Held-Out Test Split Breakdown by Query Language & Category

### By Language (Held-Out Test)
| Language | Queries | Recall@5 | MRR@5 | Abstention Acc | Faithfulness |
|---|---|---|---|---|---|
| devanagari | 8 | 0.6020 | 0.6429 | 1.0000 | 0.4559 |
| english | 8 | 0.6667 | 0.7143 | 0.8750 | 0.5246 |
| iast | 8 | 0.9365 | 1.0000 | 1.0000 | 0.3989 |
| sanskrit_oriented | 8 | 0.9286 | 0.9048 | 1.0000 | 0.4627 |

### By Category (Held-Out Test)
| Category | Queries | Recall@5 | MRR@5 | Abstention Acc | Faithfulness |
|---|---|---|---|---|---|
| chandas | 4 | 0.7500 | 0.5833 | 1.0000 | 0.3493 |
| deity | 5 | 0.8667 | 1.0000 | 1.0000 | 0.3088 |
| factual | 6 | 0.8333 | 0.7500 | 1.0000 | 0.5453 |
| insufficient_evidence | 4 | 0.0000 | 0.0000 | 0.7500 | 0.9651 |
| multi_mantra | 4 | 0.5000 | 0.5000 | 1.0000 | 0.3954 |
| rishi | 4 | 0.6508 | 1.0000 | 1.0000 | 0.6001 |
| specific_mantra | 5 | 1.0000 | 1.0000 | 1.0000 | 0.1362 |

## 4. Per-Query Diagnostics & Failures (Combined Dev + Held-Out Test)

Queries with `Recall@5 < 1.0`, incorrect abstention, or rejected citations:

- `dev_ris_03` (dev/rishi/iast, route=`metadata_kg_filter`): abstained=False (expected=False), R@5=0.7143, exp=['RV 10.129.1', 'RV 10.129.2', 'RV 10.129.3', 'RV 10.129.4', 'RV 10.129.5', 'RV 10.129.6', 'RV 10.129.7'], got5=['RV 10.129.1', 'RV 10.129.2', 'RV 10.129.3', 'RV 10.129.4', 'RV 10.129.5'], rejected=[]
- `dev_ris_04` (dev/rishi/sanskrit_oriented, route=`metadata_kg_filter`): abstained=False (expected=False), R@5=0.625, exp=['RV 10.125.1', 'RV 10.125.2', 'RV 10.125.3', 'RV 10.125.4', 'RV 10.125.5', 'RV 10.125.6', 'RV 10.125.7', 'RV 10.125.8'], got5=['RV 10.125.1', 'RV 10.125.2', 'RV 10.125.3', 'RV 10.125.4', 'RV 10.125.5'], rejected=[]
- `dev_mul_01` (dev/multi_mantra/english, route=`hybrid_with_metadata_boost`): abstained=False (expected=False), R@5=0.3333, exp=['RV 1.154.1', 'RV 1.154.2', 'RV 1.154.3', 'RV 1.154.4', 'RV 1.154.5', 'RV 1.154.6'], got5=['RV 1.154.1', 'RV 6.49.13', 'RV 1.22.18', 'RV 1.22.16', 'RV 1.154.3'], rejected=[]
- `dev_mul_04` (dev/multi_mantra/sanskrit_oriented, route=`hybrid_with_metadata_boost`): abstained=False (expected=False), R@5=0.6667, exp=['RV 10.129.1', 'RV 10.129.2', 'RV 10.129.3'], got5=['RV 10.129.1', 'RV 10.129.2', 'RV 10.129.7', 'RV 10.181.2', 'RV 10.129.5'], rejected=[]
- `test_fac_04` (test/factual/devanagari, route=`hybrid_with_metadata_boost`): abstained=False (expected=False), R@5=0.0, exp=['RV 7.86.4'], got5=['RV 7.34.24', 'RV 7.57.4', 'RV 4.55.1', 'RV 8.44.18', 'RV 7.88.1'], rejected=[]
- `test_dei_01` (test/deity/english, route=`metadata_kg_filter`): abstained=False (expected=False), R@5=0.8333, exp=['RV 10.146.1', 'RV 10.146.2', 'RV 10.146.3', 'RV 10.146.4', 'RV 10.146.5', 'RV 10.146.6'], got5=['RV 10.146.1', 'RV 10.146.2', 'RV 10.146.3', 'RV 10.146.4', 'RV 10.146.5'], rejected=[]
- `test_dei_02` (test/deity/devanagari, route=`metadata_kg_filter`): abstained=False (expected=False), R@5=0.5, exp=['RV 7.103.1', 'RV 7.103.2', 'RV 7.103.3', 'RV 7.103.4', 'RV 7.103.5', 'RV 7.103.6', 'RV 7.103.7', 'RV 7.103.8', 'RV 7.103.9', 'RV 7.103.10'], got5=['RV 7.103.1', 'RV 7.103.8', 'RV 7.103.4', 'RV 7.103.10', 'RV 7.103.9'], rejected=[]
- `test_ris_01` (test/rishi/english, route=`metadata_kg_filter`): abstained=False (expected=False), R@5=0.8333, exp=['RV 5.28.1', 'RV 5.28.2', 'RV 5.28.3', 'RV 5.28.4', 'RV 5.28.5', 'RV 5.28.6'], got5=['RV 5.28.1', 'RV 5.28.2', 'RV 5.28.3', 'RV 5.28.4', 'RV 5.28.5'], rejected=[]
- `test_ris_02` (test/rishi/devanagari, route=`metadata_kg_filter`): abstained=False (expected=False), R@5=0.7143, exp=['RV 8.91.1', 'RV 8.91.2', 'RV 8.91.3', 'RV 8.91.4', 'RV 8.91.5', 'RV 8.91.6', 'RV 8.91.7'], got5=['RV 8.91.1', 'RV 8.91.2', 'RV 8.91.3', 'RV 8.91.4', 'RV 8.91.5'], rejected=[]
- `test_ris_03` (test/rishi/iast, route=`metadata_kg_filter`): abstained=False (expected=False), R@5=0.5556, exp=['RV 10.75.1', 'RV 10.75.2', 'RV 10.75.3', 'RV 10.75.4', 'RV 10.75.5', 'RV 10.75.6', 'RV 10.75.7', 'RV 10.75.8', 'RV 10.75.9'], got5=['RV 10.75.1', 'RV 10.75.4', 'RV 10.75.6', 'RV 10.75.7', 'RV 10.75.3'], rejected=[]
- `test_ris_04` (test/rishi/sanskrit_oriented, route=`metadata_kg_filter`): abstained=False (expected=False), R@5=0.5, exp=['RV 10.121.1', 'RV 10.121.2', 'RV 10.121.3', 'RV 10.121.4', 'RV 10.121.5', 'RV 10.121.6', 'RV 10.121.7', 'RV 10.121.8', 'RV 10.121.9', 'RV 10.121.10'], got5=['RV 10.121.6', 'RV 10.121.10', 'RV 10.121.1', 'RV 10.121.4', 'RV 10.121.9'], rejected=[]
- `test_cha_01` (test/chandas/english, route=`metadata_kg_filter`): abstained=False (expected=False), R@5=0.0, exp=['RV 8.35.23'], got5=['RV 1.36.15', 'RV 1.36.9', 'RV 1.36.5', 'RV 1.36.3', 'RV 1.36.2'], rejected=[]
- `test_mul_01` (test/multi_mantra/english, route=`hybrid_with_metadata_boost`): abstained=False (expected=False), R@5=0.0, exp=['RV 1.32.1', 'RV 1.32.2'], got5=['RV 1.85.9', 'RV 1.165.4', 'RV 1.165.8', 'RV 1.121.12', 'RV 1.32.4'], rejected=[]
- `test_mul_02` (test/multi_mantra/devanagari, route=`metadata_kg_filter`): abstained=False (expected=False), R@5=0.0, exp=['RV 9.113.7', 'RV 9.113.11'], got5=['RV 9.114.2', 'RV 9.64.13', 'RV 9.113.10', 'RV 9.64.5', 'RV 1.99.1'], rejected=[]
- `test_ins_01` (test/insufficient_evidence/english, route=`semantic_hybrid`): abstained=False (expected=True), R@5=None, exp=[], got5=['RV 1.117.7', 'RV 9.16.6', 'RV 1.58.9', 'RV 1.134.6', 'RV 2.23.4'], rejected=[]

## 5. Sample Grounded Outputs (Primary Sanskrit + Attributed Translations + Isolated AI Explanation)

### `dev_fac_01` (dev/factual)
- **Query:** Which Rigveda mantra asks to what god we should offer oblation after Hiranyagarbha arose in the beginning as sole lord of created beings?
- **Routing:** `semantic_hybrid` | **Abstained:** `False`
- **Verified Sources:** `['RV 10.121.1']` | **Rejected Citations:** `[]`
- **Isolated AI Explanation:** The mantra asking which god we should offer oblation after Hiranyagarbha arose in the beginning as sole lord of created beings is [RV 10.121.1].
- **Original Devanagari (`RV 10.121.1`):** हि॒र॒ण्य॒ग॒र्भः सम॑वर्त॒ताग्रे॑ भू॒तस्य॑ जा॒तः पति॒रेक॑ आसीत्
स दा॑धार पृथि॒वीं द्यामु॒तेमां कस्मै॑ दे॒वाय॑ ह॒विषा॑ विधेम
- **Griffith (`Ralph T.H. Griffith`):** IN the beginning rose Hiranyagarbha, born Only Lord of all created beings. He fixed and holdeth up this earth and heaven. What God shall we adore with our oblation?
- **Wilson (`H.H. Wilson`):** HiRANYAGAEBHA^ was present at the beginning; wlien born, lie was the sole lord of created beings; he npheld this earth and heaven, — let us offer worship with an oblation to the divine Ka.^

### `dev_ris_01` (dev/rishi)
- **Query:** Which two Rigveda mantras are attributed by the Anukramani exclusively to the woman seer Lopamudra?
- **Routing:** `metadata_kg_filter` | **Abstained:** `False`
- **Verified Sources:** `['RV 1.179.1', 'RV 1.179.2']` | **Rejected Citations:** `[]`
- **Isolated AI Explanation:** The two Rigvedic mantras attributed by the Anukramani exclusively to the woman seer Lopamudra are:

[Mandala 1, Sukta 179, Mantra 1]: [RV 1.179.1]
[Mandala 1, Sukta 179, Mantra 2]: [RV 1.179.2]

These mantras are found in the Rig Veda Manuscript (RV M.S.V) and are attributed to Lopamudra, the wife of the god Indra.
- **Original Devanagari (`RV 1.179.1`):** पू॒र्वीर॒हं श॒रदः॑ शश्रमा॒णा दो॒षा वस्तो॑रु॒षसो॑ ज॒रय॑न्तीः
मि॒नाति॒ श्रियं॑ जरि॒मा त॒नूना॒मप्यू॒ नु पत्नी॒र्वृष॑णो जगम्युः
- **Griffith (`Ralph T.H. Griffith`):** 'Through many autumns have I toiled and laboured, at night and morn, through age-inducing dawnings. Old age impairs the beauty of our bodies. Let husbands still come near unto their spouses.
- **Wilson (`H.H. Wilson`):** (Lopamudra), — Many years have I been serving thee diligently, both day and 'night, and through mornings, bringing on old age : decay now impairs the beauty of my limbs : what, therefore, is now (to be done) : let husban

### `dev_ins_01` (dev/insufficient_evidence)
- **Query:** What does the Bhagavad Gita teach about Arjuna's hesitation on the battlefield of Kurukshetra?
- **Routing:** `out_of_corpus_abstain` | **Abstained:** `True`
- **Verified Sources:** `[]` | **Rejected Citations:** `[]`
- **Isolated AI Explanation:** Query asks about non-Rigveda source(s) (bhagavad_gita, kurukshetra_arjuna), which are outside the currently indexed Rigveda Samhita corpus.

### `test_fac_01` (test/factual)
- **Query:** In the Rigveda gambler's lament, which mantra states that his devoted wife was gracious and never angry yet he alienated her for the die's single throw?
- **Routing:** `semantic_hybrid` | **Abstained:** `False`
- **Verified Sources:** `['RV 10.34.2']` | **Rejected Citations:** `[]`
- **Isolated AI Explanation:** The mantra stating that the gambler's devoted wife was gracious and never angry yet he alienated her for the die's single throw is [RV 10.34.2].
- **Original Devanagari (`RV 10.34.2`):** न मा॑ मिमेथ॒ न जि॑हीळ ए॒षा शि॒वा सखि॑भ्य उ॒त मह्य॑मासीत्
अ॒क्षस्या॒हमे॑कप॒रस्य॑ हे॒तोरनु॑व्रता॒मप॑ जा॒याम॑रोधम्
- **Griffith (`Ralph T.H. Griffith`):** She never vexed me nor was angry with me, but to my friends and me was ever gracious. For the die's sake, whose single point is final, mine own devoted wife I alienated.
- **Wilson (`H.H. Wilson`):** This (my wife) has not been angry (with me), nor was she overcome with shame ; kind was she to me and to my friends ; yet for the sake of one or other die, I have deserted this affectionate spouse.

### `test_cha_01` (test/chandas)
- **Query:** Which single Rigveda mantra is composed in the rare mahabrhati meter?
- **Routing:** `metadata_kg_filter` | **Abstained:** `False`
- **Verified Sources:** `['RV 1.36.15']` | **Rejected Citations:** `[]`
- **Isolated AI Explanation:** The single Rigvedic mantra composed in the rare mahabharta meter is [RV 1.36.15], Mantra 15. This is evident from the metadata provided, which states that it belongs to the Rishi Gauraha Kaṇva, Devata Agni, and Chanda Bṛhatī.
- **Original Devanagari (`RV 1.36.15`):** पा॒हि नो॑ अग्ने र॒क्षसः॑ पा॒हि धू॒र्तेररा॑व्णः
पा॒हि रीष॑त उ॒त वा॒ जिघां॑सतो॒ बृह॑द्भानो॒ यवि॑ष्ठ्य
- **Griffith (`Ralph T.H. Griffith`):** Preserve us, Agni, from the fiend, preserve us from malicious wrong. Save us from him who fain would injure us or slay, Most Youthful, thou with lofty light.
- **Wilson (`H.H. Wilson`):** Youthful and most resplendent Agni, protect us against evil spirits, and from the malevolent (man) who gives no gifts : protect us from noxious (animals), and from those who seek to kill us.

### `test_ins_01` (test/insufficient_evidence)
- **Query:** Which passages describe Gautama Buddha attaining Nirvana or Krishna's childhood in Vrindavana and Ayodhya?
- **Routing:** `semantic_hybrid` | **Abstained:** `False`
- **Verified Sources:** `['RV 1.117.7', 'RV 9.16.6', 'RV 1.58.9']` | **Rejected Citations:** `[]`
- **Isolated AI Explanation:** The passages describing Gautama Buddha attaining Nirvana or Krishna's childhood in Vrindavana and Ayodhya are:

[RV 1.117.7]: "To Kr̥ishṇa's son, to Viṣvaka who praised you, O Heroes, ye restored his son Vishṇâpû. To Ghoshâ, living in her father's dwelling, stricken in years, ye gave a husband, Aṣvins."

[RV 9.16.6]: "Purified in his woollen robe, and attaining all honours, he stands as a hero amidst the kine."

[RV 1.58.9]: "Be thou a refuge, Bright One, to the singer, a shelter, Bounteous Lord, to those who worship. Preserve the singer from distress, O Agni. May
- **Original Devanagari (`RV 1.117.7`):** यु॒वं न॑रा स्तुव॒ते कृ॑ष्णि॒याय॑ विष्णा॒प्वं॑ ददथु॒र्विश्व॑काय
घोषा॑यै चित्पितृ॒षदे॑ दुरो॒णे पतिं॒ जूर्य॑न्त्या अश्विनावदत्तम्
- **Griffith (`Ralph T.H. Griffith`):** To Kr̥ishṇa's son, to Viṣvaka who praised you, O Heroes, ye restored his son Vishṇâpû. To Ghoshâ, living in her father's dwelling, stricken in years, ye gave a husband, Aṣvins.
- **Wilson (`H.H. Wilson`):** You restored, leaders (of sacrifices), Yishnapu (his lost son,) to Viswaka, the son of Krishna, when he praised you : '' you bestowed, Aswins, a husband upon Ghosha, growing old, and tarrying in her father's dwelling. '^
