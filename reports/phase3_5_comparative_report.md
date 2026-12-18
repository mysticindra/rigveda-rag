# VedaQuery Phase 3.5: Generation Quality Improvement & Comparative Model Evaluation

- **Generated (UTC):** 2026-11-12T08:32:30.489784+00:00
- **Frozen Retrieval & Reranking:** `mantra_atomic` (`multilingual-e5-small` + BM25, 0.35/0.65) + `mmarco-mMiniLMv2-L12-H384-v1` (top_n=20 -> top_k=5)
- **Protected Artifact Integrity (Pre/Post):** `VERIFIED UNCHANGED` (12 files checked)

> **Evaluation Method Caveat:** Automated faithfulness, citation-existence, citation-grounding, and Anukramani relationship checks measure surface grounding and database consistency only. **They do NOT claim or substitute for human-level Vedic scholarly or factual accuracy.**

## 1. Hardware, Licensing & Memory Measurements

- **Machine:** NVIDIA GeForce RTX 3050 6GB Laptop GPU (6.44 GB VRAM total / 5.41 GB free), 16.8 GB RAM (7.55 GB free), Torch 2.14.1+cu130 (CUDA 13.0)

| Model | Source & License | Quantization / Precision | Device | Load Time (s) | Peak Process RAM (MB) | Peak CUDA VRAM (MB) | Mean Gen Latency (ms/query) | Batch Total (s) |
|---|---|---|---|---|---|---|---|---|
| `Qwen/Qwen2-1.5B-Instruct` | HF Transformers (Apache-2.0) | `float16` | `cuda` | 5.869 | 5089.56 | 3217.64 | 7380.3 | 415.49 |
| `unsloth/Qwen3-4B-Instruct-2507-bnb-4bit` | Pre-quantized BNB 4-bit (Apache-2.0, 2.65 GB) | `bnb-4bit-nf4` | `cuda` | 5.113 | 5223.55 | 3103.85 | 15427.7 | 866.08 |

## 2. Quantitative Comparative Benchmark (Dev n=32 & Held-Out Test n=32)

All systems evaluated on identical 64 benchmark queries using the exact same upgraded Phase 3.5 retrieval, abstention, prompt, and verification harness:

| Metric Dimension | Phase 3 Baseline Test (`Qwen2-1.5B`) | Phase 3.5 `Qwen2-1.5B` Dev / Test | Phase 3.5 `Qwen3-4B (4-bit)` Dev / Test | Combined (`Qwen2-1.5B` vs `Qwen3-4B`) |
|---|---|---|---|---|
| Retrieval Recall@5 | 0.7834 | 0.9407 / 0.8549 | 0.9407 / 0.8549 | 0.8978 vs 0.8978 |
| Abstention Accuracy | 0.9688 | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 1.0000 vs 1.0000 |
| Citation Presence (1st Pass LLM) | N/A | 1.0000 / 0.9286 | 1.0000 / 1.0000 | 0.9643 vs 1.0000 |
| Citation Presence (Post-Retry LLM) | 0.7857 | 1.0000 / 0.9286 | 1.0000 / 1.0000 | 0.9643 vs 1.0000 |
| Citation Existence Rate | 0.7857 | 1.0000 / 0.9286 | 1.0000 / 1.0000 | 0.9643 vs 1.0000 |
| Grounded-in-Retrieved Rate | 0.7857 | 1.0000 / 0.9286 | 1.0000 / 1.0000 | 0.9643 vs 1.0000 |
| Anukramani Relationship Consistency | N/A | 0.9643 / 0.9286 | 1.0000 / 0.9643 | 0.9464 vs 0.9821 |
| Total Relationship Conflicts | N/A | 1 / 2 | 0 / 2 | 3 vs 2 |
| Rejected Citations (All Splits) | 0 | 0 total | 0 total | 0 vs 0 |
| Unverified Quote Warnings | 3 | 3 total | 4 total | 3 vs 4 |
| Grounding Overlap Score (Deterministic)* | 0.4605 | 0.6891 / 0.6251 | 0.5276 / 0.5096 | 0.6571 vs 0.5186 |
| Reference/Topic Alignment Score* | 0.5392 | 0.8107 / 0.6569 | 0.9276 / 0.8570 | 0.7338 vs 0.8923 |

*Note: Grounding Overlap & Reference Alignment are automated lexical heuristics and do NOT claim human scholarly correctness.*

## 3. Targeted Phase 3.5 Regression & Edge-Case Verification

- **Longest-Match Chandas (`Mahābṛhatī` vs `Bṛhatī`):** passed=`True`, matches=`['mahābṛhatī']`, total=`1`
- **Multi-Entity Single-Keyword Non-Rigveda Abstention:** all_abstained=`True` (3 probes)
- **High-Cardinality Metadata Pagination (`gāyatrī`):** total_matched=`2427`, has_more=`True`, disjoint_pages=`True` (`p1=['RV 1.1.1', 'RV 1.1.2', 'RV 1.1.3', 'RV 1.1.4', 'RV 1.1.5']`, `p2=['RV 1.1.6', 'RV 1.1.7', 'RV 1.1.8', 'RV 1.1.9', 'RV 1.2.1']`)

## 4. Representative Side-by-Side Comparison & Failure Analysis

### `test_fac_01` (success_or_grounded: test / factual)
- **Query:** In the Rigveda gambler's lament, which mantra states that his devoted wife was gracious and never angry yet he alienated her for the die's single throw?
- **Expected:** `['RV 10.34.2']` (should_abstain=`False`)
- **Qwen2-1.5B:** cited=`['RV 10.34.2']`, first_pass_cited=`True`, rel_ok=`True`, gen_ms=`6473.49`
  > The mantra stating that the gambler's devoted wife was gracious and never angry yet he alienated her for the die's single throw is found in [RV 10.34.2]. It translates as:

"Sad is the gambler when he sees a matron, another's wife, and his well-ordered dwelling. He yokes the brown steeds in the early morning, and when the fire is cold sinks down an outcast."

This verse directly addresses the gambler's plight and his estrangement from his wife due to the die's single throw.
- **Qwen3-4B (4-bit):** cited=`['RV 10.34.2']`, first_pass_cited=`True`, rel_ok=`True`, gen_ms=`11758.31`
  > The mantra that states the devoted wife was gracious and never angry is [RV 10.34.2], as it explicitly says: "She never vexed me nor was angry with me" and "kind was she to me and to my friends" [RV 10.34.2]. It further states that the speaker alienated her "for the die's sake" [RV 10.34.2]. This directly answers the research question using only the allowed passages.

### `test_cha_01` (metadata_and_model_delta: test / chandas)
- **Query:** Which single Rigveda mantra is composed in the rare mahabrhati meter?
- **Expected:** `['RV 8.35.23']` (should_abstain=`False`)
- **Qwen2-1.5B:** cited=`['RV 10.139.5']`, first_pass_cited=`True`, rel_ok=`True`, gen_ms=`3823.29`
  > The single Rigvedic mantra composed in the rare mahabhṛthati meter is [RV 10.139.5]. It is sung by the celestial Gaudharva Viswavasu, who measures the praise-song with the Trishtup meter.
- **Qwen3-4B (4-bit):** cited=`['RV 8.35.23']`, first_pass_cited=`True`, rel_ok=`True`, gen_ms=`12176.44`
  > The single Rigveda mantra composed in the rare mahabrhati meter is [RV 8.35.23], as explicitly stated in its metadata with Chandas=mahābṛhatī. This mantra is attributed to the rishi ātreyaḥ śyāvāśvaḥ and invokes the devata aśvinau. No other mantra in the allowed list uses the mahabrhati meter, as confirmed by the metadata of the other passages, which specify triṣṭup or other meters.

### `test_ins_01` (abstention: test / insufficient_evidence)
- **Query:** Which passages describe Gautama Buddha attaining Nirvana or Krishna's childhood in Vrindavana and Ayodhya?
- **Expected:** `[]` (should_abstain=`True`)
- **Qwen2-1.5B:** cited=`[]`, first_pass_cited=`False`, rel_ok=`True`, gen_ms=`0.0`
  > Insufficient grounded Rigveda evidence across multiple verification signals (single_keyword_multi_entity_overlap).
- **Qwen3-4B (4-bit):** cited=`[]`, first_pass_cited=`False`, rel_ok=`True`, gen_ms=`0.0`
  > Insufficient grounded Rigveda evidence across multiple verification signals (single_keyword_multi_entity_overlap).

### `dev_fac_03` (cross_script_hindi_query: dev / factual)
- **Query:** स्वर्भानु असुर के द्वारा सूर्य को अन्धकार (तम) से आच्छादित किए जाने का वर्णन किस ऋग्वेद मन्त्र में मिलता है?
- **Expected:** `['RV 5.40.5']` (should_abstain=`False`)
- **Qwen2-1.5B:** cited=`['RV 5.40.5']`, first_pass_cited=`True`, rel_ok=`True`, gen_ms=`4722.01`
  > The verse describing how the Atris freed the sun from the grip of Svarbhânu of the brood of Asuras is from the fifth chapter of the Rig Veda, specifically from the mantra "Yát tvā sū́rya svàrbhānus támasā́vidhyad āsuráḥ" [RV 5.40.5]. This verse states that the sons of Atri later recovered the sun, who was previously enveloped with darkness by Svarbhânu. No other verses in the Rig Veda mention this event.
- **Qwen3-4B (4-bit):** cited=`['RV 5.40.9', 'RV 5.40.5']`, first_pass_cited=`True`, rel_ok=`True`, gen_ms=`14265.5`
  > The passage describing Swarbhānu, an Asura, enveloping the Sun with darkness is found in [RV 5.40.9] and [RV 5.40.5]. In [RV 5.40.9], it is stated that "the Asura, Swarbhanu, had enveloped the Sun with darkness" and that "the sons of Atri subsequently recovered" the Sun. Similarly, [RV 5.40.5] explicitly states that "the Asura's descendant Svarbhânu pierced thee through and through with darkness," referring to the Sun. Thus, the event of the Sun being covered by darkness due to Swarbhānu is directly described in these mantras.

### `dev_cha_04` (failure_or_weakness: dev / chandas)
- **Query:** Within sukta 10.191 (sañjñāna), which single mantra is composed in tristup chandas rather than anustup?
- **Expected:** `['RV 10.191.3']` (should_abstain=`False`)
- **Qwen2-1.5B:** cited=`['RV 10.191.3']`, first_pass_cited=`True`, rel_ok=`False`, gen_ms=`3118.01`
  > The single mantra composed in tristup chandas rather than anustup in sukta 10.191 (sañjñāna) is [RV 10.191.3].
- **Qwen3-4B (4-bit):** cited=`['RV 10.191.3', 'RV 1.191.8', 'RV 1.164.48', 'RV 10.106.11', 'RV 10.57.3']`, first_pass_cited=`True`, rel_ok=`True`, gen_ms=`13936.81`
  > [RV 10.191.3] is composed in tristup chandas, as explicitly stated in its metadata. All other mantras in the allowed passages are either in anustup (e.g., [RV 1.191.8]) or in other chandas (e.g., [RV 1.164.48], [RV 10.106.11], [RV 10.57.3]), with no other mantra in the list specified as tristup. Therefore, the only mantra in the provided passages composed in tristup chandas is [RV 10.191.3].

### `test_fac_03` (failure_or_weakness: test / factual)
- **Query:** शुनःशेप द्वारा वरुण से ऊपर, मध्य और नीचे के तीनों पाशों को खोलकर अदिति के प्रति अनागस बनाने की प्रार्थना किस ऋग्वेद मन्त्र में है?
- **Expected:** `['RV 1.24.15']` (should_abstain=`False`)
- **Qwen2-1.5B:** cited=`[]`, first_pass_cited=`False`, rel_ok=`True`, gen_ms=`14124.93`
  > The prayer mentioned in the verses you provided is found in the Rig Veda, specifically in Mantra 12 of the Samhitas. It is addressed to the god Varuna, who is also known as the son of Aditi. The prayer is:

"Loosen the bonds, O Varuṇa, that hold me, loosen the bonds above, between, and under. So in thy holy law may we made sinless belong to Aditi, O thou Âditya."

This prayer is part of the hymn dedicated to the goddess Parvati, which is sung during the festival of Navaratri.

[Citation Compliance Notice: Model omitted inline references; top verified retrieved source(s): [RV 1.24.13], [RV 1.24.15], [RV 1.24.12].]
- **Qwen3-4B (4-bit):** cited=`['RV 1.24.15']`, first_pass_cited=`True`, rel_ok=`True`, gen_ms=`13312.9`
  > The prayer requesting Varuṇa to loosen the upper, middle, and lower bonds to liberate Aditi is found in [RV 1.24.15]. The mantra explicitly states: "Loosen the bonds, O Varuṇa, that hold me, loosen the bonds above, between, and under. So in thy holy law may we made sinless belong to Aditi, O thou Âditya." This passage directly describes the invocation of Varuṇa to release the bound entity (Śunāśepa) from threefold bonds—above, middle, and below—on behalf of Aditi.
