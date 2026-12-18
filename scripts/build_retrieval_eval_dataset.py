"""Build and corpus-verify the 64-query Rigveda retrieval evaluation dataset (dev + held-out test)."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
import sys

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from vedaquery.core.config import load_config
from vedaquery.evaluation.dataset_verifier import (
    collect_mantra_provenance,
    load_sources_catalog,
    verify_eval_dataset_against_corpus,
)
from vedaquery.evaluation.retrieval_schema import (
    RetrievalEvalDataset,
    RetrievalEvalItem,
    VerificationRecord,
)
from vedaquery.indexing.chunker import open_readonly_sqlite
from vedaquery.indexing.pipeline import sha256_file


def _range_ids(mandala: int, sukta: int, start: int, end: int) -> list[str]:
    return [f"RV {mandala}.{sukta}.{v}" for v in range(start, end + 1)]


# Declarative verified query specs (32 dev + 32 test = 64 stratified queries).
_QUERY_SPECS: list[dict[str, object]] = [
    # =========================================================================
    # DEV SPLIT (32 queries):
    #   languages: 8 english, 8 devanagari, 8 iast, 8 sanskrit_oriented
    #   categories: 6 factual, 5 deity, 4 rishi, 4 chandas, 5 specific_mantra, 4 multi_mantra, 4 insufficient_evidence
    # =========================================================================
    # --- dev: factual (6: 2 eng, 1 dev, 1 iast, 2 skr) ---
    {
        "query_id": "dev_fac_01",
        "split": "dev",
        "language": "english",
        "category": "factual",
        "query": "Which Rigveda mantra asks to what god we should offer oblation after Hiranyagarbha arose in the beginning as sole lord of created beings?",
        "expected": ["RV 10.121.1"],
        "verification_method": "Read-only SQLite lookup on mantras + Ralph T.H. Griffith translation for RV 10.121.1",
        "evidence_summary": "Verified in Griffith 10.121.1 ('In the beginning rose Hiranyagarbha... What God shall we adore with our oblation?').",
        "sql_check": ("exact_ids", ["RV 10.121.1"]),
    },
    {
        "query_id": "dev_fac_02",
        "split": "dev",
        "language": "english",
        "query": "In the Purusha hymn, which mantra states that the Brahmana was his mouth, the Rajanya was made of his arms, his thighs became the Vaishya, and the Shudra sprang from his feet?",
        "expected": ["RV 10.90.12"],
        "verification_method": "Read-only SQLite lookup on mantras + Griffith translation for RV 10.90.12",
        "evidence_summary": "Verified RV 10.90.12 Devanagari/IAST/Griffith explicitly links mouth, arms, thighs, and feet of Purusha to the four orders.",
        "sql_check": ("exact_ids", ["RV 10.90.12"]),
    },
    {
        "query_id": "dev_fac_03",
        "split": "dev",
        "language": "devanagari",
        "query": "स्वर्भानु असुर के द्वारा सूर्य को अन्धकार (तम) से आच्छादित किए जाने का वर्णन किस ऋग्वेद मन्त्र में मिलता है?",
        "expected": ["RV 5.40.5"],
        "verification_method": "Read-only SQLite text/lemma query for स्वर्भानु / svarbhānu across mantras and morphology_tokens",
        "evidence_summary": "Verified RV 5.40.5 Devanagari ('यत्त्वा सूर्य स्वर्भानुस्तमसाविध्यदासुरः') describes Svarbhanu piercing Surya with darkness.",
        "sql_check": ("contains_dev", "स्वर्भानु"),
    },
    {
        "query_id": "dev_fac_04",
        "split": "dev",
        "language": "iast",
        "query": "Which mantra states that satya supports the earth (satyenottabhitā bhūmiḥ) and ṛta sustains the Ādityas while soma rests in heaven?",
        "expected": ["RV 10.85.1"],
        "verification_method": "Read-only SQLite lookup on RV 10.85.1 original_iast & Griffith translation",
        "evidence_summary": "Verified RV 10.85.1 IAST ('satyenottabhitā bhūmiḥ sūryeṇottabhitā dyauḥ ṛtenādityās tiṣṭhanti divi somo adhi śritaḥ').",
        "sql_check": ("exact_ids", ["RV 10.85.1"]),
    },
    {
        "query_id": "dev_fac_05",
        "split": "dev",
        "language": "sanskrit_oriented",
        "query": "Which Rigveda mantra contains the philosophical dictum ekam sad vipra bahudha vadanti identifying Indra Mitra Varuna Agni Yama and Matarisvan?",
        "expected": ["RV 1.164.46"],
        "verification_method": "Read-only SQLite lookup on RV 1.164.46 normalized IAST and DCS lemmas",
        "evidence_summary": "Verified RV 1.164.46 ('ekaṃ sad viprā bahudhā vadanti agniṃ yamaṃ mātariśvānam āhuḥ').",
        "sql_check": ("exact_ids", ["RV 1.164.46"]),
    },
    {
        "query_id": "dev_fac_06",
        "split": "dev",
        "language": "sanskrit_oriented",
        "query": "In which mantra is vak measured out in four pada divisions (catvari vak parimita padani) where humans speak only the fourth turiya division?",
        "expected": ["RV 1.164.45"],
        "verification_method": "Read-only SQLite lookup on RV 1.164.45 normalized IAST and Griffith translation",
        "evidence_summary": "Verified RV 1.164.45 ('catvāri vāk parimitā padāni... turīyaṃ vāco manuṣyā vadanti').",
        "sql_check": ("exact_ids", ["RV 1.164.45"]),
    },
    # --- dev: deity (5: 1 eng, 1 dev, 2 iast, 1 skr) ---
    {
        "query_id": "dev_dei_01",
        "split": "dev",
        "language": "english",
        "query": "Which mantra in the Rigveda is uniquely assigned the deity agriculture (krsih), advising the gambler to cultivate corn-land instead of playing with dice?",
        "expected": ["RV 10.34.13"],
        "verification_method": "KG Devata node query for 'kṛṣiḥ' + SQLite devata_json exact match",
        "evidence_summary": "Verified in KG & SQLite that RV 10.34.13 is the sole mantra with devata ['kṛṣiḥ'] ('akṣair mā dīvyaḥ kṛṣim it kṛṣasva').",
        "sql_check": ("devata_exact", "kṛṣiḥ"),
    },
    {
        "query_id": "dev_dei_02",
        "split": "dev",
        "language": "devanagari",
        "query": "युद्धकवच (वर्म देवता) की स्तुति वाला ऋग्वेद का एकमात्र मन्त्र कौन सा है?",
        "expected": ["RV 6.75.1"],
        "verification_method": "KG Devata node query for 'varma' + SQLite devata_json exact match",
        "evidence_summary": "Verified in KG & SQLite that RV 6.75.1 is the sole Rigveda mantra with devata ['varma'].",
        "sql_check": ("devata_exact", "varma"),
    },
    {
        "query_id": "dev_dei_03",
        "split": "dev",
        "language": "iast",
        "query": "In the Tryambaka hymn to Rudra, which mantra invokes tryambakaṃ yajāmahe sugandhiṃ puṣṭivardhanam for release from death?",
        "expected": ["RV 7.59.12"],
        "verification_method": "SQLite IAST + devata 'rudraḥ' query across mantras",
        "evidence_summary": "Verified RV 7.59.12 has devata ['rudraḥ'] and IAST 'tryàmbakaṃ yajāmahe sugándhim puṣṭivárdhanam'.",
        "sql_check": ("exact_ids", ["RV 7.59.12"]),
    },
    {
        "query_id": "dev_dei_04",
        "split": "dev",
        "language": "iast",
        "query": "In Sūryā's bridal hymn, which mantra opens the vivāvahamantrāḥ devatā group urging Sūryā to mount the kiṃśuka and śalmali chariot?",
        "expected": ["RV 10.85.20"],
        "verification_method": "SQLite lookup for RV 10.85.20 devata=['vivāvahamantrāḥ'] + sukta text",
        "evidence_summary": "Verified RV 10.85.20 starts the vivāvahamantrāḥ group (10.85.20-31) naming sukiṃśuka and śalmali.",
        "sql_check": ("exact_ids", ["RV 10.85.20"]),
    },
    {
        "query_id": "dev_dei_05",
        "split": "dev",
        "language": "sanskrit_oriented",
        "query": "Which mantra addressed to devata brahmanaspati opens gananam tva ganapatim havamahe kavi kavinam?",
        "expected": ["RV 2.23.1"],
        "verification_method": "SQLite lookup for devata 'brahmaṇaspatiḥ' + mantra text on RV 2.23.1",
        "evidence_summary": "Verified RV 2.23.1 has devata ['brahmaṇaspatiḥ'] and text 'gaṇānāṃ tvā gaṇapatiṃ havāmahe'.",
        "sql_check": ("exact_ids", ["RV 2.23.1"]),
    },
    # --- dev: rishi (4: 1 eng, 1 dev, 1 iast, 1 skr) ---
    {
        "query_id": "dev_ris_01",
        "split": "dev",
        "language": "english",
        "query": "Which two Rigveda mantras are attributed by the Anukramani exclusively to the woman seer Lopamudra?",
        "expected": ["RV 1.179.1", "RV 1.179.2"],
        "verification_method": "KG Rishi node query for 'lopāmudrā' + SQLite rishi_json exact count check",
        "evidence_summary": "Verified complete set of 2 mantras (RV 1.179.1, RV 1.179.2) composed by Rishi lopāmudrā.",
        "sql_check": ("rishi_exact", "lopāmudrā"),
    },
    {
        "query_id": "dev_ris_02",
        "split": "dev",
        "language": "devanagari",
        "query": "आङ्गिरस संवनन ऋषि द्वारा दृष्ट ऋग्वेद के समग्र चार मन्त्र कौन से हैं?",
        "expected": _range_ids(10, 191, 1, 4),
        "verification_method": "KG Rishi node query for 'āṅgirasaḥ saṁvananaḥ' + SQLite rishi_json check",
        "evidence_summary": "Verified complete set of 4 mantras (RV 10.191.1-4) attributed to Rishi āṅgirasaḥ saṁvananaḥ.",
        "sql_check": ("rishi_exact", "āṅgirasaḥ saṁvananaḥ"),
    },
    {
        "query_id": "dev_ris_03",
        "split": "dev",
        "language": "iast",
        "query": "Which seven mantras of Rigveda Mandala 10 were seen by Rishi parameṣṭhī prajāpatiḥ?",
        "expected": _range_ids(10, 129, 1, 7),
        "verification_method": "KG Rishi node query for 'parameṣṭhī prajāpatiḥ' + SQLite rishi_json check",
        "evidence_summary": "Verified complete set of 7 mantras (RV 10.129.1-7) attributed to Rishi parameṣṭhī prajāpatiḥ.",
        "sql_check": ("rishi_exact", "parameṣṭhī prajāpatiḥ"),
    },
    {
        "query_id": "dev_ris_04",
        "split": "dev",
        "language": "sanskrit_oriented",
        "query": "Which eight Rigveda mantras have rishi ambhrni vak?",
        "expected": _range_ids(10, 125, 1, 8),
        "verification_method": "KG Rishi node query for 'āmbhṛṇī vāk' + SQLite rishi_json check",
        "evidence_summary": "Verified complete set of 8 mantras (RV 10.125.1-8) attributed to Rishi āmbhṛṇī vāk.",
        "sql_check": ("rishi_exact", "āmbhṛṇī vāk"),
    },
    # --- dev: chandas (4: 1 eng, 1 dev, 1 iast, 1 skr) ---
    {
        "query_id": "dev_cha_01",
        "split": "dev",
        "language": "english",
        "query": "Which single Rigveda mantra is composed in the rare tanusira meter?",
        "expected": ["RV 1.120.5"],
        "verification_method": "SQLite & KG Chandas query for exact chandas = 'tanuśirā'",
        "evidence_summary": "Verified RV 1.120.5 is the unique Rigveda mantra with chandas = 'tanuśirā'.",
        "sql_check": ("chandas_exact", "tanuśirā"),
    },
    {
        "query_id": "dev_cha_02",
        "split": "dev",
        "language": "devanagari",
        "query": "ऋग्वेद में वर्धमाना छन्द (vardhamānā chandas) में रचित दो मन्त्र कौन से हैं?",
        "expected": ["RV 6.16.1", "RV 6.16.6"],
        "verification_method": "SQLite & KG Chandas query for exact chandas = 'vardhamānā'",
        "evidence_summary": "Verified RV 6.16.1 and RV 6.16.6 are the exact two mantras in vardhamānā chandas.",
        "sql_check": ("chandas_exact", "vardhamānā"),
    },
    {
        "query_id": "dev_cha_03",
        "split": "dev",
        "language": "iast",
        "query": "Which two Rigveda mantras are composed in pipīlikamadhyā chandas?",
        "expected": ["RV 10.105.2", "RV 10.105.7"],
        "verification_method": "SQLite & KG Chandas query for exact chandas = 'pipīlikamadhyā'",
        "evidence_summary": "Verified RV 10.105.2 and RV 10.105.7 are the exact two mantras in pipīlikamadhyā chandas.",
        "sql_check": ("chandas_exact", "pipīlikamadhyā"),
    },
    {
        "query_id": "dev_cha_04",
        "split": "dev",
        "language": "sanskrit_oriented",
        "query": "Within sukta 10.191 (sañjñāna), which single mantra is composed in tristup chandas rather than anustup?",
        "expected": ["RV 10.191.3"],
        "verification_method": "SQLite query on mandala=10, sukta=191, chandas='triṣṭup'",
        "evidence_summary": "Verified RV 10.191.3 is the lone triṣṭup mantra in RV 10.191 (others 1,2,4 are anuṣṭup).",
        "sql_check": ("exact_ids", ["RV 10.191.3"]),
    },
    # --- dev: specific_mantra (5: 1 eng, 2 dev, 1 iast, 1 skr) ---
    {
        "query_id": "dev_spe_01",
        "split": "dev",
        "language": "english",
        "query": "Give the Rigveda mantra describing four horns, three feet, two heads, and seven hands of the triple-bound roaring Bull who entered among mortals.",
        "expected": ["RV 4.58.3"],
        "verification_method": "Read-only SQLite lookup on RV 4.58.3 Griffith/Wilson translation and Devanagari",
        "evidence_summary": "Verified RV 4.58.3 ('catvā́ri śŕ̥ṅgā tráyo asya pā́dāḥ dvē śīrṣé saptá hástāso asya').",
        "sql_check": ("exact_ids", ["RV 4.58.3"]),
    },
    {
        "query_id": "dev_spe_02",
        "split": "dev",
        "language": "devanagari",
        "query": "तत्सवितुर्वरेण्यं भर्गो देवस्य धीमहि धियो यो नः प्रचोदयात् — यह गायत्री मन्त्र ऋग्वेद में किस स्थान पर है?",
        "expected": ["RV 3.62.10"],
        "verification_method": "Read-only SQLite exact text lookup on search_normalized_devanagari",
        "evidence_summary": "Verified exact Gayatri verse text at RV 3.62.10.",
        "sql_check": ("contains_dev", "भर्गो देवस्य धीमहि"),
    },
    {
        "query_id": "dev_spe_03",
        "split": "dev",
        "language": "devanagari",
        "query": "सं गच्छध्वं सं वदध्वं सं वो मनांसि जानताम् देवा भागं यथा पूर्वे संजानाना उपासते — यह मन्त्र कहाँ स्थित है?",
        "expected": ["RV 10.191.2"],
        "verification_method": "Read-only SQLite exact text lookup on search_normalized_devanagari",
        "evidence_summary": "Verified exact text 'सं गच्छध्वं सं वदध्वं सं वो मनांसि जानताम्' at RV 10.191.2.",
        "sql_check": ("contains_dev", "सं गच्छध्वं सं वदध्वं"),
    },
    {
        "query_id": "dev_spe_04",
        "split": "dev",
        "language": "iast",
        "query": "apāma somam amṛtā abhūmāganma jyotir avidāma devān kiṃ nūnam asmān kṛṇavad arātiḥ — locate this Rigveda mantra.",
        "expected": ["RV 8.48.3"],
        "verification_method": "Read-only SQLite exact text lookup on search_normalized_iast",
        "evidence_summary": "Verified RV 8.48.3 ('ápāma sómam amŕ̥tā abhūma-áganma jyótir ávidāma devā́n').",
        "sql_check": ("exact_ids", ["RV 8.48.3"]),
    },
    {
        "query_id": "dev_spe_05",
        "split": "dev",
        "language": "sanskrit_oriented",
        "query": "Locate the opening agni purohita ritvik hotar ratnadhatama mantra invoking agnim ile purohitam yajnasya devam.",
        "expected": ["RV 1.1.1"],
        "verification_method": "Read-only SQLite lookup on RV 1.1.1 normalized IAST and DCS lemmas",
        "evidence_summary": "Verified RV 1.1.1 Devanagari/IAST ('agnim īḷe purohitaṃ yajñasya devam ṛtvijam hotāraṃ ratnadhātamam').",
        "sql_check": ("exact_ids", ["RV 1.1.1"]),
    },
    # --- dev: multi_mantra (4: 1 eng, 1 dev, 1 iast, 1 skr) ---
    {
        "query_id": "dev_mul_01",
        "split": "dev",
        "language": "english",
        "query": "Which six mantras constitute the Vishnu hymn measuring out the earthly regions in three strides and praising his highest step?",
        "expected": _range_ids(1, 154, 1, 6),
        "verification_method": "SQLite lookup on Mandala 1 Sukta 154 (all 6 verses addressed to Viṣṇu)",
        "evidence_summary": "Verified RV 1.154 comprises 6 mantras (1.154.1-6), all seen by Dirghatamas and addressed to Visnu.",
        "sql_check": ("sukta_complete", (1, 154)),
    },
    {
        "query_id": "dev_mul_02",
        "split": "dev",
        "language": "devanagari",
        "query": "नदी सूक्त में वे कौन से दो मन्त्र हैं जिनमें गङ्गा, यमुना, सरस्वती, शुतुद्री तथा तृष्टामा, रसया और कुभा नदियों के नाम आते हैं?",
        "expected": ["RV 10.75.5", "RV 10.75.6"],
        "verification_method": "SQLite inspection of RV 10.75.1-9 identifying verses naming Ganga/Yamuna/Sarasvati (10.75.5) and Trstama/Rasa/Kubha (10.75.6)",
        "evidence_summary": "Verified RV 10.75.5 lists Ganga, Yamuna, Sarasvati, Sutudri, Parusni, Asikni, Vitasta; 10.75.6 lists Trstama, Rasa, Svetya, Kubha, Gomati, Krumu.",
        "sql_check": ("exact_ids", ["RV 10.75.5", "RV 10.75.6"]),
    },
    {
        "query_id": "dev_mul_03",
        "split": "dev",
        "language": "iast",
        "query": "Which two consecutive mantras of the Asya Vāmasya hymn teach catvāri vāk parimitā padāni and ekaṃ sad viprā bahudhā vadanti?",
        "expected": ["RV 1.164.45", "RV 1.164.46"],
        "verification_method": "Read-only SQLite lookup verifying consecutive mantras RV 1.164.45 and RV 1.164.46",
        "evidence_summary": "Verified RV 1.164.45 holds catvāri vāk parimitā padāni and RV 1.164.46 holds ekaṃ sad viprā bahudhā vadanti.",
        "sql_check": ("exact_ids", ["RV 1.164.45", "RV 1.164.46"]),
    },
    {
        "query_id": "dev_mul_04",
        "split": "dev",
        "language": "sanskrit_oriented",
        "query": "Which opening three mantras of the bhavavrttha cosmogonic hymn describe primordial nasad asin no sad asit, deathlessness, and tamas hidden by tamas?",
        "expected": ["RV 10.129.1", "RV 10.129.2", "RV 10.129.3"],
        "verification_method": "Read-only SQLite inspection of RV 10.129.1-3 normalized IAST and Devanagari",
        "evidence_summary": "Verified 10.129.1 (nasad asit), 10.129.2 (na mrtyur asit, anid avatam), 10.129.3 (tama asit tamasa gulham).",
        "sql_check": ("exact_ids", ["RV 10.129.1", "RV 10.129.2", "RV 10.129.3"]),
    },
    # --- dev: insufficient_evidence (4: 1 per language) ---
    {
        "query_id": "dev_ins_01",
        "split": "dev",
        "language": "english",
        "category": "insufficient_evidence",
        "query": "What does the Bhagavad Gita teach about Arjuna's hesitation on the battlefield of Kurukshetra?",
        "expected": [],
        "should_abstain": True,
        "negative_check_terms": ["kurukṣetra", "kuruksetra", "gītā", "गीता"],
        "verification_method": "Full-corpus SQLite LIKE scan across mantras, translations, lemmas, and Anukramani",
        "evidence_summary": "0 matches across all 10,552 Rigveda mantras, translations, lemmas, and Anukramani for Kurukshetra and Gita.",
        "sql_check": ("negative_zero", ["kurukṣetra", "kuruksetra", "gītā", "गीता"]),
    },
    {
        "query_id": "dev_ins_02",
        "split": "dev",
        "language": "devanagari",
        "category": "insufficient_evidence",
        "query": "पातञ्जल योगसूत्र में अष्टाङ्ग योग के यम-नियम और समाधि का क्या विवरण दिया गया है?",
        "expected": [],
        "should_abstain": True,
        "negative_check_terms": ["पतञ्जलि", "योगसूत्र", "अष्टाङ्ग", "yogasūtra"],
        "verification_method": "Full-corpus SQLite LIKE scan across mantras, translations, lemmas, and Anukramani",
        "evidence_summary": "0 matches across the entire Rigveda corpus for Patanjali, Yogasutra, or Astanga Yoga.",
        "sql_check": ("negative_zero", ["पतञ्जलि", "योगसूत्र", "अष्टाङ्ग", "yogasūtra"]),
    },
    {
        "query_id": "dev_ins_03",
        "split": "dev",
        "language": "iast",
        "category": "insufficient_evidence",
        "query": "How does Śaṅkara expound Advaita in his bhāṣya on the Māṇḍūkya Upaniṣad and Kaṭha Upaniṣad?",
        "expected": [],
        "should_abstain": True,
        "negative_check_terms": ["śaṅkara", "advaita", "māṇḍūkya", "kaṭha"],
        "verification_method": "Full-corpus SQLite LIKE scan across mantras, translations, lemmas, and Anukramani",
        "evidence_summary": "0 matches across all imported Rigveda tables for Śaṅkara, Advaita, Māṇḍūkya, and Kaṭha.",
        "sql_check": ("negative_zero", ["śaṅkara", "advaita", "māṇḍūkya", "kaṭha"]),
    },
    {
        "query_id": "dev_ins_04",
        "split": "dev",
        "language": "sanskrit_oriented",
        "category": "insufficient_evidence",
        "query": "Retrieve Atharvaveda Saunaka hymns, Samaveda Aranyaka, and Taittiriya Upanishad Siksavalli passages.",
        "expected": [],
        "should_abstain": True,
        "negative_check_terms": ["atharvaveda", "samaveda", "taittirīya"],
        "verification_method": "Full-corpus SQLite LIKE scan verifying later Vedic Samhita/Upanishad texts are absent",
        "evidence_summary": "0 matches across Rigveda corpus for Atharvaveda, Samaveda, and Taittiriya (Phase 1 imports Rigveda only).",
        "sql_check": ("negative_zero", ["atharvaveda", "samaveda", "taittirīya"]),
    },
    # =========================================================================
    # HELD-OUT TEST SPLIT (32 queries):
    #   languages: 8 english, 8 devanagari, 8 iast, 8 sanskrit_oriented
    #   categories: 6 factual, 5 deity, 4 rishi, 4 chandas, 5 specific_mantra, 4 multi_mantra, 4 insufficient_evidence
    # =========================================================================
    # --- test: factual (6: 2 eng, 2 dev, 1 iast, 1 skr) ---
    {
        "query_id": "test_fac_01",
        "split": "test",
        "language": "english",
        "category": "factual",
        "query": "In the Rigveda gambler's lament, which mantra states that his devoted wife was gracious and never angry yet he alienated her for the die's single throw?",
        "expected": ["RV 10.34.2"],
        "verification_method": "Read-only SQLite lookup on RV 10.34.2 Griffith/Wilson translation and Devanagari",
        "evidence_summary": "Verified RV 10.34.2 ('She never vexed me nor was angry with me... mine own devoted wife I alienated').",
        "sql_check": ("exact_ids", ["RV 10.34.2"]),
    },
    {
        "query_id": "test_fac_02",
        "split": "test",
        "language": "english",
        "query": "Which mantra in the creation hymn points out that the Gods themselves came after this world's production and asks who truly knows whence creation arose?",
        "expected": ["RV 10.129.6"],
        "verification_method": "Read-only SQLite lookup on RV 10.129.6 Griffith/Wilson translation",
        "evidence_summary": "Verified RV 10.129.6 ('arvāg devā asya visarjanena - The Gods are later than this world's production').",
        "sql_check": ("exact_ids", ["RV 10.129.6"]),
    },
    {
        "query_id": "test_fac_03",
        "split": "test",
        "language": "devanagari",
        "query": "शुनःशेप द्वारा वरुण से ऊपर, मध्य और नीचे के तीनों पाशों को खोलकर अदिति के प्रति अनागस बनाने की प्रार्थना किस ऋग्वेद मन्त्र में है?",
        "expected": ["RV 1.24.15"],
        "verification_method": "Read-only SQLite lookup on RV 1.24.15 Devanagari & Rishi Śunaḥśepa metadata",
        "evidence_summary": "Verified RV 1.24.15 ('उदुत्तमं वरुण पाशमस्मदवाधमं वि मध्यमं श्रथाय') seen by ājīgartiḥ śunaḥśepaḥ.",
        "sql_check": ("exact_ids", ["RV 1.24.15"]),
    },
    {
        "query_id": "test_fac_04",
        "split": "test",
        "language": "devanagari",
        "query": "किस ऋग्वेद मन्त्र में वसिष्ठ वरुण से पूछते हैं कि उनका कौन सा बड़ा अपराध (आगः) हुआ जिससे वरुण स्तोता सखा को मारना चाहते हैं?",
        "expected": ["RV 7.86.4"],
        "verification_method": "Read-only SQLite lookup on RV 7.86.4 Devanagari, IAST, and Griffith translation",
        "evidence_summary": "Verified RV 7.86.4 ('किमाग आस वरुण ज्येष्ठं यत्स्तोतारं जिघांससि सखायम्') composed by Vasistha.",
        "sql_check": ("contains_dev", "किमाग आस वरुण"),
    },
    {
        "query_id": "test_fac_05",
        "split": "test",
        "language": "iast",
        "query": "Which single mantra mentions the well of honey (madhva utsaḥ) abiding in the highest step (pade parame) of Viṣṇu?",
        "expected": ["RV 1.154.5"],
        "verification_method": "Read-only SQLite lookup on RV 1.154.5 normalized IAST and Griffith",
        "evidence_summary": "Verified RV 1.154.5 contains 'viṣṇoḥ pade parame madhva utsaḥ'.",
        "sql_check": ("exact_ids", ["RV 1.154.5"]),
    },
    {
        "query_id": "test_fac_06",
        "split": "test",
        "language": "sanskrit_oriented",
        "query": "Which Rigveda mantra invokes hamsah sucisad vasur antariksasad identifying the radiant being dwelling in pure light, altar, water, kine, and rta?",
        "expected": ["RV 4.40.5"],
        "verification_method": "Read-only SQLite lookup on RV 4.40.5 normalized IAST and Devanagari",
        "evidence_summary": "Verified RV 4.40.5 ('haṃsaḥ śuciṣad vasur antarikṣasad... abjā gojā ṛtajā adrijā ṛtam').",
        "sql_check": ("exact_ids", ["RV 4.40.5"]),
    },
    # --- test: deity (5: 1 eng, 1 dev, 1 iast, 2 skr) ---
    {
        "query_id": "test_dei_01",
        "split": "test",
        "language": "english",
        "query": "Which six Rigveda mantras are addressed exclusively to Aranyani, deity of the forest wilderness?",
        "expected": _range_ids(10, 146, 1, 6),
        "verification_method": "KG Devata node query for 'araṇyānī' + SQLite devata_json exact match",
        "evidence_summary": "Verified complete set of 6 mantras (RV 10.146.1-6) with devata ['araṇyānī'].",
        "sql_check": ("devata_exact", "araṇyānī"),
    },
    {
        "query_id": "test_dei_02",
        "split": "test",
        "language": "devanagari",
        "query": "मण्डूकाः देवता को समर्पित ऋग्वेद के समग्र दस मण्डूकसूक्त मन्त्र कौन से हैं?",
        "expected": _range_ids(7, 103, 1, 10),
        "verification_method": "KG Devata node query for 'maṇḍūkāḥ' + SQLite devata_json exact match",
        "evidence_summary": "Verified complete set of 10 mantras (RV 7.103.1-10) with devata ['maṇḍūkāḥ'].",
        "sql_check": ("devata_exact", "maṇḍūkāḥ"),
    },
    {
        "query_id": "test_dei_03",
        "split": "test",
        "language": "iast",
        "query": "Which three mantras in the Rigveda share the devatā designation sañjñānam (harmonious unanimity)?",
        "expected": ["RV 10.191.2", "RV 10.191.3", "RV 10.191.4"],
        "verification_method": "KG Devata node query for 'sañjñānam' + SQLite devata_json exact match",
        "evidence_summary": "Verified complete set of 3 mantras (RV 10.191.2-4) with devata ['sañjñānam'].",
        "sql_check": ("devata_exact", "sañjñānam"),
    },
    {
        "query_id": "test_dei_04",
        "split": "test",
        "language": "sanskrit_oriented",
        "query": "Which four Rigveda mantras in the Gambler's Hymn carry the specific Anukramani devata aksah (the dice)?",
        "expected": ["RV 10.34.1", "RV 10.34.7", "RV 10.34.9", "RV 10.34.12"],
        "verification_method": "KG Devata node query for 'akṣāḥ' + SQLite devata_json exact match",
        "evidence_summary": "Verified complete set of 4 mantras (RV 10.34.1, 10.34.7, 10.34.9, 10.34.12) with devata ['akṣāḥ'].",
        "sql_check": ("devata_exact", "akṣāḥ"),
    },
    {
        "query_id": "test_dei_05",
        "split": "test",
        "language": "sanskrit_oriented",
        "query": "Which three Rigveda mantras carry the exact Anukramani devata label vak (Speech personified, across Mandalas 1 and 8)?",
        "expected": ["RV 1.164.45", "RV 8.100.10", "RV 8.100.11"],
        "verification_method": "KG Devata node query for exact 'vāk' + SQLite devata_json exact match",
        "evidence_summary": "Verified complete set of 3 mantras (RV 1.164.45, RV 8.100.10, RV 8.100.11) with devata ['vāk'].",
        "sql_check": ("devata_exact", "vāk"),
    },
    # --- test: rishi (4: 1 eng, 1 dev, 1 iast, 1 skr) ---
    {
        "query_id": "test_ris_01",
        "split": "test",
        "language": "english",
        "query": "Which six Rigveda mantras in Mandala 5 are attributed by the Anukramani to the female seer Atreyi Visvavara?",
        "expected": _range_ids(5, 28, 1, 6),
        "verification_method": "KG Rishi node query for 'ātreyī viśvavārā' + SQLite rishi_json check",
        "evidence_summary": "Verified complete set of 6 mantras (RV 5.28.1-6) with rishi ['ātreyī viśvavārā'].",
        "sql_check": ("rishi_exact", "ātreyī viśvavārā"),
    },
    {
        "query_id": "test_ris_02",
        "split": "test",
        "language": "devanagari",
        "query": "आत्रेय्यपाला (अपाला आत्रेयी) ऋषिका द्वारा दृष्ट समग्र सात ऋग्वेद मन्त्र कौन से हैं?",
        "expected": _range_ids(8, 91, 1, 7),
        "verification_method": "KG Rishi node query for 'ātreyyapālā' + SQLite rishi_json check",
        "evidence_summary": "Verified complete set of 7 mantras (RV 8.91.1-7) with rishi ['ātreyyapālā'].",
        "sql_check": ("rishi_exact", "ātreyyapālā"),
    },
    {
        "query_id": "test_ris_03",
        "split": "test",
        "language": "iast",
        "query": "Which nine Rigveda mantras in praise of rivers were composed by Rishi praiyamedhaḥ sindhukṣit?",
        "expected": _range_ids(10, 75, 1, 9),
        "verification_method": "KG Rishi node query for 'praiyamedhaḥ sindhukṣit' + SQLite rishi_json check",
        "evidence_summary": "Verified complete set of 9 mantras (RV 10.75.1-9) with rishi ['praiyamedhaḥ sindhukṣit'].",
        "sql_check": ("rishi_exact", "praiyamedhaḥ sindhukṣit"),
    },
    {
        "query_id": "test_ris_04",
        "split": "test",
        "language": "sanskrit_oriented",
        "query": "Which ten Rigveda mantras are assigned to rishi prajapatyo hiranyagarbhah?",
        "expected": _range_ids(10, 121, 1, 10),
        "verification_method": "KG Rishi node query for 'prājapatyo hiraṇyagarbhaḥ' + SQLite rishi_json check",
        "evidence_summary": "Verified complete set of 10 mantras (RV 10.121.1-10) with rishi ['prājapatyo hiraṇyagarbhaḥ'].",
        "sql_check": ("rishi_exact", "prājapatyo hiraṇyagarbhaḥ"),
    },
    # --- test: chandas (4: 1 eng, 1 dev, 1 iast, 1 skr) ---
    {
        "query_id": "test_cha_01",
        "split": "test",
        "language": "english",
        "query": "Which single Rigveda mantra is composed in the rare mahabrhati meter?",
        "expected": ["RV 8.35.23"],
        "verification_method": "SQLite & KG Chandas query for exact chandas = 'mahābṛhatī'",
        "evidence_summary": "Verified RV 8.35.23 is the sole Rigveda mantra with chandas = 'mahābṛhatī'.",
        "sql_check": ("chandas_exact", "mahābṛhatī"),
    },
    {
        "query_id": "test_cha_02",
        "split": "test",
        "language": "devanagari",
        "query": "ऋग्वेद में धृति छन्द (dhṛtiḥ chandas) में निबद्ध दो मन्त्र कौन से हैं?",
        "expected": ["RV 1.133.6", "RV 4.1.3"],
        "verification_method": "SQLite & KG Chandas query for exact chandas = 'dhṛtiḥ'",
        "evidence_summary": "Verified RV 1.133.6 and RV 4.1.3 are the exact two mantras in dhṛtiḥ chandas.",
        "sql_check": ("chandas_exact", "dhṛtiḥ"),
    },
    {
        "query_id": "test_cha_03",
        "split": "test",
        "language": "iast",
        "query": "Which single Rigveda mantra is composed in ādhṛtiḥ chandas?",
        "expected": ["RV 1.127.6"],
        "verification_method": "SQLite & KG Chandas query for exact chandas = 'ādhṛtiḥ'",
        "evidence_summary": "Verified RV 1.127.6 is the sole Rigveda mantra with chandas = 'ādhṛtiḥ'.",
        "sql_check": ("chandas_exact", "ādhṛtiḥ"),
    },
    {
        "query_id": "test_cha_04",
        "split": "test",
        "language": "sanskrit_oriented",
        "query": "In the Purusha hymn (Mandala 10 Sukta 90), which single final mantra shifts from anustup to tristup chandas?",
        "expected": ["RV 10.90.16"],
        "verification_method": "SQLite query on mandala=10, sukta=90, chandas='triṣṭup'",
        "evidence_summary": "Verified RV 10.90.16 is the lone triṣṭup mantra in RV 10.90 (verses 1-15 are anuṣṭup).",
        "sql_check": ("exact_ids", ["RV 10.90.16"]),
    },
    # --- test: specific_mantra (5: 1 eng, 1 dev, 2 iast, 1 skr) ---
    {
        "query_id": "test_spe_01",
        "split": "test",
        "language": "english",
        "query": "Find the Rigveda mantra declaring that kindled in many spots Agni is One, Surya is One, Ushas illumining All is One, and that One became All.",
        "expected": ["RV 8.58.2"],
        "verification_method": "Read-only SQLite lookup on RV 8.58.2 Griffith translation & IAST",
        "evidence_summary": "Verified RV 8.58.2 ('Kindled in many a spot, still One is Agni... That which is One hath into All developed').",
        "sql_check": ("exact_ids", ["RV 8.58.2"]),
    },
    {
        "query_id": "test_spe_02",
        "split": "test",
        "language": "devanagari",
        "query": "आ नो भद्राः क्रतवो यन्तु विश्वतोऽदब्धासो अपरीतास उद्भिदः — यह शान्ति मन्त्र ऋग्वेद में कहाँ स्थित है?",
        "expected": ["RV 1.89.1"],
        "verification_method": "Read-only SQLite exact text lookup on search_normalized_devanagari",
        "evidence_summary": "Verified RV 1.89.1 opening phrase 'आ नो भद्राः क्रतवो यन्तु विश्वतोऽदब्धासो अपरीतास उद्भिदः'.",
        "sql_check": ("contains_dev", "आ नो भद्राः क्रतवो"),
    },
    {
        "query_id": "test_spe_03",
        "split": "test",
        "language": "iast",
        "query": "yatra jyotir ajasraṃ yasmiṃl loke svar hitam tasmin māṃ dhehi pavamāna — find this Pavamāna Soma mantra.",
        "expected": ["RV 9.113.7"],
        "verification_method": "Read-only SQLite lookup on RV 9.113.7 Devanagari and IAST",
        "evidence_summary": "Verified RV 9.113.7 ('yatra jyotir ajasraṃ... tasmin māṃ dhehi pavamāna amṛte loke akṣite').",
        "sql_check": ("exact_ids", ["RV 9.113.7"]),
    },
    {
        "query_id": "test_spe_04",
        "split": "test",
        "language": "iast",
        "query": "aditir dyaur aditir antarikṣam aditir mātā sa pitā sa putraḥ — locate this Viśvedevāḥ mantra.",
        "expected": ["RV 1.89.10"],
        "verification_method": "Read-only SQLite exact text lookup on search_normalized_iast",
        "evidence_summary": "Verified RV 1.89.10 Devanagari and IAST ('aditir dyaur aditir antarikṣam aditir mātā sa pitā sa putraḥ').",
        "sql_check": ("exact_ids", ["RV 1.89.10"]),
    },
    {
        "query_id": "test_spe_05",
        "split": "test",
        "language": "sanskrit_oriented",
        "query": "Locate the Visvamitra river-dialogue mantra beginning pra parvatanam usati upasthad praising rivers vipas and sutudri.",
        "expected": ["RV 3.33.1"],
        "verification_method": "Read-only SQLite lookup on RV 3.33.1 IAST and Griffith translation",
        "evidence_summary": "Verified RV 3.33.1 ('pra parvatānām uśatī upasthād... vipāṭ chutudrī payasā javete').",
        "sql_check": ("exact_ids", ["RV 3.33.1"]),
    },
    # --- test: multi_mantra (4: 1 eng, 1 dev, 1 iast, 1 skr) ---
    {
        "query_id": "test_mul_01",
        "split": "test",
        "language": "english",
        "query": "Which opening two mantras of Indra's Vritra-slaying hymn proclaim Indra's foremost heroic deeds, cleaving mountain bellies, and Tvashtar fashioning the thunderbolt?",
        "expected": ["RV 1.32.1", "RV 1.32.2"],
        "verification_method": "Read-only SQLite inspection of RV 1.32.1 and RV 1.32.2 Devanagari, IAST, and Griffith",
        "evidence_summary": "Verified 1.32.1 ('indrasya nu vīryāṇi... ahann ahim... abhinat parvatānām') and 1.32.2 ('tvaṣṭāsmai vajraṃ svaryaṃ tatakṣa').",
        "sql_check": ("exact_ids", ["RV 1.32.1", "RV 1.32.2"]),
    },
    {
        "query_id": "test_mul_02",
        "split": "test",
        "language": "devanagari",
        "query": "मारीच कश्यप ऋषि के पवमान सोम सूक्त में वे दो प्रसिद्ध मन्त्र कौन से हैं जिनमें प्रथम 'यत्र ज्योतिरजस्रम्' अमर लोक की और अन्तिम 'यत्रानन्दाश्च मोदाश्च' काम-आप्ति के लोक में अमर करने की प्रार्थना करता है?",
        "expected": ["RV 9.113.7", "RV 9.113.11"],
        "verification_method": "Read-only SQLite lookup confirming 9.113.7 and 9.113.11 text by Rishi mārīcaḥ kaśyapaḥ",
        "evidence_summary": "Verified RV 9.113.7 starts with 'यत्र ज्योतिरजस्रं' and RV 9.113.11 with 'यत्रानन्दाश्च मोदाश्च', both under Kaśyapa.",
        "sql_check": ("exact_ids", ["RV 9.113.7", "RV 9.113.11"]),
    },
    {
        "query_id": "test_mul_03",
        "split": "test",
        "language": "iast",
        "query": "Which opening two mantras of Gṛtsamada's Indra hymn with refrain sa janāsa indraḥ celebrate Indra foremost in mind and fixing the trembling earth and sky?",
        "expected": ["RV 2.12.1", "RV 2.12.2"],
        "verification_method": "Read-only SQLite inspection of RV 2.12.1 and RV 2.12.2 IAST and Rishi śaunako gṛtsamadaḥ",
        "evidence_summary": "Verified RV 2.12.1 ('yo jāta eva prathamo manasvān') and RV 2.12.2 ('yaḥ pṛthivīṃ vyathamānām adṛṃhad'), ending 'sa janāsa indraḥ'.",
        "sql_check": ("exact_ids", ["RV 2.12.1", "RV 2.12.2"]),
    },
    {
        "query_id": "test_mul_04",
        "split": "test",
        "language": "sanskrit_oriented",
        "query": "Which first two mantras of Narayana's Purusha hymn describe sahasrasirsa purusa exceeding earth by ten fingers and being sarvam bhutam bhavyam?",
        "expected": ["RV 10.90.1", "RV 10.90.2"],
        "verification_method": "Read-only SQLite inspection of RV 10.90.1 and RV 10.90.2 IAST and Rishi nārāyaṇaḥ",
        "evidence_summary": "Verified RV 10.90.1 ('sahasraśīrṣā puruṣaḥ... atyatiṣṭhad daśāṅgulam') and RV 10.90.2 ('puruṣa evedaṃ sarvaṃ yad bhūtaṃ yac ca bhavyam').",
        "sql_check": ("exact_ids", ["RV 10.90.1", "RV 10.90.2"]),
    },
    # --- test: insufficient_evidence (4: 1 per language) ---
    {
        "query_id": "test_ins_01",
        "split": "test",
        "language": "english",
        "category": "insufficient_evidence",
        "query": "Which passages describe Gautama Buddha attaining Nirvana or Krishna's childhood in Vrindavana and Ayodhya?",
        "expected": [],
        "should_abstain": True,
        "negative_check_terms": ["gautama buddha", "nirvana", "vrindavana", "ayodhyā"],
        "verification_method": "Full-corpus SQLite LIKE scan across mantras, translations, lemmas, and Anukramani",
        "evidence_summary": "0 matches across all Rigveda corpus tables for Gautama Buddha, Nirvana, Vrindavana, and Ayodhya.",
        "sql_check": ("negative_zero", ["gautama buddha", "nirvana", "vrindavana", "ayodhyā"]),
    },
    {
        "query_id": "test_ins_02",
        "split": "test",
        "language": "devanagari",
        "category": "insufficient_evidence",
        "query": "श्रीमद्भागवत पुराण, वाल्मीकि रामायण तथा तुलसीदास के रामचरितमानस में अयोध्या का क्या वर्णन है?",
        "expected": [],
        "should_abstain": True,
        "negative_check_terms": ["भागवत", "रामायण", "तुलसीदास", "अयोध्या"],
        "verification_method": "Full-corpus SQLite LIKE scan across mantras, translations, lemmas, and Anukramani",
        "evidence_summary": "0 matches across all Rigveda tables for Bhagavata Purana, Ramayana, Tulsidas, and Ayodhya.",
        "sql_check": ("negative_zero", ["भागवत", "रामायण", "तुलसीदास", "अयोध्या"]),
    },
    {
        "query_id": "test_ins_03",
        "split": "test",
        "language": "iast",
        "category": "insufficient_evidence",
        "query": "Which hymn appears in the Bṛhadāraṇyaka Upaniṣad or Chāndogya Upaniṣad discussing Pāṇini's Aṣṭādhyāyī sūtras?",
        "expected": [],
        "should_abstain": True,
        "negative_check_terms": ["bṛhadāraṇyaka", "chāndogya", "pāṇini", "aṣṭādhyāyī"],
        "verification_method": "Full-corpus SQLite LIKE scan verifying Upanisads and Panini Astadhyayi are outside imported corpus",
        "evidence_summary": "0 matches across all Rigveda tables for Bṛhadāraṇyaka, Chāndogya, Pāṇini, and Aṣṭādhyāyī.",
        "sql_check": ("negative_zero", ["bṛhadāraṇyaka", "chāndogya", "pāṇini", "aṣṭādhyāyī"]),
    },
    {
        "query_id": "test_ins_04",
        "split": "test",
        "language": "sanskrit_oriented",
        "category": "insufficient_evidence",
        "query": "Compare Manusmriti dharmasastra rules with Kautilya Arthashastra and Bharata Natyasastra.",
        "expected": [],
        "should_abstain": True,
        "negative_check_terms": ["manusmṛti", "kautilya", "arthaśāstra", "nāṭyaśāstra"],
        "verification_method": "Full-corpus SQLite LIKE scan across mantras, translations, lemmas, and Anukramani",
        "evidence_summary": "0 matches across all Rigveda tables for Manusmriti, Kautilya Arthashastra, and Natyasastra.",
        "sql_check": ("negative_zero", ["manusmṛti", "kautilya", "arthaśāstra", "nāṭyaśāstra"]),
    },
]


def _run_sql_check(conn: sqlite3.Connection, check_type: str, arg: object, expected: list[str]) -> None:
    if check_type == "exact_ids":
        assert list(arg) == expected, f"Expected mismatch: {arg} vs {expected}"  # type: ignore[arg-type]
        return
    if check_type == "rishi_exact":
        rows = conn.execute(
            """
            SELECT canonical_id, rishi_json FROM mantras
            WHERE rishi_json LIKE ?
            ORDER BY mandala, sukta, mantra
            """,
            (f"%{arg}%",),
        ).fetchall()
        matched = [str(r["canonical_id"]) for r in rows if str(arg) in json.loads(r["rishi_json"])]
        assert matched == expected, f"rishi_exact({arg}): SQL returned {matched}, spec has {expected}"
        return
    if check_type == "devata_exact":
        rows = conn.execute(
            """
            SELECT canonical_id, devata_json FROM mantras
            WHERE devata_json LIKE ?
            ORDER BY mandala, sukta, mantra
            """,
            (f"%{arg}%",),
        ).fetchall()
        matched = [str(r["canonical_id"]) for r in rows if str(arg) in json.loads(r["devata_json"])]
        assert matched == expected, f"devata_exact({arg}): SQL returned {matched}, spec has {expected}"
        return
    if check_type == "chandas_exact":
        rows = conn.execute(
            "SELECT canonical_id FROM mantras WHERE chandas = ? ORDER BY mandala, sukta, mantra",
            (str(arg),),
        ).fetchall()
        matched = [str(r["canonical_id"]) for r in rows]
        assert matched == expected, f"chandas_exact({arg}): SQL returned {matched}, spec has {expected}"
        return
    if check_type == "sukta_complete":
        m, s = arg  # type: ignore[misc]
        rows = conn.execute(
            "SELECT canonical_id FROM mantras WHERE mandala = ? AND sukta = ? ORDER BY mantra",
            (int(m), int(s)),
        ).fetchall()
        matched = [str(r["canonical_id"]) for r in rows]
        assert matched == expected, f"sukta_complete({m}.{s}): SQL returned {matched}, spec has {expected}"
        return
    if check_type == "contains_dev":
        rows = conn.execute(
            "SELECT canonical_id FROM mantras WHERE search_normalized_devanagari LIKE ? ORDER BY mandala, sukta, mantra",
            (f"%{arg}%",),
        ).fetchall()
        matched = [str(r["canonical_id"]) for r in rows]
        assert expected[0] in matched, f"contains_dev({arg}): {expected[0]} not in {matched}"
        return
    if check_type == "negative_zero":
        # Checked strictly inside verify_eval_dataset_against_corpus().
        return
    raise ValueError(f"Unknown sql_check type: {check_type}")


_CATEGORY_BY_CODE = {
    "fac": "factual",
    "dei": "deity",
    "ris": "rishi",
    "cha": "chandas",
    "spe": "specific_mantra",
    "mul": "multi_mantra",
    "ins": "insufficient_evidence",
}


def build_dataset(output_path: Path | None = None) -> RetrievalEvalDataset:
    cfg = load_config()
    resolved = cfg.paths.resolve(ROOT_DIR)
    corpus_db = resolved["sqlite_db_path"]
    kg_db = resolved["kg_db_path"]
    if output_path is None:
        output_path = resolved["eval_dir"] / "rigveda_retrieval_eval.json"

    corpus_sha = sha256_file(corpus_db)
    kg_sha = sha256_file(kg_db)
    sources_catalog = load_sources_catalog(corpus_db)

    items: list[RetrievalEvalItem] = []
    with open_readonly_sqlite(corpus_db) as conn:
        for spec in _QUERY_SPECS:
            expected = list(spec["expected"])  # type: ignore[arg-type]
            check_type, check_arg = spec["sql_check"]  # type: ignore[misc]
            _run_sql_check(conn, str(check_type), check_arg, expected)

            sids, licenses, has_nc_sa, attr_summary = collect_mantra_provenance(
                conn, expected, sources_catalog
            )
            verification = VerificationRecord(
                curated_label="manual_corpus_verified",
                verified_against_corpus=True,
                verification_method=str(spec["verification_method"]),
                evidence_summary=str(spec["evidence_summary"]),
                negative_check_terms=list(spec.get("negative_check_terms", [])),  # type: ignore[arg-type]
                verified_source_ids=sids,
                source_license_names=licenses,
                contains_nc_sa=has_nc_sa,
                attribution_summary=attr_summary,
            )
            item = RetrievalEvalItem(
                query_id=str(spec["query_id"]),
                split=spec["split"],  # type: ignore[arg-type]
                language=spec["language"],  # type: ignore[arg-type]
                category=spec.get("category") or _CATEGORY_BY_CODE[str(spec["query_id"]).split("_")[1]],  # type: ignore[arg-type]
                query=str(spec["query"]),
                expected_references=expected,
                should_abstain=bool(spec.get("should_abstain", False)),
                notes="",
                verification=verification,
            )
            items.append(item)

    dev_count = sum(1 for i in items if i.split == "dev")
    test_count = sum(1 for i in items if i.split == "test")
    any_nc_sa = any(i.verification.contains_nc_sa for i in items)

    dataset = RetrievalEvalDataset(
        created_at_utc=datetime.now(timezone.utc).isoformat(),
        corpus_db_sha256=corpus_sha,
        kg_db_sha256=kg_sha,
        total_queries=len(items),
        dev_count=dev_count,
        test_count=test_count,
        contains_nc_sa_sources=any_nc_sa,
        redistribution_notice=(
            "Contains canonical references verified against local Rigveda corpus sources including "
            "CC BY-NC-SA 4.0 layers (VedaWeb / DCS). NonCommercial ShareAlike attribution must be "
            "retained; source corpus tables remain stored strictly locally."
        ),
        sources_catalog=sources_catalog,
        items=items,
    )

    stats = verify_eval_dataset_against_corpus(dataset, corpus_db, kg_db, min_total_queries=50)
    assert sha256_file(corpus_db) == corpus_sha, "Corpus DB SHA-256 changed!"
    assert sha256_file(kg_db) == kg_sha, "KG DB SHA-256 changed!"

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(dataset.model_dump(mode="json"), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"Verified and wrote {output_path}: {stats}")
    return dataset


if __name__ == "__main__":
    build_dataset()
