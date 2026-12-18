"""Phase 1 automated tests for Sanskrit normalization, provenance, alignment, and SQLite integrity."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest

from vedaquery.core.config import PROJECT_ROOT, load_config
from vedaquery.core.exceptions import VedaQueryError
from vedaquery.core.schema import (
    AnukramaniMetadata,
    MantraRecord,
    ProvenanceRecord,
)
from vedaquery.ingestion.anukramani_parser import _expand_verse_spec
from vedaquery.ingestion.identifiers import (
    format_canonical_id,
    format_padded_id,
    parse_rv_reference,
)
from vedaquery.ingestion.sqlite_store import SQLiteCorpusStore
from vedaquery.sanskrit.normalizer import (
    build_mantra_text_variants,
    fold_iast_to_ascii,
    normalize_iso15919_and_strip_accents,
    normalize_query_variants,
    strip_vedic_accents_devanagari,
    transliterate_sanskrit,
)


def _get_db_path() -> Path:
    cfg = load_config()
    return cfg.paths.resolve(PROJECT_ROOT)["sqlite_db_path"]


# ---------------------------------------------------------------------------
# 1 & 2. Sanskrit Unicode & Vedic accent preservation vs search normalization
# ---------------------------------------------------------------------------


def test_vedic_accent_and_unicode_preservation_devanagari_and_iast() -> None:
    orig_dev = "अ॒ग्निमी॑ळे पु॒रोहि॑तं य॒ज्ञस्य॑ दे॒वमृ॒त्विज॑म्"
    orig_iast = "agním īḷe puróhitaṃ\nyajñásya devám r̥tvíjam"
    orig_pada = "agnim īl̥e puraḥ-hitam yajñasya devam r̥tvijam"

    variants = build_mantra_text_variants(orig_dev, orig_iast, orig_pada)

    # Originals MUST remain byte-for-byte identical, including U+0951, U+0952, combining acute
    assert variants.original_devanagari == orig_dev
    assert "\u0951" in (variants.original_devanagari or "")
    assert "\u0952" in (variants.original_devanagari or "")
    assert variants.original_iast == orig_iast
    assert "\u0301" in (variants.original_iast or "") or "í" in (variants.original_iast or "")
    assert variants.original_padapatha == orig_pada

    # Search-normalized representations must be separate and accent-free
    assert variants.search_normalized_devanagari == "अग्निमीळे पुरोहितं यज्ञस्य देवमृत्विजम्"
    assert "\u0951" not in (variants.search_normalized_devanagari or "")
    assert "\u0952" not in (variants.search_normalized_devanagari or "")
    assert variants.search_normalized_iast == "agnim īḷe purohitaṃ yajñasya devam ṛtvijam"
    assert variants.ascii_folded is not None
    assert "agnim ile purohitam yajnasya devam rtvijam" in variants.ascii_folded


def test_sanskrit_normalizer_handles_iso15919_and_queries() -> None:
    assert normalize_iso15919_and_strip_accents("r̥tásya") == "ṛtasya"
    assert fold_iast_to_ascii("ṛtásya śrī́ uṣás") == "rtasya sri usas"
    assert strip_vedic_accents_devanagari("ऋ॒तस्य॑ । १ ॥") == "ऋतस्य"
    assert transliterate_sanskrit("अ॒ग्निम्", "devanagari", "iast") == "agnim"

    q_dev = normalize_query_variants("अग्नि")
    assert q_dev["devanagari"] == "अग्नि"
    assert q_dev["iast"] == "agni"
    assert q_dev["ascii"] == "agni"


# ---------------------------------------------------------------------------
# 3. Canonical mantra identifiers
# ---------------------------------------------------------------------------


def test_canonical_mantra_identifiers_roundtrip_and_bounds() -> None:
    assert format_canonical_id(1, 1, 1) == "RV 1.1.1"
    assert format_padded_id(1, 1, 1) == "01.001.01"
    assert parse_rv_reference("RV 1.1.1") == (1, 1, 1)
    assert parse_rv_reference("01.001.01") == (1, 1, 1)
    assert parse_rv_reference("b10_h129_07") == (10, 129, 7)

    with pytest.raises(VedaQueryError):
        parse_rv_reference("RV 11.1.1")
    with pytest.raises(VedaQueryError):
        parse_rv_reference("invalid-ref")


def test_anukramani_range_expansion() -> None:
    expanded = _expand_verse_spec("(1-3)aśvinau,(4-6)indraḥ", 6)
    assert expanded[1] == ["aśvinau"]
    assert expanded[3] == ["aśvinau"]
    assert expanded[4] == ["indraḥ"]
    assert expanded[6] == ["indraḥ"]


# ---------------------------------------------------------------------------
# 4, 5, 6, 7, 8, 9. Persisted SQLite ingestion tests (requires ingested DB)
# ---------------------------------------------------------------------------


def test_database_integrity_and_complete_mantra_count() -> None:
    db_path = _get_db_path()
    assert db_path.exists(), f"SQLite DB missing at {db_path}; run scripts/run_ingestion.py first."

    store = SQLiteCorpusStore(db_path)
    with store.connect() as conn:
        fk_status = conn.execute("PRAGMA foreign_keys;").fetchone()[0]
        assert fk_status == 1
        total = conn.execute("SELECT COUNT(*) FROM mantras WHERE corpus_id = 'rigveda'").fetchone()[0]
        mandala_cnt = conn.execute("SELECT COUNT(DISTINCT mandala) FROM mantras").fetchone()[0]
        sukta_cnt = conn.execute("SELECT COUNT(DISTINCT mandala || '.' || sukta) FROM mantras").fetchone()[0]
        run_cnt = conn.execute("SELECT COUNT(*) FROM ingestion_runs").fetchone()[0]

    assert total == 10552
    assert mandala_cnt == 10
    assert sukta_cnt == 1028
    assert run_cnt >= 1


def test_duplicate_detection_in_db_and_store_guard(tmp_path: Path) -> None:
    db_path = _get_db_path()
    store = SQLiteCorpusStore(db_path)
    with store.connect() as conn:
        dups = conn.execute(
            "SELECT canonical_id, COUNT(*) c FROM mantras GROUP BY canonical_id HAVING c > 1"
        ).fetchall()
    assert dups == []

    # Verify duplicate guard raises VedaQueryError on duplicate batch entry
    test_db = tmp_path / "dup.db"
    test_store = SQLiteCorpusStore(test_db)
    test_store.initialize_fresh()
    prov = ProvenanceRecord(
        source_id="test_src",
        source_name="Test",
        edition="1.0",
        license_name="CC BY 4.0",
        attribution_text="Test attribution",
    )
    rec = MantraRecord(
        canonical_id="RV 1.1.1",
        mandala=1,
        sukta=1,
        mantra=1,
        texts=build_mantra_text_variants("अ॒ग्निम्", "agním", "agnim"),
        anukramani=AnukramaniMetadata(rishi=["Madhucchandas"], devata=["Agni"], chandas="Gāyatrī"),
        provenance=prov,
    )
    meta = {
        "RV 1.1.1": {
            "padded_id": "01.001.01",
            "dev_src_id": "test_src",
            "iast_src_id": "test_src",
            "pada_src_id": "test_src",
            "dev_alt": None,
            "dev_alt_src_id": None,
            "iast_lubotsky": None,
            "iast_vnh": None,
            "strata_json": "[]",
        }
    }
    with pytest.raises(VedaQueryError, match="Duplicate canonical_id"):
        test_store.write_corpus_batch([rec, rec], meta, [], "{}", "2026-01-01T00:00:00Z")


def test_cross_source_alignment_and_translation_attribution() -> None:
    store = SQLiteCorpusStore(_get_db_path())
    rv_1_1_1 = store.get_mantra("RV 1.1.1")
    assert rv_1_1_1 is not None

    # Original Sanskrit layers preserved with Vedic accents
    assert rv_1_1_1.texts.original_devanagari is not None
    assert "\u0951" in rv_1_1_1.texts.original_devanagari
    assert "\u0952" in rv_1_1_1.texts.original_devanagari
    assert rv_1_1_1.texts.original_iast is not None
    assert rv_1_1_1.texts.original_padapatha is not None

    # Anukramaṇī metadata aligned
    assert any("madhucch" in r.lower() for r in rv_1_1_1.anukramani.rishi)
    assert any("agni" in d.lower() for d in rv_1_1_1.anukramani.devata)
    assert rv_1_1_1.anukramani.chandas is not None and "gāyatrī" in rv_1_1_1.anukramani.chandas.lower()

    # Morphology includes both VedaWeb Zurich and DCS CoNLL-U
    morph_sources = {tok.provenance_id for tok in rv_1_1_1.morphology}
    assert "vedaweb_zurich" in morph_sources
    assert "dcs_conllu" in morph_sources

    # Translations include distinct attributed translators
    translators = {t.translator: t for t in rv_1_1_1.translations}
    assert "Ralph T.H. Griffith" in translators
    assert translators["Ralph T.H. Griffith"].language == "en"
    assert "CC BY-NC-SA 4.0" in translators["Ralph T.H. Griffith"].provenance.license_name
    assert "Horace Hayman Wilson" in translators
    assert translators["Horace Hayman Wilson"].provenance.license_name == "Public Domain"


def test_license_metadata_preserved_across_all_sources() -> None:
    store = SQLiteCorpusStore(_get_db_path())
    sources = store.get_source_map()

    assert "vedaweb_zurich" in sources
    assert sources["vedaweb_zurich"].license_name == "CC BY 4.0"
    assert sources["vedaweb_eichler"].license_name == "CC BY-NC-SA 4.0"
    assert sources["vedaweb_griffith"].license_name == "CC BY-NC-SA 4.0"
    assert sources["dcs_conllu"].license_name == "CC BY 4.0 / CC BY 3.0"
    assert sources["wsc2023_anukramani"].license_name == "Apache-2.0"
    assert sources["dharmic_data_rv"].license_name == "ODbL v1.0"
    assert sources["wilson_archive"].license_name == "Public Domain"
    for src in sources.values():
        assert src.attribution_text.strip()
        assert src.edition.strip()


def test_missing_data_preserved_as_none_never_fabricated() -> None:
    store = SQLiteCorpusStore(_get_db_path())
    # Per VedaWeb documentation, RV 9.97.35 has no Padapāṭha transliteration
    rv_9_97_35 = store.get_mantra("RV 9.97.35")
    assert rv_9_97_35 is not None
    assert rv_9_97_35.texts.original_padapatha is None

    # Ensure zero 'N/A' sentinel placeholders exist anywhere in SQLite
    with store.connect() as conn:
        for col in ("original_devanagari", "original_iast", "original_padapatha"):
            sentinel_cnt = conn.execute(
                f"SELECT COUNT(*) FROM mantras WHERE upper(trim({col})) IN ('N/A', 'NA', '-', '')"
            ).fetchone()[0]
            assert sentinel_cnt == 0
        tr_sentinels = conn.execute(
            "SELECT COUNT(*) FROM translations WHERE upper(trim(text)) IN ('N/A', 'NA', '-', '')"
        ).fetchone()[0]
        assert tr_sentinels == 0

    # Check explicitly that missing optional translations (e.g. Macdonell) are absent on unannotated hymns
    rv_1_2_1 = store.get_mantra("RV 1.2.1")
    assert rv_1_2_1 is not None
    assert all(t.text.strip() for t in rv_1_2_1.translations)
    assert all(t.translator != "Arthur A. Macdonell" for t in rv_1_2_1.translations)

