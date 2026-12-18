"""SQLite storage layer preserving immutable texts, provenance, morphology, and translations."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from vedaquery.core.exceptions import VedaQueryError
from vedaquery.core.logging_utils import get_logger
from vedaquery.core.schema import (
    AnukramaniMetadata,
    CommentaryEntry,
    MantraRecord,
    MantraTextVariants,
    MorphToken,
    ProvenanceRecord,
    TranslationEntry,
)

logger = get_logger(__name__)

_SCHEMA_SQL = """
PRAGMA foreign_keys = ON;
PRAGMA journal_mode = WAL;

CREATE TABLE IF NOT EXISTS corpora (
    corpus_id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    tradition TEXT NOT NULL,
    recension TEXT,
    description TEXT
);

CREATE TABLE IF NOT EXISTS sources (
    source_id TEXT PRIMARY KEY,
    source_name TEXT NOT NULL,
    edition TEXT NOT NULL,
    translator_or_editor TEXT,
    license_name TEXT NOT NULL,
    license_url TEXT,
    attribution_text TEXT NOT NULL,
    source_url TEXT,
    notes TEXT
);

CREATE TABLE IF NOT EXISTS mantras (
    canonical_id TEXT PRIMARY KEY,
    padded_id TEXT NOT NULL UNIQUE,
    corpus_id TEXT NOT NULL REFERENCES corpora(corpus_id),
    recension TEXT NOT NULL,
    mandala INTEGER NOT NULL,
    sukta INTEGER NOT NULL,
    mantra INTEGER NOT NULL,
    -- Immutable original textual layers (never overwritten)
    original_devanagari TEXT,
    original_iast TEXT,
    original_padapatha TEXT,
    original_devanagari_source_id TEXT REFERENCES sources(source_id),
    original_iast_source_id TEXT REFERENCES sources(source_id),
    original_padapatha_source_id TEXT REFERENCES sources(source_id),
    original_devanagari_alt TEXT,
    original_devanagari_alt_source_id TEXT REFERENCES sources(source_id),
    original_iast_lubotsky TEXT,
    original_iast_vnh TEXT,
    -- Separate search-normalized representations
    slp1_transliteration TEXT,
    search_normalized_devanagari TEXT,
    search_normalized_iast TEXT,
    ascii_folded TEXT,
    -- Traditional Anukramaṇī metadata
    rishi_json TEXT NOT NULL,
    devata_json TEXT NOT NULL,
    chandas TEXT,
    anukramani_source_id TEXT REFERENCES sources(source_id),
    strata_json TEXT NOT NULL,
    primary_source_id TEXT NOT NULL REFERENCES sources(source_id),
    UNIQUE(corpus_id, mandala, sukta, mantra)
);

CREATE TABLE IF NOT EXISTS translations (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    canonical_id TEXT NOT NULL REFERENCES mantras(canonical_id) ON DELETE CASCADE,
    translator TEXT NOT NULL,
    language TEXT NOT NULL,
    tradition TEXT NOT NULL,
    source_layer TEXT NOT NULL DEFAULT 'translation',
    text TEXT NOT NULL,
    alignment_confidence TEXT NOT NULL,
    source_id TEXT NOT NULL REFERENCES sources(source_id),
    UNIQUE(canonical_id, translator, source_id)
);

CREATE TABLE IF NOT EXISTS commentaries (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    canonical_id TEXT NOT NULL REFERENCES mantras(canonical_id) ON DELETE CASCADE,
    author TEXT NOT NULL,
    language TEXT NOT NULL,
    source_layer TEXT NOT NULL DEFAULT 'commentary',
    text TEXT NOT NULL,
    source_id TEXT NOT NULL REFERENCES sources(source_id)
);

CREATE TABLE IF NOT EXISTS morphology_tokens (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    canonical_id TEXT NOT NULL REFERENCES mantras(canonical_id) ON DELETE CASCADE,
    position INTEGER NOT NULL,
    surface_form TEXT NOT NULL,
    padapatha_form TEXT,
    lemma TEXT,
    upos TEXT,
    xpos TEXT,
    features_json TEXT NOT NULL,
    source_layer TEXT NOT NULL DEFAULT 'morphology',
    source_id TEXT NOT NULL REFERENCES sources(source_id)
);

CREATE TABLE IF NOT EXISTS alignment_issues (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    source_id TEXT NOT NULL,
    canonical_id TEXT,
    issue_type TEXT NOT NULL,
    detail TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS ingestion_runs (
    run_id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL,
    total_mantras INTEGER NOT NULL,
    report_json TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_mantras_coords ON mantras(corpus_id, mandala, sukta, mantra);
CREATE INDEX IF NOT EXISTS idx_mantras_chandas ON mantras(chandas);
CREATE INDEX IF NOT EXISTS idx_translations_cid ON translations(canonical_id);
CREATE INDEX IF NOT EXISTS idx_translations_translator ON translations(translator);
CREATE INDEX IF NOT EXISTS idx_morph_cid ON morphology_tokens(canonical_id);
CREATE INDEX IF NOT EXISTS idx_morph_lemma ON morphology_tokens(lemma);
"""


class SQLiteCorpusStore:
    """SQLite persistence manager for VedaQuery corpora."""

    def __init__(self, db_path: Path | str) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)

    def connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        return conn

    def initialize_fresh(self) -> None:
        """Create schema cleanly in a fresh database file."""
        if self.db_path.exists():
            self.db_path.unlink()
        with self.connect() as conn:
            conn.executescript(_SCHEMA_SQL)

    def ensure_schema(self) -> None:
        with self.connect() as conn:
            conn.executescript(_SCHEMA_SQL)

    def upsert_corpus(self, corpus_id: str, name: str, tradition: str, recension: str, description: str) -> None:
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO corpora (corpus_id, name, tradition, recension, description)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(corpus_id) DO UPDATE SET
                    name=excluded.name, tradition=excluded.tradition,
                    recension=excluded.recension, description=excluded.description
                """,
                (corpus_id, name, tradition, recension, description),
            )

    def insert_sources(self, sources: list[ProvenanceRecord]) -> None:
        with self.connect() as conn:
            conn.executemany(
                """
                INSERT INTO sources (
                    source_id, source_name, edition, translator_or_editor,
                    license_name, license_url, attribution_text, source_url, notes
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(source_id) DO UPDATE SET
                    source_name=excluded.source_name,
                    edition=excluded.edition,
                    translator_or_editor=excluded.translator_or_editor,
                    license_name=excluded.license_name,
                    license_url=excluded.license_url,
                    attribution_text=excluded.attribution_text,
                    source_url=excluded.source_url,
                    notes=excluded.notes
                """,
                [
                    (
                        s.source_id,
                        s.source_name,
                        s.edition,
                        s.translator_or_editor,
                        s.license_name,
                        s.license_url,
                        s.attribution_text,
                        s.source_url,
                        s.notes,
                    )
                    for s in sources
                ],
            )

    def write_corpus_batch(
        self,
        records: list[MantraRecord],
        extra_metadata_by_id: dict[str, dict[str, str | None]],
        issues: list[tuple[str, str | None, str, str]],
        report_json: str,
        created_at: str,
    ) -> None:
        """Atomically persist all mantras, translations, commentaries, morphology, and issues."""
        seen_ids: set[str] = set()
        for rec in records:
            if rec.canonical_id in seen_ids:
                raise VedaQueryError(f"Duplicate canonical_id detected during ingestion: {rec.canonical_id}")
            seen_ids.add(rec.canonical_id)

        with self.connect() as conn:
            conn.executemany(
                """
                INSERT INTO mantras (
                    canonical_id, padded_id, corpus_id, recension, mandala, sukta, mantra,
                    original_devanagari, original_iast, original_padapatha,
                    original_devanagari_source_id, original_iast_source_id, original_padapatha_source_id,
                    original_devanagari_alt, original_devanagari_alt_source_id,
                    original_iast_lubotsky, original_iast_vnh,
                    slp1_transliteration, search_normalized_devanagari, search_normalized_iast, ascii_folded,
                    rishi_json, devata_json, chandas, anukramani_source_id, strata_json, primary_source_id
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        r.canonical_id,
                        extra_metadata_by_id[r.canonical_id]["padded_id"],
                        r.corpus_id,
                        r.recension,
                        r.mandala,
                        r.sukta,
                        r.mantra,
                        r.texts.original_devanagari,
                        r.texts.original_iast,
                        r.texts.original_padapatha,
                        extra_metadata_by_id[r.canonical_id]["dev_src_id"],
                        extra_metadata_by_id[r.canonical_id]["iast_src_id"],
                        extra_metadata_by_id[r.canonical_id]["pada_src_id"],
                        extra_metadata_by_id[r.canonical_id]["dev_alt"],
                        extra_metadata_by_id[r.canonical_id]["dev_alt_src_id"],
                        extra_metadata_by_id[r.canonical_id]["iast_lubotsky"],
                        extra_metadata_by_id[r.canonical_id]["iast_vnh"],
                        r.texts.slp1_transliteration,
                        r.texts.search_normalized_devanagari,
                        r.texts.search_normalized_iast,
                        r.texts.ascii_folded,
                        json.dumps(r.anukramani.rishi, ensure_ascii=False),
                        json.dumps(r.anukramani.devata, ensure_ascii=False),
                        r.anukramani.chandas,
                        r.anukramani.provenance_id,
                        extra_metadata_by_id[r.canonical_id]["strata_json"],
                        r.provenance.source_id,
                    )
                    for r in records
                ],
            )

            translation_rows = [
                (
                    r.canonical_id,
                    t.translator,
                    t.language,
                    t.tradition,
                    "translation",
                    t.text,
                    t.alignment_confidence,
                    t.provenance.source_id,
                )
                for r in records
                for t in r.translations
            ]
            conn.executemany(
                """
                INSERT INTO translations (
                    canonical_id, translator, language, tradition, source_layer,
                    text, alignment_confidence, source_id
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                translation_rows,
            )

            commentary_rows = [
                (
                    r.canonical_id,
                    c.author,
                    c.language,
                    "commentary",
                    c.text,
                    c.provenance.source_id,
                )
                for r in records
                for c in r.commentaries
            ]
            conn.executemany(
                """
                INSERT INTO commentaries (
                    canonical_id, author, language, source_layer, text, source_id
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                commentary_rows,
            )

            morph_rows = [
                (
                    r.canonical_id,
                    tok.position,
                    tok.surface_form,
                    tok.padapatha_form,
                    tok.lemma,
                    tok.upos,
                    tok.xpos,
                    json.dumps(tok.features, ensure_ascii=False),
                    "morphology",
                    tok.provenance_id,
                )
                for r in records
                for tok in r.morphology
            ]
            conn.executemany(
                """
                INSERT INTO morphology_tokens (
                    canonical_id, position, surface_form, padapatha_form,
                    lemma, upos, xpos, features_json, source_layer, source_id
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                morph_rows,
            )

            conn.executemany(
                """
                INSERT INTO alignment_issues (source_id, canonical_id, issue_type, detail)
                VALUES (?, ?, ?, ?)
                """,
                issues,
            )

            conn.execute(
                """
                INSERT INTO ingestion_runs (created_at, total_mantras, report_json)
                VALUES (?, ?, ?)
                """,
                (created_at, len(records), report_json),
            )

        logger.info("Persisted %d mantras, %d translations, %d morphology tokens to %s.", len(records), len(translation_rows), len(morph_rows), self.db_path)

    def get_source_map(self) -> dict[str, ProvenanceRecord]:
        with self.connect() as conn:
            rows = conn.execute("SELECT * FROM sources").fetchall()
        return {
            row["source_id"]: ProvenanceRecord(
                source_id=row["source_id"],
                source_name=row["source_name"],
                edition=row["edition"],
                translator_or_editor=row["translator_or_editor"],
                license_name=row["license_name"],
                license_url=row["license_url"],
                attribution_text=row["attribution_text"],
                source_url=row["source_url"],
                notes=row["notes"],
            )
            for row in rows
        }

    def get_mantra(self, canonical_id: str) -> MantraRecord | None:
        with self.connect() as conn:
            row = conn.execute("SELECT * FROM mantras WHERE canonical_id = ?", (canonical_id,)).fetchone()
            if not row:
                return None
            t_rows = conn.execute("SELECT * FROM translations WHERE canonical_id = ? ORDER BY id", (canonical_id,)).fetchall()
            c_rows = conn.execute("SELECT * FROM commentaries WHERE canonical_id = ? ORDER BY id", (canonical_id,)).fetchall()
            m_rows = conn.execute("SELECT * FROM morphology_tokens WHERE canonical_id = ? ORDER BY source_id, position", (canonical_id,)).fetchall()

        sources = self.get_source_map()
        translations = [
            TranslationEntry(
                translator=tr["translator"],
                language=tr["language"],
                tradition=tr["tradition"],
                text=tr["text"],
                alignment_confidence=tr["alignment_confidence"],
                provenance=sources[tr["source_id"]],
            )
            for tr in t_rows
        ]
        commentaries = [
            CommentaryEntry(
                author=cr["author"],
                language=cr["language"],
                text=cr["text"],
                provenance=sources[cr["source_id"]],
            )
            for cr in c_rows
        ]
        morphology = [
            MorphToken(
                position=mr["position"],
                surface_form=mr["surface_form"],
                padapatha_form=mr["padapatha_form"],
                lemma=mr["lemma"],
                upos=mr["upos"],
                xpos=mr["xpos"],
                features=json.loads(mr["features_json"]),
                provenance_id=mr["source_id"],
            )
            for mr in m_rows
        ]
        return MantraRecord(
            canonical_id=row["canonical_id"],
            corpus_id=row["corpus_id"],
            recension=row["recension"],
            mandala=row["mandala"],
            sukta=row["sukta"],
            mantra=row["mantra"],
            texts=MantraTextVariants(
                original_devanagari=row["original_devanagari"],
                original_iast=row["original_iast"],
                original_padapatha=row["original_padapatha"],
                slp1_transliteration=row["slp1_transliteration"],
                search_normalized_devanagari=row["search_normalized_devanagari"],
                search_normalized_iast=row["search_normalized_iast"],
                ascii_folded=row["ascii_folded"],
            ),
            anukramani=AnukramaniMetadata(
                rishi=json.loads(row["rishi_json"]),
                devata=json.loads(row["devata_json"]),
                chandas=row["chandas"],
                provenance_id=row["anukramani_source_id"],
            ),
            morphology=morphology,
            translations=translations,
            commentaries=commentaries,
            provenance=sources[row["primary_source_id"]],
        )

