"""Dedicated read/write SQLite sidecar store for indexed chunks (keeps corpus DB untouched)."""

from __future__ import annotations

import json
from pathlib import Path
import sqlite3

from vedaquery.core.exceptions import ProvenanceError, VedaQueryError
from vedaquery.core.schema import ProvenanceRecord
from vedaquery.indexing.chunker import (
    is_nc_sa_license,
    resolve_provenance_layers,
    validate_unique_chunk_ids,
)
from vedaquery.indexing.schema import CorpusChunk

_CHUNKS_SCHEMA_SQL = """
PRAGMA foreign_keys = ON;
PRAGMA journal_mode = WAL;

CREATE TABLE IF NOT EXISTS sources (
    source_id TEXT PRIMARY KEY,
    source_name TEXT NOT NULL,
    edition TEXT NOT NULL,
    translator_or_editor TEXT,
    license_name TEXT NOT NULL,
    license_url TEXT,
    attribution_text TEXT NOT NULL,
    source_url TEXT,
    notes TEXT,
    is_nc_sa INTEGER NOT NULL,
    redistribution_policy TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS chunks (
    faiss_id INTEGER PRIMARY KEY,
    chunk_id TEXT NOT NULL UNIQUE,
    strategy TEXT NOT NULL,
    corpus_id TEXT NOT NULL,
    recension TEXT NOT NULL,
    mandala INTEGER NOT NULL,
    sukta INTEGER NOT NULL,
    mantra INTEGER,
    start_mantra INTEGER NOT NULL,
    end_mantra INTEGER NOT NULL,
    primary_canonical_id TEXT NOT NULL,
    canonical_ids_json TEXT NOT NULL,
    source_reference TEXT NOT NULL,
    pada_index INTEGER,
    pada_label TEXT,
    rishi_json TEXT NOT NULL,
    devata_json TEXT NOT NULL,
    chandas TEXT,
    search_text TEXT NOT NULL,
    lexical_text TEXT NOT NULL,
    display_snippet TEXT NOT NULL,
    source_ids_json TEXT NOT NULL,
    license_names_json TEXT NOT NULL,
    contains_nc_sa INTEGER NOT NULL,
    redistribution_policy TEXT NOT NULL,
    layer_sources_json TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_chunks_coords ON chunks(mandala, sukta, start_mantra);
CREATE INDEX IF NOT EXISTS idx_chunks_cid ON chunks(primary_canonical_id);
CREATE INDEX IF NOT EXISTS idx_chunks_strategy ON chunks(strategy);
"""


class ChunkSQLiteStore:
    """Persists chunks aligned 1-to-1 with FAISS integer IDs `0..N-1`."""

    def __init__(self, db_path: Path | str) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._sources_cache: dict[str, ProvenanceRecord] | None = None

    def connect(self, read_only: bool = False) -> sqlite3.Connection:
        if read_only:
            resolved = self.db_path.resolve()
            if not resolved.exists():
                raise FileNotFoundError(f"Chunks SQLite DB not found: {resolved}")
            conn = sqlite3.connect(f"file:{resolved.as_posix()}?mode=ro", uri=True)
            conn.execute("PRAGMA query_only = ON;")
        else:
            conn = sqlite3.connect(str(self.db_path))
            conn.execute("PRAGMA foreign_keys = ON;")
        conn.row_factory = sqlite3.Row
        return conn

    def write_chunks(
        self,
        chunks: list[CorpusChunk],
        sources_map: dict[str, ProvenanceRecord],
    ) -> None:
        """Atomically overwrite chunks store with validated, duplicate-free chunks."""
        validate_unique_chunk_ids(chunks)
        for ch in chunks:
            for sid in ch.source_ids:
                if sid not in sources_map:
                    raise ProvenanceError(f"Missing provenance record for source_id={sid!r}")

        if self.db_path.exists():
            self.db_path.unlink()

        with self.connect(read_only=False) as conn:
            conn.executescript(_CHUNKS_SCHEMA_SQL)
            conn.executemany(
                """
                INSERT INTO sources (
                    source_id, source_name, edition, translator_or_editor,
                    license_name, license_url, attribution_text, source_url,
                    notes, is_nc_sa, redistribution_policy
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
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
                        1 if is_nc_sa_license(s.license_name) else 0,
                        "local_only_nc_sa" if is_nc_sa_license(s.license_name) else "attributable_open",
                    )
                    for s in sources_map.values()
                ],
            )
            conn.executemany(
                """
                INSERT INTO chunks (
                    faiss_id, chunk_id, strategy, corpus_id, recension,
                    mandala, sukta, mantra, start_mantra, end_mantra,
                    primary_canonical_id, canonical_ids_json, source_reference,
                    pada_index, pada_label, rishi_json, devata_json, chandas,
                    search_text, lexical_text, display_snippet,
                    source_ids_json, license_names_json, contains_nc_sa,
                    redistribution_policy, layer_sources_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        idx,
                        ch.chunk_id,
                        ch.strategy,
                        ch.corpus_id,
                        ch.recension,
                        ch.mandala,
                        ch.sukta,
                        ch.mantra,
                        ch.start_mantra,
                        ch.end_mantra,
                        ch.primary_canonical_id,
                        json.dumps(ch.canonical_ids, ensure_ascii=False),
                        ch.source_reference,
                        ch.pada_index,
                        ch.pada_label,
                        json.dumps(ch.rishi, ensure_ascii=False),
                        json.dumps(ch.devata, ensure_ascii=False),
                        ch.chandas,
                        ch.search_text,
                        ch.lexical_text,
                        ch.display_snippet,
                        json.dumps(ch.source_ids, ensure_ascii=False),
                        json.dumps(ch.license_names, ensure_ascii=False),
                        1 if ch.contains_nc_sa else 0,
                        ch.redistribution_policy,
                        json.dumps(ch.layer_sources, ensure_ascii=False),
                    )
                    for idx, ch in enumerate(chunks)
                ],
            )
        self._sources_cache = dict(sources_map)

    def get_source_map(self) -> dict[str, ProvenanceRecord]:
        if self._sources_cache is not None:
            return self._sources_cache
        with self.connect(read_only=True) as conn:
            rows = conn.execute("SELECT * FROM sources").fetchall()
        self._sources_cache = {
            r["source_id"]: ProvenanceRecord(
                source_id=r["source_id"],
                source_name=r["source_name"],
                edition=r["edition"],
                translator_or_editor=r["translator_or_editor"],
                license_name=r["license_name"],
                license_url=r["license_url"],
                attribution_text=r["attribution_text"],
                source_url=r["source_url"],
                notes=r["notes"],
            )
            for r in rows
        }
        return self._sources_cache

    def _row_to_chunk(self, r: sqlite3.Row, include_full_layers: bool) -> CorpusChunk:
        sources_map = self.get_source_map()
        layer_sources = json.loads(r["layer_sources_json"])
        source_ids, license_names, contains_nc_sa, policy, layers = resolve_provenance_layers(
            layer_sources, sources_map, include_full_layers=include_full_layers
        )
        return CorpusChunk(
            chunk_id=r["chunk_id"],
            strategy=r["strategy"],
            corpus_id=r["corpus_id"],
            recension=r["recension"],
            mandala=int(r["mandala"]),
            sukta=int(r["sukta"]),
            mantra=int(r["mantra"]) if r["mantra"] is not None else None,
            start_mantra=int(r["start_mantra"]),
            end_mantra=int(r["end_mantra"]),
            primary_canonical_id=r["primary_canonical_id"],
            canonical_ids=json.loads(r["canonical_ids_json"]),
            source_reference=r["source_reference"],
            pada_index=int(r["pada_index"]) if r["pada_index"] is not None else None,
            pada_label=r["pada_label"],
            rishi=json.loads(r["rishi_json"]),
            devata=json.loads(r["devata_json"]),
            chandas=r["chandas"],
            search_text=r["search_text"],
            lexical_text=r["lexical_text"],
            display_snippet=r["display_snippet"],
            source_ids=source_ids,
            license_names=license_names,
            contains_nc_sa=contains_nc_sa,
            redistribution_policy=policy,
            layer_sources=layer_sources,
            layer_provenance=layers,
        )

    def count(self) -> int:
        with self.connect(read_only=True) as conn:
            return int(conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0])

    def get_by_faiss_ids(
        self,
        faiss_ids: list[int],
        include_full_layers: bool = True,
    ) -> dict[int, CorpusChunk]:
        if not faiss_ids:
            return {}
        placeholders = ",".join("?" for _ in faiss_ids)
        with self.connect(read_only=True) as conn:
            rows = conn.execute(
                f"SELECT * FROM chunks WHERE faiss_id IN ({placeholders})",
                [int(fid) for fid in faiss_ids],
            ).fetchall()
        return {
            int(r["faiss_id"]): self._row_to_chunk(r, include_full_layers=include_full_layers)
            for r in rows
        }

    def get_matching_faiss_ids(
        self,
        mandala: int | None = None,
        canonical_id: str | None = None,
        devata: str | None = None,
        rishi: str | None = None,
        chandas: str | None = None,
    ) -> set[int] | None:
        """Return matching faiss_ids for metadata filtering, or None if no filter supplied."""
        if not any(v is not None for v in (mandala, canonical_id, devata, rishi, chandas)):
            return None

        clauses: list[str] = []
        params: list[object] = []
        if mandala is not None:
            clauses.append("mandala = ?")
            params.append(int(mandala))
        if canonical_id is not None:
            clauses.append("(primary_canonical_id = ? OR canonical_ids_json LIKE ?)")
            params.extend([canonical_id, f'%"{canonical_id}"%'])
        if devata is not None:
            clauses.append("lower(devata_json) LIKE ?")
            params.append(f"%{devata.lower()}%")
        if rishi is not None:
            clauses.append("lower(rishi_json) LIKE ?")
            params.append(f"%{rishi.lower()}%")
        if chandas is not None:
            clauses.append("lower(coalesce(chandas, '')) LIKE ?")
            params.append(f"%{chandas.lower()}%")

        sql = "SELECT faiss_id FROM chunks WHERE " + " AND ".join(clauses)
        with self.connect(read_only=True) as conn:
            rows = conn.execute(sql, params).fetchall()
        return {int(r["faiss_id"]) for r in rows}

    def verify_alignment(self) -> tuple[int, int, int]:
        """Verify 0..N-1 contiguous faiss_id range, unique chunk_ids, and license tracking."""
        with self.connect(read_only=True) as conn:
            row = conn.execute(
                "SELECT COUNT(*), MIN(faiss_id), MAX(faiss_id), SUM(contains_nc_sa) FROM chunks"
            ).fetchone()
            total = int(row[0] or 0)
            min_id = row[1]
            max_id = row[2]
            nc_sa_count = int(row[3] or 0)
        if total == 0:
            raise VedaQueryError("ChunkSQLiteStore is empty.")
        if min_id != 0 or max_id != total - 1:
            raise VedaQueryError(
                f"FAISS ID alignment broken: expected 0..{total - 1}, got {min_id}..{max_id}."
            )
        return total, nc_sa_count, total - nc_sa_count

