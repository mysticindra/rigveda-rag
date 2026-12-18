"""Corpus-backed verification utilities for Rigveda retrieval evaluation datasets."""

from __future__ import annotations

import json
from pathlib import Path
import sqlite3
from typing import Iterable

from vedaquery.core.exceptions import ProvenanceError, VedaQueryError
from vedaquery.evaluation.retrieval_schema import (
    EvalSplit,
    QueryLanguage,
    RetrievalEvalDataset,
    RetrievalEvalItem,
    RetrievalQueryCategory,
)
from vedaquery.indexing.chunker import is_nc_sa_license, open_readonly_sqlite


def load_sources_catalog(corpus_db_path: Path) -> dict[str, dict[str, str]]:
    """Read source attribution, edition, and license catalog strictly read-only."""
    with open_readonly_sqlite(corpus_db_path) as conn:
        rows = conn.execute(
            """
            SELECT source_id, source_name, edition, translator_or_editor,
                   license_name, license_url, attribution_text, source_url, notes
            FROM sources
            ORDER BY source_id
            """
        ).fetchall()
    return {
        str(r["source_id"]): {
            "source_id": str(r["source_id"]),
            "source_name": str(r["source_name"]),
            "edition": str(r["edition"]),
            "translator_or_editor": str(r["translator_or_editor"] or ""),
            "license_name": str(r["license_name"]),
            "license_url": str(r["license_url"] or ""),
            "attribution_text": str(r["attribution_text"]),
            "source_url": str(r["source_url"] or ""),
            "notes": str(r["notes"] or ""),
        }
        for r in rows
    }


def collect_mantra_provenance(
    conn: sqlite3.Connection,
    canonical_ids: Iterable[str],
    sources_catalog: dict[str, dict[str, str]],
) -> tuple[list[str], list[str], bool, str]:
    """Collect verified source_ids, licenses, NC-SA flag, and attribution summary for mantras."""
    ids = list(dict.fromkeys(canonical_ids))
    if not ids:
        all_sids = sorted(sources_catalog.keys())
        licenses = list(dict.fromkeys(sources_catalog[s]["license_name"] for s in all_sids))
        has_nc_sa = any(is_nc_sa_license(lic) for lic in licenses)
        attr = "; ".join(f"{s} ({sources_catalog[s]['license_name']})" for s in all_sids)
        return all_sids, licenses, has_nc_sa, f"Full-corpus check across sources: {attr}"

    placeholders = ",".join("?" * len(ids))
    m_rows = conn.execute(
        f"""
        SELECT canonical_id, primary_source_id, original_devanagari_source_id,
               original_iast_source_id, original_padapatha_source_id, anukramani_source_id
        FROM mantras
        WHERE canonical_id IN ({placeholders})
        """,
        ids,
    ).fetchall()
    found_ids = {str(r["canonical_id"]) for r in m_rows}
    missing = [cid for cid in ids if cid not in found_ids]
    if missing:
        raise VedaQueryError(f"Canonical IDs missing in corpus DB: {missing}")

    source_ids: list[str] = []
    seen_sids: set[str] = set()

    def _add_sid(sid: str | None) -> None:
        if sid and sid in sources_catalog and sid not in seen_sids:
            seen_sids.add(sid)
            source_ids.append(sid)

    for r in m_rows:
        for col in (
            "primary_source_id",
            "original_devanagari_source_id",
            "original_iast_source_id",
            "original_padapatha_source_id",
            "anukramani_source_id",
        ):
            _add_sid(r[col])

    tr_rows = conn.execute(
        f"SELECT DISTINCT source_id FROM translations WHERE canonical_id IN ({placeholders})",
        ids,
    ).fetchall()
    for r in tr_rows:
        _add_sid(r["source_id"])

    morph_rows = conn.execute(
        f"SELECT DISTINCT source_id FROM morphology_tokens WHERE canonical_id IN ({placeholders})",
        ids,
    ).fetchall()
    for r in morph_rows:
        _add_sid(r["source_id"])

    if not source_ids:
        raise ProvenanceError(f"No verified sources resolved for canonical IDs: {ids}")

    licenses = list(dict.fromkeys(sources_catalog[s]["license_name"] for s in source_ids))
    has_nc_sa = any(is_nc_sa_license(lic) for lic in licenses)
    attr = "; ".join(
        f"{sources_catalog[s]['source_name']} [{sources_catalog[s]['edition']}, {sources_catalog[s]['license_name']}]"
        for s in source_ids
    )
    return source_ids, licenses, has_nc_sa, attr


def count_term_occurrences_in_corpus(conn: sqlite3.Connection, term: str) -> int:
    """Count total case-insensitive LIKE matches of a term across all corpus layers."""
    pat = f"%{term}%"
    t_cnt = int(
        conn.execute(
            "SELECT COUNT(*) FROM translations WHERE LOWER(text) LIKE LOWER(?)", (pat,)
        ).fetchone()[0]
    )
    m_cnt = int(
        conn.execute(
            """
            SELECT COUNT(*) FROM mantras
            WHERE LOWER(original_devanagari) LIKE LOWER(?)
               OR LOWER(original_iast) LIKE LOWER(?)
               OR LOWER(search_normalized_devanagari) LIKE LOWER(?)
               OR LOWER(search_normalized_iast) LIKE LOWER(?)
               OR LOWER(ascii_folded) LIKE LOWER(?)
               OR LOWER(rishi_json) LIKE LOWER(?)
               OR LOWER(devata_json) LIKE LOWER(?)
               OR LOWER(chandas) LIKE LOWER(?)
            """,
            (pat, pat, pat, pat, pat, pat, pat, pat),
        ).fetchone()[0]
    )
    l_cnt = int(
        conn.execute(
            "SELECT COUNT(*) FROM morphology_tokens WHERE LOWER(lemma) LIKE LOWER(?)", (pat,)
        ).fetchone()[0]
    )
    return t_cnt + m_cnt + l_cnt


def verify_eval_dataset_against_corpus(
    dataset: RetrievalEvalDataset,
    corpus_db_path: Path,
    kg_db_path: Path,
    min_total_queries: int = 50,
) -> dict[str, object]:
    """Validate dataset schema, split integrity, SQLite/KG references, negative checks, and provenance."""
    items = dataset.items
    if len(items) < min_total_queries:
        raise VedaQueryError(f"Dataset must have >= {min_total_queries} items, got {len(items)}.")
    if dataset.total_queries != len(items):
        raise VedaQueryError(f"total_queries={dataset.total_queries} != len(items)={len(items)}.")

    dev_items = [i for i in items if i.split == "dev"]
    test_items = [i for i in items if i.split == "test"]
    if dataset.dev_count != len(dev_items) or dataset.test_count != len(test_items):
        raise VedaQueryError("dev_count/test_count mismatch against items.")

    # Disjoint IDs and disjoint normalized query texts across dev vs held-out test.
    qids = [i.query_id for i in items]
    if len(set(qids)) != len(qids):
        raise VedaQueryError("Duplicate query_id found in evaluation dataset.")

    dev_queries_norm = {i.query.strip().lower() for i in dev_items}
    test_queries_norm = {i.query.strip().lower() for i in test_items}
    if len(dev_queries_norm) != len(dev_items):
        raise VedaQueryError("Duplicate query text detected inside dev split.")
    if len(test_queries_norm) != len(test_items):
        raise VedaQueryError("Duplicate query text detected inside held-out test split.")
    overlap = dev_queries_norm & test_queries_norm
    if overlap:
        raise VedaQueryError(f"Held-out test leakage: overlapping queries in dev & test: {overlap}")

    required_langs: set[QueryLanguage] = {"english", "devanagari", "iast", "sanskrit_oriented"}
    required_cats: set[RetrievalQueryCategory] = {
        "factual",
        "deity",
        "rishi",
        "chandas",
        "specific_mantra",
        "multi_mantra",
        "insufficient_evidence",
    }
    for split_name, subset in (("dev", dev_items), ("test", test_items)):
        langs = {i.language for i in subset}
        cats = {i.category for i in subset}
        if langs != required_langs:
            raise VedaQueryError(f"Split {split_name} missing languages: {required_langs - langs}")
        if cats != required_cats:
            raise VedaQueryError(f"Split {split_name} missing categories: {required_cats - cats}")

    sources_catalog = load_sources_catalog(corpus_db_path)
    if not sources_catalog:
        raise ProvenanceError("Empty sources catalog in corpus DB.")

    with open_readonly_sqlite(corpus_db_path) as conn, open_readonly_sqlite(kg_db_path) as kg_conn:
        kg_mantras = {
            str(r["label"])
            for r in kg_conn.execute("SELECT label FROM kg_nodes WHERE node_type = 'Mantra'").fetchall()
        }
        for item in items:
            if not item.verification.verified_against_corpus:
                raise VedaQueryError(f"{item.query_id}: verified_against_corpus must be True.")
            if item.should_abstain:
                for term in item.verification.negative_check_terms:
                    hits = count_term_occurrences_in_corpus(conn, term)
                    if hits != 0:
                        raise VedaQueryError(
                            f"{item.query_id}: negative_check_term {term!r} matched {hits} times in corpus!"
                        )
            else:
                sids, licenses, has_nc_sa, _ = collect_mantra_provenance(
                    conn, item.expected_references, sources_catalog
                )
                missing_in_kg = [cid for cid in item.expected_references if cid not in kg_mantras]
                if missing_in_kg:
                    raise VedaQueryError(f"{item.query_id}: expected IDs missing from KG: {missing_in_kg}")
                if not item.verification.verified_source_ids:
                    raise ProvenanceError(f"{item.query_id}: missing verified_source_ids.")
                if not set(item.verification.verified_source_ids).issubset(set(sids)):
                    raise ProvenanceError(f"{item.query_id}: invalid verified_source_ids.")
                if item.verification.contains_nc_sa != has_nc_sa:
                    raise ProvenanceError(f"{item.query_id}: contains_nc_sa flag mismatch.")
                if not item.verification.source_license_names:
                    raise ProvenanceError(f"{item.query_id}: missing source_license_names.")

    return {
        "total_queries": len(items),
        "dev_count": len(dev_items),
        "test_count": len(test_items),
        "unique_expected_references": len({cid for i in items for cid in i.expected_references}),
        "all_verified": True,
    }


def load_eval_dataset(path: Path) -> RetrievalEvalDataset:
    """Load and validate a RetrievalEvalDataset JSON file."""
    return RetrievalEvalDataset.model_validate(json.loads(Path(path).read_text(encoding="utf-8")))

