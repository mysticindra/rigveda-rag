"""Verified metadata-only Knowledge Graph builder, SQLite store, and NetworkX exporter."""

from __future__ import annotations

from collections import Counter, defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
import time
from typing import Any, Literal

import networkx as nx

from vedaquery.core.exceptions import ProvenanceError, VedaQueryError
from vedaquery.core.logging_utils import get_logger
from vedaquery.indexing.chunker import open_readonly_sqlite
from vedaquery.kg.schema import EdgeType, KGEdge, KGNode, KGStats, NodeType
from vedaquery.sanskrit.normalizer import fold_iast_to_ascii

logger = get_logger(__name__)

_KG_SCHEMA_SQL = """
PRAGMA foreign_keys = ON;
PRAGMA journal_mode = WAL;

CREATE TABLE IF NOT EXISTS kg_sources (
    source_id TEXT PRIMARY KEY,
    source_name TEXT NOT NULL,
    edition TEXT NOT NULL,
    license_name TEXT NOT NULL,
    attribution_text TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS kg_nodes (
    node_id TEXT PRIMARY KEY,
    node_type TEXT NOT NULL,
    label TEXT NOT NULL,
    search_key TEXT NOT NULL,
    provenance_id TEXT NOT NULL REFERENCES kg_sources(source_id),
    license_name TEXT NOT NULL,
    attributes_json TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS kg_edges (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    src_id TEXT NOT NULL REFERENCES kg_nodes(node_id),
    dst_id TEXT NOT NULL REFERENCES kg_nodes(node_id),
    rel_type TEXT NOT NULL,
    provenance_id TEXT NOT NULL REFERENCES kg_sources(source_id),
    license_name TEXT NOT NULL,
    attributes_json TEXT NOT NULL,
    UNIQUE(src_id, dst_id, rel_type)
);

CREATE TABLE IF NOT EXISTS kg_meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_kg_nodes_type_search ON kg_nodes(node_type, search_key);
CREATE INDEX IF NOT EXISTS idx_kg_edges_src ON kg_edges(src_id, rel_type);
CREATE INDEX IF NOT EXISTS idx_kg_edges_dst ON kg_edges(dst_id, rel_type);
"""


def _norm_id_slug(label: str) -> str:
    return label.strip().lower()


def build_verified_knowledge_graph(
    corpus_db_path: Path | str,
    kg_db_path: Path | str,
    include_dcs_lemmas: bool = True,
) -> KGStats:
    """Construct a verified metadata-only Knowledge Graph without inferred relationships."""
    t0 = time.perf_counter()
    nodes: dict[str, KGNode] = {}
    edges: list[KGEdge] = []
    seen_edges: set[tuple[str, str, str]] = set()

    with open_readonly_sqlite(Path(corpus_db_path)) as conn:
        sources_rows = conn.execute("SELECT * FROM sources").fetchall()
        sources = {
            r["source_id"]: {
                "source_id": r["source_id"],
                "source_name": r["source_name"],
                "edition": r["edition"],
                "license_name": r["license_name"],
                "attribution_text": r["attribution_text"],
            }
            for r in sources_rows
        }

        mantra_rows = conn.execute(
            """
            SELECT canonical_id, corpus_id, recension, mandala, sukta, mantra,
                   rishi_json, devata_json, chandas, anukramani_source_id, primary_source_id
            FROM mantras
            WHERE corpus_id = 'rigveda'
            ORDER BY mandala, sukta, mantra
            """
        ).fetchall()

        lemma_att_map: dict[str, dict[str, tuple[int, set[str]]]] = defaultdict(dict)
        lemma_upos_global: dict[str, set[str]] = defaultdict(set)
        if include_dcs_lemmas:
            if "dcs_conllu" not in sources:
                raise ProvenanceError("Expected 'dcs_conllu' source in corpus DB for lemma edges.")
            tok_rows = conn.execute(
                """
                SELECT canonical_id, lemma, upos
                FROM morphology_tokens
                WHERE source_id = 'dcs_conllu' AND lemma IS NOT NULL AND trim(lemma) != ''
                """
            ).fetchall()
            for tr in tok_rows:
                cid = tr["canonical_id"]
                lem = tr["lemma"].strip()
                upos = tr["upos"].strip() if tr["upos"] else None
                cnt, upos_set = lemma_att_map[cid].get(lem, (0, set()))
                if upos:
                    upos_set.add(upos)
                    lemma_upos_global[lem].add(upos)
                lemma_att_map[cid][lem] = (cnt + 1, upos_set)

    def add_node(node: KGNode) -> None:
        if node.node_id not in nodes:
            nodes[node.node_id] = node

    def add_edge(
        src_id: str,
        dst_id: str,
        rel_type: EdgeType,
        provenance_id: str,
        attributes: dict[str, Any] | None = None,
    ) -> None:
        if provenance_id not in sources:
            raise ProvenanceError(f"Unknown provenance_id '{provenance_id}' for KG edge {rel_type}.")
        key = (src_id, dst_id, rel_type)
        if key in seen_edges:
            return
        seen_edges.add(key)
        edges.append(
            KGEdge(
                src_id=src_id,
                dst_id=dst_id,
                rel_type=rel_type,
                provenance_id=provenance_id,
                license_name=sources[provenance_id]["license_name"],
                attributes=attributes or {},
            )
        )

    structural_prov = "vedaweb_zurich" if "vedaweb_zurich" in sources else mantra_rows[0]["primary_source_id"]
    structural_lic = sources[structural_prov]["license_name"]

    corpus_node_id = "corpus:rigveda"
    add_node(
        KGNode(
            node_id=corpus_node_id,
            node_type="Corpus",
            label="Ṛgveda Saṃhitā (Śākala)",
            search_key="rgveda samhita sakala rigveda",
            provenance_id=structural_prov,
            license_name=structural_lic,
            attributes={"corpus_id": "rigveda", "recension": "Śākala"},
        )
    )

    for row in mantra_rows:
        cid = row["canonical_id"]
        mandala = int(row["mandala"])
        sukta = int(row["sukta"])
        mantra_num = int(row["mantra"])
        p_src = row["primary_source_id"]
        p_lic = sources[p_src]["license_name"]

        mandala_nid = f"mandala:{mandala}"
        add_node(
            KGNode(
                node_id=mandala_nid,
                node_type="Mandala",
                label=f"Maṇḍala {mandala}",
                search_key=f"mandala {mandala}",
                provenance_id=structural_prov,
                license_name=structural_lic,
                attributes={"mandala": mandala},
            )
        )
        add_edge(corpus_node_id, mandala_nid, "HAS_MANDALA", structural_prov)

        sukta_nid = f"sukta:RV_{mandala}.{sukta}"
        add_node(
            KGNode(
                node_id=sukta_nid,
                node_type="Sukta",
                label=f"RV {mandala}.{sukta}",
                search_key=f"rv {mandala}.{sukta}",
                provenance_id=structural_prov,
                license_name=structural_lic,
                attributes={"mandala": mandala, "sukta": sukta},
            )
        )
        add_edge(mandala_nid, sukta_nid, "HAS_SUKTA", structural_prov)

        mantra_nid = f"mantra:{cid.replace(' ', '_')}"
        add_node(
            KGNode(
                node_id=mantra_nid,
                node_type="Mantra",
                label=cid,
                search_key=cid.lower(),
                provenance_id=p_src,
                license_name=p_lic,
                attributes={"canonical_id": cid, "mandala": mandala, "sukta": sukta, "mantra": mantra_num},
            )
        )
        add_edge(sukta_nid, mantra_nid, "CONTAINS_MANTRA", structural_prov)

        anuk_src = row["anukramani_source_id"]
        if anuk_src and anuk_src in sources:
            anuk_lic = sources[anuk_src]["license_name"]
            for rishi in json.loads(row["rishi_json"]):
                rishi_clean = rishi.strip()
                if not rishi_clean:
                    continue
                rnid = f"rishi:{_norm_id_slug(rishi_clean)}"
                add_node(
                    KGNode(
                        node_id=rnid,
                        node_type="Rishi",
                        label=rishi_clean,
                        search_key=fold_iast_to_ascii(rishi_clean),
                        provenance_id=anuk_src,
                        license_name=anuk_lic,
                    )
                )
                add_edge(mantra_nid, rnid, "COMPOSED_BY_RISHI", anuk_src)

            for devata in json.loads(row["devata_json"]):
                dev_clean = devata.strip()
                if not dev_clean:
                    continue
                dnid = f"devata:{_norm_id_slug(dev_clean)}"
                add_node(
                    KGNode(
                        node_id=dnid,
                        node_type="Devata",
                        label=dev_clean,
                        search_key=fold_iast_to_ascii(dev_clean),
                        provenance_id=anuk_src,
                        license_name=anuk_lic,
                    )
                )
                add_edge(mantra_nid, dnid, "ADDRESSED_TO_DEVATA", anuk_src)

            chandas = row["chandas"]
            if chandas and chandas.strip():
                ch_clean = chandas.strip()
                cnid = f"chandas:{_norm_id_slug(ch_clean)}"
                add_node(
                    KGNode(
                        node_id=cnid,
                        node_type="Chandas",
                        label=ch_clean,
                        search_key=fold_iast_to_ascii(ch_clean),
                        provenance_id=anuk_src,
                        license_name=anuk_lic,
                    )
                )
                add_edge(mantra_nid, cnid, "IN_CHANDAS", anuk_src)

        if include_dcs_lemmas and cid in lemma_att_map:
            dcs_lic = sources["dcs_conllu"]["license_name"]
            for lem, (cnt, upos_set) in sorted(lemma_att_map[cid].items()):
                lnid = f"lemma:{_norm_id_slug(lem)}"
                add_node(
                    KGNode(
                        node_id=lnid,
                        node_type="Lemma",
                        label=lem,
                        search_key=fold_iast_to_ascii(lem),
                        provenance_id="dcs_conllu",
                        license_name=dcs_lic,
                        attributes={"upos": sorted(lemma_upos_global.get(lem, set()))},
                    )
                )
                add_edge(
                    mantra_nid,
                    lnid,
                    "ATTESTS_LEMMA",
                    "dcs_conllu",
                    attributes={"token_count": cnt, "upos": sorted(upos_set)},
                )

    build_seconds = round(time.perf_counter() - t0, 3)

    out_db = Path(kg_db_path)
    out_db.parent.mkdir(parents=True, exist_ok=True)
    if out_db.exists():
        out_db.unlink()

    with sqlite3.connect(str(out_db)) as kg_conn:
        kg_conn.executescript(_KG_SCHEMA_SQL)
        kg_conn.executemany(
            "INSERT INTO kg_sources (source_id, source_name, edition, license_name, attribution_text) VALUES (?, ?, ?, ?, ?)",
            [
                (s["source_id"], s["source_name"], s["edition"], s["license_name"], s["attribution_text"])
                for s in sources.values()
            ],
        )
        kg_conn.executemany(
            "INSERT INTO kg_nodes (node_id, node_type, label, search_key, provenance_id, license_name, attributes_json) VALUES (?, ?, ?, ?, ?, ?, ?)",
            [
                (
                    n.node_id,
                    n.node_type,
                    n.label,
                    n.search_key,
                    n.provenance_id,
                    n.license_name,
                    json.dumps(n.attributes, ensure_ascii=False),
                )
                for n in nodes.values()
            ],
        )
        kg_conn.executemany(
            "INSERT INTO kg_edges (src_id, dst_id, rel_type, provenance_id, license_name, attributes_json) VALUES (?, ?, ?, ?, ?, ?)",
            [
                (
                    e.src_id,
                    e.dst_id,
                    e.rel_type,
                    e.provenance_id,
                    e.license_name,
                    json.dumps(e.attributes, ensure_ascii=False),
                )
                for e in edges
            ],
        )
        kg_conn.executemany(
            "INSERT INTO kg_meta (key, value) VALUES (?, ?)",
            [
                ("strict_metadata_only", "true"),
                ("inferred_relationships_present", "false"),
                ("created_at_utc", datetime.now(timezone.utc).isoformat()),
                ("build_seconds", str(build_seconds)),
            ],
        )

    nodes_by_type = dict(Counter(n.node_type for n in nodes.values()))
    edges_by_type = dict(Counter(e.rel_type for e in edges))
    used_sources = sorted({n.provenance_id for n in nodes.values()} | {e.provenance_id for e in edges})
    stats = KGStats(
        total_nodes=len(nodes),
        total_edges=len(edges),
        nodes_by_type=nodes_by_type,
        edges_by_type=edges_by_type,
        sources_used={sid: sources[sid]["license_name"] for sid in used_sources},
        inferred_relationships_present=False,
    )
    logger.info(
        "Built verified metadata-only KG (%d nodes, %d edges) in %.2fs.",
        stats.total_nodes,
        stats.total_edges,
        build_seconds,
    )
    return stats


class KnowledgeGraphStore:
    """Read-only query and NetworkX adapter for the persisted verified Knowledge Graph."""

    def __init__(self, kg_db_path: Path | str) -> None:
        self.db_path = Path(kg_db_path)

    def _connect_ro(self) -> sqlite3.Connection:
        return open_readonly_sqlite(self.db_path)

    def get_stats(self) -> KGStats:
        with self._connect_ro() as conn:
            n_rows = conn.execute("SELECT node_type, COUNT(*) c FROM kg_nodes GROUP BY node_type").fetchall()
            e_rows = conn.execute("SELECT rel_type, COUNT(*) c FROM kg_edges GROUP BY rel_type").fetchall()
            s_rows = conn.execute(
                """
                SELECT DISTINCT s.source_id, s.license_name
                FROM kg_sources s
                WHERE s.source_id IN (
                    SELECT provenance_id FROM kg_nodes UNION SELECT provenance_id FROM kg_edges
                )
                """
            ).fetchall()
            inferred_flag = conn.execute(
                "SELECT value FROM kg_meta WHERE key = 'inferred_relationships_present'"
            ).fetchone()
        nodes_by_type = {r["node_type"]: int(r["c"]) for r in n_rows}
        edges_by_type = {r["rel_type"]: int(r["c"]) for r in e_rows}
        return KGStats(
            total_nodes=sum(nodes_by_type.values()),
            total_edges=sum(edges_by_type.values()),
            nodes_by_type=nodes_by_type,
            edges_by_type=edges_by_type,
            sources_used={r["source_id"]: r["license_name"] for r in s_rows},
            inferred_relationships_present=(inferred_flag and inferred_flag["value"] == "true") or False,
        )

    def get_mantra_entities(self, canonical_id: str) -> dict[str, Any]:
        mantra_nid = f"mantra:{canonical_id.replace(' ', '_')}"
        with self._connect_ro() as conn:
            m_row = conn.execute("SELECT * FROM kg_nodes WHERE node_id = ?", (mantra_nid,)).fetchone()
            if not m_row:
                raise VedaQueryError(f"Mantra '{canonical_id}' not found in Knowledge Graph.")

            parent_rows = conn.execute(
                """
                SELECT e.rel_type, n.node_id, n.node_type, n.label, e.provenance_id, e.license_name
                FROM kg_edges e
                JOIN kg_nodes n ON e.src_id = n.node_id
                WHERE e.dst_id = ?
                """,
                (mantra_nid,),
            ).fetchall()
            child_rows = conn.execute(
                """
                SELECT e.rel_type, n.node_id, n.node_type, n.label, e.provenance_id, e.license_name, e.attributes_json
                FROM kg_edges e
                JOIN kg_nodes n ON e.dst_id = n.node_id
                WHERE e.src_id = ?
                ORDER BY e.rel_type, n.label
                """,
                (mantra_nid,),
            ).fetchall()

        result: dict[str, Any] = {
            "canonical_id": canonical_id,
            "node_id": mantra_nid,
            "sukta": [r["label"] for r in parent_rows if r["rel_type"] == "CONTAINS_MANTRA"],
            "rishi": [],
            "devata": [],
            "chandas": None,
            "lemmas": [],
        }
        for r in child_rows:
            entry = {
                "node_id": r["node_id"],
                "label": r["label"],
                "provenance_id": r["provenance_id"],
                "license_name": r["license_name"],
            }
            if r["rel_type"] == "COMPOSED_BY_RISHI":
                result["rishi"].append(entry)
            elif r["rel_type"] == "ADDRESSED_TO_DEVATA":
                result["devata"].append(entry)
            elif r["rel_type"] == "IN_CHANDAS":
                result["chandas"] = entry
            elif r["rel_type"] == "ATTESTS_LEMMA":
                entry["attributes"] = json.loads(r["attributes_json"])
                result["lemmas"].append(entry)
        return result

    def find_mantras_by_entity(
        self,
        entity_type: Literal["Rishi", "Devata", "Chandas", "Lemma"],
        query: str,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        rel_map: dict[str, EdgeType] = {
            "Rishi": "COMPOSED_BY_RISHI",
            "Devata": "ADDRESSED_TO_DEVATA",
            "Chandas": "IN_CHANDAS",
            "Lemma": "ATTESTS_LEMMA",
        }
        rel = rel_map[entity_type]
        q_ascii = fold_iast_to_ascii(query)
        q_lower = query.strip().lower()
        if not q_lower:
            return []

        with self._connect_ro() as conn:
            matched_nodes = conn.execute(
                """
                SELECT node_id, label, search_key, provenance_id, license_name
                FROM kg_nodes
                WHERE node_type = ? AND (lower(label) LIKE ? OR search_key LIKE ?)
                ORDER BY length(label), label
                LIMIT 25
                """,
                (entity_type, f"%{q_lower}%", f"%{q_ascii}%"),
            ).fetchall()

            results: list[dict[str, Any]] = []
            for node in matched_nodes:
                m_rows = conn.execute(
                    """
                    SELECT m.label AS canonical_id, m.attributes_json, e.provenance_id, e.license_name
                    FROM kg_edges e
                    JOIN kg_nodes m ON e.src_id = m.node_id
                    WHERE e.dst_id = ? AND e.rel_type = ?
                    """,
                    (node["node_id"], rel),
                ).fetchall()
                sorted_mantras = sorted(
                    m_rows,
                    key=lambda r: (
                        json.loads(r["attributes_json"]).get("mandala", 0),
                        json.loads(r["attributes_json"]).get("sukta", 0),
                        json.loads(r["attributes_json"]).get("mantra", 0),
                    ),
                )
                results.append(
                    {
                        "node_id": node["node_id"],
                        "entity_type": entity_type,
                        "label": node["label"],
                        "provenance_id": node["provenance_id"],
                        "license_name": node["license_name"],
                        "mantra_count": len(sorted_mantras),
                        "canonical_ids": [r["canonical_id"] for r in sorted_mantras[:limit]],
                    }
                )
        return results

    def get_sukta_metadata(self, mandala: int, sukta: int) -> dict[str, Any]:
        sukta_nid = f"sukta:RV_{mandala}.{sukta}"
        with self._connect_ro() as conn:
            m_rows = conn.execute(
                """
                SELECT m.node_id, m.label AS canonical_id, m.attributes_json
                FROM kg_edges e
                JOIN kg_nodes m ON e.dst_id = m.node_id
                WHERE e.src_id = ? AND e.rel_type = 'CONTAINS_MANTRA'
                """,
                (sukta_nid,),
            ).fetchall()
            if not m_rows:
                raise VedaQueryError(f"Sukta RV {mandala}.{sukta} not found in Knowledge Graph.")

            ordered_mantras = sorted(
                m_rows, key=lambda r: json.loads(r["attributes_json"]).get("mantra", 0)
            )
            mantra_nids = [r["node_id"] for r in ordered_mantras]
            placeholders = ",".join("?" for _ in mantra_nids)
            rel_rows = conn.execute(
                f"""
                SELECT DISTINCT e.rel_type, n.label
                FROM kg_edges e
                JOIN kg_nodes n ON e.dst_id = n.node_id
                WHERE e.src_id IN ({placeholders})
                  AND e.rel_type IN ('COMPOSED_BY_RISHI', 'ADDRESSED_TO_DEVATA', 'IN_CHANDAS')
                ORDER BY n.label
                """,
                mantra_nids,
            ).fetchall()

        return {
            "sukta_id": f"RV {mandala}.{sukta}",
            "mantras": [r["canonical_id"] for r in ordered_mantras],
            "rishis": [r["label"] for r in rel_rows if r["rel_type"] == "COMPOSED_BY_RISHI"],
            "devatas": [r["label"] for r in rel_rows if r["rel_type"] == "ADDRESSED_TO_DEVATA"],
            "chandas": [r["label"] for r in rel_rows if r["rel_type"] == "IN_CHANDAS"],
        }

    def to_networkx(self, include_lemmas: bool = False) -> nx.MultiDiGraph:
        """Load persisted verified KG into a NetworkX MultiDiGraph."""
        graph = nx.MultiDiGraph()
        graph.graph["strict_metadata_only"] = True
        graph.graph["inferred_relationships_present"] = False

        with self._connect_ro() as conn:
            node_sql = "SELECT * FROM kg_nodes"
            edge_sql = "SELECT * FROM kg_edges"
            if not include_lemmas:
                node_sql += " WHERE node_type != 'Lemma'"
                edge_sql += " WHERE rel_type != 'ATTESTS_LEMMA'"

            for r in conn.execute(node_sql):
                graph.add_node(
                    r["node_id"],
                    node_type=r["node_type"],
                    label=r["label"],
                    search_key=r["search_key"],
                    provenance_id=r["provenance_id"],
                    license_name=r["license_name"],
                    **json.loads(r["attributes_json"]),
                )
            for r in conn.execute(edge_sql):
                graph.add_edge(
                    r["src_id"],
                    r["dst_id"],
                    key=r["rel_type"],
                    rel_type=r["rel_type"],
                    provenance_id=r["provenance_id"],
                    license_name=r["license_name"],
                    **json.loads(r["attributes_json"]),
                )
        return graph

