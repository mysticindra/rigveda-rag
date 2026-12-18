"""Schemas for verified metadata-only Vedic Knowledge Graph entities and edges."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

NodeType = Literal[
    "Corpus",
    "Mandala",
    "Sukta",
    "Mantra",
    "Rishi",
    "Devata",
    "Chandas",
    "Lemma",
]

EdgeType = Literal[
    "HAS_MANDALA",
    "HAS_SUKTA",
    "CONTAINS_MANTRA",
    "COMPOSED_BY_RISHI",
    "ADDRESSED_TO_DEVATA",
    "IN_CHANDAS",
    "ATTESTS_LEMMA",
]


class KGNode(BaseModel):
    """Typed entity grounded in a verified corpus, Anukramaṇī, or DCS record."""

    model_config = ConfigDict(frozen=True)

    node_id: str
    node_type: NodeType
    label: str
    search_key: str
    provenance_id: str
    license_name: str
    attributes: dict[str, Any] = Field(default_factory=dict)


class KGEdge(BaseModel):
    """Verified structural, Anukramaṇī, or lexical edge (never inferred)."""

    model_config = ConfigDict(frozen=True)

    src_id: str
    dst_id: str
    rel_type: EdgeType
    provenance_id: str
    license_name: str
    attributes: dict[str, Any] = Field(default_factory=dict)


class KGStats(BaseModel):
    """Summary statistics and metadata-only compliance audit for the KG."""

    total_nodes: int
    total_edges: int
    nodes_by_type: dict[str, int]
    edges_by_type: dict[str, int]
    sources_used: dict[str, str]
    inferred_relationships_present: bool = False

