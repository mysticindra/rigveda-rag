"""Metadata-aware query routing over verified SQLite and Knowledge Graph entities."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import re
import sqlite3
from typing import Literal

from vedaquery.ingestion.identifiers import format_canonical_id
from vedaquery.sanskrit.normalizer import (
    fold_iast_to_ascii,
    normalize_query_variants,
    transliterate_sanskrit,
)

# Explicit Rigveda canonical IDs or sukta coordinates
_EXPLICIT_RV_MANTRA_RE = re.compile(
    r"(?:\b(?:RV|ṚV|Rigveda|Rgveda)\s*0*(\d{1,3})\.0*(\d{1,3})\.0*(\d{1,3})\b|\b0*([1-9]|10)\.0*(\d{1,3})\.0*(\d{1,3})\b)",
    re.IGNORECASE,
)
_SUKTA_COORD_RE = re.compile(
    r"(?:s[uū]kta|hymn|सूक्त)\s*(?:number|no\.?|#)?\s*0*(\d{1,3})\.0*(\d{1,3})",
    re.IGNORECASE,
)
_MANDALA_NUM_RE = re.compile(
    r"(?:ma[nṇ][dḍ]ala|book|मण्डल)\s*(?:number|no\.?|#)?\s*0*(\d{1,3})",
    re.IGNORECASE,
)

_RISHI_CUE_RE = re.compile(
    r"(\b(?:rishi|rsi|seer|poet|author|composer|composed by|seen by|attributed to)\b|ऋषि|द्रष्टा|दृष्ट)",
    re.IGNORECASE,
)
_DEVATA_CUE_RE = re.compile(
    r"(\b(?:devata|deity|god|goddess|addressed to|invocation to)\b|देवता|स्तुति)",
    re.IGNORECASE,
)
_CHANDAS_CUE_RE = re.compile(
    r"(\b(?:chandas|chanda|meter|metre|prosody)\b|छन्द)",
    re.IGNORECASE,
)

# Negation cues immediately preceding an entity mention (e.g. "rather than anustup")
_NEGATION_PREFIX_RE = re.compile(
    r"(?:\brather\s+than|\binstead\s+of|\bother\s+than|\bexcept|\bnot)\s+$",
    re.IGNORECASE,
)

# Non-Rigveda / out-of-scope corpus identifiers (checked on ASCII-folded text)
_OUT_OF_CORPUS_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("samaveda", re.compile(r"\bsamaveda\b")),
    ("yajurveda", re.compile(r"\byajurveda\b")),
    ("atharvaveda", re.compile(r"\batharvaveda\b")),
    ("upanishad", re.compile(r"\b(?:upanishad|upanisad)\w*\b")),
    ("bhagavad_gita", re.compile(r"\b(?:bhagavad\s*gita|gita)\b")),
    ("yogasutra", re.compile(r"\b(?:yogasutra|yoga\s*sutra|patanjal\w*|ashtanga\s*yoga|astanga\s*yoga)\b")),
    ("brahmasutra", re.compile(r"\b(?:brahmasutra|brahma\s*sutra)\b")),
    ("advaita_bhashya", re.compile(r"\b(?:shankara|samkara|sankara)\b.*\b(?:bhashya|bhasya|advaita)\b|\b(?:bhashya|bhasya)\b.*\b(?:upanishad|upanisad|gita)\b")),
    ("ramayana_mahabharata", re.compile(r"\b(?:ramayana|mahabharata|manusmriti|manusmrti)\b")),
    ("external_brahmana_aranyaka", re.compile(r"\b(?:shatapatha|satapatha|aitareya|taittiriya|kaushitaki|chandogya|brihadaranyaka|brhadaranyaka|mandukya|katha|mundaka|siksavalli|shikshavalli)\b")),
    ("kurukshetra_arjuna", re.compile(r"\b(?:kurukshetra|arjuna)\b")),
]

# Common query/metadata filler tokens excluded when matching KG entity names
_GENERIC_ENTITY_WORDS = {
    "rishi",
    "rsi",
    "devata",
    "chandas",
    "chanda",
    "mantra",
    "mantras",
    "sukta",
    "mandala",
    "rigveda",
    "which",
    "what",
    "where",
    "hymn",
    "verse",
    "verses",
    "meter",
    "metre",
    "deity",
    "god",
    "seer",
    "single",
    "two",
    "four",
    "seven",
    "eight",
    "composed",
    "seen",
    "attributed",
    "in",
    "of",
    "to",
    "by",
    "the",
    "and",
    "or",
}


def _phonetic_sanskrit_stem(token: str) -> str:
    """Fold ASCII-Sanskrit variants (sh->s, visarga endings, long-looking suffixes) cleanly."""
    tok = token.strip().lower()
    if not tok:
        return ""
    tok = tok.replace("sh", "s").replace("cch", "ch").replace("ri", "r") if len(tok) > 5 else tok.replace("sh", "s")
    if len(tok) > 4:
        if tok.endswith(("ah", "ih", "uh", "eh", "oh")):
            tok = tok[:-1]
        elif tok.endswith("h") and tok[-2] in "aiueo":
            tok = tok[:-1]
    return tok


def _normalize_query_ascii(query: str) -> str:
    """Produce combined lowercase ASCII text covering English, IAST, and Devanagari input."""
    variants = normalize_query_variants(query)
    raw_ascii = fold_iast_to_ascii(query)
    dev_ascii = variants.get("ascii", "")
    # For mixed queries (English + Devanagari), transliterate Devanagari spans explicitly
    if any("\u0900" <= ch <= "\u097F" for ch in query):
        parts: list[str] = []
        for token in re.split(r"(\s+)", query):
            if any("\u0900" <= ch <= "\u097F" for ch in token):
                iast = transliterate_sanskrit(token, "devanagari", "iast", strip_accents_first=True)
                parts.append(fold_iast_to_ascii(iast))
            else:
                parts.append(fold_iast_to_ascii(token))
        mixed_ascii = " ".join(p for p in parts if p and not p.isspace())
        return re.sub(r"\s+", " ", f"{mixed_ascii} {raw_ascii} {dev_ascii}").strip().lower()
    return re.sub(r"\s+", " ", f"{raw_ascii} {dev_ascii}").strip().lower()


def _tokenize_ascii(text: str) -> list[str]:
    return [t for t in re.split(r"[^a-z0-9]+", text.lower()) if t]


@dataclass(frozen=True)
class MetadataEntityMatch:
    entity_type: Literal["Rishi", "Devata", "Chandas"]
    label: str
    search_key: str
    match_score: float
    mantra_count: int
    canonical_ids: list[str]


@dataclass(frozen=True)
class MetadataRouteResult:
    query: str
    routing_strategy: str
    canonical_id_matches: list[str] = field(default_factory=list)
    invalid_canonical_refs: list[str] = field(default_factory=list)
    mandala_filter: int | None = None
    invalid_mandala: int | None = None
    sukta_filter: tuple[int, int] | None = None
    invalid_sukta: tuple[int, int] | None = None
    matched_rishis: list[MetadataEntityMatch] = field(default_factory=list)
    matched_devatas: list[MetadataEntityMatch] = field(default_factory=list)
    matched_chandas: list[MetadataEntityMatch] = field(default_factory=list)
    routed_canonical_ids: list[str] = field(default_factory=list)
    out_of_corpus_signals: list[str] = field(default_factory=list)
    out_of_corpus_detected: bool = False
    zero_match_on_explicit_constraint: bool = False
    has_rishi_cue: bool = False
    has_devata_cue: bool = False
    has_chandas_cue: bool = False
    total_matched_count: int = 0


@dataclass
class _IndexedEntity:
    entity_type: Literal["Rishi", "Devata", "Chandas"]
    node_id: str
    label: str
    search_key: str
    ascii_tokens: list[str]
    stemmed_tokens: list[str]
    compact_stem: str
    canonical_ids: list[str]


class MetadataQueryRouter:
    """Routes structured metadata & coordinate queries against verified SQLite + KG records."""

    def __init__(self, corpus_db_path: Path, kg_db_path: Path) -> None:
        self.corpus_db_path = Path(corpus_db_path)
        self.kg_db_path = Path(kg_db_path)
        self._valid_canonical_ids: set[str] = set()
        self._sukta_to_mantras: dict[tuple[int, int], list[str]] = {}
        self._mandala_counts: dict[int, int] = {}
        self._entities_by_type: dict[str, list[_IndexedEntity]] = {
            "Rishi": [],
            "Devata": [],
            "Chandas": [],
        }
        self._load_catalog()

    def _connect_ro(self, path: Path) -> sqlite3.Connection:
        conn = sqlite3.connect(f"file:{path.resolve().as_posix()}?mode=ro", uri=True)
        conn.row_factory = sqlite3.Row
        return conn

    def _load_catalog(self) -> None:
        with self._connect_ro(self.corpus_db_path) as conn:
            rows = conn.execute(
                "SELECT canonical_id, mandala, sukta, mantra FROM mantras ORDER BY mandala, sukta, mantra"
            ).fetchall()
            for r in rows:
                cid = str(r["canonical_id"])
                m, s = int(r["mandala"]), int(r["sukta"])
                self._valid_canonical_ids.add(cid)
                self._sukta_to_mantras.setdefault((m, s), []).append(cid)
                self._mandala_counts[m] = self._mandala_counts.get(m, 0) + 1

        rel_map = {
            "Rishi": "COMPOSED_BY_RISHI",
            "Devata": "ADDRESSED_TO_DEVATA",
            "Chandas": "IN_CHANDAS",
        }
        with self._connect_ro(self.kg_db_path) as kg_conn:
            for entity_type, rel_type in rel_map.items():
                nodes = kg_conn.execute(
                    "SELECT node_id, label, search_key FROM kg_nodes WHERE node_type = ?",
                    (entity_type,),
                ).fetchall()
                edge_rows = kg_conn.execute(
                    """
                    SELECT e.dst_id AS node_id, m.label AS canonical_id, m.attributes_json
                    FROM kg_edges e
                    JOIN kg_nodes m ON e.src_id = m.node_id
                    WHERE e.rel_type = ?
                    """,
                    (rel_type,),
                ).fetchall()

                by_node: dict[str, list[tuple[tuple[int, int, int], str]]] = {}
                for er in edge_rows:
                    attrs = er["attributes_json"]
                    # Lightweight parse without json overhead if clean, fallback to literal
                    import json

                    parsed = json.loads(attrs)
                    sort_key = (
                        int(parsed.get("mandala", 0)),
                        int(parsed.get("sukta", 0)),
                        int(parsed.get("mantra", 0)),
                    )
                    by_node.setdefault(str(er["node_id"]), []).append(
                        (sort_key, str(er["canonical_id"]))
                    )

                indexed_list: list[_IndexedEntity] = []
                for n in nodes:
                    nid = str(n["node_id"])
                    skey = str(n["search_key"] or "").strip().lower()
                    if not skey:
                        skey = fold_iast_to_ascii(str(n["label"]))
                    toks = _tokenize_ascii(skey)
                    if not toks:
                        continue
                    stems = [_phonetic_sanskrit_stem(t) for t in toks]
                    ordered = [cid for _, cid in sorted(by_node.get(nid, []), key=lambda x: x[0])]
                    if not ordered:
                        continue
                    indexed_list.append(
                        _IndexedEntity(
                            entity_type=entity_type,  # type: ignore[arg-type]
                            node_id=nid,
                            label=str(n["label"]),
                            search_key=skey,
                            ascii_tokens=toks,
                            stemmed_tokens=stems,
                            compact_stem="".join(stems),
                            canonical_ids=ordered,
                        )
                    )
                self._entities_by_type[entity_type] = indexed_list

    def _match_entities(
        self,
        entity_type: Literal["Rishi", "Devata", "Chandas"],
        query_ascii: str,
        query_tokens: list[str],
        query_stems: list[str],
        cue_present: bool,
    ) -> list[MetadataEntityMatch]:
        q_stem_set = {s for s in query_stems if len(s) >= 3 and s not in _GENERIC_ENTITY_WORDS}
        q_tok_set = {t for t in query_tokens if len(t) >= 3 and t not in _GENERIC_ENTITY_WORDS}
        q_compact = "".join(t for t in query_stems if t not in _GENERIC_ENTITY_WORDS)

        matches: list[MetadataEntityMatch] = []
        for ent in self._entities_by_type[entity_type]:
            # Skip ultra-short generic strings unless cue explicitly present
            if len(ent.search_key) < 4 and not cue_present:
                continue

            # Ignore entities preceded by explicit negation ("rather than anustup")
            idx = query_ascii.find(ent.search_key)
            if idx != -1 and _NEGATION_PREFIX_RE.search(query_ascii[:idx]):
                continue
            negated = False
            for etok in ent.stemmed_tokens:
                if len(etok) >= 4:
                    m_pos = re.search(rf"\b{re.escape(etok)}\w*\b", query_ascii)
                    if m_pos and _NEGATION_PREFIX_RE.search(query_ascii[: m_pos.start()]):
                        negated = True
                        break
            if negated:
                continue

            score = 0.0
            # 1. Exact search_key phrase in normalized query ASCII
            if len(ent.search_key) >= 4 and re.search(
                rf"(?<![a-z]){re.escape(ent.search_key)}(?![a-z])", query_ascii
            ):
                score = 1.0
            # 2. Compact compound match: exact token match OR multi-token entity joined without spaces
            elif ent.compact_stem in q_stem_set or ent.compact_stem in q_tok_set:
                score = 0.98
            elif (
                len(ent.stemmed_tokens) >= 2
                and len(ent.compact_stem) >= 7
                and ent.compact_stem in q_compact
            ):
                score = 0.94
            else:
                ent_stems = [s for s in ent.stemmed_tokens if len(s) >= 3]
                if not ent_stems:
                    continue
                matched_stems = 0
                for estem, etok in zip(ent.stemmed_tokens, ent.ascii_tokens):
                    if estem in q_stem_set or etok in q_tok_set:
                        matched_stems += 1
                    elif len(estem) >= 5 and any(
                        (qt.startswith(estem) or estem.startswith(qt))
                        and abs(len(qt) - len(estem)) <= 2
                        for qt in q_stem_set
                        if len(qt) >= 5
                    ):
                        matched_stems += 1
                coverage = matched_stems / len(ent.stemmed_tokens)
                # Require full entity coverage for multi-token entities unless cue boosts long partial
                if coverage == 1.0:
                    score = 0.88 if len(ent.stemmed_tokens) >= 2 else (0.82 if cue_present else 0.72)
                elif cue_present and len(ent.stemmed_tokens) >= 2 and coverage >= 0.5 and matched_stems >= 1:
                    # e.g., partial Rishi name match when "rishi" cue is explicit (only for distinctive >=5-char stem)
                    matched_dist = [s for s in ent_stems if s in q_stem_set and len(s) >= 5]
                    if matched_dist:
                        score = 0.65 * coverage

            # Without explicit cue, ignore ultra-common deities like agni/indra/soma alone
            # because they should go through hybrid + reranking over verse content too
            if score > 0.0:
                if not cue_present and entity_type in ("Devata", "Rishi") and len(ent.canonical_ids) > 120:
                    continue
                matches.append(
                    MetadataEntityMatch(
                        entity_type=entity_type,
                        label=ent.label,
                        search_key=ent.search_key,
                        match_score=round(score, 4),
                        mantra_count=len(ent.canonical_ids),
                        canonical_ids=ent.canonical_ids,
                    )
                )

        # Longest-match / subsumption pruning (e.g., drop shorter 'brhati' if 'mahabrhati' matched)
        pruned: list[MetadataEntityMatch] = []
        for candidate in matches:
            cand_compact = re.sub(r"[^a-z]", "", candidate.search_key)
            cand_toks = set(_tokenize_ascii(candidate.search_key))
            subsumed = False
            for other in matches:
                if other.label == candidate.label and other.search_key == candidate.search_key:
                    continue
                other_compact = re.sub(r"[^a-z]", "", other.search_key)
                other_toks = set(_tokenize_ascii(other.search_key))
                longer = (len(other_compact) > len(cand_compact)) or (len(other_toks) > len(cand_toks))
                contained = (
                    (cand_compact and cand_compact in other_compact)
                    or (cand_toks and cand_toks < other_toks)
                )
                if longer and contained and other.match_score >= candidate.match_score - 0.10:
                    subsumed = True
                    break
            if not subsumed:
                pruned.append(candidate)

        pruned.sort(
            key=lambda m: (
                -m.match_score,
                -len(re.sub(r"[^a-z]", "", m.search_key)),
                m.mantra_count,
                m.label,
            )
        )
        return pruned[:10]

    def route(self, query: str) -> MetadataRouteResult:
        """Analyze query for canonical coordinates, Anukramani entities, and scope signals."""
        query_ascii = _normalize_query_ascii(query)
        query_tokens = _tokenize_ascii(query_ascii)
        query_stems = [_phonetic_sanskrit_stem(t) for t in query_tokens]

        has_rishi_cue = bool(_RISHI_CUE_RE.search(query))
        has_devata_cue = bool(_DEVATA_CUE_RE.search(query))
        has_chandas_cue = bool(_CHANDAS_CUE_RE.search(query))

        # 1. Explicit non-Rigveda corpus signals
        out_signals: list[str] = []
        for label, pattern in _OUT_OF_CORPUS_PATTERNS:
            if pattern.search(query_ascii):
                out_signals.append(label)

        # 2. Explicit canonical mantra coordinates (RV M.S.V or standalone valid M.S.V)
        valid_cids: list[str] = []
        invalid_cids: list[str] = []
        for m in _EXPLICIT_RV_MANTRA_RE.finditer(query):
            if m.group(1) is not None:
                coords = (int(m.group(1)), int(m.group(2)), int(m.group(3)))
            else:
                coords = (int(m.group(4)), int(m.group(5)), int(m.group(6)))
            if 1 <= coords[0] <= 10 and coords[1] >= 1 and coords[2] >= 1:
                cid = format_canonical_id(*coords)
                if cid in self._valid_canonical_ids:
                    if cid not in valid_cids:
                        valid_cids.append(cid)
                else:
                    if cid not in invalid_cids:
                        invalid_cids.append(cid)
            else:
                bad_ref = f"RV {coords[0]}.{coords[1]}.{coords[2]}"
                if bad_ref not in invalid_cids:
                    invalid_cids.append(bad_ref)

        # 3. Explicit Sukta / Mandala constraints
        sukta_filter: tuple[int, int] | None = None
        invalid_sukta: tuple[int, int] | None = None
        for sm in _SUKTA_COORD_RE.finditer(query):
            pair = (int(sm.group(1)), int(sm.group(2)))
            if pair in self._sukta_to_mantras:
                sukta_filter = pair
            else:
                invalid_sukta = pair

        mandala_filter: int | None = None
        invalid_mandala: int | None = None
        if sukta_filter is not None:
            mandala_filter = sukta_filter[0]
        else:
            mm = _MANDALA_NUM_RE.search(query)
            if mm:
                m_num = int(mm.group(1))
                if m_num in self._mandala_counts:
                    mandala_filter = m_num
                else:
                    invalid_mandala = m_num

        # 4. Out-of-corpus check (when external text named without valid Rigveda anchor)
        out_of_corpus_detected = bool(out_signals) and not valid_cids and sukta_filter is None
        zero_match_coord = bool(invalid_cids and not valid_cids) or (
            invalid_sukta is not None and sukta_filter is None
        ) or (invalid_mandala is not None and mandala_filter is None)

        if out_of_corpus_detected:
            return MetadataRouteResult(
                query=query,
                routing_strategy="out_of_corpus_abstain",
                canonical_id_matches=valid_cids,
                invalid_canonical_refs=invalid_cids,
                mandala_filter=mandala_filter,
                invalid_mandala=invalid_mandala,
                sukta_filter=sukta_filter,
                invalid_sukta=invalid_sukta,
                out_of_corpus_signals=out_signals,
                out_of_corpus_detected=True,
                zero_match_on_explicit_constraint=True,
                has_rishi_cue=has_rishi_cue,
                has_devata_cue=has_devata_cue,
                has_chandas_cue=has_chandas_cue,
            )

        if zero_match_coord:
            return MetadataRouteResult(
                query=query,
                routing_strategy="invalid_coordinate_abstain",
                canonical_id_matches=valid_cids,
                invalid_canonical_refs=invalid_cids,
                mandala_filter=mandala_filter,
                invalid_mandala=invalid_mandala,
                sukta_filter=sukta_filter,
                invalid_sukta=invalid_sukta,
                out_of_corpus_signals=out_signals,
                out_of_corpus_detected=False,
                zero_match_on_explicit_constraint=True,
                has_rishi_cue=has_rishi_cue,
                has_devata_cue=has_devata_cue,
                has_chandas_cue=has_chandas_cue,
            )

        # 5. Match KG Rishi / Devata / Chandas entities
        matched_rishis = self._match_entities(
            "Rishi", query_ascii, query_tokens, query_stems, has_rishi_cue
        )
        matched_devatas = self._match_entities(
            "Devata", query_ascii, query_tokens, query_stems, has_devata_cue
        )
        matched_chandas = self._match_entities(
            "Chandas", query_ascii, query_tokens, query_stems, has_chandas_cue
        )

        # 6. Combine constraint sets cleanly (intersect distinct orthogonal groups)
        constraint_sets: list[set[str]] = []
        if valid_cids:
            constraint_sets.append(set(valid_cids))
        if sukta_filter is not None:
            constraint_sets.append(set(self._sukta_to_mantras[sukta_filter]))
        if matched_rishis:
            top_score = matched_rishis[0].match_score
            r_ids: set[str] = set()
            for mr in matched_rishis:
                if mr.match_score >= top_score - 0.04:
                    r_ids.update(mr.canonical_ids)
            if r_ids:
                constraint_sets.append(r_ids)
        if matched_devatas:
            top_score = matched_devatas[0].match_score
            d_ids: set[str] = set()
            for md in matched_devatas:
                if md.match_score >= top_score - 0.04:
                    d_ids.update(md.canonical_ids)
            if d_ids:
                constraint_sets.append(d_ids)
        if matched_chandas:
            top_score = matched_chandas[0].match_score
            c_ids: set[str] = set()
            for mc in matched_chandas:
                if mc.match_score >= top_score - 0.04:
                    c_ids.update(mc.canonical_ids)
            if c_ids:
                constraint_sets.append(c_ids)

        routed_cids: list[str] = []
        if constraint_sets:
            combined = set(constraint_sets[0])
            for nxt in constraint_sets[1:]:
                inter = combined & nxt
                if inter:
                    combined = inter
            if mandala_filter is not None:
                prefix = f"RV {mandala_filter}."
                filtered = {cid for cid in combined if cid.startswith(prefix)}
                if filtered:
                    combined = filtered
            routed_cids = sorted(
                combined,
                key=lambda cid: tuple(int(x) for x in cid.replace("RV ", "").split(".")),
            )
        elif sukta_filter is not None:
            routed_cids = list(self._sukta_to_mantras[sukta_filter])

        if valid_cids:
            strategy = "canonical_lookup"
        elif routed_cids and (matched_rishis or matched_devatas or matched_chandas or sukta_filter):
            strategy = (
                "metadata_kg_filter"
                if (has_rishi_cue or has_devata_cue or has_chandas_cue or sukta_filter is not None)
                else "hybrid_with_metadata_boost"
            )
        else:
            strategy = "semantic_hybrid"

        return MetadataRouteResult(
            query=query,
            routing_strategy=strategy,
            canonical_id_matches=valid_cids,
            invalid_canonical_refs=invalid_cids,
            mandala_filter=mandala_filter,
            invalid_mandala=invalid_mandala,
            sukta_filter=sukta_filter,
            invalid_sukta=invalid_sukta,
            matched_rishis=matched_rishis,
            matched_devatas=matched_devatas,
            matched_chandas=matched_chandas,
            routed_canonical_ids=routed_cids,
            out_of_corpus_signals=out_signals,
            out_of_corpus_detected=False,
            zero_match_on_explicit_constraint=False,
            has_rishi_cue=has_rishi_cue,
            has_devata_cue=has_devata_cue,
            has_chandas_cue=has_chandas_cue,
            total_matched_count=len(routed_cids),
        )

