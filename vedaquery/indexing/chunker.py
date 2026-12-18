"""Multi-strategy Rigveda chunking preserving canonical IDs and per-layer provenance."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import json
from pathlib import Path
import re
import sqlite3
import string
from typing import Any

from vedaquery.core.exceptions import ProvenanceError, VedaQueryError
from vedaquery.core.logging_utils import get_logger
from vedaquery.core.schema import ProvenanceRecord
from vedaquery.indexing.schema import (
    ChunkProvenanceLayer,
    ChunkStrategy,
    CorpusChunk,
    RedistributionPolicy,
)
from vedaquery.sanskrit.normalizer import (
    fold_iast_to_ascii,
    normalize_iso15919_and_strip_accents,
    strip_vedic_accents_devanagari,
    transliterate_sanskrit,
)

logger = get_logger(__name__)

_SPLIT_HYPHEN_EDGE_RE = re.compile(r"^\s*-+|-\s*$")
_WS_RE = re.compile(r"\s+")
_PADA_LABELS = string.ascii_lowercase


def is_nc_sa_license(license_name: str) -> bool:
    """Return True if a license string imposes NonCommercial ShareAlike constraints."""
    lower = license_name.lower()
    return "by-nc-sa" in lower or ("nc" in lower and "sa" in lower)


def _dedupe_preserve_order(items: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        cleaned = item.strip()
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            out.append(cleaned)
    return out


def _pada_label(index_1based: int) -> str:
    if 1 <= index_1based <= len(_PADA_LABELS):
        return _PADA_LABELS[index_1based - 1]
    return f"p{index_1based}"


def _clip_text(text: str, max_chars: int) -> str:
    cleaned = _WS_RE.sub(" ", text).strip()
    if len(cleaned) <= max_chars:
        return cleaned
    clipped = cleaned[:max_chars].rsplit(" ", 1)[0].strip()
    return f"{clipped}..."


def open_readonly_sqlite(db_path: Path) -> sqlite3.Connection:
    """Open an existing SQLite corpus DB strictly read-only so source records cannot be altered."""
    resolved = Path(db_path).resolve()
    if not resolved.exists():
        raise FileNotFoundError(f"Corpus SQLite DB not found: {resolved}")
    conn = sqlite3.connect(f"file:{resolved.as_posix()}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA query_only = ON;")
    return conn


@dataclass(frozen=True)
class LoadedTranslation:
    translator: str
    language: str
    tradition: str
    text: str
    alignment_confidence: str
    source_id: str


@dataclass(frozen=True)
class LoadedMantra:
    canonical_id: str
    mandala: int
    sukta: int
    mantra: int
    original_devanagari: str | None
    original_iast: str | None
    original_padapatha: str | None
    original_devanagari_source_id: str | None
    original_iast_source_id: str | None
    original_padapatha_source_id: str | None
    search_normalized_devanagari: str | None
    search_normalized_iast: str | None
    ascii_folded: str | None
    rishi: list[str]
    devata: list[str]
    chandas: str | None
    anukramani_source_id: str | None
    primary_source_id: str


def load_readonly_corpus(
    db_path: Path,
) -> tuple[
    dict[str, ProvenanceRecord],
    list[LoadedMantra],
    dict[str, list[LoadedTranslation]],
    dict[str, list[str]],
]:
    """Read verified Rigveda mantras, English translations, DCS lemmas, and sources read-only."""
    with open_readonly_sqlite(db_path) as conn:
        source_rows = conn.execute("SELECT * FROM sources").fetchall()
        sources_map = {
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
            for r in source_rows
        }

        mantra_rows = conn.execute(
            """
            SELECT canonical_id, mandala, sukta, mantra,
                   original_devanagari, original_iast, original_padapatha,
                   original_devanagari_source_id, original_iast_source_id, original_padapatha_source_id,
                   search_normalized_devanagari, search_normalized_iast, ascii_folded,
                   rishi_json, devata_json, chandas, anukramani_source_id, primary_source_id
            FROM mantras
            WHERE corpus_id = 'rigveda'
            ORDER BY mandala, sukta, mantra
            """
        ).fetchall()

        mantras = [
            LoadedMantra(
                canonical_id=r["canonical_id"],
                mandala=int(r["mandala"]),
                sukta=int(r["sukta"]),
                mantra=int(r["mantra"]),
                original_devanagari=r["original_devanagari"],
                original_iast=r["original_iast"],
                original_padapatha=r["original_padapatha"],
                original_devanagari_source_id=r["original_devanagari_source_id"],
                original_iast_source_id=r["original_iast_source_id"],
                original_padapatha_source_id=r["original_padapatha_source_id"],
                search_normalized_devanagari=r["search_normalized_devanagari"],
                search_normalized_iast=r["search_normalized_iast"],
                ascii_folded=r["ascii_folded"],
                rishi=json.loads(r["rishi_json"]),
                devata=json.loads(r["devata_json"]),
                chandas=r["chandas"],
                anukramani_source_id=r["anukramani_source_id"],
                primary_source_id=r["primary_source_id"],
            )
            for r in mantra_rows
        ]

        tr_rows = conn.execute(
            """
            SELECT canonical_id, translator, language, tradition, text, alignment_confidence, source_id
            FROM translations
            WHERE language = 'en'
            ORDER BY id
            """
        ).fetchall()
        translations_by_cid: dict[str, list[LoadedTranslation]] = defaultdict(list)
        for tr in tr_rows:
            translations_by_cid[tr["canonical_id"]].append(
                LoadedTranslation(
                    translator=tr["translator"],
                    language=tr["language"],
                    tradition=tr["tradition"],
                    text=tr["text"],
                    alignment_confidence=tr["alignment_confidence"],
                    source_id=tr["source_id"],
                )
            )

        lemma_rows = conn.execute(
            """
            SELECT canonical_id, lemma
            FROM morphology_tokens
            WHERE source_id = 'dcs_conllu' AND lemma IS NOT NULL AND trim(lemma) != ''
            ORDER BY canonical_id, position
            """
        ).fetchall()
        dcs_lemmas_by_cid: dict[str, list[str]] = defaultdict(list)
        for lr in lemma_rows:
            dcs_lemmas_by_cid[lr["canonical_id"]].append(lr["lemma"])
        for cid, lems in list(dcs_lemmas_by_cid.items()):
            dcs_lemmas_by_cid[cid] = _dedupe_preserve_order(lems)

    return sources_map, mantras, translations_by_cid, dcs_lemmas_by_cid


def resolve_provenance_layers(
    layer_sources: dict[str, str],
    sources_map: dict[str, ProvenanceRecord],
    include_full_layers: bool = True,
) -> tuple[list[str], list[str], bool, RedistributionPolicy, list[ChunkProvenanceLayer]]:
    """Resolve source IDs, licenses, NC-SA flag, and per-layer provenance records."""
    source_ids = _dedupe_preserve_order(list(layer_sources.values()))
    if not source_ids:
        raise ProvenanceError("Chunk has zero verified source IDs.")

    license_names: list[str] = []
    layers: list[ChunkProvenanceLayer] = []
    contains_nc_sa = False

    for sid in source_ids:
        if sid not in sources_map:
            raise ProvenanceError(f"Unknown source_id '{sid}' in chunk provenance.")
        prov = sources_map[sid]
        if prov.license_name not in license_names:
            license_names.append(prov.license_name)
        if is_nc_sa_license(prov.license_name):
            contains_nc_sa = True

    if include_full_layers:
        for layer_name, sid in layer_sources.items():
            prov = sources_map[sid]
            layers.append(
                ChunkProvenanceLayer(
                    layer_name=layer_name,
                    source_id=prov.source_id,
                    source_name=prov.source_name,
                    edition=prov.edition,
                    license_name=prov.license_name,
                    attribution_text=prov.attribution_text,
                    is_noncommercial_sharealike=is_nc_sa_license(prov.license_name),
                )
            )

    policy: RedistributionPolicy = "local_only_nc_sa" if contains_nc_sa else "attributable_open"
    return source_ids, license_names, contains_nc_sa, policy, layers


def _format_anukramani_header(
    ref: str,
    rishi: list[str],
    devata: list[str],
    chandas: str | None,
) -> tuple[str, str]:
    """Return (iast_header, ascii_folded_header) omitting absent metadata without sentinels."""
    parts = [ref]
    if rishi:
        parts.append(f"Rishi: {', '.join(rishi)}")
    if devata:
        parts.append(f"Devata: {', '.join(devata)}")
    if chandas:
        parts.append(f"Chandas: {chandas}")
    header_iast = " | ".join(parts)
    header_ascii = " ".join(
        fold_iast_to_ascii(val) for val in (rishi + devata + ([chandas] if chandas else []))
    ).strip()
    return header_iast, header_ascii


def _pick_translation(translations: list[LoadedTranslation], prefix: str) -> LoadedTranslation | None:
    for tr in translations:
        if tr.translator.lower().startswith(prefix.lower()):
            return tr
    return None


def _build_mantra_atomic_chunk(
    m: LoadedMantra,
    translations: list[LoadedTranslation],
    dcs_lemmas: list[str],
    sources_map: dict[str, ProvenanceRecord],
    max_dense_translation_chars: int,
    include_full_layers: bool,
) -> CorpusChunk:
    header_iast, header_ascii = _format_anukramani_header(
        m.canonical_id, m.rishi, m.devata, m.chandas
    )
    layer_sources: dict[str, str] = {}

    if m.anukramani_source_id and (m.rishi or m.devata or m.chandas):
        layer_sources["anukramani"] = m.anukramani_source_id

    dev_norm = m.search_normalized_devanagari or (
        strip_vedic_accents_devanagari(m.original_devanagari) if m.original_devanagari else ""
    )
    iast_norm = m.search_normalized_iast or (
        normalize_iso15919_and_strip_accents(m.original_iast) if m.original_iast else ""
    )
    ascii_norm = m.ascii_folded or (fold_iast_to_ascii(iast_norm) if iast_norm else "")
    pada_norm = (
        normalize_iso15919_and_strip_accents(m.original_padapatha) if m.original_padapatha else ""
    )

    dense_lines = [header_iast]
    lexical_parts = [m.canonical_id, header_iast, header_ascii]

    if iast_norm:
        dense_lines.append(f"IAST: {iast_norm}")
        lexical_parts.append(iast_norm)
        if m.original_iast_source_id:
            layer_sources["original_iast"] = m.original_iast_source_id

    if dev_norm:
        lexical_parts.append(dev_norm)
        if m.original_devanagari_source_id:
            layer_sources["original_devanagari"] = m.original_devanagari_source_id

    if ascii_norm:
        lexical_parts.append(ascii_norm)

    if pada_norm:
        lexical_parts.append(pada_norm)
        lexical_parts.append(fold_iast_to_ascii(pada_norm))
        if m.original_padapatha_source_id:
            layer_sources["original_padapatha"] = m.original_padapatha_source_id

    if dcs_lemmas:
        lemma_str = " ".join(dcs_lemmas)
        lexical_parts.append(lemma_str)
        lexical_parts.append(fold_iast_to_ascii(lemma_str))
        layer_sources["morphology_lemmas"] = "dcs_conllu"

    griffith = _pick_translation(translations, "Ralph T.H. Griffith")
    wilson = _pick_translation(translations, "Horace Hayman Wilson")
    if griffith:
        dense_lines.append(f"Griffith (EN): {_clip_text(griffith.text, max_dense_translation_chars)}")
    if wilson:
        dense_lines.append(
            f"Wilson (EN, Sayana): {_clip_text(wilson.text, max_dense_translation_chars)}"
        )
    if dev_norm:
        dense_lines.append(f"Sanskrit: {dev_norm}")
    if pada_norm:
        dense_lines.append(f"Padapatha: {pada_norm}")

    for tr in translations:
        lexical_parts.append(tr.text)
        layer_sources[f"translation:{tr.translator}"] = tr.source_id

    if not layer_sources:
        layer_sources["primary_record"] = m.primary_source_id

    source_ids, license_names, contains_nc_sa, policy, layers = resolve_provenance_layers(
        layer_sources, sources_map, include_full_layers=include_full_layers
    )

    snippet_bits = [bit for bit in (iast_norm, griffith.text if griffith else None) if bit]
    return CorpusChunk(
        chunk_id=f"mantra_atomic::{m.canonical_id.replace(' ', '_')}",
        strategy="mantra_atomic",
        mandala=m.mandala,
        sukta=m.sukta,
        mantra=m.mantra,
        start_mantra=m.mantra,
        end_mantra=m.mantra,
        primary_canonical_id=m.canonical_id,
        canonical_ids=[m.canonical_id],
        source_reference=m.canonical_id,
        rishi=m.rishi,
        devata=m.devata,
        chandas=m.chandas,
        search_text="\n".join(dense_lines),
        lexical_text=" ".join(p for p in lexical_parts if p),
        display_snippet=_clip_text(" | ".join(snippet_bits), 280),
        source_ids=source_ids,
        license_names=license_names,
        contains_nc_sa=contains_nc_sa,
        redistribution_policy=policy,
        layer_sources=layer_sources,
        layer_provenance=layers,
    )


def _build_pada_granular_chunks(
    m: LoadedMantra,
    sources_map: dict[str, ProvenanceRecord],
    include_full_layers: bool,
) -> list[CorpusChunk]:
    """Split a mantra strictly by verified Zurich TEI metrical pāda lines."""
    if not m.original_iast or not m.original_iast.strip():
        raise VedaQueryError(f"Cannot build pada chunks for {m.canonical_id}: missing original_iast.")

    raw_lines = [line.strip() for line in m.original_iast.splitlines() if line.strip()]
    if not raw_lines:
        raise VedaQueryError(f"Zero non-empty pāda lines in {m.canonical_id}.")

    chunks: list[CorpusChunk] = []
    for idx, raw_pada in enumerate(raw_lines, start=1):
        label = _pada_label(idx)
        source_ref = f"{m.canonical_id} (pāda {label})"
        cleaned_raw = _SPLIT_HYPHEN_EDGE_RE.sub("", raw_pada).strip()
        pada_iast = normalize_iso15919_and_strip_accents(cleaned_raw)
        pada_ascii = fold_iast_to_ascii(pada_iast)
        pada_dev = (
            transliterate_sanskrit(pada_iast, "iast", "devanagari", strip_accents_first=False)
            if pada_iast
            else ""
        )

        header_iast, header_ascii = _format_anukramani_header(
            source_ref, m.rishi, m.devata, m.chandas
        )
        layer_sources: dict[str, str] = {}
        if m.original_iast_source_id:
            layer_sources["pada_iast"] = m.original_iast_source_id
        else:
            layer_sources["pada_iast"] = m.primary_source_id
        if m.anukramani_source_id and (m.rishi or m.devata or m.chandas):
            layer_sources["anukramani"] = m.anukramani_source_id

        source_ids, license_names, contains_nc_sa, policy, layers = resolve_provenance_layers(
            layer_sources, sources_map, include_full_layers=include_full_layers
        )

        search_text = f"{header_iast}\nPada IAST: {pada_iast}"
        lexical_text = " ".join(
            p for p in (m.canonical_id, header_iast, header_ascii, pada_iast, pada_ascii, pada_dev) if p
        )
        chunks.append(
            CorpusChunk(
                chunk_id=f"pada_granular::{m.canonical_id.replace(' ', '_')}::pada_{label}",
                strategy="pada_granular",
                mandala=m.mandala,
                sukta=m.sukta,
                mantra=m.mantra,
                start_mantra=m.mantra,
                end_mantra=m.mantra,
                primary_canonical_id=m.canonical_id,
                canonical_ids=[m.canonical_id],
                source_reference=source_ref,
                pada_index=idx,
                pada_label=label,
                rishi=m.rishi,
                devata=m.devata,
                chandas=m.chandas,
                search_text=search_text,
                lexical_text=lexical_text,
                display_snippet=raw_pada,
                source_ids=source_ids,
                license_names=license_names,
                contains_nc_sa=contains_nc_sa,
                redistribution_policy=policy,
                layer_sources=layer_sources,
                layer_provenance=layers,
            )
        )
    return chunks


def _compute_window_slices(n_mantras: int, window_size: int, stride: int) -> list[tuple[int, int]]:
    """Compute non-empty sliding windows inside a single Sukta without partial singletons at tail."""
    if window_size < 1 or stride < 1:
        raise VedaQueryError("window_size and stride must both be >= 1.")
    if n_mantras <= 0:
        return []
    if n_mantras <= window_size:
        return [(0, n_mantras)]

    slices: list[tuple[int, int]] = []
    start = 0
    while start < n_mantras:
        end = min(n_mantras, start + window_size)
        if end == n_mantras and (end - start) < window_size:
            adj_start = max(0, n_mantras - window_size)
            if not slices or adj_start > slices[-1][0]:
                slices.append((adj_start, end))
            break
        slices.append((start, end))
        if end == n_mantras:
            break
        start += stride
    return slices


def _build_sukta_context_chunks(
    sukta_mantras: list[LoadedMantra],
    translations_by_cid: dict[str, list[LoadedTranslation]],
    dcs_lemmas_by_cid: dict[str, list[str]],
    sources_map: dict[str, ProvenanceRecord],
    window_size: int,
    stride: int,
    include_full_layers: bool,
) -> list[CorpusChunk]:
    """Build sliding context windows strictly within a single Sukta."""
    ordered = sorted(sukta_mantras, key=lambda x: x.mantra)
    slices = _compute_window_slices(len(ordered), window_size, stride)
    chunks: list[CorpusChunk] = []

    for start_idx, end_idx in slices:
        win = ordered[start_idx:end_idx]
        first = win[0]
        last = win[-1]
        cids = [m.canonical_id for m in win]
        mandala, sukta = first.mandala, first.sukta
        if len(win) == 1:
            source_ref = first.canonical_id
        else:
            source_ref = f"RV {mandala}.{sukta}.{first.mantra}–{last.mantra}"

        rishis = _dedupe_preserve_order([r for m in win for r in m.rishi])
        devatas = _dedupe_preserve_order([d for m in win for d in m.devata])
        chandas_list = _dedupe_preserve_order([m.chandas for m in win if m.chandas])
        chandas_joined = ", ".join(chandas_list) if chandas_list else None

        header_iast, header_ascii = _format_anukramani_header(
            source_ref, rishis, devatas, chandas_joined
        )
        dense_lines = [header_iast]
        lexical_parts = [source_ref, header_iast, header_ascii]
        layer_sources: dict[str, str] = {}

        for m in win:
            if m.anukramani_source_id and (m.rishi or m.devata or m.chandas):
                layer_sources.setdefault("anukramani", m.anukramani_source_id)

            iast_norm = m.search_normalized_iast or (
                normalize_iso15919_and_strip_accents(m.original_iast) if m.original_iast else ""
            )
            dev_norm = m.search_normalized_devanagari or (
                strip_vedic_accents_devanagari(m.original_devanagari) if m.original_devanagari else ""
            )
            ascii_norm = m.ascii_folded or (fold_iast_to_ascii(iast_norm) if iast_norm else "")

            trs = translations_by_cid.get(m.canonical_id, [])
            griffith = _pick_translation(trs, "Ralph T.H. Griffith")

            verse_dense = [f"[{m.canonical_id}]"]
            if iast_norm:
                verse_dense.append(iast_norm)
                lexical_parts.append(iast_norm)
                if m.original_iast_source_id:
                    layer_sources.setdefault("original_iast", m.original_iast_source_id)
            if dev_norm:
                lexical_parts.append(dev_norm)
                if m.original_devanagari_source_id:
                    layer_sources.setdefault("original_devanagari", m.original_devanagari_source_id)
            if ascii_norm:
                lexical_parts.append(ascii_norm)
            if m.original_padapatha:
                pada_norm = normalize_iso15919_and_strip_accents(m.original_padapatha)
                lexical_parts.append(pada_norm)
                lexical_parts.append(fold_iast_to_ascii(pada_norm))
                if m.original_padapatha_source_id:
                    layer_sources.setdefault("original_padapatha", m.original_padapatha_source_id)

            lems = dcs_lemmas_by_cid.get(m.canonical_id, [])
            if lems:
                lem_str = " ".join(lems)
                lexical_parts.append(lem_str)
                lexical_parts.append(fold_iast_to_ascii(lem_str))
                layer_sources.setdefault("morphology_lemmas", "dcs_conllu")

            if griffith:
                verse_dense.append(f"Griffith: {_clip_text(griffith.text, 250)}")
            for tr in trs:
                lexical_parts.append(tr.text)
                layer_sources.setdefault(f"translation:{tr.translator}", tr.source_id)

            dense_lines.append(" ".join(verse_dense))

        if not layer_sources:
            layer_sources["primary_record"] = first.primary_source_id

        source_ids, license_names, contains_nc_sa, policy, layers = resolve_provenance_layers(
            layer_sources, sources_map, include_full_layers=include_full_layers
        )

        chunk_id = (
            f"sukta_context::RV_{mandala}.{sukta}"
            f"::m{first.mantra:03d}_{last.mantra:03d}"
        )
        chunks.append(
            CorpusChunk(
                chunk_id=chunk_id,
                strategy="sukta_context",
                mandala=mandala,
                sukta=sukta,
                mantra=first.mantra if len(win) == 1 else None,
                start_mantra=first.mantra,
                end_mantra=last.mantra,
                primary_canonical_id=first.canonical_id,
                canonical_ids=cids,
                source_reference=source_ref,
                rishi=rishis,
                devata=devatas,
                chandas=chandas_joined,
                search_text="\n".join(dense_lines),
                lexical_text=" ".join(p for p in lexical_parts if p),
                display_snippet=_clip_text(" ".join(dense_lines[1:]), 280),
                source_ids=source_ids,
                license_names=license_names,
                contains_nc_sa=contains_nc_sa,
                redistribution_policy=policy,
                layer_sources=layer_sources,
                layer_provenance=layers,
            )
        )
    return chunks


def build_chunks_for_strategy(
    db_path: Path,
    strategy: ChunkStrategy,
    sukta_window_size: int = 3,
    sukta_window_stride: int = 2,
    max_dense_translation_chars: int = 1200,
    include_full_layers: bool = False,
) -> tuple[dict[str, ProvenanceRecord], list[CorpusChunk]]:
    """Build verified, provenance-preserving chunks for one chunking strategy."""
    sources_map, mantras, translations_by_cid, dcs_lemmas_by_cid = load_readonly_corpus(db_path)

    chunks: list[CorpusChunk] = []
    if strategy == "mantra_atomic":
        for m in mantras:
            chunks.append(
                _build_mantra_atomic_chunk(
                    m=m,
                    translations=translations_by_cid.get(m.canonical_id, []),
                    dcs_lemmas=dcs_lemmas_by_cid.get(m.canonical_id, []),
                    sources_map=sources_map,
                    max_dense_translation_chars=max_dense_translation_chars,
                    include_full_layers=include_full_layers,
                )
            )
    elif strategy == "pada_granular":
        for m in mantras:
            chunks.extend(
                _build_pada_granular_chunks(
                    m=m,
                    sources_map=sources_map,
                    include_full_layers=include_full_layers,
                )
            )
    elif strategy == "sukta_context":
        by_sukta: dict[tuple[int, int], list[LoadedMantra]] = defaultdict(list)
        for m in mantras:
            by_sukta[(m.mandala, m.sukta)].append(m)
        for key in sorted(by_sukta.keys()):
            chunks.extend(
                _build_sukta_context_chunks(
                    sukta_mantras=by_sukta[key],
                    translations_by_cid=translations_by_cid,
                    dcs_lemmas_by_cid=dcs_lemmas_by_cid,
                    sources_map=sources_map,
                    window_size=sukta_window_size,
                    stride=sukta_window_stride,
                    include_full_layers=include_full_layers,
                )
            )
    else:
        raise VedaQueryError(f"Unsupported chunking strategy: {strategy}")

    validate_unique_chunk_ids(chunks)
    logger.info("Built %d chunks for strategy '%s'.", len(chunks), strategy)
    return sources_map, chunks


def validate_unique_chunk_ids(chunks: list[CorpusChunk]) -> None:
    """Enforce zero duplicate chunk_ids before indexing."""
    seen: set[str] = set()
    for ch in chunks:
        if ch.chunk_id in seen:
            raise VedaQueryError(f"Duplicate chunk_id detected: {ch.chunk_id}")
        seen.add(ch.chunk_id)

