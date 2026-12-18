"""Streaming TEI-XML parser for the VedaWeb Rigveda corpus."""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass, field
from pathlib import Path
import re

import lxml.etree as ET

from vedaquery.core.logging_utils import get_logger
from vedaquery.core.schema import (
    CommentaryEntry,
    MorphToken,
    ProvenanceRecord,
    TranslationEntry,
)
from vedaquery.ingestion.identifiers import (
    format_canonical_id,
    format_padded_id,
    parse_rv_reference,
)
from vedaquery.ingestion.provenance import extract_vedaweb_provenance

logger = get_logger(__name__)

_TEI_NS = "http://www.tei-c.org/ns/1.0"
_XML_ID = "{http://www.w3.org/XML/1998/namespace}id"
_XML_LANG = "{http://www.w3.org/XML/1998/namespace}lang"
_WS_RE = re.compile(r"\s+")

# Translator metadata per VedaWeb source id
_TRANSLATION_META: dict[str, tuple[str, str, str]] = {
    "griffith": ("Ralph T.H. Griffith", "en", "19th-century comparative philological (1890/1896)"),
    "macdonell": ("Arthur A. Macdonell", "en", "Early 20th-century philological (1922)"),
    "mueller": ("F. Max Müller", "en", "Sacred Books of the East Vol. 32 (1891)"),
    "oldenberg": ("Hermann Oldenberg", "en", "Sacred Books of the East Vol. 46 (1897)"),
    "geldner": ("Karl Friedrich Geldner", "de", "German philological standard (HOS, 1951)"),
    "grassmann": ("Hermann Grassmann", "de", "19th-century German metrical philology (1876-1877)"),
    "otto": ("Rudolf Otto", "de", "Varuna hymns German translation (1948)"),
    "renou": ("Louis Renou", "fr", "Études védiques et pāṇinéennes (1955-1964)"),
    "elizarenkova": ("Tatyana Y. Elizarenkova", "ru", "Russian academic philological translation (1989-1999)"),
}


@dataclass
class VedaWebStanza:
    canonical_id: str
    padded_id: str
    mandala: int
    sukta: int
    mantra: int
    original_devanagari_eichler: str | None = None
    original_iast_zurich: str | None = None
    original_iast_lubotsky: str | None = None
    original_iast_vnh: str | None = None
    original_iast_aufrecht: str | None = None
    original_padapatha: str | None = None
    hymn_addressee_en: str | None = None
    hymn_group_en: str | None = None
    strata: list[dict[str, str]] = field(default_factory=list)
    zurich_tokens: list[MorphToken] = field(default_factory=list)
    translations: list[TranslationEntry] = field(default_factory=list)
    commentaries: list[CommentaryEntry] = field(default_factory=list)


def _clean_space(text: str) -> str:
    return _WS_RE.sub(" ", text).strip()


_MISSING_SENTINELS = {"", "N/A", "NA", "NONE", "-", "—"}


def _none_if_missing(text: str | None) -> str | None:
    if text is None:
        return None
    stripped = text.strip()
    if stripped.upper() in _MISSING_SENTINELS:
        return None
    return stripped


def _tag_local(tag: str) -> str:
    return tag.split("}", 1)[-1]


def load_oldenberg_notes_refs(vedaweb_root: Path) -> dict[str, list[str]]:
    """Load Oldenberg (1909/1912) Heidelberg digitized commentary page references."""
    refs: dict[str, list[str]] = {}
    oldenberg_dir = vedaweb_root / "rigveda" / "external-resources" / "Oldenberg"
    band_urls = {
        "Oldenberg_Band_1.csv": ("1909 Bd. 1 (Books 1-6)", "https://digi.ub.uni-heidelberg.de/diglit/oldenberg1909bd1/"),
        "Oldenberg_Band_2.csv": ("1912 Bd. 2 (Books 7-10)", "https://digi.ub.uni-heidelberg.de/diglit/oldenberg1909bd2/"),
    }
    for fname, (label, base_url) in band_urls.items():
        fpath = oldenberg_dir / fname
        if not fpath.exists():
            continue
        with fpath.open("r", encoding="utf-8") as handle:
            reader = csv.reader(handle, delimiter=";")
            for row in reader:
                if len(row) < 2:
                    continue
                loc, pages = row[0].strip(), row[1].strip()
                parts = loc.split(".")
                if len(parts) != 3:
                    continue
                canonical = format_canonical_id(int(parts[0]), int(parts[1]), int(parts[2]))
                page_links = [
                    f"{label}, p. ref {p.strip()} ({base_url}{p.strip()})"
                    for p in pages.split(",")
                    if p.strip()
                ]
                if page_links:
                    refs.setdefault(canonical, []).extend(page_links)
    return refs


def parse_vedaweb_corpus(
    vedaweb_root: Path,
) -> tuple[dict[str, VedaWebStanza], dict[str, ProvenanceRecord], dict[tuple[int, int], int]]:
    """Stream all 10 VedaWeb TEI book files into memory-lean VedaWebStanza records.

    Returns:
        stanzas: dict keyed by canonical_id ('RV M.S.V')
        provenance_map: dict keyed by VedaWeb layer id ('zurich', 'eichler', 'griffith', ...)
        sukta_counts: dict mapping (mandala, sukta) -> stanza count in VedaWeb
    """
    tei_dir = vedaweb_root / "rigveda" / "TEI"
    provenance_map = extract_vedaweb_provenance(tei_dir / "vedaweb_corpus.tei")
    oldenberg_refs = load_oldenberg_notes_refs(vedaweb_root)

    stanzas: dict[str, VedaWebStanza] = {}
    sukta_counts: dict[tuple[int, int], int] = {}

    tei_files = sorted(tei_dir.glob("rv_book_*.tei"))
    if not tei_files:
        raise FileNotFoundError(f"No rv_book_*.tei files found under {tei_dir}")

    for tei_file in tei_files:
        current_addressee_en: str | None = None
        current_group_en: str | None = None

        context = ET.iterparse(str(tei_file), events=("end",), tag=f"{{{_TEI_NS}}}div")
        for _, elem in context:
            div_type = elem.get("type")
            if div_type == "dedication":
                addr_els = elem.xpath("./tei:div[@type='addressee']/tei:p[@xml:lang='eng']", namespaces={"tei": _TEI_NS})
                grp_els = elem.xpath("./tei:div[@type='group']/tei:p[@xml:lang='eng']", namespaces={"tei": _TEI_NS})
                current_addressee_en = _clean_space("".join(addr_els[0].itertext())) if addr_els else None
                current_group_en = _clean_space("".join(grp_els[0].itertext())) if grp_els else None
            elif div_type == "stanza":
                stanza_xml_id = elem.get(_XML_ID, "")
                mandala, sukta, mantra = parse_rv_reference(stanza_xml_id)
                canonical_id = format_canonical_id(mandala, sukta, mantra)
                padded_id = format_padded_id(mandala, sukta, mantra)

                rec = _extract_stanza_element(
                    elem=elem,
                    canonical_id=canonical_id,
                    padded_id=padded_id,
                    mandala=mandala,
                    sukta=sukta,
                    mantra=mantra,
                    addressee_en=current_addressee_en,
                    group_en=current_group_en,
                    provenance_map=provenance_map,
                    oldenberg_refs=oldenberg_refs.get(canonical_id, []),
                )
                stanzas[canonical_id] = rec
                sukta_counts[(mandala, sukta)] = max(sukta_counts.get((mandala, sukta), 0), mantra)
                elem.clear()
                while elem.getprevious() is not None:
                    del elem.getparent()[0]
            elif div_type == "hymn":
                current_addressee_en = None
                current_group_en = None
                elem.clear()
                while elem.getprevious() is not None:
                    del elem.getparent()[0]

        del context
        logger.info("Parsed VedaWeb TEI file %s (cumulative stanzas: %d)", tei_file.name, len(stanzas))

    return stanzas, provenance_map, sukta_counts


def _extract_stanza_element(
    elem: ET._Element,
    canonical_id: str,
    padded_id: str,
    mandala: int,
    sukta: int,
    mantra: int,
    addressee_en: str | None,
    group_en: str | None,
    provenance_map: dict[str, ProvenanceRecord],
    oldenberg_refs: list[str],
) -> VedaWebStanza:
    stanza = VedaWebStanza(
        canonical_id=canonical_id,
        padded_id=padded_id,
        mandala=mandala,
        sukta=sukta,
        mantra=mantra,
        hymn_addressee_en=addressee_en,
        hymn_group_en=group_en,
    )

    for child in elem:
        if _tag_local(child.tag) != "lg":
            continue
        lg_type = child.get("type")
        source = child.get("source")

        if lg_type == "strata":
            for l_el in child:
                if _tag_local(l_el.tag) != "l":
                    continue
                for fs in l_el:
                    if _tag_local(fs.tag) == "fs":
                        entry = {
                            f_el.get("name", ""): _clean_space("".join(f_el.itertext()))
                            for f_el in fs
                            if _tag_local(f_el.tag) == "f"
                        }
                        if entry:
                            stanza.strata.append(entry)
            continue

        if source == "zurich":
            lines: list[str] = []
            tok_pos = 0
            for l_el in child:
                if _tag_local(l_el.tag) != "l":
                    continue
                l_id = l_el.get(_XML_ID, "")
                if l_id.endswith("_tokens"):
                    for fs in l_el:
                        if _tag_local(fs.tag) == "fs":
                            tok_pos += 1
                            tok = _parse_zurich_token(fs, tok_pos, provenance_map["zurich"].source_id)
                            if tok is not None:
                                stanza.zurich_tokens.append(tok)
                else:
                    txt = _clean_space("".join(l_el.itertext()))
                    if txt:
                        lines.append(txt)
            joined_zurich = _none_if_missing("\n".join(lines))
            if joined_zurich:
                stanza.original_iast_zurich = joined_zurich
            continue

        if source == "eichler":
            lines = [
                _clean_space("".join(l_el.itertext()))
                for l_el in child
                if _tag_local(l_el.tag) == "l"
            ]
            joined = _none_if_missing("\n".join(ln for ln in lines if ln))
            if joined:
                stanza.original_devanagari_eichler = joined
            continue

        if source == "padapatha":
            words = [
                _clean_space("".join(w.itertext()))
                for w in child.xpath(".//tei:w", namespaces={"tei": _TEI_NS})
            ]
            words = [w for w in words if w]
            if not words:
                lines = [
                    _clean_space("".join(l_el.itertext()))
                    for l_el in child
                    if _tag_local(l_el.tag) == "l"
                ]
                joined = _none_if_missing(" ".join(ln for ln in lines if ln))
                if joined:
                    stanza.original_padapatha = joined
            else:
                joined = _none_if_missing(" ".join(words))
                if joined:
                    stanza.original_padapatha = joined
            continue

        if source in {"lubotsky", "vnh", "aufrecht"}:
            lines = [
                _clean_space("".join(l_el.itertext()))
                for l_el in child
                if _tag_local(l_el.tag) == "l"
            ]
            joined = _none_if_missing("\n".join(ln for ln in lines if ln))
            if joined:
                if source == "lubotsky":
                    stanza.original_iast_lubotsky = joined
                elif source == "vnh":
                    stanza.original_iast_vnh = joined
                elif source == "aufrecht":
                    stanza.original_iast_aufrecht = joined
            continue

        if source in _TRANSLATION_META and source in provenance_map:
            lines = [
                _clean_space("".join(l_el.itertext()))
                for l_el in child
                if _tag_local(l_el.tag) == "l"
            ]
            joined = _none_if_missing("\n".join(ln for ln in lines if ln))
            if joined:
                translator, lang, tradition = _TRANSLATION_META[source]
                stanza.translations.append(
                    TranslationEntry(
                        translator=translator,
                        language=lang,
                        tradition=tradition,
                        text=joined,
                        alignment_confidence="exact",
                        provenance=provenance_map[source],
                    )
                )

    if oldenberg_refs and "stanza_properties" in provenance_map:
        stanza.commentaries.append(
            CommentaryEntry(
                author="Hermann Oldenberg (Textkritische und exegetische Noten)",
                language="de",
                text="Reference notes available at: " + "; ".join(oldenberg_refs),
                provenance=provenance_map["stanza_properties"],
            )
        )

    return stanza


def _parse_zurich_token(fs: ET._Element, position: int, provenance_id: str) -> MorphToken | None:
    surface = ""
    lemma: str | None = None
    gra_gramm: str | None = None
    features: dict[str, str] = {}

    for f_el in fs:
        if _tag_local(f_el.tag) != "f":
            continue
        fname = f_el.get("name", "")
        if fname == "surface":
            surface = _clean_space("".join(f_el.itertext()))
        elif fname == "gra_lemma":
            lemma = _clean_space("".join(f_el.itertext())) or None
        elif fname == "gra_gramm":
            sym = f_el.find(f"{{{_TEI_NS}}}symbol")
            gra_gramm = sym.get("value") if sym is not None else (_clean_space("".join(f_el.itertext())) or None)
        elif fname == "morphosyntax":
            for inner_fs in f_el:
                if _tag_local(inner_fs.tag) == "fs":
                    for mf in inner_fs:
                        if _tag_local(mf.tag) != "f":
                            continue
                        mname = mf.get("name", "")
                        sym = mf.find(f"{{{_TEI_NS}}}symbol")
                        mval = sym.get("value") if sym is not None else _clean_space("".join(mf.itertext()))
                        if mname and mval:
                            features[mname] = mval

    if not surface:
        return None
    if gra_gramm:
        features.setdefault("gra_gramm", gra_gramm)

    return MorphToken(
        position=position,
        surface_form=surface,
        padapatha_form=None,
        lemma=lemma,
        upos=None,
        xpos=gra_gramm,
        features=features,
        provenance_id=provenance_id,
    )

