"""Source provenance and license extraction from TEI headers and verified manifests."""

from __future__ import annotations

from pathlib import Path
import re

import lxml.etree as ET

from vedaquery.core.exceptions import ProvenanceError
from vedaquery.core.schema import ProvenanceRecord

_TEI_NS = {"tei": "http://www.tei-c.org/ns/1.0"}
_WS_RE = re.compile(r"\s+")


def _clean(text: str | None) -> str:
    if not text:
        return ""
    return _WS_RE.sub(" ", text).strip()


def _infer_short_license(licence_text: str, licence_url: str | None) -> str:
    url = (licence_url or "").lower()
    txt = licence_text.lower()
    if "by-nc-sa/4.0" in url or "attribution-noncommercial-sharealike 4.0" in txt:
        return "CC BY-NC-SA 4.0"
    if "by-sa/4.0" in url or "attribution-sharealike 4.0" in txt:
        return "CC BY-SA 4.0"
    if "by/4.0" in url or "attribution 4.0" in txt:
        return "CC BY 4.0"
    if "by/3.0" in url or "attribution 3.0" in txt:
        return "CC BY 3.0"
    return _clean(licence_text) or "Unspecified"


def extract_vedaweb_provenance(tei_corpus_path: Path) -> dict[str, ProvenanceRecord]:
    """Parse per-layer <biblFull> provenance and license records from vedaweb_corpus.tei."""
    if not tei_corpus_path.exists():
        raise ProvenanceError(f"VedaWeb TEI corpus header not found: {tei_corpus_path}")

    tree = ET.parse(str(tei_corpus_path))
    root = tree.getroot()
    records: dict[str, ProvenanceRecord] = {}

    for bibl in root.xpath(
        "/tei:teiCorpus/tei:teiHeader/tei:fileDesc/tei:sourceDesc/tei:listBibl/tei:biblFull",
        namespaces=_TEI_NS,
    ):
        xml_id = bibl.get("{http://www.w3.org/XML/1998/namespace}id")
        if not xml_id:
            continue

        title_parts = [
            _clean("".join(el.itertext()))
            for el in bibl.xpath("./tei:fileDesc/tei:titleStmt/tei:title", namespaces=_TEI_NS)
        ]
        title = " — ".join(p for p in title_parts if p) or xml_id

        authors = [
            _clean("".join(el.itertext()))
            for el in bibl.xpath(
                "./tei:fileDesc/tei:titleStmt/tei:author//tei:persName | ./tei:fileDesc/tei:sourceDesc//tei:author//tei:persName",
                namespaces=_TEI_NS,
            )
        ]
        editors = [
            _clean(el if isinstance(el, str) else (el.text or "".join(el.itertext())))
            for el in bibl.xpath(
                "./tei:fileDesc/tei:titleStmt/tei:respStmt/tei:persName | ./tei:fileDesc/tei:sourceDesc//tei:editor//tei:persName",
                namespaces=_TEI_NS,
            )
        ]
        translator_or_editor = ", ".join(dict.fromkeys(a for a in (authors + editors) if a)) or None

        licence_el = bibl.xpath("./tei:fileDesc/tei:publicationStmt/tei:availability/tei:licence", namespaces=_TEI_NS)
        if not licence_el:
            raise ProvenanceError(f"Missing <licence> element in VedaWeb header for layer '{xml_id}'.")

        licence_url = licence_el[0].get("target")
        licence_text = _clean("".join(licence_el[0].itertext()))
        license_name = _infer_short_license(licence_text, licence_url)

        ptr_els = bibl.xpath("./tei:fileDesc/tei:publicationStmt/tei:ptr", namespaces=_TEI_NS)
        source_url = ptr_els[-1].get("target") if ptr_els else "https://github.com/VedaWebProject/vedaweb-data"

        dates = [_clean(d.text) for d in bibl.xpath("./tei:fileDesc/tei:publicationStmt/tei:date", namespaces=_TEI_NS) if _clean(d.text)]
        edition_date = ", ".join(dates) if dates else "VedaWeb"

        records[xml_id] = ProvenanceRecord(
            source_id=f"vedaweb_{xml_id}",
            source_name=f"VedaWeb ({xml_id})",
            edition=f"{title} (VedaWeb edition {edition_date})",
            translator_or_editor=translator_or_editor,
            license_name=license_name,
            license_url=licence_url,
            attribution_text=(
                f"Cologne Center for eHumanities (CCeH), VedaWeb Project — {title} "
                f"[{translator_or_editor or 'CCeH'}] ({license_name})"
            ),
            source_url=source_url,
        )

    return records


def build_external_provenance_registry() -> dict[str, ProvenanceRecord]:
    """Return verified provenance records for approved non-VedaWeb sources."""
    return {
        "dcs_conllu": ProvenanceRecord(
            source_id="dcs_conllu",
            source_name="Digital Corpus of Sanskrit (DCS) — Ṛgveda CoNLL-U",
            edition="OliverHellwig/sanskrit (dcs/data/conllu/files/Ṛgveda) + sanskrit-texts/rigveda (LREC 2018)",
            translator_or_editor="Oliver Hellwig, Heinrich Hettrich, Ashutosh Modi, Manfred Pinkal",
            license_name="CC BY 4.0 / CC BY 3.0",
            license_url="https://creativecommons.org/licenses/by/4.0/",
            attribution_text=(
                "Oliver Hellwig & Heinrich Hettrich (2018), Digital Corpus of Sanskrit / "
                "Multi-layer Annotation of the Ṛgveda (CC BY 4.0 / CC BY 3.0)."
            ),
            source_url="https://github.com/OliverHellwig/sanskrit",
            notes="Token alignment verified via OccId == id_tea join against sanskrit-texts/rigveda morpho-lexical/rigveda.csv.",
        ),
        "wsc2023_anukramani": ProvenanceRecord(
            source_id="wsc2023_anukramani",
            source_name="WSC2023 Digital Rig Vedic Index (Anukramaṇī)",
            edition="WSC 2023 Computational Sanskrit & Digital Humanities",
            translator_or_editor="V.S.D.S. Mahesh Akavarapu, Arnab Bhattacharya",
            license_name="Apache-2.0",
            license_url="https://www.apache.org/licenses/LICENSE-2.0",
            attribution_text=(
                "Akavarapu & Bhattacharya (2023), Creation of a Digital Rig Vedic Index "
                "(Anukramani), WSC 2023 (Apache-2.0)."
            ),
            source_url="https://github.com/mahesh-ak/WSC2023",
        ),
        "dharmic_data_rv": ProvenanceRecord(
            source_id="dharmic_data_rv",
            source_name="DharmicData — Rigveda Devanagari JSON",
            edition="bhavykhatri/DharmicData Rigveda",
            translator_or_editor="Bhavya Khatri et al. (community curated)",
            license_name="ODbL v1.0",
            license_url="https://opendatacommons.org/licenses/odbl/1-0/",
            attribution_text="bhavykhatri/DharmicData Rigveda JSON corpus (ODC Open Database License v1.0).",
            source_url="https://github.com/bhavykhatri/DharmicData",
        ),
        "wilson_archive": ProvenanceRecord(
            source_id="wilson_archive",
            source_name="Rig-Veda-Sanhitā (H.H. Wilson Public-Domain Scans)",
            edition="Trübner & Co. / Wm. H. Allen / Ashtekar Poona 1854–1888 (Vols. 1–6)",
            translator_or_editor="Horace Hayman Wilson (Vols. 5–6 ed. E.B. Cowell & W.F. Webster)",
            license_name="Public Domain",
            license_url="https://creativecommons.org/publicdomain/mark/1.0/",
            attribution_text=(
                "Horace Hayman Wilson (1850–1888), Rig-Veda-Sanhitá: A Collection of Ancient Hindu Hymns "
                "(following Sāyaṇācārya), Internet Archive Public Domain scans."
            ),
            source_url="https://archive.org/details/rigvedasanhita01wils",
            notes="OCR texts aligned conservatively against canonical VedaWeb Sukta stanza counts; unverified stanzas left explicitly missing.",
        ),
    }
