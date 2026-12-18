"""End-to-end Phase 1 Rigveda corpus ingestion, alignment, and report generator."""

from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

from vedaquery.core.config import PROJECT_ROOT, load_config
from vedaquery.core.logging_utils import get_logger
from vedaquery.core.schema import (
    AnukramaniMetadata,
    MantraRecord,
    ProvenanceRecord,
)
from vedaquery.ingestion.anukramani_parser import parse_wsc2023_anukramani
from vedaquery.ingestion.dcs_parser import parse_dcs_rigveda
from vedaquery.ingestion.dharmic_parser import parse_dharmic_rigveda
from vedaquery.ingestion.provenance import build_external_provenance_registry
from vedaquery.ingestion.sqlite_store import SQLiteCorpusStore
from vedaquery.ingestion.vedaweb_parser import parse_vedaweb_corpus
from vedaquery.ingestion.wilson_parser import parse_wilson_archive
from vedaquery.sanskrit.normalizer import (
    build_mantra_text_variants,
    strip_vedic_accents_devanagari,
)

logger = get_logger(__name__)


def run_rigveda_ingestion(
    raw_dir: Path | None = None,
    db_path: Path | None = None,
    reports_dir: Path | None = None,
) -> dict[str, Any]:
    """Ingest all verified Rigveda sources into SQLite and generate a detailed corpus report."""
    cfg = load_config()
    resolved = cfg.paths.resolve(PROJECT_ROOT)
    raw_root = raw_dir or resolved["raw_dir"]
    sqlite_path = db_path or resolved["sqlite_db_path"]
    out_reports = reports_dir or resolved["reports_dir"]
    out_reports.mkdir(parents=True, exist_ok=True)

    vedaweb_root = raw_root / "vedaweb-data"
    wsc_root = raw_root / "wsc2023-anukramani"
    dcs_conllu_dir = raw_root / "dcs-sanskrit" / "dcs" / "data" / "conllu" / "files" / "Ṛgveda"
    lrec_csv_path = raw_root / "sanskrit-texts-rigveda" / "morpho-lexical" / "rigveda.csv"
    dharmic_rv_dir = raw_root / "dharmic-data" / "Rigveda"
    wilson_dir = raw_root / "wilson_archive"

    # 1. Parse all verified sources
    stanzas, vedaweb_prov, sukta_counts = parse_vedaweb_corpus(vedaweb_root)
    external_prov = build_external_provenance_registry()
    anukramani_map = parse_wsc2023_anukramani(wsc_root)
    dcs_res = parse_dcs_rigveda(dcs_conllu_dir, lrec_csv_path, provenance_id="dcs_conllu")
    dharmic_verses, dharmic_warnings = parse_dharmic_rigveda(dharmic_rv_dir)
    wilson_res = parse_wilson_archive(wilson_dir, sukta_counts, external_prov["wilson_archive"])

    all_sources: list[ProvenanceRecord] = list(vedaweb_prov.values()) + list(external_prov.values())

    # 2. Align & validate across sources without ever fabricating missing data
    records: list[MantraRecord] = []
    extra_meta: dict[str, dict[str, str | None]] = {}
    issues: list[tuple[str, str | None, str, str]] = []

    for w in dharmic_warnings:
        issues.append(("dharmic_data_rv", None, "parse_warning", w))
    for w in wilson_res.suktas_unparsed_or_rejected:
        issues.append(("wilson_archive", None, "partial_or_missing_sukta", w))

    # Alignment & coverage counters
    mandala_stats: dict[int, dict[str, int]] = {
        m: {
            "mantras": 0,
            "devanagari": 0,
            "iast": 0,
            "padapatha": 0,
            "griffith": 0,
            "wilson": 0,
            "zurich_morph": 0,
            "dcs_morph": 0,
            "anukramani": 0,
        }
        for m in range(1, 11)
    }
    dharmic_matched = 0
    dharmic_accent_stripped_exact = 0
    dharmic_divergences = 0
    anuk_mismatches = 0
    missing_records: dict[str, list[str]] = {
        "missing_devanagari": [],
        "missing_iast": [],
        "missing_padapatha": [],
        "missing_griffith": [],
        "missing_wilson": [],
        "missing_zurich_morph": [],
        "missing_dcs_morph": [],
        "missing_anukramani_chandas": [],
    }

    sorted_cids = sorted(
        stanzas.keys(),
        key=lambda cid: (stanzas[cid].mandala, stanzas[cid].sukta, stanzas[cid].mantra),
    )

    for cid in sorted_cids:
        st = stanzas[cid]
        m = st.mandala

        # Immutable originals (never overwritten; missing stays None)
        orig_dev = st.original_devanagari_eichler
        orig_iast = st.original_iast_zurich or st.original_iast_lubotsky or st.original_iast_vnh
        orig_pada = st.original_padapatha
        dharmic_alt = dharmic_verses.get(cid)

        # Cross-source Devanagari check (compare accent/digit-stripped forms without touching originals)
        if dharmic_alt:
            dharmic_matched += 1
            if orig_dev:
                n_eich = strip_vedic_accents_devanagari(orig_dev).replace(" ", "")
                n_dhar = strip_vedic_accents_devanagari(dharmic_alt).replace(" ", "")
                if n_eich == n_dhar:
                    dharmic_accent_stripped_exact += 1
                else:
                    dharmic_divergences += 1
                    issues.append(
                        (
                            "dharmic_data_rv",
                            cid,
                            "devanagari_text_variant",
                            "Accent/orthographic variant between VedaWeb Eichler and DharmicData.",
                        )
                    )
        else:
            issues.append(("dharmic_data_rv", cid, "missing_verse", "Not matched in DharmicData JSON."))

        # Cross-source Anukramaṇī check
        anuk = anukramani_map.get(cid)
        if anuk is not None:
            rishi = anuk.rishi or ([st.hymn_group_en] if st.hymn_group_en else [])
            devata = anuk.devata or ([st.hymn_addressee_en] if st.hymn_addressee_en else [])
            chandas = anuk.chandas
            anuk_src_id = "wsc2023_anukramani" if (anuk.rishi or anuk.devata or chandas) else "vedaweb_addressees"
        else:
            rishi = [st.hymn_group_en] if st.hymn_group_en else []
            devata = [st.hymn_addressee_en] if st.hymn_addressee_en else []
            chandas = None
            anuk_src_id = "vedaweb_addressees" if (rishi or devata) else None
            anuk_mismatches += 1
            issues.append(("wsc2023_anukramani", cid, "missing_anukramani", "Verse absent from WSC2023 index."))

        # Translations (VedaWeb + Wilson Public Domain)
        translations = list(st.translations)
        wilson_entry = wilson_res.translations_by_mantra.get(cid)
        if wilson_entry is not None:
            translations.append(wilson_entry)

        # Morphology (Zurich TEI + DCS CoNLL-U)
        dcs_tokens = dcs_res.tokens_by_mantra.get(cid, [])
        all_morph = list(st.zurich_tokens) + list(dcs_tokens)

        text_variants = build_mantra_text_variants(
            original_devanagari=orig_dev,
            original_iast=orig_iast,
            original_padapatha=orig_pada,
        )

        primary_prov = vedaweb_prov["zurich"] if st.original_iast_zurich else vedaweb_prov["eichler"]
        record = MantraRecord(
            canonical_id=cid,
            corpus_id="rigveda",
            recension="Śākala",
            mandala=st.mandala,
            sukta=st.sukta,
            mantra=st.mantra,
            texts=text_variants,
            anukramani=AnukramaniMetadata(
                rishi=rishi,
                devata=devata,
                chandas=chandas,
                provenance_id=anuk_src_id,
            ),
            morphology=all_morph,
            translations=translations,
            commentaries=st.commentaries,
            provenance=primary_prov,
        )
        records.append(record)

        iast_src_id = (
            vedaweb_prov["zurich"].source_id
            if st.original_iast_zurich
            else (
                vedaweb_prov["lubotsky"].source_id
                if st.original_iast_lubotsky
                else (vedaweb_prov["vnh"].source_id if st.original_iast_vnh else None)
            )
        )
        extra_meta[cid] = {
            "padded_id": st.padded_id,
            "dev_src_id": vedaweb_prov["eichler"].source_id if orig_dev else None,
            "iast_src_id": iast_src_id,
            "pada_src_id": vedaweb_prov["padapatha"].source_id if orig_pada else None,
            "dev_alt": dharmic_alt,
            "dev_alt_src_id": "dharmic_data_rv" if dharmic_alt else None,
            "iast_lubotsky": st.original_iast_lubotsky,
            "iast_vnh": st.original_iast_vnh,
            "strata_json": json.dumps(st.strata, ensure_ascii=False),
        }

        # Update detailed statistics
        ms = mandala_stats[m]
        ms["mantras"] += 1
        if orig_dev:
            ms["devanagari"] += 1
        else:
            missing_records["missing_devanagari"].append(cid)

        if orig_iast:
            ms["iast"] += 1
        else:
            missing_records["missing_iast"].append(cid)

        if orig_pada:
            ms["padapatha"] += 1
        else:
            missing_records["missing_padapatha"].append(cid)

        if any(t.translator == "Ralph T.H. Griffith" for t in translations):
            ms["griffith"] += 1
        else:
            missing_records["missing_griffith"].append(cid)

        if wilson_entry is not None:
            ms["wilson"] += 1
        else:
            missing_records["missing_wilson"].append(cid)

        if st.zurich_tokens:
            ms["zurich_morph"] += 1
        else:
            missing_records["missing_zurich_morph"].append(cid)

        if dcs_tokens:
            ms["dcs_morph"] += 1
        else:
            missing_records["missing_dcs_morph"].append(cid)

        if anuk and chandas:
            ms["anukramani"] += 1
        else:
            missing_records["missing_anukramani_chandas"].append(cid)

    # 3. Compile ingestion report metrics
    translator_counts = Counter(t.translator for r in records for t in r.translations)
    license_counts_by_source = {
        s.source_id: {"source_name": s.source_name, "license": s.license_name, "edition": s.edition}
        for s in all_sources
    }
    license_record_distribution = Counter(
        t.provenance.license_name for r in records for t in r.translations
    )

    total_mantras = len(records)
    report: dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "total_imported_mantras": total_mantras,
        "total_suktas": len(sukta_counts),
        "coverage_by_mandala": mandala_stats,
        "translation_coverage": {
            translator: {
                "count": cnt,
                "coverage_pct": round(100.0 * cnt / total_mantras, 2),
            }
            for translator, cnt in sorted(translator_counts.items(), key=lambda x: -x[1])
        },
        "morphology_coverage": {
            "zurich_mantras": sum(v["zurich_morph"] for v in mandala_stats.values()),
            "dcs_conllu_mantras": sum(v["dcs_morph"] for v in mandala_stats.values()),
            "dcs_total_tokens": dcs_res.total_tokens,
            "dcs_aligned_sentences": dcs_res.aligned_sentences,
            "dcs_unaligned_sentences": dcs_res.unaligned_sentences,
        },
        "metadata_coverage": {
            "rishi_nonempty": sum(1 for r in records if r.anukramani.rishi),
            "devata_nonempty": sum(1 for r in records if r.anukramani.devata),
            "chandas_nonempty": sum(1 for r in records if r.anukramani.chandas),
        },
        "source_alignment_statistics": {
            "vedaweb_total_mantras": total_mantras,
            "wsc2023_total_entries": len(anukramani_map),
            "wsc2023_unmatched_in_vedaweb": len(set(anukramani_map.keys()) - set(stanzas.keys())),
            "vedaweb_missing_in_wsc2023": anuk_mismatches,
            "dharmic_matched_mantras": dharmic_matched,
            "dharmic_exact_consonant_vowel_match_after_accent_strip": dharmic_accent_stripped_exact,
            "dharmic_orthographic_variants": dharmic_divergences,
            "wilson_exact_suktas": wilson_res.suktas_exact_count,
            "wilson_partial_suktas": wilson_res.suktas_partial_count,
            "wilson_aligned_mantras": len(wilson_res.translations_by_mantra),
        },
        "license_distribution": {
            "registered_sources": license_counts_by_source,
            "translation_rows_by_license": dict(license_record_distribution),
        },
        "missing_and_problematic_summary": {
            key: {"count": len(vals), "sample_ids": vals[:15]}
            for key, vals in missing_records.items()
        },
        "wilson_unparsed_or_partial_sample": wilson_res.suktas_unparsed_or_rejected[:25],
    }

    report_json_str = json.dumps(report, indent=2, ensure_ascii=False)

    # 4. Write SQLite database atomically
    store = SQLiteCorpusStore(sqlite_path)
    store.initialize_fresh()
    store.upsert_corpus(
        corpus_id="rigveda",
        name="Ṛgveda Saṃhitā",
        tradition="Vedic Śruti (Śākala recension)",
        recension="Śākala",
        description="10 Maṇḍalas, 1,028 Sūktas, 10,552 Mantras with multi-layer philological & traditional annotations.",
    )
    store.insert_sources(all_sources)
    store.write_corpus_batch(
        records=records,
        extra_metadata_by_id=extra_meta,
        issues=issues,
        report_json=report_json_str,
        created_at=report["generated_at_utc"],
    )

    # 5. Save JSON + Markdown reports
    (out_reports / "phase1_ingestion_report.json").write_text(report_json_str, encoding="utf-8")
    md_report = _render_markdown_report(report)
    (out_reports / "phase1_ingestion_report.md").write_text(md_report, encoding="utf-8")

    logger.info("Phase 1 ingestion complete. Report written to %s", out_reports)
    return report


def _render_markdown_report(report: dict[str, Any]) -> str:
    lines = [
        "# VedaQuery Phase 1 Corpus Ingestion Report",
        "",
        f"- **Generated (UTC):** {report['generated_at_utc']}",
        f"- **Total Imported Mantras:** {report['total_imported_mantras']:,}",
        f"- **Total Suktas:** {report['total_suktas']:,}",
        "",
        "## 1. Coverage by Mandala",
        "",
        "| Mandala | Mantras | Devanagari | IAST | Padapāṭha | Griffith | Wilson | Zurich Morph | DCS Morph | Anukramaṇī |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for m in range(1, 11):
        s = report["coverage_by_mandala"][m]
        lines.append(
            f"| {m} | {s['mantras']} | {s['devanagari']} | {s['iast']} | {s['padapatha']} | "
            f"{s['griffith']} | {s['wilson']} | {s['zurich_morph']} | {s['dcs_morph']} | {s['anukramani']} |"
        )

    lines.extend(["", "## 2. Translation Coverage", "", "| Translator | Mantras | Coverage |", "|---|---:|---:|"])
    for tr, info in report["translation_coverage"].items():
        lines.append(f"| {tr} | {info['count']:,} | {info['coverage_pct']}% |")

    mc = report["metadata_coverage"]
    lines.extend(
        [
            "",
            "## 3. Metadata & Morphology Coverage",
            f"- **Rishi populated:** {mc['rishi_nonempty']:,}",
            f"- **Devata populated:** {mc['devata_nonempty']:,}",
            f"- **Chandas populated:** {mc['chandas_nonempty']:,}",
            f"- **Zurich Morphology mantras:** {report['morphology_coverage']['zurich_mantras']:,}",
            f"- **DCS CoNLL-U mantras:** {report['morphology_coverage']['dcs_conllu_mantras']:,} "
            f"({report['morphology_coverage']['dcs_total_tokens']:,} tokens)",
            "",
            "## 4. Source Alignment Statistics",
        ]
    )
    for k, v in report["source_alignment_statistics"].items():
        lines.append(f"- **{k}:** {v:,}" if isinstance(v, int) else f"- **{k}:** {v}")

    lines.extend(["", "## 5. License Distribution", "", "| Source ID | Source Name | License |", "|---|---|---|"])
    for sid, meta in report["license_distribution"]["registered_sources"].items():
        lines.append(f"| `{sid}` | {meta['source_name']} | {meta['license']} |")

    lines.extend(["", "## 6. Missing or Problematic Records (Explicitly Preserved as Missing)", ""])
    for key, info in report["missing_and_problematic_summary"].items():
        lines.append(f"- **{key}:** {info['count']:,} (sample: {', '.join(info['sample_ids'][:8]) or 'None'})")

    return "\n".join(lines) + "\n"
