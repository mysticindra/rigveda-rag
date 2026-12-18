"""Research Mode assembly separating immutable Sanskrit texts, translations, and AI notes."""

from __future__ import annotations

from vedaquery.core.schema import MantraRecord, ResearchView, TranslationEntry
from vedaquery.rag.schema import SourcePassageCitation
from vedaquery.sanskrit.normalizer import transliterate_sanskrit


def partition_comparative_translations(
    translations: list[TranslationEntry],
) -> tuple[TranslationEntry | None, TranslationEntry | None, list[TranslationEntry]]:
    """Separate Griffith, Wilson, and additional translations without ever merging translators."""
    griffith: TranslationEntry | None = None
    wilson: TranslationEntry | None = None
    additional: list[TranslationEntry] = []

    for tr in translations:
        name_l = tr.translator.lower()
        if "griffith" in name_l and griffith is None:
            griffith = tr
        elif "wilson" in name_l and wilson is None:
            wilson = tr
        else:
            additional.append(tr)

    return griffith, wilson, additional


def collect_record_licenses(record: MantraRecord) -> list[str]:
    """Collect deduplicated licenses across the primary record, translations, and commentaries."""
    licenses: list[str] = []
    seen: set[str] = set()

    def _add(val: str | None) -> None:
        if val and val not in seen:
            seen.add(val)
            licenses.append(val)

    _add(record.provenance.license_name)
    for tr in record.translations:
        _add(tr.provenance.license_name)
    for cm in record.commentaries:
        _add(cm.provenance.license_name)
    return licenses


def build_research_view(
    record: MantraRecord,
    *,
    ai_interpretation: str | None = None,
    ai_model_used: str | None = None,
    ai_citations_verified: list[str] | None = None,
    abstained: bool = False,
    abstention_reason: str | None = None,
) -> ResearchView:
    """Build a ResearchView directly from an immutable SQLite MantraRecord."""
    tv = record.texts
    griffith, wilson, additional = partition_comparative_translations(record.translations)

    transliterations: dict[str, str] = {}
    if tv.original_iast:
        transliterations["iso15919_original"] = tv.original_iast
    if tv.search_normalized_iast:
        transliterations["iast_unaccented"] = tv.search_normalized_iast
    if tv.ascii_folded:
        transliterations["ascii_folded"] = tv.ascii_folded
    if tv.slp1_transliteration:
        transliterations["slp1"] = tv.slp1_transliteration
    elif tv.search_normalized_devanagari:
        try:
            transliterations["slp1"] = transliterate_sanskrit(
                tv.search_normalized_devanagari, "devanagari", "slp1", strip_accents_first=False
            )
        except Exception:
            pass

    return ResearchView(
        canonical_id=record.canonical_id,
        original_sanskrit_devanagari=tv.original_devanagari,
        original_sanskrit_iast=tv.original_iast,
        padapatha=tv.original_padapatha,
        transliterations=transliterations,
        morphology_tokens=list(record.morphology),
        griffith_translation=griffith,
        wilson_translation=wilson,
        additional_translations=additional,
        commentaries=list(record.commentaries),
        anukramani=record.anukramani,
        primary_provenance=record.provenance,
        ai_interpretation=ai_interpretation,
        ai_model_used=ai_model_used,
        ai_citations_verified=list(ai_citations_verified or []),
        abstained=abstained,
        abstention_reason=abstention_reason,
    )


def build_source_passage_citation(
    record: MantraRecord,
    *,
    rerank_score: float | None = None,
    retrieval_score: float | None = None,
    cited_by_llm: bool = False,
) -> SourcePassageCitation:
    """Build an attributed source citation with comparative translations kept cleanly separated."""
    return SourcePassageCitation(
        canonical_id=record.canonical_id,
        mandala=record.mandala,
        sukta=record.sukta,
        mantra=record.mantra,
        original_devanagari=record.texts.original_devanagari,
        original_iast=record.texts.original_iast,
        padapatha=record.texts.original_padapatha,
        anukramani=record.anukramani,
        translations=list(record.translations),
        commentaries=list(record.commentaries),
        primary_provenance=record.provenance,
        source_licenses=collect_record_licenses(record),
        rerank_score=rerank_score,
        retrieval_score=retrieval_score,
        cited_by_llm=cited_by_llm,
        verified_against_db=True,
        grounded_in_retrieved=True,
    )

