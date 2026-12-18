"""Canonical immutable schemas for texts, provenance, morphology, and Research Mode."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class ProvenanceRecord(BaseModel):
    """Explicit attribution, edition, and licensing metadata for every imported artifact."""

    model_config = ConfigDict(frozen=True)

    source_id: str
    source_name: str
    edition: str
    translator_or_editor: str | None = None
    license_name: str
    license_url: str | None = None
    attribution_text: str
    source_url: str | None = None
    notes: str | None = None


class MantraTextVariants(BaseModel):
    """Immutable original Vedic texts paired with separate search-normalized strings.

    Original Sanskrit fields (`original_devanagari`, `original_iast`, `original_padapatha`)
    are frozen and must NEVER be mutated or stripped of Vedic pitch accents or diacritics.
    """

    model_config = ConfigDict(frozen=True)

    original_devanagari: str | None = None
    original_iast: str | None = None
    original_padapatha: str | None = None
    slp1_transliteration: str | None = None

    # Separate normalized representations derived exclusively for search/BM25/embeddings
    search_normalized_devanagari: str | None = None
    search_normalized_iast: str | None = None
    ascii_folded: str | None = None


class MorphToken(BaseModel):
    """Token-level morphological and lexical annotation (e.g., from DCS CoNLL-U or UZH)."""

    model_config = ConfigDict(frozen=True)

    position: int
    surface_form: str
    padapatha_form: str | None = None
    lemma: str | None = None
    upos: str | None = None
    xpos: str | None = None
    features: dict[str, str] = Field(default_factory=dict)
    provenance_id: str


class TranslationEntry(BaseModel):
    """Attributed translation entry distinguishing translator, language, and tradition."""

    model_config = ConfigDict(frozen=True)

    translator: str
    language: str
    tradition: str
    text: str
    alignment_confidence: Literal["exact", "verified_range", "partial", "unverified"] = "exact"
    provenance: ProvenanceRecord


class CommentaryEntry(BaseModel):
    """Attributed philological note or traditional commentary excerpt."""

    model_config = ConfigDict(frozen=True)

    author: str
    language: str
    text: str
    provenance: ProvenanceRecord


class AnukramaniMetadata(BaseModel):
    """Traditional Sarvānukramaṇī metadata for a Vedic mantra or hymn."""

    model_config = ConfigDict(frozen=True)

    rishi: list[str] = Field(default_factory=list)
    devata: list[str] = Field(default_factory=list)
    chandas: str | None = None
    provenance_id: str | None = None


class MantraRecord(BaseModel):
    """Canonical extensible Vedic text unit supporting Rigveda and future Vedic corpora."""

    model_config = ConfigDict(frozen=True)

    canonical_id: str  # e.g., "RV 1.1.1"
    corpus_id: Literal[
        "rigveda",
        "samaveda",
        "yajurveda",
        "atharvaveda",
        "brahmana",
        "aranyaka",
        "upanishad",
        "custom",
    ] = "rigveda"
    recension: str = "Śākala"
    mandala: int
    sukta: int
    mantra: int
    texts: MantraTextVariants
    anukramani: AnukramaniMetadata = Field(default_factory=AnukramaniMetadata)
    morphology: list[MorphToken] = Field(default_factory=list)
    translations: list[TranslationEntry] = Field(default_factory=list)
    commentaries: list[CommentaryEntry] = Field(default_factory=list)
    provenance: ProvenanceRecord


class ResearchView(BaseModel):
    """Structured Research Mode payload strictly isolating primary texts from AI synthesis."""

    canonical_id: str
    original_sanskrit_devanagari: str | None = None
    original_sanskrit_iast: str | None = None
    padapatha: str | None = None
    transliterations: dict[str, str] = Field(default_factory=dict)
    morphology_tokens: list[MorphToken] = Field(default_factory=list)
    griffith_translation: TranslationEntry | None = None
    wilson_translation: TranslationEntry | None = None
    additional_translations: list[TranslationEntry] = Field(default_factory=list)
    commentaries: list[CommentaryEntry] = Field(default_factory=list)
    anukramani: AnukramaniMetadata = Field(default_factory=AnukramaniMetadata)
    primary_provenance: ProvenanceRecord
    ai_interpretation: str | None = None
    ai_model_used: str | None = None
    ai_citations_verified: list[str] = Field(default_factory=list)
    abstained: bool = False
    abstention_reason: str | None = None

