"""Configuration loader and validation for VedaQuery."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field

from vedaquery.core.exceptions import ConfigurationError


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "default.yaml"


class PathsConfig(BaseModel):
    data_dir: str = "data"
    raw_dir: str = "data/raw"
    processed_dir: str = "data/processed"
    indices_dir: str = "data/indices"
    eval_dir: str = "data/eval"
    reports_dir: str = "reports"
    models_dir: str = "models"
    sqlite_db_path: str = "data/processed/vedaquery.db"
    kg_db_path: str = "data/processed/vedaquery_kg.db"

    def resolve(self, root: Path = PROJECT_ROOT) -> dict[str, Path]:
        return {
            name: (root / value).resolve()
            for name, value in self.model_dump().items()
        }


class HardwareConfig(BaseModel):
    device_preference: Literal["auto", "cuda", "cpu"] = "auto"
    min_free_ram_gb_for_model_load: float = 1.5
    min_free_vram_gb_for_gpu_load: float = 1.5
    interactive_embedding_device: Literal["auto", "cuda", "cpu"] = "cpu"
    interactive_reranker_device: Literal["auto", "cuda", "cpu"] = "cpu"


class OllamaProviderConfig(BaseModel):
    base_url: str = "http://localhost:11434"
    model_name: str = "qwen3:4b"
    alternative_models: list[str] = Field(default_factory=lambda: ["llama3.2:3b", "phi4-mini"])
    num_ctx: int = 6144
    temperature: float = 0.1
    max_tokens: int = 768
    timeout_seconds: int = 120
    keep_alive: str = "5m"


class HuggingFaceLocalProviderConfig(BaseModel):
    model_name: str = "Qwen/Qwen2-1.5B-Instruct"
    device: Literal["auto", "cuda", "cpu"] = "auto"
    max_new_tokens: int = 512
    temperature: float = 0.1
    local_files_only: bool = True


class LLMProvidersConfig(BaseModel):
    ollama: OllamaProviderConfig = Field(default_factory=OllamaProviderConfig)
    huggingface_local: HuggingFaceLocalProviderConfig = Field(
        default_factory=HuggingFaceLocalProviderConfig
    )


class LLMConfig(BaseModel):
    primary_provider: str = "ollama"
    fallback_provider: str = "huggingface_local"
    providers: LLMProvidersConfig = Field(default_factory=LLMProvidersConfig)


class EmbeddingCandidateConfig(BaseModel):
    name: str
    role: Literal["baseline", "candidate"] = "candidate"
    dimensions: int
    max_tokens: int
    approx_ram_gb: float
    approx_vram_gb: float


class EmbeddingsConfig(BaseModel):
    baseline_model: str = "intfloat/multilingual-e5-small"
    normalize_embeddings: bool = True
    batch_size: int = 32
    sequential_lab_candidates: list[EmbeddingCandidateConfig] = Field(default_factory=list)


class RerankerConfig(BaseModel):
    enabled: bool = True
    default_model: str = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
    lab_candidates: list[str] = Field(default_factory=list)
    top_n_candidates: int = 20
    final_top_k: int = 5


class RetrievalConfig(BaseModel):
    default_mode: Literal["semantic", "bm25", "hybrid", "hybrid_rerank"] = "hybrid_rerank"
    rrf_k: int = 60
    semantic_weight: float = 0.5
    bm25_weight: float = 0.5
    abstention_min_rerank_score: float = 0.15
    abstention_min_rrf_score: float = 0.012


class SanskritConfig(BaseModel):
    preserve_original_accents: bool = True
    generate_search_normalized: bool = True
    generate_ascii_folded: bool = True


class ResearchModeConfig(BaseModel):
    enabled: bool = True
    show_original_sanskrit: bool = True
    show_padapatha: bool = True
    show_transliteration: bool = True
    show_morphology: bool = True
    show_griffith: bool = True
    show_wilson: bool = True
    show_anukramani: bool = True
    isolate_ai_interpretation: bool = True


class EvaluationConfig(BaseModel):
    dimensions: list[str] = Field(
        default_factory=lambda: [
            "citation_existence",
            "citation_correctness",
            "answer_faithfulness",
            "factual_correctness",
        ]
    )
    top_k_grid: list[int] = Field(default_factory=lambda: [3, 5, 10, 20])
    chunking_strategies: list[str] = Field(
        default_factory=lambda: [
            "mantra_atomic",
            "mantra_multi_view",
            "sukta_sliding_window",
            "pada_granular",
        ]
    )


class ProjectMetaConfig(BaseModel):
    name: str = "VedaQuery"
    version: str = "0.1.0"
    default_corpus: str = "rigveda"


class ChunkingConfig(BaseModel):
    strategies: list[Literal["mantra_atomic", "pada_granular", "sukta_context"]] = Field(
        default_factory=lambda: ["mantra_atomic", "pada_granular", "sukta_context"]
    )
    sukta_window_size: int = 3
    sukta_window_stride: int = 2
    max_dense_translation_chars: int = 800


class IndexingConfig(BaseModel):
    batch_size: int = 32
    device_preference: Literal["auto", "cuda", "cpu"] = "auto"
    normalize_embeddings: bool = True
    sequential_unload: bool = True
    local_files_only: bool = True
    allow_download: bool = False


class KGConfig(BaseModel):
    db_path: str = "data/processed/vedaquery_kg.db"
    include_dcs_lemmas: bool = True
    strict_metadata_only: bool = True
    allow_inferred_relations: bool = False


class VedaQueryConfig(BaseModel):
    project: ProjectMetaConfig = Field(default_factory=ProjectMetaConfig)
    paths: PathsConfig = Field(default_factory=PathsConfig)
    hardware: HardwareConfig = Field(default_factory=HardwareConfig)
    llm: LLMConfig = Field(default_factory=LLMConfig)
    embeddings: EmbeddingsConfig = Field(default_factory=EmbeddingsConfig)
    reranker: RerankerConfig = Field(default_factory=RerankerConfig)
    retrieval: RetrievalConfig = Field(default_factory=RetrievalConfig)
    sanskrit: SanskritConfig = Field(default_factory=SanskritConfig)
    research_mode: ResearchModeConfig = Field(default_factory=ResearchModeConfig)
    evaluation: EvaluationConfig = Field(default_factory=EvaluationConfig)
    chunking: ChunkingConfig = Field(default_factory=ChunkingConfig)
    indexing: IndexingConfig = Field(default_factory=IndexingConfig)
    kg: KGConfig = Field(default_factory=KGConfig)


def load_config(config_path: Path | str | None = None) -> VedaQueryConfig:
    """Load and validate VedaQuery YAML configuration."""
    path = Path(config_path) if config_path is not None else DEFAULT_CONFIG_PATH
    if not path.exists():
        raise ConfigurationError(f"Configuration file not found: {path}")
    try:
        raw_data: Any = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        return VedaQueryConfig.model_validate(raw_data)
    except Exception as exc:
        raise ConfigurationError(f"Invalid configuration in {path}: {exc}") from exc

