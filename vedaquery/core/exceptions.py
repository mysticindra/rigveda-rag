"""Domain-specific exceptions for VedaQuery."""


class VedaQueryError(Exception):
    """Base exception for all VedaQuery failures."""


class ConfigurationError(VedaQueryError):
    """Raised when configuration loading or validation fails."""


class InsufficientMemoryError(VedaQueryError):
    """Raised when system RAM or GPU VRAM is insufficient to safely load a model."""


class ProvenanceError(VedaQueryError):
    """Raised when required source attribution, edition, or license metadata is missing."""


class TextIntegrityError(VedaQueryError):
    """Raised if an operation attempts to mutate immutable original Sanskrit text."""


class ProviderUnavailableError(VedaQueryError):
    """Raised when an LLM or embedding provider cannot be reached or initialized."""

