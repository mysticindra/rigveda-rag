"""Sanskrit-aware BM25 lexical indexing with persistence and query variant expansion."""

from __future__ import annotations

import pickle
from pathlib import Path
import re

import numpy as np
from rank_bm25 import BM25Okapi

from vedaquery.core.exceptions import VedaQueryError
from vedaquery.indexing.schema import CorpusChunk
from vedaquery.sanskrit.normalizer import normalize_query_variants

# Split only on whitespace and punctuation so Devanagari combining matras/virama stay attached
_TOKEN_SPLIT_RE = re.compile(r"[\s।॥|,.;:!?\"'()\[\]{}<>/\\–—\-]+")
# Retain combining diacritics and Devanagari combining vowel signs/virama; strip Vedic svaras
_DEV_COMBINING_RE = re.compile(r"[\u0951-\u0954\u1CD0-\u1CFF]")


def tokenize_for_bm25(text: str) -> list[str]:
    """Tokenize mixed Devanagari, IAST, ASCII-folded Sanskrit, and English for BM25."""
    if not text:
        return []
    cleaned = _DEV_COMBINING_RE.sub("", text).lower()
    raw_tokens = _TOKEN_SPLIT_RE.split(cleaned)
    return [tok for tok in raw_tokens if tok and len(tok) >= 1]


def expand_query_tokens_for_bm25(query: str) -> list[str]:
    """Expand a query into raw, Devanagari-stripped, IAST, and ASCII-folded tokens."""
    variants = normalize_query_variants(query)
    parts = [
        variants.get("raw", ""),
        variants.get("devanagari", ""),
        variants.get("iast", ""),
        variants.get("ascii", ""),
    ]
    seen: set[str] = set()
    tokens: list[str] = []
    for part in parts:
        for tok in tokenize_for_bm25(part):
            if tok not in seen:
                seen.add(tok)
                tokens.append(tok)
    return tokens


class BM25Index:
    """Persisted BM25Okapi lexical index aligned with `faiss_id` `0..N-1`."""

    def __init__(
        self,
        bm25: BM25Okapi,
        chunk_ids: list[str],
        strategy: str,
    ) -> None:
        self.bm25 = bm25
        self.chunk_ids = chunk_ids
        self.strategy = strategy

    @property
    def doc_count(self) -> int:
        return len(self.chunk_ids)

    @classmethod
    def build(cls, chunks: list[CorpusChunk], strategy: str) -> "BM25Index":
        if not chunks:
            raise VedaQueryError("Cannot build BM25 index from empty chunk list.")
        chunk_ids = [ch.chunk_id for ch in chunks]
        if len(chunk_ids) != len(set(chunk_ids)):
            raise VedaQueryError("Duplicate chunk_ids passed to BM25Index.build.")
        tokenized_docs = [tokenize_for_bm25(ch.lexical_text) for ch in chunks]
        bm25 = BM25Okapi(tokenized_docs)
        return cls(bm25=bm25, chunk_ids=chunk_ids, strategy=strategy)

    def save(self, path: Path | str) -> Path:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": 1,
            "strategy": self.strategy,
            "chunk_ids": self.chunk_ids,
            "bm25": self.bm25,
        }
        with out_path.open("wb") as f:
            pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)
        return out_path

    @classmethod
    def load(cls, path: Path | str) -> "BM25Index":
        in_path = Path(path)
        if not in_path.exists():
            raise FileNotFoundError(f"BM25 index file not found: {in_path}")
        with in_path.open("rb") as f:
            payload = pickle.load(f)
        return cls(
            bm25=payload["bm25"],
            chunk_ids=payload["chunk_ids"],
            strategy=payload["strategy"],
        )

    def search(
        self,
        query: str,
        top_k: int = 20,
        allowed_faiss_ids: set[int] | None = None,
    ) -> list[tuple[int, float]]:
        """Return `(faiss_id, bm25_score)` sorted descending; filters positive matches."""
        if top_k <= 0 or not query.strip():
            return []
        tokens = expand_query_tokens_for_bm25(query)
        if not tokens:
            return []

        scores = np.asarray(self.bm25.get_scores(tokens), dtype=np.float64)
        if allowed_faiss_ids is not None:
            if not allowed_faiss_ids:
                return []
            mask = np.zeros(len(scores), dtype=bool)
            valid_ids = [i for i in allowed_faiss_ids if 0 <= i < len(scores)]
            if not valid_ids:
                return []
            mask[valid_ids] = True
            scores = np.where(mask, scores, -1.0)

        positive_idx = np.flatnonzero(scores > 0.0)
        if len(positive_idx) == 0:
            return []

        if len(positive_idx) > top_k:
            part_idx = positive_idx[np.argpartition(scores[positive_idx], -top_k)[-top_k:]]
            ranked_idx = part_idx[np.argsort(scores[part_idx])[::-1]]
        else:
            ranked_idx = positive_idx[np.argsort(scores[positive_idx])[::-1]]

        return [(int(idx), float(scores[idx])) for idx in ranked_idx]
