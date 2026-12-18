"""CLI runner for Phase 2: chunking, baseline embeddings, FAISS+BM25, KG, and benchmarks."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import vedaquery  # noqa: F401 - initializes Windows OpenMP/faiss guard before torch
from vedaquery.indexing.pipeline import run_phase2_pipeline


def main() -> int:
    report = run_phase2_pipeline()
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

