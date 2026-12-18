"""CLI entrypoint to run Phase 1 Rigveda corpus ingestion and generate reports."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from vedaquery.ingestion.pipeline import run_rigveda_ingestion


def main() -> int:
    report = run_rigveda_ingestion()
    print(json.dumps({
        "total_imported_mantras": report["total_imported_mantras"],
        "total_suktas": report["total_suktas"],
        "translation_coverage": report["translation_coverage"],
        "morphology_coverage": report["morphology_coverage"],
        "metadata_coverage": report["metadata_coverage"],
        "source_alignment_statistics": report["source_alignment_statistics"],
    }, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

