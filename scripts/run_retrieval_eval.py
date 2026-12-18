"""Execute Stage-2.5 Retrieval Evaluation and generate detailed MD & JSON reports."""

from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from vedaquery.core.config import load_config
from vedaquery.evaluation.retrieval_runner import run_retrieval_evaluation
from vedaquery.evaluation.retrieval_schema import RetrievalEvaluationReport


def _fmt(val: float | None, digits: int = 4) -> str:
    if val is None:
        return "—"
    return f"{val:.{digits}f}"


def render_markdown_report(report: RetrievalEvaluationReport) -> str:
    lines: list[str] = []
    lines.append("# VedaQuery — Rigveda Retrieval Evaluation Report (Pre-Phase 3)\n")
    lines.append(f"- **Generated (UTC)**: `{report.generated_at_utc}`")
    lines.append(f"- **Dataset**: `{report.dataset_name}` (`v{report.dataset_version}`)")
    lines.append(
        f"- **Queries**: `{report.total_queries}` total "
        f"(`{report.answerable_queries}` answerable + `{report.insufficient_evidence_queries}` insufficient-evidence)"
    )
    lines.append(f"- **Embedding Model**: `{report.embedding_model}` (no alternative models downloaded)")
    lines.append(
        f"- **Hybrid RRF Config**: `rrf_k={report.rrf_k}`, "
        f"`semantic_weight={report.semantic_weight}`, `bm25_weight={report.bm25_weight}`, "
        f"`candidate_k={report.candidate_k}`, `top_k={report.top_k_evaluated}`"
    )
    lines.append(f"- **Contains CC BY-NC-SA 4.0 Content**: `{report.contains_nc_sa_content}`")
    lines.append(
        f"- **Original Corpus & Index Artifacts Unchanged (SHA-256 Verified)**: "
        f"`{report.integrity_check.all_artifacts_unchanged}`\n"
    )

    lines.append("> [!NOTE]\n> " + report.redistribution_notice + "\n")

    # 1. Overall Matrix
    lines.append("## 1. Overall Retrieval Performance Matrix (Answerable Queries Only, n=56)\n")
    lines.append(
        "| Strategy | Mode | Recall@5 | Recall@10 | MRR | nDCG@5 | nDCG@10 | Hit@10 | Mean Latency (ms) | P95 Latency (ms) | Prov Preserved |"
    )
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for s in report.summaries:
        o = s.overall
        lines.append(
            f"| `{s.strategy}` | `{s.mode}` | {_fmt(o.mean_recall_at_5)} | {_fmt(o.mean_recall_at_10)} | "
            f"{_fmt(o.mrr)} | {_fmt(o.mean_ndcg_at_5)} | {_fmt(o.mean_ndcg_at_10)} | "
            f"{_fmt(o.hit_rate_at_10)} | {o.mean_latency_ms:.2f} | {o.p95_latency_ms:.2f} | "
            f"{s.provenance_preserved_rate * 100:.1f}% |"
        )
    lines.append("")

    # 2. Dev vs Held-Out Test Split
    lines.append("## 2. Development vs. Held-Out Test Split Breakdown (n=28 Answerable per Split)\n")
    lines.append("| Strategy | Mode | Split | R@5 | R@10 | MRR | nDCG@5 | nDCG@10 |")
    lines.append("|---|---|---|---:|---:|---:|---:|---:|")
    for s in report.summaries:
        for split_name in ("dev", "test"):
            m = s.by_split.get(split_name)
            if not m:
                continue
            lines.append(
                f"| `{s.strategy}` | `{s.mode}` | `{split_name}` | "
                f"{_fmt(m.mean_recall_at_5)} | {_fmt(m.mean_recall_at_10)} | "
                f"{_fmt(m.mrr)} | {_fmt(m.mean_ndcg_at_5)} | {_fmt(m.mean_ndcg_at_10)} |"
            )
    lines.append("")

    # 3. Breakdown by Query Language
    lines.append("## 3. Breakdown by Query Language (Answerable Queries)\n")
    for s in report.summaries:
        lines.append(f"### `{s.strategy}` — `{s.mode}`\n")
        lines.append("| Language | n | Recall@5 | Recall@10 | MRR | nDCG@5 | nDCG@10 | Mean ms |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
        for lang in ("english", "devanagari", "iast", "sanskrit_oriented"):
            m = s.by_language.get(lang)
            if not m:
                continue
            lines.append(
                f"| `{lang}` | {m.query_count} | {_fmt(m.mean_recall_at_5)} | {_fmt(m.mean_recall_at_10)} | "
                f"{_fmt(m.mrr)} | {_fmt(m.mean_ndcg_at_5)} | {_fmt(m.mean_ndcg_at_10)} | {m.mean_latency_ms:.2f} |"
            )
        lines.append("")

    # 4. Breakdown by Query Category
    lines.append("## 4. Breakdown by Query Category (Answerable Queries)\n")
    for s in report.summaries:
        lines.append(f"### `{s.strategy}` — `{s.mode}`\n")
        lines.append("| Category | n | Recall@5 | Recall@10 | MRR | nDCG@5 | nDCG@10 |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|")
        for cat in ("factual", "deity", "rishi", "chandas", "specific_mantra", "multi_mantra"):
            m = s.by_category.get(cat)
            if not m:
                continue
            lines.append(
                f"| `{cat}` | {m.query_count} | {_fmt(m.mean_recall_at_5)} | {_fmt(m.mean_recall_at_10)} | "
                f"{_fmt(m.mrr)} | {_fmt(m.mean_ndcg_at_5)} | {_fmt(m.mean_ndcg_at_10)} |"
            )
        lines.append("")

    # 5. Insufficient-Evidence Score Distributions
    lines.append("## 5. Insufficient-Evidence Score Distributions (Abstention Calibration, n=8)\n")
    lines.append(
        "*(Evaluated separately from answerable Recall/MRR/nDCG so non-Rigveda abstain queries do not distort ranking metrics.)*\n"
    )
    lines.append(
        "| Strategy | Mode | Mean Top-1 | Median Top-1 | Max Top-1 | Min Top-1 | Mean Top-1 Sem | Max Top-1 Sem | Threshold | Above Threshold |"
    )
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for s in report.summaries:
        st = s.insufficient_evidence_stats
        lines.append(
            f"| `{s.strategy}` | `{s.mode}` | {st.mean_top1_score:.5f} | {st.median_top1_score:.5f} | "
            f"{st.max_top1_score:.5f} | {st.min_top1_score:.5f} | "
            f"{_fmt(st.mean_top1_semantic_score, 4)} | {_fmt(st.max_top1_semantic_score, 4)} | "
            f"{_fmt(st.abstention_threshold_used, 4)} | {st.above_abstention_threshold_count}/{st.query_count} |"
        )
    lines.append("")

    # 6. Concrete Observed Failures
    lines.append("## 6. Representative Retrieval Failures & Diagnostic Causes\n")
    for idx, f in enumerate(report.failure_examples, start=1):
        lines.append(
            f"### {idx}. `{f.query_id}` (`{f.split}` | `{f.language}` | `{f.category}` | `{f.strategy}/{f.mode}`)\n"
        )
        lines.append(f"- **Query**: {f.query}")
        lines.append(f"- **Expected**: `{f.expected_references}`")
        lines.append(f"- **Top-5 Retrieved**: `{f.top_retrieved_references}` (top1 score=`{f.top1_score:.5f}`)")
        lines.append(
            f"- **Metrics**: `Recall@10={_fmt(f.recall_at_10)}`, `MRR={_fmt(f.reciprocal_rank)}`, "
            f"`FailureType={f.failure_type}`"
        )
        lines.append(f"- **Likely Cause**: {f.likely_cause}\n")

    # 7. Attribution & Artifact Integrity
    lines.append("## 7. Source Attribution, Edition & Licensing Metadata\n")
    lines.append("| Source ID | Source Name | Edition | License | Attribution |")
    lines.append("|---|---|---|---|---|")
    for sid, info in report.sources_catalog.items():
        lines.append(
            f"| `{sid}` | {info['source_name']} | {info['edition']} | {info['license_name']} | "
            f"{info['attribution_text']} |"
        )
    lines.append("\n### Artifact Integrity (SHA-256 Verified Before vs. After)\n")
    lines.append("| Artifact | SHA-256 (Before == After) |")
    lines.append("|---|---|")
    for art, sha in report.integrity_check.checksums_after.items():
        lines.append(f"| `{art}` | `{sha}` |")
    lines.append("")

    # 8. Limitations & Recommendations
    lines.append("## 8. Limitations\n")
    for lim in report.limitations:
        lines.append(f"- {lim}")
    lines.append("\n## 9. Recommendations for Phase 3\n")
    for rec in report.recommendations:
        lines.append(f"- {rec}")
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    cfg = load_config()
    resolved = cfg.paths.resolve(ROOT_DIR)
    reports_dir = resolved["reports_dir"]
    reports_dir.mkdir(parents=True, exist_ok=True)

    report, _ = run_retrieval_evaluation(root_dir=ROOT_DIR)

    json_path = reports_dir / "retrieval_eval_report.json"
    md_path = reports_dir / "retrieval_eval_report.md"

    json_path.write_text(
        json.dumps(report.model_dump(mode="json"), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    md_path.write_text(render_markdown_report(report), encoding="utf-8")
    print(f"Wrote {json_path} and {md_path}")
    print(f"Artifacts unchanged: {report.integrity_check.all_artifacts_unchanged}")


if __name__ == "__main__":
    main()

