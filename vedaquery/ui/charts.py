"""Plotly visualization builders for Knowledge Graph Explorer & RAG Evaluation Lab."""

from __future__ import annotations

from typing import Any

import networkx as nx
import plotly.graph_objects as go

_NODE_COLORS: dict[str, str] = {
    "Corpus": "#1A1815",
    "Mandala": "#5E4675",
    "Sukta": "#2A5C8A",
    "Mantra": "#9E3B1E",
    "Rishi": "#B37D22",
    "Devata": "#1E6B42",
    "Chandas": "#822727",
    "Lemma": "#6E665E",
}

_LAYOUT_BG = "#FAF7F2"
_PLOT_BG = "#FFFFFF"
_GRID_COLOR = "#EAE3D6"
_FONT_FAMILY = "Plus Jakarta Sans, -apple-system, sans-serif"
_SERIF_FAMILY = "Crimson Pro, Georgia, serif"


def build_kg_plotly_figure(subgraph: dict[str, Any]) -> go.Figure:
    """Build an interactive Plotly graph over strictly verified KG nodes and edges."""
    nodes = subgraph.get("nodes", [])
    edges = subgraph.get("edges", [])
    if not nodes:
        fig = go.Figure()
        fig.update_layout(
            title="No Knowledge Graph nodes match selection",
            paper_bgcolor=_LAYOUT_BG,
            plot_bgcolor=_PLOT_BG,
            height=420,
            font=dict(family=_FONT_FAMILY, color="#1A1815"),
        )
        return fig

    graph = nx.DiGraph()
    for n in nodes:
        graph.add_node(n["node_id"], **n)
    for e in edges:
        graph.add_edge(e["src_id"], e["dst_id"], **e)

    # Deterministic spring layout centered tightly around the focal entity
    pos = nx.spring_layout(graph, seed=42, k=1.35 / max(1, len(nodes) ** 0.35), iterations=80)

    edge_x: list[float | None] = []
    edge_y: list[float | None] = []
    edge_mid_x: list[float] = []
    edge_mid_y: list[float] = []
    edge_hover: list[str] = []

    for e in edges:
        x0, y0 = pos[e["src_id"]]
        x1, y1 = pos[e["dst_id"]]
        edge_x.extend([x0, x1, None])
        edge_y.extend([y0, y1, None])
        edge_mid_x.append((x0 + x1) / 2.0)
        edge_mid_y.append((y0 + y1) / 2.0)
        edge_hover.append(
            f"<b>{e['rel_type']}</b><br>"
            f"Source: {e['src_id']} &rarr; {e['dst_id']}<br>"
            f"Provenance: {e['provenance_id']} ({e['license_name']})"
        )

    traces: list[Any] = [
        go.Scatter(
            x=edge_x,
            y=edge_y,
            line=dict(width=1.2, color="#B8AEA0"),
            hoverinfo="none",
            mode="lines",
            showlegend=False,
        ),
        go.Scatter(
            x=edge_mid_x,
            y=edge_mid_y,
            mode="markers",
            marker=dict(size=5, color="#948777", opacity=0.5),
            hovertext=edge_hover,
            hoverinfo="text",
            showlegend=False,
        ),
    ]

    nodes_by_type: dict[str, list[dict[str, Any]]] = {}
    for n in nodes:
        nodes_by_type.setdefault(n["node_type"], []).append(n)

    for ntype, group in sorted(nodes_by_type.items()):
        xs = [pos[n["node_id"]][0] for n in group]
        ys = [pos[n["node_id"]][1] for n in group]
        sizes = [24 if n.get("is_center") else 14 for n in group]
        labels = [n["label"] if (n.get("is_center") or len(nodes) <= 28) else "" for n in group]
        hovers = [
            f"<b>{n['label']}</b> ({n['node_type']})<br>"
            f"ID: {n['node_id']}<br>"
            f"Provenance: {n['provenance_id']} ({n['license_name']})"
            for n in group
        ]
        traces.append(
            go.Scatter(
                x=xs,
                y=ys,
                mode="markers+text",
                name=ntype,
                text=labels,
                textposition="top center",
                textfont=dict(size=10, family=_FONT_FAMILY, color="#1A1815"),
                hovertext=hovers,
                hoverinfo="text",
                marker=dict(
                    size=sizes,
                    color=_NODE_COLORS.get(ntype, "#5C554E"),
                    line=dict(
                        width=[2.5 if n.get("is_center") else 1 for n in group],
                        color="#1A1815",
                    ),
                ),
            )
        )

    center = subgraph.get("center") or {}
    title_label = f"Verified Subgraph: {center.get('label', '')} ({center.get('node_type', '')})"
    fig = go.Figure(data=traces)
    fig.update_layout(
        title=dict(
            text=title_label,
            font=dict(family=_SERIF_FAMILY, size=16, color="#1A1815"),
        ),
        paper_bgcolor=_LAYOUT_BG,
        plot_bgcolor=_PLOT_BG,
        height=500,
        margin=dict(l=16, r=16, t=48, b=16),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
            font=dict(family=_FONT_FAMILY, size=11, color="#1A1815"),
        ),
        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
    )
    return fig


def build_stage25_comparison_chart(
    retrieval_report: dict[str, Any], split_key: str = "test", metric: str = "mean_recall_at_5"
) -> go.Figure:
    """Compare Semantic, BM25, and Hybrid RRF across Phase 2 / Stage 2.5 chunk strategies."""
    summaries = retrieval_report.get("summaries", [])
    strategies = ["mantra_atomic", "pada_granular", "sukta_context"]
    modes = ["semantic", "bm25", "hybrid"]
    mode_labels = {"semantic": "FAISS Semantic", "bm25": "BM25 Lexical", "hybrid": "Hybrid RRF"}
    colors = {"semantic": "#5E4675", "bm25": "#B37D22", "hybrid": "#9E3B1E"}

    lookup = {(s["strategy"], s["mode"]): s["by_split"][split_key][metric] for s in summaries}
    fig = go.Figure()
    for mode in modes:
        vals = [lookup.get((strat, mode), 0.0) for strat in strategies]
        fig.add_trace(
            go.Bar(
                name=mode_labels[mode],
                x=strategies,
                y=vals,
                text=[f"{v:.3f}" for v in vals],
                textposition="outside",
                marker_color=colors[mode],
            )
        )

    fig.update_layout(
        title=dict(
            text=f"Stage 2.5 Retrieval Benchmark ({split_key.title()} Split · {metric})",
            font=dict(family=_SERIF_FAMILY, size=15, color="#1A1815"),
        ),
        barmode="group",
        paper_bgcolor=_LAYOUT_BG,
        plot_bgcolor=_PLOT_BG,
        font=dict(family=_FONT_FAMILY, size=11, color="#1A1815"),
        yaxis=dict(range=[0, 1.08], gridcolor=_GRID_COLOR),
        height=390,
        margin=dict(l=24, r=24, t=48, b=32),
        legend=dict(orientation="h", y=1.12),
    )
    return fig


def build_phase35_model_comparison_chart(
    phase35_report: dict[str, Any], split_key: str = "test"
) -> go.Figure:
    """Compare Qwen2-1.5B-Instruct vs Qwen3-4B (4-bit NF4) on Phase 3.5 metrics."""
    models = phase35_report.get("models", {})
    m_a = "Qwen/Qwen2-1.5B-Instruct"
    m_b = "unsloth/Qwen3-4B-Instruct-2507-bnb-4bit"

    metrics_spec = [
        ("Retrieval Recall@5", lambda s: s["retrieval"]["recall_at_5"]),
        ("Abstention Acc", lambda s: s["abstention"]["overall_accuracy"]),
        ("1st-Pass Citation", lambda s: s["generation_4d"]["first_pass_citation_presence_rate"]),
        ("Citation Existence", lambda s: s["generation_4d"]["mean_citation_existence_rate"]),
        ("Grounded-in-Retrieved", lambda s: s["generation_4d"]["mean_grounded_in_retrieved_rate"]),
        ("Anukramaṇī Consistency", lambda s: s["generation_4d"]["relationship_consistent_rate"]),
        ("Ref/Topic Alignment*", lambda s: s["generation_4d"]["mean_factual_score"]),
        ("Grounding Overlap*", lambda s: s["generation_4d"]["mean_faithfulness_score"]),
    ]
    labels = [m[0] for m in metrics_spec]
    split_a = models[m_a]["splits"][split_key]
    split_b = models[m_b]["splits"][split_key]

    vals_a = [fn(split_a) for _, fn in metrics_spec]
    vals_b = [fn(split_b) for _, fn in metrics_spec]

    fig = go.Figure(
        data=[
            go.Bar(
                name="Qwen2-1.5B-Instruct (FP16 Baseline)",
                x=labels,
                y=vals_a,
                text=[f"{v:.3f}" for v in vals_a],
                textposition="outside",
                marker_color="#8C8278",
            ),
            go.Bar(
                name="Qwen3-4B-Instruct (4-bit NF4)",
                x=labels,
                y=vals_b,
                text=[f"{v:.3f}" for v in vals_b],
                textposition="outside",
                marker_color="#9E3B1E",
            ),
        ]
    )
    fig.update_layout(
        title=dict(
            text=f"Phase 3.5 Comparative Generation Quality ({'Held-Out Test' if split_key == 'test' else 'Dev'} Split, n={split_b['total_queries']})",
            font=dict(family=_SERIF_FAMILY, size=15, color="#1A1815"),
        ),
        barmode="group",
        paper_bgcolor=_LAYOUT_BG,
        plot_bgcolor=_PLOT_BG,
        font=dict(family=_FONT_FAMILY, size=11, color="#1A1815"),
        yaxis=dict(range=[0, 1.14], gridcolor=_GRID_COLOR),
        height=420,
        margin=dict(l=24, r=24, t=54, b=48),
        legend=dict(orientation="h", y=1.12),
    )
    return fig


def build_phase35_breakdown_chart(
    phase35_report: dict[str, Any], dimension: str = "test_by_language"
) -> go.Figure:
    """Compare Qwen2-1.5B vs Qwen3-4B on held-out test split by query language or category."""
    models = phase35_report.get("models", {})
    m_a = "Qwen/Qwen2-1.5B-Instruct"
    m_b = "unsloth/Qwen3-4B-Instruct-2507-bnb-4bit"

    bd_a = models[m_a].get(dimension, {})
    bd_b = models[m_b].get(dimension, {})
    keys = list(bd_b.keys())

    fig = go.Figure(
        data=[
            go.Bar(
                name="Qwen2-1.5B (Ref/Topic Align*)",
                x=keys,
                y=[bd_a[k]["generation_4d"]["mean_factual_score"] for k in keys],
                marker_color="#8C8278",
            ),
            go.Bar(
                name="Qwen3-4B 4-bit (Ref/Topic Align*)",
                x=keys,
                y=[bd_b[k]["generation_4d"]["mean_factual_score"] for k in keys],
                marker_color="#9E3B1E",
            ),
            go.Bar(
                name="Qwen3-4B 4-bit (1st-Pass Citation)",
                x=keys,
                y=[bd_b[k]["generation_4d"]["first_pass_citation_presence_rate"] for k in keys],
                marker_color="#1E6B42",
            ),
        ]
    )
    dim_label = "Held-Out Test by Query Language" if dimension == "test_by_language" else "Held-Out Test by Query Category"
    fig.update_layout(
        title=dict(
            text=dim_label,
            font=dict(family=_SERIF_FAMILY, size=15, color="#1A1815"),
        ),
        barmode="group",
        paper_bgcolor=_LAYOUT_BG,
        plot_bgcolor=_PLOT_BG,
        font=dict(family=_FONT_FAMILY, size=11, color="#1A1815"),
        yaxis=dict(range=[0, 1.14], gridcolor=_GRID_COLOR),
        height=380,
        margin=dict(l=24, r=24, t=48, b=36),
        legend=dict(orientation="h", y=1.12),
    )
    return fig
