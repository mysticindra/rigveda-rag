"""VedaQuery: Dedicated Rigveda RAG Research Assistant.

Exclusively focused on Retrieval-Augmented Generation (RAG) for querying and researching the Rigveda:
Workflow: Ask a question -> Retrieve relevant passages -> Generate grounded answer -> View citations & evidence.
"""

from __future__ import annotations

import html
import os
from typing import Any

import vedaquery  # noqa: F401 - initializes NumPy/FAISS DLLs safely on Windows
import pandas as pd
import streamlit as st
from vedaquery.core.config import load_config
from vedaquery.core.schema import MantraRecord
from vedaquery.rag.schema import RAGResearchAnswer
from vedaquery.ui.services import (
    FALLBACK_MODEL_ID,
    PREFERRED_MODEL_ID,
    InteractiveRAGRunner,
    ReadOnlyCorpusRepository,
    ResearchQueryOutcome,
    build_sample_demo_outcome,
    get_process_memory_snapshot,
    list_model_options,
    summarize_research_layers,
)
from vedaquery.ui.theme import (
    format_citations_as_html,
    inject_scholarly_css,
    render_anukramani_plaque,
    render_app_header,
    render_badge_row,
    render_masthead,
    render_sanskrit_card,
)

st.set_page_config(
    page_title="VedaQuery · Dedicated Rigveda RAG Assistant",
    page_icon="📜",
    layout="wide",
    initial_sidebar_state="expanded",
)

SAMPLE_RESEARCH_QUERIES = [
    ("RV 1.1.1 (Purohita & Agni)", "Who is invoked as purohita and hotṛ in RV 1.1.1, and what is its R̥ṣi and Chandas?"),
    ("Svarbhānu Eclipse (Hindi)", "स्वर्भानु असुर के द्वारा सूर्य को अन्धकार से आच्छादित किए जाने का वर्णन किस ऋग्वेद मन्त्र में मिलता है?"),
    ("Mahābṛhatī (Rare Metre)", "Which single Rigveda mantra is composed in the rare mahābṛhatī chandas?"),
    ("Gāyatrī (High-Cardinality)", "Which Rigveda mantras are composed in gāyatrī chandas?"),
    ("Adversarial Check", "Did Gautama Buddha and Socrates discuss Agni sacrifice with Plato in Rigveda?"),
]


@st.cache_resource(show_spinner=False)
def get_corpus_repo() -> ReadOnlyCorpusRepository:
    return ReadOnlyCorpusRepository(load_config())


@st.cache_resource(show_spinner=False)
def get_rag_runner() -> InteractiveRAGRunner:
    return InteractiveRAGRunner(load_config())


@st.cache_data(ttl=60, show_spinner=False)
def get_cached_model_options():
    return list_model_options(load_config())


def _render_translation_card(
    title: str,
    entry: Any | None,
    missing_reason: str = "Translation not present for this mantra.",
) -> None:
    if entry is None:
        st.markdown(
            f"""
            <div class="vq-missing-card">
                <div class="vq-missing-title">{html.escape(title)} · Not Available</div>
                <div class="vq-missing-body">{html.escape(missing_reason)}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        return

    prov = entry.provenance
    st.markdown(
        f"""
        <div class="vq-translation-card">
            <div>
                <div class="vq-translation-title">{html.escape(title)} · {html.escape(entry.language.upper())}</div>
                <div class="vq-translation-body">{html.escape(entry.text)}</div>
            </div>
            <div class="vq-translation-meta">
                <b>Tradition:</b> {html.escape(entry.tradition)} ·
                <b>Alignment:</b> <code>{html.escape(entry.alignment_confidence)}</code><br>
                <b>Edition:</b> {html.escape(prov.edition)} ·
                <b>License:</b> <code>{html.escape(prov.license_name)}</code>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_anukramani_strip(record: MantraRecord, licenses: list[str] | None = None) -> None:
    anu = record.anukramani
    render_anukramani_plaque(
        rishi=anu.rishi,
        devata=anu.devata,
        chandas=anu.chandas,
        licenses=licenses,
    )


def _render_morphology_panel(record: MantraRecord) -> None:
    if not record.morphology:
        st.info("Word-level morphological tokens are not available for this mantra in the imported DCS layers.")
        return
    rows = [
        {
            "Position": tok.position,
            "Word Form": tok.surface_form,
            "Padapatha": tok.padapatha_form or "—",
            "Lemma": tok.lemma or "—",
            "Grammar Category": tok.upos or "—",
            "Detailed Tag": tok.xpos or "—",
            "Morphological Features": ", ".join(f"{k}={v}" for k, v in sorted(tok.features.items())) or "—",
        }
        for tok in record.morphology
    ]
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)


def _render_sidebar() -> dict[str, Any]:
    with st.sidebar:
        st.markdown(
            """
            <div style="padding-bottom:0.75rem;border-bottom:1px solid #DDD4C2;margin-bottom:1rem;">
                <div style="font-family:'Cinzel','Crimson Pro',serif;font-size:1.35rem;font-weight:700;letter-spacing:0.12em;color:#1A1815;">
                    VEDAQUERY
                </div>
                <div style="font-size:0.8rem;color:#5C554E;margin-top:0.15rem;">
                    Rigveda RAG Research Assistant
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.caption("RAG CONTROLS & MODEL")
        model_opts = get_cached_model_options()
        opt_labels = [o.display_label for o in model_opts]
        pref_idx = 0
        for idx, opt in enumerate(model_opts):
            if opt.model_id == PREFERRED_MODEL_ID and opt.available_locally:
                pref_idx = idx
                break
        selected_label = st.selectbox(
            "Generation Model",
            opt_labels,
            index=pref_idx,
            key="sidebar_model_select",
        )
        selected_opt = next(o for o in model_opts if o.display_label == selected_label)
        st.caption(f"Precision: {selected_opt.precision} · {selected_opt.status_detail}")

        st.divider()
        st.caption("RETRIEVAL & RERANK SETTINGS")
        retrieval_mode = st.selectbox(
            "Search Mode",
            ["hybrid", "semantic", "bm25"],
            index=0,
            key="rag_retrieval_mode",
            help="Hybrid combines dense semantic FAISS and sparse BM25 lexical ranking via RRF.",
        )
        top_k = st.slider(
            "Context Passages (top_k)",
            min_value=3,
            max_value=10,
            value=5,
            key="rag_top_k",
            help="Number of top reranked passages provided as evidence context to the generator.",
        )
        max_tokens = st.number_input(
            "Max Generated Tokens",
            min_value=80,
            max_value=512,
            value=160,
            step=20,
            key="rag_max_tokens",
        )
        offset_val = st.number_input(
            "Result Page Offset",
            min_value=0,
            step=int(top_k),
            value=int(st.session_state.get("ra_metadata_offset", 0)),
            key="rag_metadata_offset",
            help="For high-cardinality metadata queries (e.g. all Gayatri mantras), page through results.",
        )
        sequential_unload = st.checkbox(
            "Unload Model from Memory after Query",
            value=False,
            key="rag_sequential_unload",
            help="Keep unchecked for fast repeat queries; enable to free GPU VRAM immediately after each response.",
        )

        st.divider()
        st.caption("SYSTEM TELEMETRY")
        last_status = st.session_state.get("last_gen_status", "Idle (ready)")
        st.markdown(
            f"<div style='font-size:0.82rem;margin-bottom:0.3rem;'><b>Engine State:</b> {html.escape(last_status)}</div>",
            unsafe_allow_html=True,
        )

        mem = get_process_memory_snapshot()
        c1, c2 = st.columns(2)
        c1.metric("Memory (RSS)", f"{mem['process_rss_mb']:.0f} MB")
        if mem["cuda_available"] and mem["gpu_total_vram_gb"]:
            c2.metric("CUDA Free", f"{mem['gpu_free_vram_gb']:.2f} GB")
            st.caption(f"{mem['gpu_name']} ({mem['gpu_total_vram_gb']:.1f} GB total)")
        else:
            c2.metric("Compute", "CPU Mode")

    return {
        "selected_model": selected_opt,
        "retrieval_mode": retrieval_mode,
        "top_k": int(top_k),
        "max_tokens": int(max_tokens),
        "offset_val": int(offset_val),
        "sequential_unload": bool(sequential_unload),
    }


def _render_rag_interface(
    repo: ReadOnlyCorpusRepository,
    runner: InteractiveRAGRunner,
    controls: dict[str, Any],
) -> None:
    render_masthead(
        "Rigveda RAG Research Assistant",
        "Ask questions in English, Hindi, Devanagari, IAST, or canonical references (RV M.S.V). "
        "Answers are generated exclusively from retrieved corpus passages with citation verification and evidence-gated abstention.",
        kicker="Retrieval-Augmented Generation",
    )

    # 1. Ask a Question
    st.markdown(
        "<div style='font-size:0.78rem;font-weight:700;letter-spacing:0.06em;text-transform:uppercase;color:var(--vq-ink-secondary);margin-bottom:0.4rem;'>Quick Research Prompts:</div>",
        unsafe_allow_html=True,
    )
    sample_cols = st.columns(len(SAMPLE_RESEARCH_QUERIES))
    for col, (btn_label, prompt_text) in zip(sample_cols, SAMPLE_RESEARCH_QUERIES):
        if col.button(btn_label, width="stretch", key=f"sample_{btn_label}"):
            st.session_state["ra_query_input"] = prompt_text
            st.session_state["ra_metadata_offset"] = 0

    with st.form("rag_query_form", clear_on_submit=False):
        query_text = st.text_area(
            "Research Query",
            value=st.session_state.get("ra_query_input", SAMPLE_RESEARCH_QUERIES[0][1]),
            height=90,
            key="ra_query_input",
            placeholder="Ask a factual question, deity lookup, or canonical reference (e.g., Explain RV 1.1.1)...",
            label_visibility="collapsed",
        )
        submitted = st.form_submit_button("Run Research Query", type="primary", width="stretch")

    if submitted and query_text.strip():
        st.session_state["ra_metadata_offset"] = controls["offset_val"]
        selected_opt = controls["selected_model"]
        custom_pipe = st.session_state.get("custom_pipeline")
        if custom_pipe is None and not selected_opt.available_locally:
            st.error(f"Selected model is not available locally: {selected_opt.status_detail}")
            return
        st.session_state["last_gen_status"] = f"Running ({selected_opt.model_id})..."
        with st.spinner("Retrieving evidence, reranking passages, and generating grounded synthesis..."):
            try:
                outcome = runner.run_query(
                    query_text.strip(),
                    model_id=selected_opt.model_id,
                    provider_type=selected_opt.provider_type,
                    retrieval_mode=controls["retrieval_mode"],
                    top_k=controls["top_k"],
                    metadata_offset=controls["offset_val"],
                    sequential_unload_after=controls["sequential_unload"],
                    max_tokens=controls["max_tokens"],
                    custom_pipeline=custom_pipe,
                )
                st.session_state["ra_last_outcome"] = outcome
                if outcome.answer.abstained:
                    st.session_state["last_gen_status"] = "Abstained (insufficient evidence)"
                else:
                    st.session_state["last_gen_status"] = (
                        f"Completed ({outcome.answer.model_name}, {outcome.answer.latency_breakdown.total_ms:.0f} ms)"
                    )
            except Exception as exc:
                st.session_state["last_gen_status"] = f"Error: {exc}"
                st.error(f"Query execution failed: {exc}")
                return

    outcome: ResearchQueryOutcome | None = st.session_state.get("ra_last_outcome")
    if outcome is None and st.query_params.get("demo") == "sample":
        outcome = build_sample_demo_outcome(repo)
        st.session_state["ra_last_outcome"] = outcome

    if outcome is None:
        st.markdown(
            """
            <div style="background-color:var(--vq-surface);border:1px solid var(--vq-border);border-radius:4px;padding:2.2rem 1.6rem;text-align:center;margin:1.6rem 0;">
                <div style="font-family:'Crimson Pro',serif;font-size:1.45rem;font-weight:600;color:var(--vq-ink);margin-bottom:0.5rem;">
                    Ready for Rigvedic Research Inquiries
                </div>
                <div style="font-size:0.95rem;color:var(--vq-ink-secondary);max-width:680px;margin:0 auto;line-height:1.65;">
                    Submit a query above or click a prompt to start. VedaQuery runs hybrid dense (FAISS) + lexical (BM25)
                    retrieval, cross-encoder reranking, Anukramaṇī verification, and evidence-gating to produce
                    a fully grounded synthesis with verified citations.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        return

    ans: RAGResearchAnswer = outcome.answer
    bundle = outcome.bundle

    if ans.metadata_pagination is not None:
        pg = ans.metadata_pagination
        st.info(
            f"Showing {pg.returned_count} of {pg.total_matched_count} verified matches "
            f"(offset={pg.offset}, {pg.remaining_count} remaining). Increase Result Page Offset in sidebar to view more."
        )

    # 2 & 3. Evidence-Based Abstention Notice OR Grounded AI Synthesis Card
    if ans.abstained:
        reasons_str = bundle.abstention.reason or ans.abstention_reason or "Insufficient corpus evidence."
        st.markdown(
            f"""
            <div class="vq-abstain-card">
                <div class="vq-abstain-header">
                    <span>Evidence Gate Triggered · Research Abstention</span>
                </div>
                <div class="vq-abstain-body">
                    {html.escape(ans.ai_explanation or reasons_str)}
                </div>
                <div style="font-size:0.84rem;color:#7A3525;margin-top:0.6rem;line-height:1.5;">
                    <b>Reason:</b> The Rigveda text corpus does not contain sufficient verified evidence to support a factual answer for this query. 
                    VedaQuery abstains rather than generating ungrounded assertions.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        cv = ans.citation_verification
        rel_audit = outcome.relationship_audit

        badges: list[tuple[str, str]] = [
            (f"Model: {ans.model_name.split('/')[-1]}", "neutral"),
            (
                f"Verified Citations ({len(cv.verified_citations)})",
                "verified" if cv.verified_citations else "rejected",
            ),
            (
                f"Consistency Audit: {'Consistent' if rel_audit.get('relationship_consistent') else 'Conflicts Found'}",
                "verified" if rel_audit.get("relationship_consistent") else "rejected",
            ),
        ]
        if cv.rejected_citations:
            badges.append((f"Rejected Citations ({len(cv.rejected_citations)})", "rejected"))

        formatted_ai = format_citations_as_html(ans.ai_explanation, cv.verified_citations)
        st.markdown(
            f"""
            <div class="vq-ai-card">
                <div class="vq-ai-disclaimer">
                    <span>AI-Generated Research Synthesis · Strictly Grounded in Retrieved Evidence</span>
                </div>
                <div class="vq-ai-body">{formatted_ai}</div>
                <div style="margin-top:0.85rem;">{render_badge_row(badges)}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        with st.expander("Citation Verification, Relationship Audit & Stage Latency", expanded=False):
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Citation Existence Rate", f"{cv.existence_metrics.existence_rate:.2f}")
            m2.metric("Grounded-in-Retrieved", f"{cv.correctness_metrics.grounded_in_retrieved_rate:.2f}")
            m3.metric("Total Latency", f"{ans.latency_breakdown.total_ms:.0f} ms")
            m4.metric("Gen Latency", f"{ans.latency_breakdown.generation_ms:.0f} ms")

            st.markdown(
                f"- **Verified Citations:** `{cv.verified_citations}`\n"
                f"- **Rejected / Unretrieved Citations:** `{cv.rejected_citations}`\n"
                f"- **Unverified Quote Warnings:** `{cv.unverified_quote_warnings}`\n"
                f"- **Anukramaṇī Conflicts:** `{rel_audit.get('conflicts', [])}`\n"
                f"- **Stage Latency (ms):** Routing `{ans.latency_breakdown.routing_ms}` · "
                f"Retrieval `{ans.latency_breakdown.retrieval_ms}` · Rerank `{ans.latency_breakdown.rerank_ms}` · "
                f"Abstention `{ans.latency_breakdown.abstention_ms}` · Generation `{ans.latency_breakdown.generation_ms}` · "
                f"Verification `{ans.latency_breakdown.verification_ms}`"
            )

    # 4. Inspect Retrieved Passages & Supporting Evidence
    st.markdown("### Retrieved Passages & Supporting Evidence")
    if not bundle.reranked:
        st.warning("No passages cleared the retrieval filter for this query.")
        return

    verified_set = set(ans.citation_verification.verified_citations)
    for rank, rc in enumerate(bundle.reranked, start=1):
        cid = rc.retrieved.chunk.primary_canonical_id
        rec = outcome.retrieved_records.get(cid) or repo.get_mantra(cid)
        if rec is None:
            continue
        layers = summarize_research_layers(rec)
        cited_tag = "Verified Citation" if cid in verified_set else "Context Passage (Uncited)"
        header = f"#{rank} · {cid} · {cited_tag}"

        with st.expander(header, expanded=(rank <= 2 and cid in verified_set) or rank == 1):
            _render_anukramani_strip(rec, layers["licenses"])
            render_sanskrit_card(
                canonical_id=rec.canonical_id,
                devanagari=rec.texts.original_devanagari,
                iast=rec.texts.original_iast,
                padapatha=rec.texts.original_padapatha,
            )
            t_col1, t_col2 = st.columns(2)
            with t_col1:
                _render_translation_card(
                    "Ralph T.H. Griffith",
                    layers["griffith"],
                    missing_reason="Griffith translation not present for this mantra in the imported source.",
                )
            with t_col2:
                _render_translation_card(
                    "H.H. Wilson (Sāyaṇa Tradition)",
                    layers["wilson"],
                    missing_reason="Wilson translation is missing for this mantra in aligned public-domain sources (never synthesized).",
                )

            with st.expander("Diagnostic Scores & Search Details"):
                st.caption(
                    f"Rerank Score: `{rc.rerank_score:.3f}` · Hybrid Score: `{rc.retrieved.score:.4f}` · "
                    f"Semantic Score: `{rc.retrieved.semantic_score}` · Lexical Score: `{rc.retrieved.bm25_score}` · "
                    f"Chunk: `{rc.retrieved.chunk.chunk_id}`"
                )
                _render_morphology_panel(rec)


def main() -> None:
    inject_scholarly_css()
    repo = get_corpus_repo()
    runner = get_rag_runner()
    if st.session_state.get("custom_pipeline") is None and "PYTEST_CURRENT_TEST" not in os.environ:
        runner.start_background_warmup()

    controls = _render_sidebar()
    render_app_header()

    _render_rag_interface(repo, runner, controls)


if __name__ == "__main__":
    main()
