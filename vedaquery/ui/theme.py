"""Scholarly typography, CSS theme, and HTML/Markdown formatters for VedaQuery UI.

Implements an authentic, elegant digital humanities aesthetic inspired by traditional
Indian textual manuscripts, archival typography, and modern research tools.
"""

from __future__ import annotations

import html
import re
from typing import Iterable

import streamlit as st

_CITATION_TAG_RE = re.compile(r"\[(RV\s+\d+\.\d+\.\d+)\]")

_SCHOLARLY_CSS = """
<style>
/* Import Archival Serif, Devanagari, Interface Sans & Monospace Fonts */
@import url('https://fonts.googleapis.com/css2?family=Cinzel:wght@500;600;700&family=Crimson+Pro:ital,wght@0,400;0,500;0,600;0,700;1,400;1,600&family=Noto+Serif+Devanagari:wght@400;500;600;700&family=Plus+Jakarta+Sans:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600&display=swap');

:root {
    --vq-bg: #FAF7F2;
    --vq-surface: #FFFFFF;
    --vq-surface-inset: #FDFBF8;
    --vq-parchment: #F3EDE2;
    --vq-parchment-deep: #ECE4D6;
    --vq-ink: #1A1815;
    --vq-ink-secondary: #5C554E;
    --vq-ink-muted: #8C8278;
    --vq-accent: #9E3B1E;
    --vq-accent-dark: #7F2D15;
    --vq-accent-subtle: #FAF0EC;
    --vq-gold: #B37D22;
    --vq-gold-subtle: #FCF6EA;
    --vq-gold-border: #E3CDA0;
    --vq-border: #E2DCD2;
    --vq-border-subtle: #ECE6DC;
    --vq-border-strong: #C8BFB0;

    --vq-verified-bg: #EAF5EE;
    --vq-verified-fg: #1E6B42;
    --vq-verified-border: #A3D9B8;

    --vq-ai-bg: #F7FAFD;
    --vq-ai-fg: #1E3F66;
    --vq-ai-border: #BED1E6;

    --vq-warn-bg: #FDF7EC;
    --vq-warn-fg: #8C5810;
    --vq-warn-border: #EAC88C;

    --vq-abstain-bg: #FAF0EC;
    --vq-abstain-fg: #9E3B1E;
    --vq-abstain-border: #E8B8AC;
}

/* Global Application Shell */
html, body, [class*="css"], .stApp {
    font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
    color: var(--vq-ink);
    background-color: var(--vq-bg);
    -webkit-font-smoothing: antialiased;
}

.stApp {
    background-color: var(--vq-bg);
}

/* Streamlit Header Override & Layout Spacing */
header[data-testid="stHeader"] {
    background-color: transparent !important;
    height: 2.4rem !important;
}

.block-container {
    padding-top: 3.25rem !important; /* Ample clearance so header chrome never overlaps masthead */
    padding-bottom: 3.5rem !important;
    padding-left: 2.2rem !important;
    padding-right: 2.2rem !important;
    max-width: 1360px !important;
}

/* Sidebar Styling */
section[data-testid="stSidebar"] {
    background-color: var(--vq-parchment);
    border-right: 1px solid var(--vq-border);
}

section[data-testid="stSidebar"] .block-container {
    padding-top: 2rem !important;
    padding-bottom: 2rem !important;
    padding-left: 1.15rem !important;
    padding-right: 1.15rem !important;
}

/* Typography Hierarchy */
h1, h2, h3, h4, .vq-serif {
    font-family: 'Crimson Pro', 'Cinzel', 'Georgia', 'Noto Serif Devanagari', serif !important;
    color: var(--vq-ink);
    letter-spacing: -0.01em;
    font-weight: 600;
}

h1 {
    font-size: 1.85rem !important;
    line-height: 1.25 !important;
    margin-bottom: 0.5rem !important;
}

h2 {
    font-size: 1.45rem !important;
    line-height: 1.3 !important;
    margin-top: 1.2rem !important;
    margin-bottom: 0.5rem !important;
}

h3 {
    font-size: 1.2rem !important;
    line-height: 1.35 !important;
    margin-top: 1rem !important;
    margin-bottom: 0.4rem !important;
}

p, li, span {
    font-size: 0.95rem;
    line-height: 1.6;
}

/* Universal Top Application Masthead */
.vq-app-banner {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 0.85rem 1.4rem;
    background-color: var(--vq-parchment);
    border: 1px solid var(--vq-border);
    border-top: 3px solid var(--vq-accent);
    border-radius: 4px;
    margin-bottom: 1.6rem;
    box-shadow: 0 1px 3px rgba(26, 24, 21, 0.03);
}

.vq-app-banner-title {
    display: flex;
    align-items: baseline;
    gap: 0.85rem;
}

.vq-brand-name {
    font-family: 'Cinzel', 'Crimson Pro', serif;
    font-size: 1.35rem;
    font-weight: 700;
    letter-spacing: 0.12em;
    color: var(--vq-ink);
}

.vq-brand-seal {
    font-family: 'Noto Serif Devanagari', serif;
    font-size: 0.88rem;
    font-weight: 600;
    color: var(--vq-accent);
    background-color: var(--vq-accent-subtle);
    padding: 0.18rem 0.6rem;
    border-radius: 3px;
    border: 1px solid #E8B8AC;
}

.vq-app-banner-meta {
    font-size: 0.82rem;
    color: var(--vq-ink-secondary);
    display: flex;
    align-items: center;
    gap: 0.6rem;
}

.vq-app-banner-meta .vq-pill {
    background-color: var(--vq-surface);
    border: 1px solid var(--vq-border);
    padding: 0.14rem 0.55rem;
    border-radius: 3px;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.74rem;
}

/* Section Header (Masthead) */
.vq-masthead {
    background-color: var(--vq-surface);
    border: 1px solid var(--vq-border);
    border-left: 4px solid var(--vq-accent);
    border-radius: 4px;
    padding: 1.15rem 1.45rem;
    margin-bottom: 1.4rem;
    box-shadow: 0 1px 3px rgba(26, 24, 21, 0.03);
}

.vq-masthead-kicker {
    font-size: 0.72rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.09em;
    color: var(--vq-accent);
    margin-bottom: 0.2rem;
}

.vq-masthead-title {
    font-family: 'Crimson Pro', 'Cinzel', serif;
    font-size: 1.55rem;
    font-weight: 700;
    color: var(--vq-ink);
    margin: 0;
    line-height: 1.25;
}

.vq-masthead-sub {
    font-size: 0.92rem;
    color: var(--vq-ink-secondary);
    margin-top: 0.35rem;
    line-height: 1.5;
}

/* Sanskrit Typography Box (Preserving Vedic Pitch Accents) */
.vq-sanskrit-box {
    background-color: var(--vq-surface);
    border: 1px solid var(--vq-border);
    border-left: 4px solid var(--vq-gold);
    border-radius: 4px;
    padding: 1.15rem 1.45rem;
    margin: 0.75rem 0 1.1rem 0;
    box-shadow: 0 1px 3px rgba(179, 125, 34, 0.04);
}

.vq-sanskrit-header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    border-bottom: 1px solid var(--vq-border-subtle);
    padding-bottom: 0.45rem;
    margin-bottom: 0.85rem;
}

.vq-sanskrit-id {
    font-family: 'Cinzel', 'Crimson Pro', serif;
    font-size: 0.92rem;
    font-weight: 700;
    letter-spacing: 0.04em;
    color: var(--vq-accent);
}

.vq-sanskrit-status {
    font-size: 0.72rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: var(--vq-gold);
    background-color: var(--vq-gold-subtle);
    padding: 0.12rem 0.5rem;
    border: 1px solid var(--vq-gold-border);
    border-radius: 3px;
}

.vq-devanagari {
    font-family: 'Noto Serif Devanagari', 'Tiro Devanagari Sanskrit', 'Nirmala UI', serif;
    font-size: 1.38rem;
    font-weight: 500;
    line-height: 2.15 !important; /* Vital clearance for Vedic pitch accents (udātta/anudātta) */
    color: #12100E;
    white-space: pre-wrap;
    word-break: break-word;
    letter-spacing: 0.01em;
    margin: 0.25rem 0 0.65rem 0;
}

.vq-iast {
    font-family: 'Crimson Pro', 'Georgia', serif;
    font-size: 1.12rem;
    font-style: italic;
    line-height: 1.8;
    color: #2F2A24;
    white-space: pre-wrap;
}

.vq-padapatha-container {
    background-color: var(--vq-surface-inset);
    border: 1px solid var(--vq-border-subtle);
    border-radius: 3px;
    padding: 0.75rem 1rem;
    margin-top: 0.85rem;
}

.vq-padapatha-title {
    font-size: 0.72rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: var(--vq-ink-muted);
    margin-bottom: 0.25rem;
}

.vq-padapatha-text {
    font-family: 'Crimson Pro', serif;
    font-size: 1.05rem;
    line-height: 1.75;
    color: var(--vq-ink-secondary);
}

/* AI Research Synthesis Card (Quarantined and Distinct from Canonical Scripture) */
.vq-ai-card {
    background-color: var(--vq-ai-bg);
    border: 1px solid var(--vq-ai-border);
    border-left: 4px solid var(--vq-ai-fg);
    border-radius: 4px;
    padding: 1.15rem 1.4rem;
    margin: 0.85rem 0 1.25rem 0;
    box-shadow: 0 1px 3px rgba(30, 63, 102, 0.04);
}

.vq-ai-disclaimer {
    display: flex;
    align-items: center;
    gap: 0.45rem;
    font-size: 0.74rem;
    font-weight: 700;
    color: var(--vq-ai-fg);
    text-transform: uppercase;
    letter-spacing: 0.06em;
    margin-bottom: 0.65rem;
    border-bottom: 1px solid #D6E4F2;
    padding-bottom: 0.4rem;
}

.vq-ai-body {
    font-family: 'Crimson Pro', 'Georgia', serif;
    font-size: 1.12rem;
    line-height: 1.75;
    color: #1A2838;
}

/* Grounded Abstention Notice Card */
.vq-abstain-card {
    background-color: var(--vq-abstain-bg);
    border: 1px solid var(--vq-abstain-border);
    border-left: 4px solid var(--vq-abstain-fg);
    border-radius: 4px;
    padding: 1.15rem 1.4rem;
    margin: 0.85rem 0 1.25rem 0;
}

.vq-abstain-header {
    display: flex;
    align-items: center;
    gap: 0.5rem;
    font-size: 0.75rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.07em;
    color: var(--vq-abstain-fg);
    border-bottom: 1px solid #E8B8AC;
    padding-bottom: 0.4rem;
    margin-bottom: 0.55rem;
}

.vq-abstain-body {
    font-size: 0.98rem;
    line-height: 1.6;
    color: #5E2010;
}

/* Translation Cards */
.vq-translation-card {
    background-color: var(--vq-surface);
    border: 1px solid var(--vq-border);
    border-radius: 4px;
    padding: 1.1rem 1.3rem;
    margin-bottom: 0.85rem;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    height: 100%;
    box-shadow: 0 1px 2px rgba(26, 24, 21, 0.02);
}

.vq-translation-title {
    font-family: 'Cinzel', 'Crimson Pro', serif;
    font-size: 0.88rem;
    font-weight: 700;
    color: var(--vq-ink);
    letter-spacing: 0.04em;
    margin-bottom: 0.5rem;
    border-bottom: 1px solid var(--vq-border-subtle);
    padding-bottom: 0.35rem;
}

.vq-translation-body {
    font-family: 'Crimson Pro', 'Georgia', serif;
    font-size: 1.06rem;
    line-height: 1.7;
    color: #23201C;
    margin-bottom: 0.85rem;
    flex-grow: 1;
}

.vq-translation-meta {
    font-size: 0.76rem;
    color: var(--vq-ink-muted);
    border-top: 1px solid var(--vq-border-subtle);
    padding-top: 0.45rem;
    line-height: 1.45;
}

.vq-missing-card {
    background-color: var(--vq-warn-bg);
    border: 1px dashed var(--vq-warn-border);
    border-radius: 4px;
    padding: 1.1rem 1.3rem;
    margin-bottom: 0.85rem;
    height: 100%;
}

.vq-missing-title {
    font-size: 0.78rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: var(--vq-warn-fg);
    margin-bottom: 0.4rem;
}

.vq-missing-body {
    font-size: 0.92rem;
    line-height: 1.55;
    color: #5C3806;
}

/* Single Indian Translation Card & Limitation Display */
.vq-indian-translation-card {
    background-color: var(--vq-surface);
    border: 1px solid var(--vq-border-strong);
    border-left: 4px solid #C4722B;
    border-radius: 4px;
    padding: 1.15rem 1.35rem;
    margin-top: 0.9rem;
    margin-bottom: 1.15rem;
    box-shadow: 0 1px 3px rgba(26, 24, 21, 0.03);
}

.vq-indian-card-header {
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    border-bottom: 1px solid var(--vq-border);
    padding-bottom: 0.6rem;
    margin-bottom: 0.85rem;
    flex-wrap: wrap;
    gap: 0.5rem;
}

.vq-indian-card-title {
    font-family: 'Cinzel', 'Crimson Pro', serif;
    font-size: 1.05rem;
    font-weight: 700;
    color: var(--vq-ink);
    letter-spacing: 0.02em;
}

.vq-indian-card-meta {
    font-family: 'Plus Jakarta Sans', sans-serif;
    font-size: 0.82rem;
    font-weight: 600;
    color: #8C4312;
}

.vq-indian-translation-body {
    font-family: 'Crimson Pro', serif;
    font-size: 1.15rem;
    line-height: 1.8;
    color: var(--vq-ink);
}

.vq-indian-limitation-box {
    background-color: #FAF4EB;
    border: 1px solid #E8D9C5;
    border-radius: 4px;
    padding: 0.95rem 1.15rem;
}

.vq-limitation-badge {
    display: inline-block;
    font-size: 0.74rem;
    font-weight: 700;
    letter-spacing: 0.05em;
    text-transform: uppercase;
    color: #8C4312;
    background-color: #F5E5D0;
    border: 1px solid #DFBE99;
    border-radius: 3px;
    padding: 0.15rem 0.55rem;
    margin-bottom: 0.65rem;
}

.vq-limitation-content p {
    font-size: 0.88rem;
    line-height: 1.55;
    color: #42382E;
    margin-bottom: 0.5rem;
}

.vq-limitation-content p:last-child {
    margin-bottom: 0;
}

/* Scholarly Mantra Details Plaque (Accessible Seer / Deity / Metre) */
.vq-anukramani-plaque {
    background-color: var(--vq-surface);
    border: 1px solid var(--vq-border);
    border-radius: 4px;
    padding: 0.65rem 1rem;
    margin-bottom: 0.85rem;
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 1.1rem;
}

.vq-anukramani-item {
    display: flex;
    align-items: baseline;
    gap: 0.4rem;
    font-size: 0.88rem;
}

.vq-anukramani-key {
    font-size: 0.74rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.07em;
    color: var(--vq-ink-muted);
}

.vq-anukramani-val {
    font-family: 'Crimson Pro', serif;
    font-size: 1.02rem;
    font-weight: 600;
    color: var(--vq-ink);
}

/* Badges & Inline Citation Chips */
.vq-badge {
    display: inline-block;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.74rem;
    font-weight: 500;
    padding: 0.14rem 0.5rem;
    border-radius: 3px;
    margin: 0.1rem 0.25rem 0.1rem 0;
    border: 1px solid transparent;
}

.vq-badge-verified {
    background-color: var(--vq-verified-bg);
    color: var(--vq-verified-fg);
    border-color: var(--vq-verified-border);
}

.vq-badge-rejected {
    background-color: var(--vq-abstain-bg);
    color: var(--vq-abstain-fg);
    border-color: var(--vq-abstain-border);
}

.vq-badge-neutral {
    background-color: var(--vq-parchment);
    color: var(--vq-ink);
    border-color: var(--vq-border);
}

.vq-badge-license {
    background-color: var(--vq-gold-subtle);
    color: #6E4909;
    border-color: var(--vq-gold-border);
}

.vq-cite-inline {
    display: inline-block;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.82rem;
    font-weight: 600;
    background-color: #E6F3EC;
    color: #175435;
    border: 1px solid #9BD1B5;
    border-radius: 3px;
    padding: 0.05rem 0.4rem;
    letter-spacing: -0.01em;
}

/* Streamlit Widget Overrides for Cohesive Editorial Look */
div[data-testid="stMetricValue"] {
    font-family: 'Crimson Pro', 'Cinzel', serif !important;
    font-size: 1.75rem !important;
    font-weight: 700 !important;
    color: var(--vq-ink) !important;
}

div[data-testid="stMetricLabel"] {
    font-size: 0.78rem !important;
    font-weight: 700 !important;
    text-transform: uppercase !important;
    letter-spacing: 0.06em !important;
    color: var(--vq-ink-muted) !important;
}

/* Refined Streamlit Buttons */
.stButton > button {
    border-radius: 3px !important;
    font-weight: 600 !important;
    font-size: 0.86rem !important;
    letter-spacing: 0.02em !important;
    border: 1px solid var(--vq-border-strong) !important;
    background-color: var(--vq-surface) !important;
    color: var(--vq-ink) !important;
    padding: 0.45rem 1rem !important;
    transition: all 0.15s ease-in-out !important;
    box-shadow: 0 1px 2px rgba(26, 24, 21, 0.04) !important;
}

.stButton > button:hover {
    border-color: var(--vq-accent) !important;
    color: var(--vq-accent) !important;
    background-color: #FFFDF9 !important;
}

.stButton > button[kind="primary"] {
    background-color: var(--vq-accent) !important;
    color: #FFFFFF !important;
    border-color: var(--vq-accent-dark) !important;
    box-shadow: 0 2px 4px rgba(158, 59, 30, 0.2) !important;
}

.stButton > button[kind="primary"]:hover {
    background-color: var(--vq-accent-dark) !important;
    color: #FFFFFF !important;
}

/* Refined Tabs */
button[data-baseweb="tab"] {
    font-family: 'Plus Jakarta Sans', sans-serif !important;
    font-size: 0.88rem !important;
    font-weight: 600 !important;
    color: var(--vq-ink-secondary) !important;
    padding: 0.65rem 1.15rem !important;
    border-bottom: 2px solid transparent !important;
}

button[data-baseweb="tab"][aria-selected="true"] {
    color: var(--vq-accent) !important;
    border-bottom: 2px solid var(--vq-accent) !important;
    background-color: transparent !important;
}

/* Refined Input Fields & Text Areas */
.stTextInput > div > div > input,
.stTextArea > div > div > textarea {
    background-color: #FFFFFF !important;
    color: var(--vq-ink) !important;
    border: 1px solid var(--vq-border) !important;
    border-radius: 3px !important;
    font-size: 0.94rem !important;
}

.stTextInput > div > div > input:focus,
.stTextArea > div > div > textarea:focus {
    border-color: var(--vq-accent) !important;
    box-shadow: 0 0 0 1px var(--vq-accent) !important;
}

/* Refined Expanders */
div[data-testid="stExpander"] {
    background-color: var(--vq-surface) !important;
    border: 1px solid var(--vq-border) !important;
    border-radius: 4px !important;
    box-shadow: 0 1px 2px rgba(26, 24, 21, 0.02) !important;
    margin-bottom: 0.65rem !important;
}

/* Sidebar Radio Navigation Override */
section[data-testid="stSidebar"] div[data-testid="stRadio"] > div {
    gap: 0.35rem !important;
}

section[data-testid="stSidebar"] div[data-testid="stRadio"] label {
    background-color: var(--vq-surface);
    border: 1px solid var(--vq-border);
    border-radius: 3px;
    padding: 0.55rem 0.85rem;
    font-weight: 600;
    font-size: 0.88rem;
    transition: all 0.15s ease;
    cursor: pointer;
}

section[data-testid="stSidebar"] div[data-testid="stRadio"] label:hover {
    border-color: var(--vq-accent);
    background-color: #FFFDF9;
}

/* Clean Dataframes */
div[data-testid="stDataFrame"] {
    border: 1px solid var(--vq-border) !important;
    border-radius: 3px !important;
    background-color: #FFFFFF !important;
}

/* Subtle Horizontal Dividers */
hr {
    border: none !important;
    border-top: 1px solid var(--vq-border) !important;
    margin: 1.25rem 0 !important;
}
</style>
"""


def inject_scholarly_css() -> None:
    """Apply the VedaQuery digital-humanities CSS stylesheet cleanly once per render."""
    st.markdown(_SCHOLARLY_CSS, unsafe_allow_html=True)


def render_app_header(active_section: str = "RAG Assistant") -> None:
    """Render the top brand masthead with pure text wordmark and RAG summary."""
    st.markdown(
        """
        <div class="vq-app-banner">
            <div class="vq-app-banner-title">
                <span class="vq-brand-name">VEDAQUERY</span>
                <span class="vq-brand-seal">Rigveda Samhita · Dedicated RAG Assistant</span>
            </div>
            <div class="vq-app-banner-meta">
                <span class="vq-pill">10,552 Mantras</span>
                <span class="vq-pill">Hybrid Retrieval</span>
                <span class="vq-pill">Cross-Encoder Rerank</span>
                <span class="vq-pill">Citation Verified</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_masthead(title: str, subtitle: str, kicker: str = "Research Section") -> None:
    """Render a compact scholarly header band for the active section."""
    st.markdown(
        f"""
        <div class="vq-masthead">
            <div class="vq-masthead-kicker">{html.escape(kicker)}</div>
            <div class="vq-masthead-title">{html.escape(title)}</div>
            <div class="vq-masthead-sub">{html.escape(subtitle)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def format_citations_as_html(text: str, verified_ids: Iterable[str] | None = None) -> str:
    """Escape text safely and highlight verified canonical [RV M.S.V] references inline."""
    escaped = html.escape(text or "")
    verified_set = {cid.strip() for cid in (verified_ids or [])}

    def _replace(match: re.Match[str]) -> str:
        cid = " ".join(match.group(1).split())
        if not verified_set or cid in verified_set:
            return f'<span class="vq-cite-inline">[{html.escape(cid)}]</span>'
        return f'<span class="vq-badge vq-badge-rejected">[{html.escape(cid)} ?]</span>'

    highlighted = _CITATION_TAG_RE.sub(_replace, escaped)
    return highlighted.replace("\n", "<br>")


def render_badge_row(items: list[tuple[str, str]]) -> str:
    """Build an HTML row of (label, variant) badges where variant is verified/rejected/neutral/license."""
    cls_map = {
        "verified": "vq-badge vq-badge-verified",
        "rejected": "vq-badge vq-badge-rejected",
        "neutral": "vq-badge vq-badge-neutral",
        "license": "vq-badge vq-badge-license",
    }
    spans = [
        f'<span class="{cls_map.get(variant, "vq-badge vq-badge-neutral")}">{html.escape(label)}</span>'
        for label, variant in items
        if label
    ]
    return "".join(spans)


def render_sanskrit_card(
    *,
    canonical_id: str,
    devanagari: str | None,
    iast: str | None,
    padapatha: str | None = None,
    label_suffix: str = "Immutable Original Text (Accents Preserved)",
) -> None:
    """Render immutable Devanagari, IAST, and Padapatha in distinct scholarly typography."""
    parts = [
        '<div class="vq-sanskrit-box">',
        '<div class="vq-sanskrit-header">',
        f'<span class="vq-sanskrit-id">{html.escape(canonical_id)}</span>',
        f'<span class="vq-sanskrit-status">{html.escape(label_suffix)}</span>',
        '</div>',
    ]
    if devanagari:
        parts.append(f'<div class="vq-devanagari" lang="sa-Deva">{html.escape(devanagari)}</div>')
    else:
        parts.append('<div class="vq-devanagari" style="font-size:1rem;color:var(--vq-ink-muted);">(Devanagari text missing in source corpus)</div>')
    if iast:
        parts.append(f'<div class="vq-iast">{html.escape(iast)}</div>')
    if padapatha:
        parts.append(
            '<div class="vq-padapatha-container">'
            '<div class="vq-padapatha-title">Padapatha (Word-Segmented)</div>'
            f'<div class="vq-padapatha-text">{html.escape(padapatha)}</div>'
            '</div>'
        )
    parts.append('</div>')
    st.markdown("".join(parts), unsafe_allow_html=True)


def render_anukramani_plaque(
    rishi: str | list[str] | None,
    devata: str | list[str] | None,
    chandas: str | None,
    licenses: list[str] | None = None,
) -> None:
    """Render a structured, clean Mantra Details plaque using accessible labels: Seer, Deity, Metre."""
    rishi_txt = ", ".join(rishi) if isinstance(rishi, list) else (rishi or "Missing")
    devata_txt = ", ".join(devata) if isinstance(devata, list) else (devata or "Missing")
    chandas_txt = chandas or "Missing"

    badges = [
        f'<div class="vq-anukramani-item"><span class="vq-anukramani-key">Seer</span><span class="vq-anukramani-val">{html.escape(rishi_txt)}</span></div>',
        f'<div class="vq-anukramani-item"><span class="vq-anukramani-key">Deity</span><span class="vq-anukramani-val">{html.escape(devata_txt)}</span></div>',
        f'<div class="vq-anukramani-item"><span class="vq-anukramani-key">Metre</span><span class="vq-anukramani-val">{html.escape(chandas_txt)}</span></div>',
    ]
    lic_spans = ""
    if licenses:
        lic_badges = "".join(
            f'<span class="vq-badge vq-badge-license">{html.escape(lic)}</span>'
            for lic in licenses
        )
        lic_spans = f'<div style="margin-left:auto;display:flex;gap:0.3rem;">{lic_badges}</div>'

    html_out = f'<div class="vq-anukramani-plaque">{"".join(badges)}{lic_spans}</div>'
    st.markdown(html_out, unsafe_allow_html=True)


def render_single_indian_translation(
    canonical_id: str,
    translation_text: str | None = None,
) -> None:
    """Render the single designated Indian translation directly alongside the Sanskrit mantra.

    Strictly satisfies the requirement: ONE translation source only, authored by an Indian scholar.
    Designated authority: Pandit Shripad Damodar Satvalekar, 'Rigveda Ka Subodh Bhashya' (Swadhyay Mandal, Pardi).
    Reports copyright status under Section 22 of the Indian Copyright Act 1957 without foreign substitution
    or synthetic AI hallucination.
    """
    if translation_text:
        st.markdown(
            f"""
            <div class="vq-indian-translation-card">
                <div class="vq-indian-card-header">
                    <div class="vq-indian-card-title">ऋग्वेद का सुबोध भाष्य · हिन्दी अनुवाद</div>
                    <div class="vq-indian-card-meta">पण्डित श्रीपाद दामोदर सातवलेकर (स्वाध्याय मण्डल, पारडी)</div>
                </div>
                <div class="vq-indian-translation-body">
                    {html.escape(translation_text)}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            f"""
            <div class="vq-indian-translation-card">
                <div class="vq-indian-card-header">
                    <div class="vq-indian-card-title">भाष्य एवं अनुवाद · Indian Translation</div>
                    <div class="vq-indian-card-meta">पण्डित श्रीपाद दामोदर सातवलेकर · ऋग्वेद का सुबोध भाष्य (स्वाध्याय मण्डल, पारडी)</div>
                </div>
                <div class="vq-indian-limitation-box">
                    <div class="vq-limitation-badge">Sole Designated Translation Source: Pt. S.D. Satvalekar (Subodh Bhashya)</div>
                    <div class="vq-limitation-content">
                        <p><b>Designated Authority:</b> <i>Rigveda Ka Subodh Bhashya</i> (4 volumes) by <b>पण्डित श्रीपाद दामोदर सातवलेकर</b> is the designated sole Indian translation for the primary reading experience.</p>
                        <p><b>Copyright Protection:</b> Under Section 22 of the <b>Indian Copyright Act, 1957</b> (term: author's life [1867–1968] + 60 years), copyright on this literary work subsists through <b>December 31, 2028</b>. It enters the public domain on January 1, 2029.</p>
                        <p><b>Scholarly Integrity & Authenticity:</b> In strict observance of Indian copyright law and Vedic textual authenticity, VedaQuery <b>does not scrape unlicensed texts</b>, <b>excludes foreign translations</b> from this reading interface, and <b>strictly refuses to fabricate synthetic AI translations</b> as a substitute. The authentic Hindi text will be integrated here upon formal licensing or public domain entry.</p>
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_hindi_translation_status_card() -> None:
    """Backwards-compatible alias for render_single_indian_translation."""
    render_single_indian_translation(canonical_id="")
