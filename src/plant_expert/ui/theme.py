"""Minimal Apple-inspired organic theme and reusable UI helpers for Streamlit."""
from __future__ import annotations

import html
import streamlit as st

APPLE_ORGANIC_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Be+Vietnam+Pro:wght@400;500;600;700&display=swap');

:root {
    --apple-bg: #F5F5F7;
    --apple-surface: #FFFFFF;
    --apple-surface-subtle: #F9F9FB;
    --apple-fill: #EFEFF2;
    --apple-fill-hover: #E6E6EB;
    --apple-green: #1D6F42;
    --apple-green-hover: #165934;
    --apple-green-soft: #EAF4EE;
    --apple-amber: #B26A00;
    --apple-amber-soft: #FFF4E5;
    --apple-text: #1D1D1F;
    --apple-secondary: #6E6E73;
    --apple-tertiary: #86868B;
    --apple-border: rgba(29, 29, 31, 0.08);
    --apple-border-strong: rgba(29, 29, 31, 0.14);
    --apple-shadow: 0 2px 14px rgba(0, 0, 0, 0.04);
}

html, body, [class*="css"], .stApp {
    font-family: -apple-system, BlinkMacSystemFont, 'SF Pro Display', 'SF Pro Text',
                 'Be Vietnam Pro', 'Helvetica Neue', sans-serif;
    color: var(--apple-text);
    -webkit-font-smoothing: antialiased;
    -moz-osx-font-smoothing: grayscale;
}

.stApp {
    background-color: var(--apple-bg);
}

.block-container {
    padding-top: 1.5rem !important;
    padding-bottom: 2.5rem !important;
    max-width: 1400px;
}

#MainMenu { visibility: hidden; }
footer { visibility: hidden; }
header[data-testid="stHeader"] {
    background: rgba(245, 245, 247, 0.78);
    backdrop-filter: saturate(180%) blur(18px);
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background-color: #FBFBFD;
    border-right: 1px solid var(--apple-border);
}

section[data-testid="stSidebar"] .block-container {
    padding-top: 1.35rem !important;
}

.sidebar-brand {
    padding: 0.25rem 0 1rem 0;
    margin-bottom: 0.9rem;
    border-bottom: 1px solid var(--apple-border);
}

.sidebar-brand-eyebrow {
    font-size: 0.7rem;
    font-weight: 600;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: var(--apple-green);
    margin: 0 0 0.25rem 0;
}

.sidebar-brand-title {
    font-size: 1.15rem;
    font-weight: 700;
    letter-spacing: -0.02em;
    color: var(--apple-text);
    margin: 0 0 0.25rem 0;
}

.sidebar-brand-sub {
    font-size: 0.8rem;
    line-height: 1.45;
    color: var(--apple-secondary);
    margin: 0;
}

.sidebar-section-label {
    font-size: 0.72rem;
    font-weight: 600;
    letter-spacing: 0.05em;
    text-transform: uppercase;
    color: var(--apple-tertiary);
    margin: 1rem 0 0.5rem 0;
}

.status-list {
    display: flex;
    flex-direction: column;
    gap: 0.35rem;
    margin-bottom: 0.75rem;
}

.status-item {
    display: flex;
    align-items: center;
    justify-content: space-between;
    background: var(--apple-surface);
    border: 1px solid var(--apple-border);
    border-radius: 11px;
    padding: 0.52rem 0.75rem;
    font-size: 0.81rem;
}

.status-name {
    font-weight: 500;
    color: var(--apple-text);
}

.status-pill {
    display: inline-flex;
    align-items: center;
    gap: 0.38rem;
    font-size: 0.74rem;
    font-weight: 500;
    color: var(--apple-secondary);
    white-space: nowrap;
}

.status-dot {
    width: 7px;
    height: 7px;
    border-radius: 50%;
    display: inline-block;
}

.status-dot.ok {
    background: #248A3D;
}

.status-dot.warn {
    background: #C97A00;
}

.farmer-tip-box {
    background: var(--apple-bg);
    border-radius: 12px;
    padding: 0.8rem 0.9rem;
    font-size: 0.8rem;
    line-height: 1.55;
    color: var(--apple-secondary);
}

.farmer-tip-box strong {
    color: var(--apple-text);
    font-weight: 600;
}

/* Minimal Apple Hero */
.apple-hero {
    background: var(--apple-surface);
    border: 1px solid var(--apple-border);
    border-radius: 22px;
    padding: 1.6rem 2rem;
    margin-bottom: 1.25rem;
    box-shadow: var(--apple-shadow);
    display: flex;
    flex-wrap: wrap;
    align-items: flex-end;
    justify-content: space-between;
    gap: 1rem;
}

.apple-hero-main {
    max-width: 720px;
}

.apple-hero-eyebrow {
    font-size: 0.74rem;
    font-weight: 600;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: var(--apple-green);
    margin: 0 0 0.35rem 0;
}

.apple-hero-title {
    font-size: 2rem;
    font-weight: 700;
    letter-spacing: -0.03em;
    line-height: 1.15;
    color: var(--apple-text);
    margin: 0 0 0.45rem 0;
}

.apple-hero-desc {
    font-size: 0.94rem;
    line-height: 1.5;
    color: var(--apple-secondary);
    margin: 0;
}

.apple-hero-meta {
    display: flex;
    flex-wrap: wrap;
    gap: 0.45rem;
}

.apple-chip {
    display: inline-flex;
    align-items: center;
    gap: 0.4rem;
    background: var(--apple-bg);
    color: var(--apple-text);
    border-radius: 999px;
    padding: 0.36rem 0.82rem;
    font-size: 0.78rem;
    font-weight: 500;
}

/* Bento Cards */
div[data-testid="stVerticalBlockBorderWrapper"] {
    background: var(--apple-surface);
    border: 1px solid var(--apple-border) !important;
    border-radius: 20px !important;
    box-shadow: var(--apple-shadow);
    padding: 0.45rem 0.5rem;
}

.panel-header {
    padding-bottom: 0.75rem;
    margin-bottom: 0.85rem;
    border-bottom: 1px solid var(--apple-border);
}

.panel-title {
    font-size: 1.15rem;
    font-weight: 700;
    letter-spacing: -0.02em;
    color: var(--apple-text);
    margin: 0 0 0.2rem 0;
}

.panel-subtitle {
    font-size: 0.84rem;
    color: var(--apple-secondary);
    margin: 0;
    line-height: 1.45;
}

/* File uploader */
div[data-testid="stFileUploaderDropzone"] {
    background: var(--apple-surface-subtle);
    border: 1px dashed var(--apple-border-strong) !important;
    border-radius: 14px !important;
    padding: 1.05rem !important;
    transition: border-color 0.2s ease, background-color 0.2s ease;
}

div[data-testid="stFileUploaderDropzone"]:hover {
    border-color: var(--apple-green) !important;
    background: #F4F9F6;
}

/* Detection summary */
.detect-summary {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 0.55rem;
    margin: 0.85rem 0 0.9rem 0;
}

.detect-card {
    background: var(--apple-bg);
    border-radius: 14px;
    padding: 0.7rem 0.8rem;
}

.detect-card.healthy {
    background: var(--apple-green-soft);
}

.detect-card.alert {
    background: var(--apple-amber-soft);
}

.detect-label {
    font-size: 0.7rem;
    font-weight: 600;
    letter-spacing: 0.04em;
    text-transform: uppercase;
    color: var(--apple-secondary);
    margin-bottom: 0.22rem;
}

.detect-value {
    font-size: 0.94rem;
    font-weight: 600;
    letter-spacing: -0.01em;
    color: var(--apple-text);
    line-height: 1.3;
}

.photo-guide {
    background: var(--apple-bg);
    border-radius: 14px;
    padding: 0.95rem 1.05rem;
    margin-top: 0.65rem;
}

.photo-guide-title {
    font-size: 0.84rem;
    font-weight: 600;
    color: var(--apple-text);
    margin: 0 0 0.45rem 0;
}

.photo-guide ul {
    margin: 0;
    padding-left: 1.1rem;
    font-size: 0.81rem;
    color: var(--apple-secondary);
    line-height: 1.55;
}

/* Context banner in chat */
.context-banner {
    background: var(--apple-green-soft);
    border-radius: 12px;
    padding: 0.72rem 0.95rem;
    margin-bottom: 0.8rem;
    font-size: 0.84rem;
    color: var(--apple-text);
    line-height: 1.45;
}

/* Welcome card */
.chat-welcome {
    background: var(--apple-bg);
    border-radius: 16px;
    padding: 1.2rem 1.25rem;
    margin-bottom: 0.8rem;
}

.chat-welcome h4 {
    font-size: 1rem;
    font-weight: 600;
    letter-spacing: -0.015em;
    color: var(--apple-text);
    margin: 0 0 0.35rem 0;
}

.chat-welcome p {
    font-size: 0.85rem;
    color: var(--apple-secondary);
    margin: 0;
    line-height: 1.55;
}

/* Chat messages - crisp Apple style without icon clutter */
div[data-testid="stChatMessage"] {
    background: var(--apple-surface-subtle);
    border: 1px solid var(--apple-border);
    border-radius: 16px;
    padding: 0.85rem 1.05rem;
    margin-bottom: 0.65rem;
}

div[data-testid="stChatMessage"] [data-testid^="chatAvatarIcon"] {
    display: none !important;
}

/* Buttons */
.stButton > button {
    border-radius: 11px !important;
    border: 1px solid var(--apple-border) !important;
    background: var(--apple-surface-subtle) !important;
    color: var(--apple-text) !important;
    font-weight: 500 !important;
    font-size: 0.82rem !important;
    padding: 0.45rem 0.78rem !important;
    transition: background-color 0.16s ease, border-color 0.16s ease, color 0.16s ease !important;
    text-align: left !important;
}

.stButton > button:hover {
    background: var(--apple-fill) !important;
    border-color: var(--apple-border-strong) !important;
    color: var(--apple-text) !important;
}

.stButton > button[kind="primary"] {
    background: var(--apple-green) !important;
    border-color: var(--apple-green) !important;
    color: #FFFFFF !important;
    font-weight: 600 !important;
}

.stButton > button[kind="primary"]:hover {
    background: var(--apple-green-hover) !important;
    border-color: var(--apple-green-hover) !important;
    color: #FFFFFF !important;
}

/* Chat input */
div[data-testid="stChatInput"] {
    border-radius: 14px !important;
}

/* Expander */
details[data-testid="stExpander"] {
    background: var(--apple-bg);
    border: 1px solid var(--apple-border) !important;
    border-radius: 12px !important;
}

/* Chat history sidebar */
.history-panel-header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 0.5rem;
    padding-bottom: 0.65rem;
    margin-bottom: 0.7rem;
    border-bottom: 1px solid var(--apple-border);
}

.history-panel-title {
    font-size: 0.92rem;
    font-weight: 700;
    letter-spacing: -0.015em;
    color: var(--apple-text);
    margin: 0;
}

.history-count-badge {
    font-size: 0.72rem;
    font-weight: 600;
    background: var(--apple-bg);
    color: var(--apple-secondary);
    padding: 0.16rem 0.55rem;
    border-radius: 999px;
}

.history-empty {
    background: var(--apple-bg);
    border-radius: 12px;
    padding: 0.9rem 0.8rem;
    font-size: 0.8rem;
    color: var(--apple-secondary);
    line-height: 1.5;
    text-align: center;
    margin-top: 0.5rem;
}

@media (max-width: 768px) {
    .apple-hero {
        padding: 1.2rem 1.25rem;
    }
    .apple-hero-title {
        font-size: 1.5rem;
    }
    .detect-summary {
        grid-template-columns: 1fr;
    }
}
</style>
"""


def inject_farmer_theme() -> None:
    """Inject the minimal Apple-inspired organic CSS theme."""
    st.markdown(APPLE_ORGANIC_CSS, unsafe_allow_html=True)


def render_hero_banner(*, has_detector: bool, use_doc_rag: bool, crop_choice: str) -> None:
    """Render the clean Apple-style header."""
    detector_dot = "ok" if has_detector else "warn"
    detector_text = "Nhận diện lá: Sẵn sàng" if has_detector else "Nhận diện lá: Chưa kích hoạt"
    rag_dot = "ok" if use_doc_rag else "warn"
    rag_text = "GraphRAG: Đang bật" if use_doc_rag else "GraphRAG: Tắt"
    st.markdown(
        f"""
        <div class="apple-hero">
            <div class="apple-hero-main">
                <div class="apple-hero-eyebrow">Nông nghiệp thông minh</div>
                <h1 class="apple-hero-title">Trợ lý cây trồng</h1>
                <p class="apple-hero-desc">
                    Nhận diện dấu hiệu sâu bệnh qua ảnh lá và tư vấn kỹ thuật canh tác dựa trên tài liệu bảo vệ thực vật cùng đồ thị tri thức.
                </p>
            </div>
            <div class="apple-hero-meta">
                <span class="apple-chip"><span class="status-dot {detector_dot}"></span>{detector_text}</span>
                <span class="apple-chip"><span class="status-dot {rag_dot}"></span>{rag_text}</span>
                <span class="apple-chip">Cây trồng: {html.escape(crop_choice)}</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_sidebar_brand() -> None:
    """Render the minimal brand header at the top of the sidebar."""
    st.markdown(
        """
        <div class="sidebar-brand">
            <div class="sidebar-brand-eyebrow">Plant Expert</div>
            <div class="sidebar-brand-title">Sổ tay nhà nông</div>
            <p class="sidebar-brand-sub">
                Tra cứu bệnh hại, hoạt chất bảo vệ thực vật và quy trình chăm sóc cây trồng.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_status_cards(items: list[tuple[str, bool, str, str]]) -> None:
    """Render clean status rows with minimal indicator dots."""
    rows = []
    for label, is_ready, ready_text, fallback_text in items:
        dot_cls = "ok" if is_ready else "warn"
        badge = ready_text if is_ready else fallback_text
        rows.append(
            f'<div class="status-item">'
            f'<span class="status-name">{html.escape(label)}</span>'
            f'<span class="status-pill"><span class="status-dot {dot_cls}"></span>{html.escape(badge)}</span>'
            f"</div>"
        )
    st.markdown(f'<div class="status-list">{"".join(rows)}</div>', unsafe_allow_html=True)


def render_panel_header(title: str, subtitle: str) -> None:
    """Render a clean typography-only header inside a card."""
    st.markdown(
        f"""
        <div class="panel-header">
            <div class="panel-title">{html.escape(title)}</div>
            <p class="panel-subtitle">{html.escape(subtitle)}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
