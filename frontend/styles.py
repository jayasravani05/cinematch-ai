"""Netflix-inspired dark theme CSS for CineMatch AI Streamlit frontend."""

import streamlit as st


def inject_cinematic_styles() -> None:
    st.markdown(
        """
<style>
@import url('https://fonts.googleapis.com/css2?family=Bebas+Neue&family=Inter:wght@400;500;600;700;800&display=swap');

:root {
    --nf-black: #141414;
    --nf-card: #181818;
    --nf-red: #E50914;
    --nf-red-hover: #F40612;
    --nf-amber: #F5C518;
    --nf-green: #46D369;
    --nf-text: #FFFFFF;
    --nf-muted: #B3B3B3;
}

/* Fix white Streamlit header bar & dark text contrast */
header[data-testid="stHeader"] {
    background: rgba(20, 20, 20, 0.92) !important;
    border-bottom: 1px solid rgba(255, 255, 255, 0.06) !important;
}
header[data-testid="stHeader"] * {
    color: #E5E5E5 !important;
}
[data-testid="stToolbar"] {
    color: #E5E5E5 !important;
}

html, body, .stApp, [class*="css"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    background-color: #141414 !important;
    color: #FFFFFF !important;
}

[data-testid="stSidebar"] {
    background-color: #0F0F0F !important;
    border-right: 1px solid rgba(255, 255, 255, 0.08) !important;
}
[data-testid="stSidebar"] * {
    color: #E5E5E5 !important;
}

/* Fix selectbox / input contrast in dark mode */
[data-baseweb="select"] > div,
[data-baseweb="input"] > div,
.stTextInput input {
    background-color: #242424 !important;
    color: #FFFFFF !important;
    border-color: rgba(255, 255, 255, 0.22) !important;
}

.block-container {
    padding-top: 2.2rem !important;
    padding-bottom: 3rem !important;
    max-width: 1460px !important;
}

/* Netflix Top Brand Bar */
.nf-brand {
    font-family: 'Bebas Neue', sans-serif;
    font-size: 2.15rem;
    letter-spacing: 2px;
    color: #E50914 !important;
    line-height: 1;
}
.nf-ai-pill {
    font-family: 'Inter', sans-serif;
    font-size: 0.62rem;
    font-weight: 800;
    background: #E50914;
    color: #FFFFFF !important;
    padding: 2px 6px;
    border-radius: 3px;
    vertical-align: middle;
    margin-left: 4px;
}

/* Full-Bleed Netflix Hero Billboard */
.nf-billboard {
    position: relative;
    border-radius: 10px;
    overflow: hidden;
    min-height: 390px;
    display: flex;
    align-items: flex-end;
    padding: 2.4rem 2.6rem;
    margin-bottom: 1.5rem;
    background-size: cover;
    background-position: center 22%;
    box-shadow: 0 22px 48px rgba(0, 0, 0, 0.75);
}
.nf-billboard-overlay {
    position: absolute;
    inset: 0;
    background: linear-gradient(90deg, rgba(20,20,20,0.95) 0%, rgba(20,20,20,0.62) 48%, rgba(20,20,20,0.12) 100%),
                linear-gradient(0deg, rgba(20,20,20,0.98) 0%, rgba(20,20,20,0.25) 55%, rgba(20,20,20,0) 100%);
}
.nf-billboard-content {
    position: relative;
    z-index: 2;
    max-width: 640px;
}
.nf-billboard-tag {
    color: #E5E5E5;
    font-size: 0.78rem;
    font-weight: 700;
    letter-spacing: 2px;
    text-transform: uppercase;
    margin-bottom: 6px;
}
.nf-billboard h1 {
    font-size: 2.55rem;
    font-weight: 800;
    color: #FFFFFF !important;
    margin: 0 0 10px 0;
    line-height: 1.08;
}
.nf-billboard-meta {
    font-size: 0.92rem;
    font-weight: 600;
    margin-bottom: 10px;
    color: #E5E5E5;
}
.nf-match {
    color: #46D369 !important;
    font-weight: 700;
    margin-right: 10px;
}
.nf-billboard p {
    color: #D4D4D4 !important;
    font-size: 0.96rem;
    line-height: 1.45;
    margin: 0;
}

/* Netflix Movie Poster Cards */
.nf-card-frame {
    background: #181818;
    border-radius: 6px;
    overflow: hidden;
    border: 1px solid rgba(255, 255, 255, 0.06);
    transition: transform 0.22s ease, box-shadow 0.22s ease, border-color 0.22s ease;
    margin-bottom: 6px;
}
.nf-card-frame:hover {
    transform: translateY(-4px) scale(1.02);
    border-color: rgba(255, 255, 255, 0.28);
    box-shadow: 0 14px 32px rgba(0, 0, 0, 0.85);
}
.nf-card-body {
    padding: 8px 10px 9px 10px;
}
.movie-title {
    font-size: 0.9rem;
    font-weight: 600;
    line-height: 1.2rem;
    height: 2.4rem;
    overflow: hidden;
    color: #FFFFFF !important;
}
.movie-meta {
    display: flex;
    justify-content: space-between;
    align-items: center;
    font-size: 0.76rem;
    color: #B3B3B3 !important;
    margin-top: 4px;
}
.rating-pill {
    color: #F5C518 !important;
    font-weight: 700;
}
.explain-pill {
    background: rgba(59, 130, 246, 0.12);
    border-left: 2px solid #60A5FA;
    color: #BFDBFE !important;
    border-radius: 3px;
    padding: 5px 7px;
    font-size: 0.73rem;
    line-height: 1.05rem;
    margin-top: 6px;
    min-height: 2.4rem;
}
.overview-snippet {
    color: #A3A3A3 !important;
    font-size: 0.75rem;
    line-height: 1.1rem;
    max-height: 3.3rem;
    overflow: hidden;
    margin-top: 5px;
}
.poster-placeholder {
    width: 100%;
    aspect-ratio: 2 / 3;
    background: linear-gradient(145deg, #262626, #141414);
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    color: #A3A3A3;
    font-size: 0.82rem;
    text-align: center;
    padding: 12px;
}
.detail-card {
    background: #181818;
    border: 1px solid rgba(255, 255, 255, 0.08);
    border-radius: 8px;
    padding: 1.35rem;
}
.genre-chip {
    display: inline-block;
    background: rgba(255, 255, 255, 0.10);
    border: 1px solid rgba(255, 255, 255, 0.16);
    color: #FFFFFF !important;
    border-radius: 999px;
    padding: 3px 12px;
    font-size: 0.78rem;
    margin-right: 6px;
    margin-bottom: 6px;
}
.small-muted {
    color: #B3B3B3 !important;
    font-size: 0.9rem;
}

/* Netflix Buttons */
.stButton > button {
    border-radius: 4px !important;
    border: 1px solid rgba(255, 255, 255, 0.18) !important;
    background: #262626 !important;
    color: #FFFFFF !important;
    font-weight: 600 !important;
    transition: all 0.16s ease !important;
}
.stButton > button:hover {
    background: #363636 !important;
    border-color: #FFFFFF !important;
}
.stButton > button[kind="primary"] {
    background: #E50914 !important;
    border-color: #E50914 !important;
    color: #FFFFFF !important;
}
.stButton > button[kind="primary"]:hover {
    background: #F40612 !important;
    border-color: #F40612 !important;
}

[data-testid="stMetric"] {
    background: #181818 !important;
    border: 1px solid rgba(255, 255, 255, 0.08) !important;
    border-radius: 6px !important;
    padding: 12px 16px !important;
}
[data-testid="stMetric"] * {
    color: #FFFFFF !important;
}

/* Tabs Netflix underline */
.stTabs [data-baseweb="tab-list"] {
    gap: 18px;
    border-bottom: 1px solid rgba(255, 255, 255, 0.10);
}
.stTabs [data-baseweb="tab"] {
    color: #B3B3B3 !important;
    font-weight: 600;
}
.stTabs [aria-selected="true"] {
    color: #FFFFFF !important;
}
</style>
""",
        unsafe_allow_html=True,
    )
