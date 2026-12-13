"""Launch the interactive research note with streamlit run app.py."""

import streamlit as st
import torch

from dashboard.paper import render


st.set_page_config(page_title="Learning how heat moves", layout="centered")
torch.set_num_threads(1)

# A restrained reading layout keeps the narrative primary and figures legible.
# Streamlit's own columns and widgets continue to adapt to narrow screens.
st.markdown(
    """
    <style>
        .stApp { background: #fffefa; }
        .block-container { max-width: 1080px; padding-top: 3rem; padding-bottom: 5rem; }
        h1, h2, h3 { color: #253348; }
        h1 { font-family: Georgia, serif !important; font-size: clamp(2.5rem, 5vw, 4rem) !important; }
        h2 { font-family: Georgia, serif !important; margin-top: 0 !important; }
        p { line-height: 1.8; }
        .eyebrow { letter-spacing: 0.14em; color: #96634b; font-size: 0.72rem; }
        .research-question { font-family: Georgia, serif; font-size: clamp(1.25rem, 2.3vw, 1.7rem) !important;
                             line-height: 1.55; color: #3c4b5b; margin: 0.8rem 0 1.7rem; }
        .section-number { color: #b84b36; border-top: 1px solid #e5dfd4; padding-top: 1.6rem;
                          margin-top: 2.6rem; margin-bottom: 0; font-size: 0.8rem; letter-spacing: 0.15em; }
        [data-testid="stMetricValue"] { font-size: clamp(1.15rem, 2.2vw, 1.9rem); }
        [data-testid="stCode"] { border: 1px solid #e5dfd4; }
    </style>
    """,
    unsafe_allow_html=True,
)

render()
