"""Drishti Streamlit navigation entry point."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

st.set_page_config(
    page_title="Drishti — Retinal Screening Prototype",
    page_icon="👁️",
    layout="wide",
)

from ui.styles import inject_custom_css

inject_custom_css()

home_page = st.Page("ui/home.py", title="Home", icon="🏠", default=True)
screening_page = st.Page("ui/screening.py", title="Screening", icon="🔬")
performance_page = st.Page("ui/performance.py", title="Model Performance", icon="📊")
about_page = st.Page("ui/about.py", title="About", icon="ℹ️")

pg = st.navigation([home_page, screening_page, performance_page, about_page])
pg.run()
