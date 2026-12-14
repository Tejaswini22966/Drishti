"""Shared medical UI styles, eye-style SVG logo, animations, and card helpers."""

from __future__ import annotations

import streamlit as st

PALETTE = {
    "background": "#F6F8FC",
    "card": "#FFFFFF",
    "brand_blue": "#155EEF",
    "navy_text": "#101828",
    "secondary_text": "#475467",
    "muted_text": "#667085",
    "border": "#E4E7EC",
    "teal": "#0D9488",
    "success": "#16A34A",
    "warning": "#F59E0B",
    "error": "#DC2626",
}


def inject_custom_css() -> None:
    """Inject clean high-contrast CSS with subtle, lively medical animations."""
    st.markdown(
        f"""
        <style>
        @keyframes fadeSlideUp {{
            from {{ opacity: 0; transform: translateY(8px); }}
            to {{ opacity: 1; transform: translateY(0); }}
        }}
        @keyframes fillWidth {{
            from {{ width: 0%; }}
        }}
        @keyframes pulseDot {{
            0%, 100% {{ transform: scale(1); opacity: 1; }}
            50% {{ transform: scale(1.35); opacity: 0.65; }}
        }}

        /* Force crisp light medical palette regardless of OS dark mode */
        html, body, .stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"] {{
            background-color: {PALETTE["background"]} !important;
            color: {PALETTE["navy_text"]} !important;
            font-family: "Inter", -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
        }}
        [data-testid="stHeader"] {{
            background-color: rgba(246, 248, 252, 0.9) !important;
            backdrop-filter: blur(8px);
        }}
        h1, h2, h3, h4, h5, h6, p, li, label, span {{
            color: inherit;
        }}

        /* Sidebar */
        [data-testid="stSidebar"] {{
            background-color: #FFFFFF !important;
            border-right: 1px solid {PALETTE["border"]} !important;
        }}
        [data-testid="stSidebar"] a {{
            border-radius: 10px !important;
            color: {PALETTE["navy_text"]} !important;
            transition: background-color 0.16s ease, transform 0.16s ease;
        }}
        [data-testid="stSidebar"] a:hover {{
            background-color: #F2F4F7 !important;
            transform: translateX(2px);
        }}
        [data-testid="stSidebar"] a[aria-current="page"] {{
            background-color: #EFF4FF !important;
            color: {PALETTE["brand_blue"]} !important;
            font-weight: 600 !important;
        }}
        [data-testid="stSidebar"] span {{
            color: {PALETTE["navy_text"]} !important;
        }}
        [data-testid="stSidebar"] a[aria-current="page"] span {{
            color: {PALETTE["brand_blue"]} !important;
        }}

        /* Buttons: always visible text at rest and on hover */
        .stButton > button,
        .stDownloadButton > button,
        [data-testid="stBaseButton-secondary"],
        [data-testid="stBaseButton-primary"] {{
            border-radius: 10px !important;
            font-weight: 600 !important;
            padding: 0.55rem 1.05rem !important;
            transition: transform 0.16s ease, box-shadow 0.16s ease, background-color 0.16s ease, border-color 0.16s ease !important;
        }}
        [data-testid="stBaseButton-primary"] {{
            background: linear-gradient(135deg, #155EEF 0%, #0F4CD4 100%) !important;
            color: #FFFFFF !important;
            border: 1px solid #155EEF !important;
            box-shadow: 0 2px 6px rgba(21, 94, 239, 0.22) !important;
        }}
        [data-testid="stBaseButton-primary"]:hover {{
            transform: translateY(-1px);
            box-shadow: 0 6px 14px rgba(21, 94, 239, 0.28) !important;
            color: #FFFFFF !important;
        }}
        [data-testid="stBaseButton-primary"] p,
        [data-testid="stBaseButton-primary"] span {{
            color: #FFFFFF !important;
        }}
        [data-testid="stBaseButton-secondary"],
        .stDownloadButton > button {{
            background-color: #FFFFFF !important;
            color: {PALETTE["navy_text"]} !important;
            border: 1px solid #D0D5DD !important;
            box-shadow: 0 1px 2px rgba(16, 24, 40, 0.05) !important;
        }}
        [data-testid="stBaseButton-secondary"]:hover,
        .stDownloadButton > button:hover {{
            background-color: #EFF4FF !important;
            border-color: {PALETTE["brand_blue"]} !important;
            color: {PALETTE["brand_blue"]} !important;
            transform: translateY(-1px);
            box-shadow: 0 4px 12px rgba(21, 94, 239, 0.12) !important;
        }}
        [data-testid="stBaseButton-secondary"] p,
        [data-testid="stBaseButton-secondary"] span,
        .stDownloadButton > button p,
        .stDownloadButton > button span {{
            color: inherit !important;
        }}

        /* Metric cards: high contrast white cards */
        [data-testid="stMetric"] {{
            background-color: #FFFFFF !important;
            border: 1px solid {PALETTE["border"]} !important;
            border-radius: 12px !important;
            padding: 0.95rem 1.1rem !important;
            box-shadow: 0 1px 3px rgba(16, 24, 40, 0.05) !important;
            transition: transform 0.18s ease, box-shadow 0.18s ease;
        }}
        [data-testid="stMetric"]:hover {{
            transform: translateY(-2px);
            box-shadow: 0 6px 16px rgba(16, 24, 40, 0.08) !important;
        }}
        [data-testid="stMetricLabel"],
        [data-testid="stMetricLabel"] p {{
            color: {PALETTE["muted_text"]} !important;
            font-weight: 600 !important;
            font-size: 0.86rem !important;
        }}
        [data-testid="stMetricValue"],
        [data-testid="stMetricValue"] div {{
            color: {PALETTE["navy_text"]} !important;
            font-weight: 700 !important;
        }}

        /* File uploader */
        [data-testid="stFileUploaderDropzone"] {{
            background-color: #FFFFFF !important;
            border: 1.5px dashed #84ADFF !important;
            border-radius: 12px !important;
            color: {PALETTE["navy_text"]} !important;
            transition: border-color 0.18s ease, background-color 0.18s ease;
        }}
        [data-testid="stFileUploaderDropzone"]:hover {{
            border-color: {PALETTE["brand_blue"]} !important;
            background-color: #F8FAFF !important;
        }}
        [data-testid="stFileUploaderDropzone"] span,
        [data-testid="stFileUploaderDropzone"] small,
        [data-testid="stFileUploaderDropzone"] p {{
            color: {PALETTE["secondary_text"]} !important;
        }}
        [data-testid="stFileUploaderDropzone"] button {{
            background-color: #EFF4FF !important;
            color: {PALETTE["brand_blue"]} !important;
            border: 1px solid #B2DDFF !important;
            font-weight: 600 !important;
        }}
        [data-testid="stFileUploaderFileName"],
        [data-testid="stFileUploaderFile"] small {{
            color: {PALETTE["navy_text"]} !important;
        }}

        /* Checkboxes, captions, expanders */
        [data-testid="stCheckbox"] label p {{
            color: {PALETTE["navy_text"]} !important;
            font-weight: 500;
        }}
        [data-testid="stCaptionContainer"] p {{
            color: {PALETTE["muted_text"]} !important;
        }}

        /* Custom cards & animations */
        .drishti-fade {{
            animation: fadeSlideUp 0.32s ease-out;
        }}
        .drishti-pill {{
            display: inline-flex;
            align-items: center;
            gap: 0.45rem;
            padding: 0.28rem 0.78rem;
            border-radius: 999px;
            background-color: #ECFDF3;
            border: 1px solid #ABEFC6;
            color: #027A48;
            font-size: 0.8rem;
            font-weight: 600;
            margin-bottom: 0.65rem;
        }}
        .drishti-pulse-dot {{
            width: 8px;
            height: 8px;
            border-radius: 50%;
            background-color: {PALETTE["teal"]};
            display: inline-block;
            animation: pulseDot 2s infinite ease-in-out;
        }}
        .drishti-card {{
            background-color: {PALETTE["card"]};
            border: 1px solid {PALETTE["border"]};
            border-radius: 12px;
            padding: 1.15rem 1.3rem;
            box-shadow: 0 1px 3px rgba(16, 24, 40, 0.05);
            margin-bottom: 0.9rem;
            transition: transform 0.18s ease, box-shadow 0.18s ease, border-color 0.18s ease;
            animation: fadeSlideUp 0.3s ease-out;
        }}
        .drishti-card:hover {{
            transform: translateY(-2px);
            box-shadow: 0 8px 20px rgba(16, 24, 40, 0.08);
            border-color: #CBD5E1;
        }}
        .drishti-card-equal {{
            min-height: 158px;
        }}
        .drishti-card h4 {{
            margin-top: 0;
            margin-bottom: 0.45rem;
            color: {PALETTE["navy_text"]};
            font-weight: 700;
        }}
        .drishti-muted {{
            color: {PALETTE["secondary_text"]};
            font-size: 0.93rem;
            line-height: 1.5;
            margin-bottom: 0;
        }}
        .drishti-step-tag {{
            display: inline-block;
            font-size: 0.75rem;
            font-weight: 700;
            color: {PALETTE["brand_blue"]};
            background-color: #EFF4FF;
            border: 1px solid #D1E0FF;
            border-radius: 6px;
            padding: 0.12rem 0.5rem;
            margin-bottom: 0.45rem;
        }}
        .drishti-badge {{
            display: inline-block;
            padding: 0.25rem 0.72rem;
            border-radius: 999px;
            font-weight: 600;
            font-size: 0.85rem;
        }}
        .badge-routine {{
            background-color: #ECFDF3;
            color: #027A48;
            border: 1px solid #ABEFC6;
        }}
        .badge-soon {{
            background-color: #FFFAEB;
            color: #B54708;
            border: 1px solid #FEDF89;
        }}
        .badge-urgent {{
            background-color: #FEF3F2;
            color: #B42318;
            border: 1px solid #FECDCA;
        }}
        .badge-neutral {{
            background-color: #EFF4FF;
            color: {PALETTE["brand_blue"]};
            border: 1px solid #D1E0FF;
        }}
        .prob-row {{
            margin-bottom: 0.65rem;
        }}
        .prob-label-row {{
            display: flex;
            justify-content: space-between;
            font-size: 0.92rem;
            margin-bottom: 0.25rem;
            color: {PALETTE["navy_text"]};
        }}
        .prob-track {{
            width: 100%;
            height: 11px;
            background-color: #EEF2F6;
            border-radius: 999px;
            overflow: hidden;
        }}
        .prob-fill {{
            height: 100%;
            border-radius: 999px;
            background: linear-gradient(90deg, {PALETTE["brand_blue"]} 0%, #3B82F6 100%);
            animation: fillWidth 0.55s ease-out;
        }}
        .prob-fill-secondary {{
            background: linear-gradient(90deg, {PALETTE["teal"]} 0%, #14B8A6 100%);
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def eye_logo_svg(size: int = 44) -> str:
    """Return a clean, original eye-style SVG logo."""
    return (
        f'<svg width="{size}" height="{size}" viewBox="0 0 48 48" fill="none" '
        f'xmlns="http://www.w3.org/2000/svg" aria-label="Drishti logo">'
        f'<rect width="48" height="48" rx="12" fill="#EFF4FF"/>'
        f'<path d="M8 24C12 16 17.5 12.5 24 12.5C30.5 12.5 36 16 40 24C36 32 30.5 35.5 24 35.5C17.5 35.5 12 32 8 24Z" '
        f'stroke="#155EEF" stroke-width="2.6" fill="#FFFFFF"/>'
        f'<circle cx="24" cy="24" r="6.5" stroke="#0D9488" stroke-width="2.4" fill="#EFF4FF"/>'
        f'<circle cx="24" cy="24" r="2.6" fill="#155EEF"/>'
        f'</svg>'
    )


def guidance_badge_html(level: str) -> str:
    """Render an HTML badge for Routine / Soon / Urgent guidance."""
    css_class = {
        "Routine": "badge-routine",
        "Soon": "badge-soon",
        "Urgent": "badge-urgent",
    }.get(level, "badge-neutral")
    return f'<span class="drishti-badge {css_class}">{level}</span>'
