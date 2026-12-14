"""Home page for Drishti."""

from __future__ import annotations

import pandas as pd
import streamlit as st
from PIL import Image

from config import config
from src.guidance import HOME_DISCLAIMER
from ui.styles import eye_logo_svg


def _load_sample_images(limit: int = 2) -> list[tuple[Image.Image, str]]:
    """Load real dataset samples from the test split for the hero visual (never fake images)."""
    test_csv = config.SPLITS_DIR / "test.csv"
    if not test_csv.exists() or not config.DATA_DIR.exists():
        return []
    df = pd.read_csv(test_csv)
    samples: list[tuple[Image.Image, str]] = []
    for cls_name in ["normal", "diabetic_retinopathy"]:
        if len(samples) >= limit:
            break
        subset = df[df["class"] == cls_name]
        if subset.empty:
            continue
        row = subset.iloc[0]
        img_path = config.DATA_DIR / row["filepath"]
        if img_path.exists():
            with Image.open(img_path) as img:
                samples.append((img.convert("RGB"), config.DISPLAY_NAMES.get(cls_name, cls_name)))
    return samples


st.markdown('<div class="drishti-fade">', unsafe_allow_html=True)

hero_left, hero_right = st.columns([1.35, 1.0], gap="large")

with hero_left:
    st.markdown(
        f"""
        <div style="display:flex; align-items:center; gap:0.75rem; margin-bottom:0.65rem;">
            {eye_logo_svg(50)}
            <div>
                <div style="font-size:1.35rem; font-weight:700; color:#101828; line-height:1.1;">Drishti</div>
                <div style="font-size:0.86rem; color:#475467;">Explainable Retinal Screening Prototype</div>
            </div>
        </div>
        <div class="drishti-pill">
            <span class="drishti-pulse-dot"></span>
            <span>Local In-Memory Screening · EfficientNet-B0 + Grad-CAM</span>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.title("AI-Powered Retinal Screening. Visualized with Clarity.")
    st.write(
        "Explore an explainable deep learning screening prototype that analyzes retinal fundus "
        "images and highlights patterns that may require professional eye care."
    )

    btn_col1, btn_col2 = st.columns(2)
    with btn_col1:
        if st.button("Start Screening", type="primary", width="stretch"):
            st.switch_page("ui/screening.py")
    with btn_col2:
        if st.button("Explore Model Performance", width="stretch"):
            st.switch_page("ui/performance.py")

with hero_right:
    samples = _load_sample_images(limit=2)
    if samples:
        st.markdown('<div class="drishti-card"><h4>Dataset Sample Fundus Images</h4>', unsafe_allow_html=True)
        img_cols = st.columns(len(samples))
        for col, (pil_img, label_name) in zip(img_cols, samples):
            with col:
                st.image(
                    pil_img,
                    caption=f"Dataset sample ({label_name})",
                    width="stretch",
                )
        st.markdown("</div>", unsafe_allow_html=True)

st.markdown("### How It Works")
step_cols = st.columns(4)
steps = [
    ("Step 1", "Upload", "Upload a retinal fundus image (JPG, JPEG, or PNG, up to 10 MB) processed locally in memory."),
    ("Step 2", "Quality Check", "OpenCV verifies readability, minimum size, retina-region brightness, and sharpness."),
    ("Step 3", "AI Analysis", "EfficientNet-B0 with circular retina preprocessing estimates model probabilities across four categories."),
    ("Step 4", "Explainable Results", "Inspect top-1/top-2 probabilities, uncertainty handling, Grad-CAM overlay, guidance, and a .txt report."),
]
for col, (tag, title, desc) in zip(step_cols, steps):
    with col:
        st.markdown(
            f'<div class="drishti-card drishti-card-equal">'
            f'<span class="drishti-step-tag">{tag}</span>'
            f'<h4>{title}</h4>'
            f'<p class="drishti-muted">{desc}</p>'
            f'</div>',
            unsafe_allow_html=True,
        )

st.markdown("### Key Features")
feat_cols = st.columns(3)
features = [
    ("4-Class Classification", "Distinguishes Normal, Cataract, Glaucoma, and Diabetic Retinopathy dataset categories."),
    ("Grad-CAM Heatmaps", "Highlights image regions that influenced the model's top-1 prediction on the cropped retina."),
    ("Probability Bars", "Displays uncalibrated model probabilities for all four categories plus top-1 and top-2."),
    ("Image Quality Check", "Blocks blurry, dark, overexposed, undersized, or unreadable inputs before inference."),
    ("Uncertainty Handling", f"Flags predictions below {int(config.UNCERTAINTY_THRESHOLD * 100)}% model probability as uncertain."),
    ("Model Performance", "Reports real held-out test metrics, charts, and v1 vs. v2 Grad-CAM audit results."),
]
for idx, (title, desc) in enumerate(features):
    with feat_cols[idx % 3]:
        st.markdown(
            f'<div class="drishti-card drishti-card-equal"><h4>{title}</h4><p class="drishti-muted">{desc}</p></div>',
            unsafe_allow_html=True,
        )

st.warning(HOME_DISCLAIMER)
st.markdown("</div>", unsafe_allow_html=True)
