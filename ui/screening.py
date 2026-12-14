"""Screening page: in-memory upload, OpenCV quality check, inference, Grad-CAM, and .txt report."""

from __future__ import annotations

import hashlib
import io

import streamlit as st
from PIL import Image

from config import config
from src.guidance import (
    LOW_CONFIDENCE_OR_POOR_QUALITY_NOTICE,
    REQUIRED_RESULT_DISCLAIMER,
    UNCERTAIN_RESULT_HEADLINE,
    URGENT_SYMPTOMS_BOX,
    URGENT_SYMPTOM_CHECKBOX_LABELS,
    resolve_guidance,
)
from src.inference import InferenceResult, run_screening_inference
from src.model import get_device, load_checkpoint
from src.quality import check_image_bytes
from src.report import build_text_report
from ui.styles import guidance_badge_html


@st.cache_resource
def load_cached_model(checkpoint_path_str: str):
    """Load and cache the EfficientNet-B0 checkpoint once across Streamlit reruns."""
    try:
        device = get_device()
        model, ckpt_meta = load_checkpoint(checkpoint_path_str, device=device)
        return model, ckpt_meta, device, None
    except Exception as exc:
        return None, None, None, str(exc)


def _clear_screening_state() -> None:
    st.session_state["uploader_counter"] = st.session_state.get("uploader_counter", 0) + 1
    for key in ("screening_result", "screening_quality", "current_file_sig"):
        st.session_state.pop(key, None)
    for idx in range(len(URGENT_SYMPTOM_CHECKBOX_LABELS)):
        st.session_state[f"urgent_symptom_{idx}"] = False


if "uploader_counter" not in st.session_state:
    st.session_state["uploader_counter"] = 0

st.markdown('<div class="drishti-fade">', unsafe_allow_html=True)
st.title("Retinal Image Screening")

st.info(
    "**Instructions:** Upload a retinal fundus photograph captured with retinal imaging equipment "
    "(do **not** use ordinary smartphone camera photos). Allowed formats: JPG, JPEG, PNG (max "
    f"{config.MAX_UPLOAD_MB} MB). Processing is designed to be local and strictly in-memory — "
    "uploaded images are never written to disk, logged, or included in downloaded reports."
)

# Checkpoint availability check (never use random/fallback predictions)
model, ckpt_meta, device, model_error = load_cached_model(str(config.CHECKPOINT_PATH))
if model_error is not None:
    st.error(
        f"Model checkpoint could not be loaded ({model_error}). "
        "Predictions are disabled until a valid checkpoint is available."
    )

# Urgent-symptom checklist
with st.container():
    st.markdown("### 1. Symptom Check (Optional)")
    st.caption(
        "If any of these urgent symptoms are present, general care guidance will be set to "
        "**Urgent** regardless of the AI screening output."
    )
    sym_cols = st.columns(2)
    urgent_checked: list[bool] = []
    for idx, label in enumerate(URGENT_SYMPTOM_CHECKBOX_LABELS):
        with sym_cols[idx % 2]:
            checked = st.checkbox(label, key=f"urgent_symptom_{idx}")
            urgent_checked.append(checked)
    has_urgent_symptoms = any(urgent_checked)

st.markdown("### 2. Upload & Image Quality Check")
ctrl_col1, ctrl_col2 = st.columns([4, 1])
with ctrl_col1:
    uploaded_file = st.file_uploader(
        "Choose a retinal fundus image (JPG, JPEG, PNG)",
        type=list(config.ALLOWED_EXTENSIONS),
        key=f"uploader_{st.session_state['uploader_counter']}",
    )
with ctrl_col2:
    st.markdown("<div style='height:1.75rem;'></div>", unsafe_allow_html=True)
    st.button("Clear", on_click=_clear_screening_state, width="stretch")

if uploaded_file is not None:
    raw_bytes = uploaded_file.getvalue()
    max_bytes = config.MAX_UPLOAD_MB * 1024 * 1024
    if len(raw_bytes) > max_bytes:
        st.error(
            f"Uploaded file exceeds the {config.MAX_UPLOAD_MB} MB limit "
            f"({len(raw_bytes) / (1024 * 1024):.2f} MB)."
        )
        st.stop()

    file_sig = f"{len(raw_bytes)}_{hashlib.sha256(raw_bytes).hexdigest()[:16]}"
    if st.session_state.get("current_file_sig") != file_sig:
        st.session_state["current_file_sig"] = file_sig
        st.session_state.pop("screening_result", None)

    quality_res = check_image_bytes(raw_bytes)
    st.session_state["screening_quality"] = quality_res

    prev_col, qual_col = st.columns([1, 1.25], gap="large")
    decoded_image: Image.Image | None = None
    image_format = "Unknown"

    if quality_res.width > 0 and quality_res.height > 0:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            image_format = img.format or "Unknown"
            decoded_image = img.convert("RGB")

    with prev_col:
        st.markdown("#### Uploaded Image Preview")
        if decoded_image is not None:
            st.image(decoded_image, width="stretch")
            st.caption(
                f"Dimensions: **{quality_res.width} × {quality_res.height} px** | "
                f"Format: **{image_format}** | Size: **{len(raw_bytes) / 1024:.1f} KB**"
            )
        else:
            st.error("Preview unavailable: the uploaded file could not be decoded as an image.")

    with qual_col:
        st.markdown("#### Pre-Screening Quality Check")
        st.caption(
            "Automated OpenCV checks verify readability, resolution, and retina-region brightness "
            "and sharpness. They do not establish clinical image quality."
        )
        if quality_res.passed:
            st.success("Image quality check **passed**.")
            st.markdown(
                f"- Resolution: `{quality_res.width} × {quality_res.height} px` (min `{config.MIN_IMAGE_DIMENSION}` px)\n"
                f"- Retina region brightness: `{quality_res.mean_brightness:.1f}` "
                f"(allowed `{config.MIN_BRIGHTNESS:.0f}`–`{config.MAX_BRIGHTNESS:.0f}`)\n"
                f"- Retina region sharpness (Laplacian var): `{quality_res.blur_variance:.1f}` "
                f"(min `{config.MIN_BLUR_VARIANCE:.0f}`)"
            )
            analyze_disabled = model_error is not None or decoded_image is None
            if st.button("Analyze", type="primary", disabled=analyze_disabled, width="stretch"):
                with st.spinner("Running screening model and Grad-CAM..."):
                    result = run_screening_inference(
                        model=model,
                        checkpoint_meta=ckpt_meta,
                        pil_image=decoded_image,
                        device=device,
                        has_urgent_symptoms=has_urgent_symptoms,
                        uncertainty_threshold=config.UNCERTAINTY_THRESHOLD,
                    )
                st.session_state["screening_result"] = result
        else:
            st.error("Image quality check **failed** — analysis is blocked until a suitable image is uploaded.")
            for reason in quality_res.reasons:
                st.markdown(f"- {reason}")
            st.warning(LOW_CONFIDENCE_OR_POOR_QUALITY_NOTICE)
            blocked_guidance = resolve_guidance(
                predicted_class=None,
                is_uncertain=True,
                quality_passed=False,
                has_urgent_symptoms=has_urgent_symptoms,
            )
            st.markdown(
                f'<div class="drishti-card"><h4>General Care Guidance, Not a Diagnosis</h4>'
                f'{guidance_badge_html(blocked_guidance.level)}'
                f'<p style="margin-top:0.55rem;">{blocked_guidance.text}</p></div>',
                unsafe_allow_html=True,
            )
            st.error(f"**Urgent Symptoms Warning:** {URGENT_SYMPTOMS_BOX}")
            st.info(REQUIRED_RESULT_DISCLAIMER)

    # Display inference results stored in session_state
    result: InferenceResult | None = st.session_state.get("screening_result")
    if quality_res.passed and result is not None:
        # Dynamically reflect urgent-symptom checkbox changes without losing results
        current_guidance = resolve_guidance(
            predicted_class=result.predicted_class,
            is_uncertain=result.is_uncertain,
            quality_passed=True,
            has_urgent_symptoms=has_urgent_symptoms,
        )
        effective_result = InferenceResult(
            is_uncertain=result.is_uncertain,
            predicted_class=result.predicted_class,
            predicted_display_name=result.predicted_display_name,
            top1=result.top1,
            top2=result.top2,
            probabilities=result.probabilities,
            original_rgb=result.original_rgb,
            heatmap=result.heatmap,
            overlay_rgb=result.overlay_rgb,
            headline=result.headline,
            notice=result.notice,
            guidance_level=current_guidance.level,
            guidance_text=current_guidance.text,
        )

        st.divider()
        st.markdown("### 3. Screening Results")

        if effective_result.is_uncertain:
            st.warning(f"**{UNCERTAIN_RESULT_HEADLINE}**")
            st.info(LOW_CONFIDENCE_OR_POOR_QUALITY_NOTICE)
        else:
            st.markdown(
                f'<div class="drishti-card">'
                f'<span class="drishti-badge badge-neutral">Model Screening Output (Not a Diagnosis)</span>'
                f'<h3 style="margin-top:0.55rem; margin-bottom:0.25rem;">{effective_result.predicted_display_name}</h3>'
                f'<p class="drishti-muted">Top-1 model probability is {effective_result.top1["probability"]:.1%} '
                f'(threshold: {config.UNCERTAINTY_THRESHOLD:.0%}). Model probabilities are not clinically calibrated.</p>'
                f'</div>',
                unsafe_allow_html=True,
            )

        metric_col1, metric_col2 = st.columns(2, gap="medium")
        with metric_col1:
            top1_label = (
                "Top-1 Model Probability (Uncertain)"
                if effective_result.is_uncertain
                else "Top-1 Model Probability"
            )
            st.markdown(
                f'<div class="drishti-card">'
                f'<div style="font-size:0.85rem; font-weight:600; color:#667085;">{top1_label}</div>'
                f'<div style="font-size:1.45rem; font-weight:700; color:#101828; margin-top:0.25rem; '
                f'line-height:1.25; white-space:normal; word-break:break-word;">'
                f'{effective_result.top1["display_name"]}</div>'
                f'<div style="font-size:1.1rem; font-weight:700; color:#155EEF; margin-top:0.2rem;">'
                f'{effective_result.top1["probability"]:.1%}</div>'
                f'</div>',
                unsafe_allow_html=True,
            )
        with metric_col2:
            st.markdown(
                f'<div class="drishti-card">'
                f'<div style="font-size:0.85rem; font-weight:600; color:#667085;">Top-2 Model Probability</div>'
                f'<div style="font-size:1.45rem; font-weight:700; color:#101828; margin-top:0.25rem; '
                f'line-height:1.25; white-space:normal; word-break:break-word;">'
                f'{effective_result.top2["display_name"]}</div>'
                f'<div style="font-size:1.1rem; font-weight:700; color:#0D9488; margin-top:0.2rem;">'
                f'{effective_result.top2["probability"]:.1%}</div>'
                f'</div>',
                unsafe_allow_html=True,
            )

        st.markdown("#### Model Probabilities Across All Four Categories")
        bars_html = ['<div class="drishti-card">']
        for idx, item in enumerate(effective_result.probabilities):
            pct = item["probability"] * 100.0
            fill_cls = "prob-fill" if idx == 0 else "prob-fill prob-fill-secondary"
            bars_html.append(
                f'<div class="prob-row">'
                f'<div class="prob-label-row"><span><strong>{item["display_name"]}</strong></span>'
                f'<span>{pct:.1f}%</span></div>'
                f'<div class="prob-track"><div class="{fill_cls}" style="width:{pct:.1f}%;"></div></div>'
                f'</div>'
            )
        bars_html.append("</div>")
        st.markdown("".join(bars_html), unsafe_allow_html=True)

        # Grad-CAM side by side
        cam_heading = (
            "#### Grad-CAM Visual Explanation — for the model's top-1 class (uncertain)"
            if effective_result.is_uncertain
            else "#### Grad-CAM Visual Explanation — for the model's top-1 class"
        )
        st.markdown(cam_heading)
        cam_col1, cam_col2 = st.columns(2, gap="medium")
        with cam_col1:
            st.image(
                effective_result.original_rgb,
                caption="Preprocessed Cropped Retina (224 × 224, circular mask)",
                width="stretch",
            )
        with cam_col2:
            overlay_caption = (
                f"Grad-CAM Overlay — {effective_result.top1['display_name']} (uncertain)"
                if effective_result.is_uncertain
                else f"Grad-CAM Overlay — {effective_result.top1['display_name']}"
            )
            st.image(
                effective_result.overlay_rgb,
                caption=overlay_caption,
                width="stretch",
            )
        st.caption(config.GRADCAM_NOTE)

        # Guidance & Disease Info
        info_col, guide_col = st.columns(2, gap="medium")
        with info_col:
            st.markdown(
                f'<div class="drishti-card"><h4>Information &amp; Context</h4>'
                f'<p>{effective_result.guidance_text}</p></div>',
                unsafe_allow_html=True,
            )
        with guide_col:
            st.markdown(
                f'<div class="drishti-card"><h4>General Care Guidance, Not a Diagnosis</h4>'
                f'{guidance_badge_html(effective_result.guidance_level)}'
                f'<p class="drishti-muted" style="margin-top:0.55rem;">'
                f'Guidance reflects the prototype category and urgent-symptom checklist only.</p></div>',
                unsafe_allow_html=True,
            )

        st.error(f"**Urgent Symptoms Warning:** {URGENT_SYMPTOMS_BOX}")
        st.warning(f"**Disclaimer:** {REQUIRED_RESULT_DISCLAIMER}")

        report_text = build_text_report(quality_res, effective_result)
        st.download_button(
            label="Download report (.txt)",
            data=report_text,
            file_name="drishti_screening_report.txt",
            mime="text/plain",
            width="stretch",
        )

st.markdown("</div>", unsafe_allow_html=True)
