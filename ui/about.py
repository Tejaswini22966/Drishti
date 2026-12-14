"""About page: project purpose, dataset counts, model & audit discussion, privacy, and limitations."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd
import streamlit as st

from config import config
from src.guidance import ABOUT_AUDIT_CAUTION, REQUIRED_RESULT_DISCLAIMER


def _load_json(path: Path) -> dict | None:
    if not path.exists():
        return None
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _caption_from_overlay_name(filename: str) -> str:
    stem = Path(filename).stem
    match = re.search(r"_(correct|wrong)_true-(.+?)_pred-(.+)$", stem)
    if match:
        status_raw, true_cls, pred_cls = match.groups()
        status = "Correct" if status_raw == "correct" else "Misclassified"
    else:
        true_cls, pred_cls, status = "unknown", "unknown", "Sample"
    true_disp = config.DISPLAY_NAMES.get(true_cls, true_cls)
    pred_disp = config.DISPLAY_NAMES.get(pred_cls, pred_cls)
    return f"v2 Test Sample — True: {true_disp} | Predicted: {pred_disp} ({status})"


st.markdown('<div class="drishti-fade">', unsafe_allow_html=True)
st.title("About Drishti")

st.markdown(
    """
    <div class="drishti-card">
        <h4>Purpose &amp; Clinical Context</h4>
        <p>
            Cataract, glaucoma, and diabetic retinopathy are major causes of avoidable vision loss,
            and glaucoma and early diabetic retinopathy can progress with few early symptoms.
            <strong>Drishti</strong> is an educational and research screening-support prototype that
            demonstrates how explainable deep learning (EfficientNet-B0 with Grad-CAM and automated
            image quality checks) could support early awareness and encourage people to seek
            professional eye examinations.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

# Dataset section using real counts from dataset_summary.json
dataset_summary = _load_json(config.ARTIFACTS_DIR / "dataset_summary.json")
st.markdown("### Dataset & Splitting Summary")
if dataset_summary is not None:
    st.write(
        f"- **Raw images discovered:** `{dataset_summary['total_raw']}` "
        f"| **Corrupt files removed:** `{dataset_summary['corrupt_count']}` "
        f"| **Exact SHA-256 duplicates removed:** `{dataset_summary['total_duplicates_removed']}` "
        f"| **Clean dataset total:** `{dataset_summary['total_clean']}`"
    )
    rows = []
    for cls_name, clean_n in dataset_summary["clean_counts"].items():
        rows.append(
            {
                "Category": config.DISPLAY_NAMES.get(cls_name, cls_name),
                "Raw Count": dataset_summary["raw_counts"][cls_name],
                "Duplicates Removed": dataset_summary["duplicates_removed"][cls_name],
                "Clean Count": clean_n,
                "Train": dataset_summary["splits"]["train"]["by_class"][cls_name],
                "Val": dataset_summary["splits"]["val"]["by_class"][cls_name],
                "Test": dataset_summary["splits"]["test"]["by_class"][cls_name],
            }
        )
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
    st.caption(
        f"Grouped stratified splits (`StratifiedGroupKFold`): "
        f"Train `{dataset_summary['splits']['train']['total']}`, "
        f"Val `{dataset_summary['splits']['val']['total']}`, "
        f"Test `{dataset_summary['splits']['test']['total']}`. "
        f"{dataset_summary.get('unique_filename_ids', 0)} unique `<number>_left`/`<number>_right` "
        "filename IDs were kept strictly separated across splits."
    )
else:
    st.info("Dataset summary artifact has not been generated yet.")

# Model & training explanation
config_used = _load_json(config.CHECKPOINTS_DIR / "config_used.json")
st.markdown("### Model & Training")
st.write(
    "Drishti uses **EfficientNet-B0** pretrained on ImageNet (`torchvision.models.efficientnet_b0`) "
    "with the final classifier layer replaced by `Linear(1280, 4)` (preserving Dropout). "
    "Training runs in two stages using Cross-Entropy loss and AdamW: "
    "(1) frozen backbone head-only training (`lr=1e-3`, 3 epochs), followed by "
    "(2) full network fine-tuning (`lr=1e-4`, up to 15 epochs with early stopping patience 4 on validation loss)."
)
if config_used is not None:
    st.write(
        f"- **Active checkpoint configuration:** architecture `{config_used.get('architecture')}`, "
        f"preprocessing `{config_used.get('preprocess_version', 'v1')}`, "
        f"best validation loss `{config_used.get('best_val_loss')}`."
    )

# Model versions and Grad-CAM audit
st.markdown("### Model versions and Grad-CAM audit")
audit_v1 = _load_json(config.METRICS_DIR / "gradcam_audit_v1.json")
audit_v2 = _load_json(config.METRICS_DIR / "gradcam_audit_v2.json")
v1_metrics = _load_json(config.ARTIFACTS_DIR / "v1_baseline" / "metrics" / "metrics.json")
v2_metrics = _load_json(config.METRICS_DIR / "metrics.json")

if audit_v1 is not None and audit_v2 is not None and v1_metrics is not None and v2_metrics is not None:
    dr_v1 = audit_v1["per_class"]["diabetic_retinopathy"]
    dr_v2 = audit_v2["per_class"]["diabetic_retinopathy"]
    st.write(
        f"In **v1** (full-frame resize without retina cropping or circular masking), Grad-CAM auditing "
        f"on the `{audit_v1['num_test_images']}` test images showed strongly edge-biased attention for "
        f"**Diabetic Retinopathy**: mean outer-ring ratio **`{dr_v1['mean_outer_ring_ratio']:.4f}`** "
        f"(median `{dr_v1['median_outer_ring_ratio']:.4f}`, with **`{dr_v1['pct_edge_biased_gt_1']:.2f}%`** "
        f"of Diabetic Retinopathy test images having outer-ring ratio > 1.0, compared to "
        f"`{audit_v1['overall']['mean_outer_ring_ratio']:.4f}` overall). Inspection of v1 overlays "
        "revealed attention on image corners/border notches rather than solely central retinal structures."
    )
    st.write(
        f"To reduce border/source shortcuts, **v2** introduces shared `preprocess_v2` (tight retina "
        f"square crop from `grayscale > {config.RETINA_MASK_THRESHOLD}`, `224×224` resize, and a "
        f"circular mask of radius `{config.CIRCULAR_MASK_RADIUS_RATIO}` of half-width applied as the "
        f"last spatial step) alongside stronger training augmentations (color jitter, random gamma, "
        f"Gaussian blur, 20° rotation, horizontal/vertical flips, and `RandomResizedCrop`). "
        f"Compared to v1 (`accuracy {v1_metrics['accuracy']:.2%}`, `macro F1 {v1_metrics['macro_f1']:.4f}`), "
        f"v2 has lower overall accuracy (`{v2_metrics['accuracy']:.2%}`, `macro F1 {v2_metrics['macro_f1']:.4f}`) "
        f"but more centred attention: overall outer-ring ratio **`{audit_v2['overall']['mean_outer_ring_ratio']:.4f}`** "
        f"(`{audit_v2['overall']['pct_edge_biased_gt_1']:.2f}%` > 1.0), and Diabetic Retinopathy "
        f"outer-ring ratio **`{dr_v2['mean_outer_ring_ratio']:.4f}`** (`{dr_v2['pct_edge_biased_gt_1']:.2f}%` > 1.0)."
    )
else:
    st.write(
        "v1 showed edge-biased attention on Diabetic Retinopathy images; v2 applies retina cropping, "
        "a circular mask, and stronger augmentations to reduce border shortcuts."
    )

st.warning(ABOUT_AUDIT_CAUTION)

# Show saved v2 Grad-CAM overlays from artifacts/gradcam_checks/
overlay_files = sorted(config.GRADCAM_CHECKS_DIR.glob("*.png"))
if overlay_files:
    st.markdown("#### Saved v2 Grad-CAM Verification Overlays (`artifacts/gradcam_checks/`)")
    ov_cols = st.columns(2)
    for idx, img_path in enumerate(overlay_files):
        with ov_cols[idx % 2]:
            st.image(
                str(img_path),
                caption=_caption_from_overlay_name(img_path.name),
                width="stretch",
            )

# Privacy statement
st.markdown("### Privacy")
st.write(
    "Drishti is designed to run locally and process uploaded images **strictly in memory**. "
    "Uploaded images are never written to disk, never logged, and never embedded (neither image bytes "
    "nor file paths) in downloadable `.txt` reports."
)

# Limitations
st.markdown("### Limitations")
limitations = [
    "Not clinically validated: Drishti is an experimental screening-support prototype and not a medical device.",
    "Only four dataset-defined categories: Normal, Cataract, Glaucoma, and Diabetic Retinopathy.",
    config.ABOUT_DATASET_LIMITATIONS,
    "Dataset quality and composition affect generalisation to real-world clinics and different fundus cameras.",
    "Patient-level separation is not guaranteed for images lacking a recognisable `<number>_left`/`<number>_right` ID.",
    "Fundus photographs cannot diagnose every eye condition.",
    "Cataract mainly affects the eye's natural lens, so classifying it from retinal photographs has inherent limits.",
    "External clinical validation on independent datasets is required before any clinical use.",
    "Grad-CAM is an explanation aid highlighting influential image regions, not proof of clinical or medical reasoning.",
]
for item in limitations:
    st.markdown(f"- {item}")

st.warning(REQUIRED_RESULT_DISCLAIMER)
st.markdown("</div>", unsafe_allow_html=True)
