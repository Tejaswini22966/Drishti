"""Model Performance page built dynamically from real test-set artifacts."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from config import config
from src.guidance import PERFORMANCE_RECALL_NOTE


def _load_json(path: Path) -> dict | None:
    if not path.exists():
        return None
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


st.markdown('<div class="drishti-fade">', unsafe_allow_html=True)
st.title("Model Performance (Held-Out Test Split)")

v2_metrics = _load_json(config.METRICS_DIR / "metrics.json")
if v2_metrics is None:
    st.info("Training and evaluation have not been completed yet.")
    st.stop()

v1_metrics = _load_json(config.ARTIFACTS_DIR / "v1_baseline" / "metrics" / "metrics.json")
audit_v1 = _load_json(config.METRICS_DIR / "gradcam_audit_v1.json")
audit_v2 = _load_json(config.METRICS_DIR / "gradcam_audit_v2.json")

st.info(
    f"Evaluated once on **{v2_metrics['num_samples']}** held-out test images. "
    f"{v2_metrics.get('note', '')}"
)

# Headline metrics for current (v2) model
m_cols = st.columns(4)
m_cols[0].metric("Test Accuracy", f"{v2_metrics['accuracy']:.2%}")
m_cols[1].metric("Macro F1", f"{v2_metrics['macro_f1']:.4f}")
m_cols[2].metric("Weighted F1", f"{v2_metrics['weighted_f1']:.4f}")
roc_val = v2_metrics.get("macro_roc_auc")
m_cols[3].metric("Macro ROC-AUC", f"{roc_val:.4f}" if roc_val is not None else "N/A")

st.markdown("### Per-Class Test Metrics (Current Model v2)")
per_class_rows = []
for cls_name in v2_metrics["class_names"]:
    vals = v2_metrics["per_class"][cls_name]
    per_class_rows.append(
        {
            "Category": vals["display_name"],
            "Precision": round(vals["precision"], 4),
            "Recall": round(vals["recall"], 4),
            "F1-Score": round(vals["f1"], 4),
            "ROC-AUC": round(vals["roc_auc"], 4) if vals.get("roc_auc") is not None else None,
            "Support": int(vals["support"]),
        }
    )
st.dataframe(pd.DataFrame(per_class_rows), width="stretch", hide_index=True)

st.info(PERFORMANCE_RECALL_NOTE)

# Saved charts from artifacts/metrics/
st.markdown("### Evaluation Charts")
chart_cols = st.columns(2)
cm_path = config.METRICS_DIR / "confusion_matrix.png"
pc_path = config.METRICS_DIR / "per_class_metrics.png"
roc_path = config.METRICS_DIR / "roc_curves.png"

if cm_path.exists():
    with chart_cols[0]:
        st.image(str(cm_path), caption="Confusion Matrix (Held-Out Test Split)", width="stretch")
if pc_path.exists():
    with chart_cols[1]:
        st.image(str(pc_path), caption="Per-Class Precision, Recall, and F1-Score", width="stretch")
if roc_path.exists():
    st.image(str(roc_path), caption="One-vs-Rest ROC Curves", width="stretch")

report_txt_path = config.METRICS_DIR / "classification_report.txt"
if report_txt_path.exists():
    with st.expander("View Raw Classification Report"):
        st.code(report_txt_path.read_text(encoding="utf-8"), language="text")

# v1 vs v2 Comparison Table (no hardcoded numbers)
if v1_metrics is not None:
    st.divider()
    st.markdown("### v1 Baseline vs. v2 (Shortcut-Reduction Retrain) Comparison")
    overall_cmp = pd.DataFrame(
        [
            {
                "Metric": "Accuracy",
                "v1 Baseline": round(v1_metrics["accuracy"], 4),
                "v2 (Crop + Mask + Aug)": round(v2_metrics["accuracy"], 4),
                "Delta (v2 - v1)": round(v2_metrics["accuracy"] - v1_metrics["accuracy"], 4),
            },
            {
                "Metric": "Macro F1",
                "v1 Baseline": round(v1_metrics["macro_f1"], 4),
                "v2 (Crop + Mask + Aug)": round(v2_metrics["macro_f1"], 4),
                "Delta (v2 - v1)": round(v2_metrics["macro_f1"] - v1_metrics["macro_f1"], 4),
            },
            {
                "Metric": "Weighted F1",
                "v1 Baseline": round(v1_metrics["weighted_f1"], 4),
                "v2 (Crop + Mask + Aug)": round(v2_metrics["weighted_f1"], 4),
                "Delta (v2 - v1)": round(v2_metrics["weighted_f1"] - v1_metrics["weighted_f1"], 4),
            },
            {
                "Metric": "Macro ROC-AUC",
                "v1 Baseline": round(v1_metrics["macro_roc_auc"], 4),
                "v2 (Crop + Mask + Aug)": round(v2_metrics["macro_roc_auc"], 4),
                "Delta (v2 - v1)": round(v2_metrics["macro_roc_auc"] - v1_metrics["macro_roc_auc"], 4),
            },
        ]
    )
    st.dataframe(overall_cmp, width="stretch", hide_index=True)

    per_cls_cmp = []
    for cls_name in v2_metrics["class_names"]:
        v1_c = v1_metrics["per_class"][cls_name]
        v2_c = v2_metrics["per_class"][cls_name]
        per_cls_cmp.append(
            {
                "Category": v2_c["display_name"],
                "v1 Precision": round(v1_c["precision"], 4),
                "v2 Precision": round(v2_c["precision"], 4),
                "v1 Recall": round(v1_c["recall"], 4),
                "v2 Recall": round(v2_c["recall"], 4),
                "v1 F1": round(v1_c["f1"], 4),
                "v2 F1": round(v2_c["f1"], 4),
            }
        )
    st.dataframe(pd.DataFrame(per_cls_cmp), width="stretch", hide_index=True)

# Grad-CAM Outer-Ring Audit Comparison
if audit_v1 is not None or audit_v2 is not None:
    st.divider()
    st.markdown("### Grad-CAM Outer-Ring Attention Audit (Test Split)")
    st.caption(
        "Outer-ring ratio = share of Grad-CAM energy outside 0.80 × retina radius divided by "
        "that ring's area share (1.0 = uniform attention; > 1.0 = edge-biased; < 1.0 = center-focused)."
    )

    if audit_v1 is not None and audit_v2 is not None:
        audit_rows = [
            {
                "Scope": "Overall (All Test Images)",
                "v1 Mean Ratio": audit_v1["overall"]["mean_outer_ring_ratio"],
                "v1 % Edge-Biased (>1.0)": audit_v1["overall"]["pct_edge_biased_gt_1"],
                "v2 Mean Ratio": audit_v2["overall"]["mean_outer_ring_ratio"],
                "v2 % Edge-Biased (>1.0)": audit_v2["overall"]["pct_edge_biased_gt_1"],
            }
        ]
        for cls_name in v2_metrics["class_names"]:
            disp = v2_metrics["per_class"][cls_name]["display_name"]
            a1 = audit_v1["per_class"][cls_name]
            a2 = audit_v2["per_class"][cls_name]
            audit_rows.append(
                {
                    "Scope": disp,
                    "v1 Mean Ratio": a1["mean_outer_ring_ratio"],
                    "v1 % Edge-Biased (>1.0)": a1["pct_edge_biased_gt_1"],
                    "v2 Mean Ratio": a2["mean_outer_ring_ratio"],
                    "v2 % Edge-Biased (>1.0)": a2["pct_edge_biased_gt_1"],
                }
            )
        st.dataframe(pd.DataFrame(audit_rows), width="stretch", hide_index=True)
    else:
        single_audit = audit_v2 or audit_v1
        st.json(single_audit)

st.markdown("</div>", unsafe_allow_html=True)
