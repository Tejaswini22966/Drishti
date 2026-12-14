"""Tests for uncertainty threshold rules, approved guidance, and .txt report generation."""

from __future__ import annotations

import numpy as np

from config import config
from src.guidance import (
    REQUIRED_RESULT_DISCLAIMER,
    UNCERTAIN_RESULT_HEADLINE,
    URGENT_SYMPTOMS_BOX,
    resolve_guidance,
)
from src.inference import InferenceResult, evaluate_uncertainty
from src.quality import QualityResult
from src.report import build_text_report


def test_uncertainty_threshold_rule() -> None:
    class_names = ["cataract", "diabetic_retinopathy", "glaucoma", "normal"]

    # Below 0.60 -> uncertain
    probs_low = np.array([0.45, 0.25, 0.20, 0.10], dtype=np.float32)
    is_uncertain, ranked = evaluate_uncertainty(probs_low, class_names, threshold=0.60)
    assert is_uncertain is True
    assert ranked[0]["class_name"] == "cataract"
    assert ranked[1]["class_name"] == "diabetic_retinopathy"

    # At or above 0.60 -> not uncertain
    probs_high = np.array([0.10, 0.72, 0.10, 0.08], dtype=np.float32)
    is_uncertain_hi, ranked_hi = evaluate_uncertainty(probs_high, class_names, threshold=0.60)
    assert is_uncertain_hi is False
    assert ranked_hi[0]["class_name"] == "diabetic_retinopathy"


def test_urgent_checkbox_overrides_guidance_level() -> None:
    normal_routine = resolve_guidance("normal", is_uncertain=False, quality_passed=True, has_urgent_symptoms=False)
    assert normal_routine.level == "Routine"

    normal_urgent = resolve_guidance("normal", is_uncertain=False, quality_passed=True, has_urgent_symptoms=True)
    assert normal_urgent.level == "Urgent"


def test_report_contains_required_fields_and_no_image_data() -> None:
    quality = QualityResult(
        passed=True,
        reasons=[],
        width=512,
        height=512,
        retina_mask_ratio=0.75,
        mean_brightness=100.0,
        blur_variance=80.0,
    )
    ranked = [
        {"class_name": "glaucoma", "display_name": "Glaucoma", "probability": 0.50},
        {"class_name": "diabetic_retinopathy", "display_name": "Diabetic Retinopathy", "probability": 0.30},
        {"class_name": "normal", "display_name": "Normal", "probability": 0.15},
        {"class_name": "cataract", "display_name": "Cataract", "probability": 0.05},
    ]
    uncertain_inf = InferenceResult(
        is_uncertain=True,
        predicted_class=None,
        predicted_display_name=None,
        top1=ranked[0],
        top2=ranked[1],
        probabilities=ranked,
        original_rgb=np.zeros((224, 224, 3), dtype=np.uint8),
        heatmap=np.zeros((224, 224), dtype=np.float32),
        overlay_rgb=np.zeros((224, 224, 3), dtype=np.uint8),
        headline=UNCERTAIN_RESULT_HEADLINE,
        notice="notice",
        guidance_level="Soon",
        guidance_text="Please consult an eye-care professional.",
    )
    report_uncertain = build_text_report(quality, uncertain_inf)
    assert "Drishti" in report_uncertain
    assert "Timestamp:" in report_uncertain
    assert "Predicted Category:" not in report_uncertain
    assert UNCERTAIN_RESULT_HEADLINE in report_uncertain
    assert "50.0%" in report_uncertain
    assert "30.0%" in report_uncertain
    assert config.GRADCAM_NOTE in report_uncertain
    assert URGENT_SYMPTOMS_BOX in report_uncertain
    assert REQUIRED_RESULT_DISCLAIMER in report_uncertain
    assert "/Users/" not in report_uncertain
    assert ".jpg" not in report_uncertain
    assert "data:image" not in report_uncertain

    confident_inf = InferenceResult(
        is_uncertain=False,
        predicted_class="cataract",
        predicted_display_name="Cataract",
        top1={"class_name": "cataract", "display_name": "Cataract", "probability": 0.92},
        top2={"class_name": "normal", "display_name": "Normal", "probability": 0.05},
        probabilities=[
            {"class_name": "cataract", "display_name": "Cataract", "probability": 0.92},
            {"class_name": "normal", "display_name": "Normal", "probability": 0.05},
            {"class_name": "glaucoma", "display_name": "Glaucoma", "probability": 0.02},
            {"class_name": "diabetic_retinopathy", "display_name": "Diabetic Retinopathy", "probability": 0.01},
        ],
        original_rgb=np.zeros((224, 224, 3), dtype=np.uint8),
        heatmap=np.zeros((224, 224), dtype=np.float32),
        overlay_rgb=np.zeros((224, 224, 3), dtype=np.uint8),
        headline="Model Screening Category: Cataract",
        notice=None,
        guidance_level="Soon",
        guidance_text="Cataract text",
    )
    report_confident = build_text_report(quality, confident_inf)
    assert "Predicted Category: Cataract" in report_confident
    assert "92.0%" in report_confident


def test_screening_missing_checkpoint_blocks_prediction(monkeypatch, tmp_path) -> None:
    from pathlib import Path
    from streamlit.testing.v1 import AppTest

    missing_path = tmp_path / "missing_best_model.pt"
    monkeypatch.setattr(config, "CHECKPOINT_PATH", missing_path)

    at = AppTest.from_file(str(config.PROJECT_ROOT / "ui" / "screening.py"), default_timeout=60).run()
    assert not at.exception
    assert any("could not be loaded" in e.value for e in at.error)

    sample = Path("Data/raw/dataset/cataract/1084_right.jpg").read_bytes()
    at.file_uploader[0].upload("1084_right.jpg", sample, "image/jpeg").run()
    assert not at.exception
    analyze_btns = [b for b in at.button if b.label == "Analyze"]
    assert len(analyze_btns) == 1
    assert analyze_btns[0].disabled is True
