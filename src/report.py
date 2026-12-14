"""Plain-text screening summary report generator (no image data, paths, or personal info)."""

from __future__ import annotations

from datetime import datetime, timezone

from config import config
from src.guidance import (
    REQUIRED_RESULT_DISCLAIMER,
    UNCERTAIN_RESULT_HEADLINE,
    URGENT_SYMPTOMS_BOX,
)
from src.inference import InferenceResult
from src.quality import QualityResult


def build_text_report(
    quality_result: QualityResult,
    inference_result: InferenceResult,
    timestamp: datetime | None = None,
) -> str:
    """Generate a downloadable .txt summary containing no image bytes, file paths, or personal data."""
    ts = (timestamp or datetime.now(timezone.utc)).strftime("%Y-%m-%d %H:%M:%S UTC")

    lines = [
        "Drishti — AI-Based Retinal Screening-Support Prototype",
        "=" * 54,
        f"Timestamp: {ts}",
        f"Image Quality Status: {'Passed' if quality_result.passed else 'Failed'}",
        "",
    ]

    if inference_result.is_uncertain or inference_result.predicted_display_name is None:
        lines.append(f"Screening Outcome: {UNCERTAIN_RESULT_HEADLINE}")
        lines.append(
            "Top-1 Model Probability (uncertain): "
            f"{inference_result.top1['display_name']} ({inference_result.top1['probability']:.1%})"
        )
    else:
        lines.append(f"Predicted Category: {inference_result.predicted_display_name}")
        lines.append(
            f"Top-1 Model Probability: "
            f"{inference_result.top1['display_name']} ({inference_result.top1['probability']:.1%})"
        )

    lines.append(
        f"Top-2 Model Probability: "
        f"{inference_result.top2['display_name']} ({inference_result.top2['probability']:.1%})"
    )
    lines.append("")
    lines.append("All Four Model Probabilities:")
    for item in inference_result.probabilities:
        lines.append(f"  - {item['display_name']}: {item['probability']:.1%}")

    lines.extend(
        [
            "",
            "Grad-CAM Note:",
            f"  {config.GRADCAM_NOTE}",
            "",
            f"General Care Guidance, Not a Diagnosis: {inference_result.guidance_level}",
            f"  {inference_result.guidance_text}",
            "",
            "Urgent Symptoms Warning:",
            f"  {URGENT_SYMPTOMS_BOX}",
            "",
            "Disclaimer:",
            f"  {REQUIRED_RESULT_DISCLAIMER}",
            "",
        ]
    )
    return "\n".join(lines)
