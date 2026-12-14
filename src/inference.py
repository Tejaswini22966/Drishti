"""Inference pipeline combining model prediction, uncertainty threshold, Grad-CAM, and guidance."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
from PIL import Image

from config import config
from src.gradcam import predict_and_explain
from src.guidance import (
    LOW_CONFIDENCE_OR_POOR_QUALITY_NOTICE,
    UNCERTAIN_RESULT_HEADLINE,
    resolve_guidance,
)


@dataclass
class InferenceResult:
    """Complete screening inference output without storing file paths or personal data."""

    is_uncertain: bool
    predicted_class: str | None
    predicted_display_name: str | None
    top1: dict
    top2: dict
    probabilities: list[dict]
    original_rgb: np.ndarray
    heatmap: np.ndarray
    overlay_rgb: np.ndarray
    headline: str
    notice: str | None
    guidance_level: str
    guidance_text: str


def evaluate_uncertainty(
    probs: np.ndarray,
    class_names: list[str],
    threshold: float = config.UNCERTAINTY_THRESHOLD,
) -> tuple[bool, list[dict]]:
    """Sort class probabilities descending and apply the uncertainty threshold."""
    prob_list = [float(p) for p in probs]
    ranked = sorted(
        [
            {
                "class_name": cls_name,
                "display_name": config.DISPLAY_NAMES.get(cls_name, cls_name),
                "probability": prob_val,
            }
            for cls_name, prob_val in zip(class_names, prob_list)
        ],
        key=lambda item: item["probability"],
        reverse=True,
    )
    is_uncertain = ranked[0]["probability"] < threshold
    return is_uncertain, ranked


def run_screening_inference(
    model: nn.Module,
    checkpoint_meta: dict,
    pil_image: Image.Image,
    device: torch.device,
    has_urgent_symptoms: bool = False,
    uncertainty_threshold: float = config.UNCERTAINTY_THRESHOLD,
) -> InferenceResult:
    """Run shared-preprocess inference, uncertainty handling, Grad-CAM, and guidance resolution."""
    class_names = list(checkpoint_meta["class_names"])
    image_size = int(checkpoint_meta["image_size"])
    mean = tuple(checkpoint_meta["mean"])
    std = tuple(checkpoint_meta["std"])
    preprocess_version = str(checkpoint_meta.get("preprocess_version", "v2"))

    explained = predict_and_explain(
        model=model,
        pil_image=pil_image,
        device=device,
        image_size=image_size,
        mean=mean,
        std=std,
        preprocess_version=preprocess_version,
    )

    is_uncertain, ranked = evaluate_uncertainty(
        probs=explained["probs"],
        class_names=class_names,
        threshold=uncertainty_threshold,
    )

    top1 = ranked[0]
    top2 = ranked[1] if len(ranked) > 1 else ranked[0]

    predicted_class = None if is_uncertain else top1["class_name"]
    predicted_display = None if is_uncertain else top1["display_name"]

    guidance = resolve_guidance(
        predicted_class=predicted_class,
        is_uncertain=is_uncertain,
        quality_passed=True,
        has_urgent_symptoms=has_urgent_symptoms,
    )

    if is_uncertain:
        headline = UNCERTAIN_RESULT_HEADLINE
        notice = LOW_CONFIDENCE_OR_POOR_QUALITY_NOTICE
    else:
        headline = f"Model Screening Category: {predicted_display}"
        notice = None

    return InferenceResult(
        is_uncertain=is_uncertain,
        predicted_class=predicted_class,
        predicted_display_name=predicted_display,
        top1=top1,
        top2=top2,
        probabilities=ranked,
        original_rgb=explained["original_rgb"],
        heatmap=explained["heatmap"],
        overlay_rgb=explained["overlay_rgb"],
        headline=headline,
        notice=notice,
        guidance_level=guidance.level,
        guidance_text=guidance.text,
    )
