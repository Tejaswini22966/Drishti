"""Tests for Grad-CAM generation on 4 real sample images."""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from PIL import Image

from config import config
from src.gradcam import predict_and_explain
from src.model import get_device, load_checkpoint


def test_gradcam_on_four_sample_images() -> None:
    device = get_device()
    model, ckpt = load_checkpoint(config.CHECKPOINT_PATH, device=device)
    test_df = pd.read_csv(config.SPLITS_DIR / "test.csv")

    sample_rows = [
        test_df[test_df["class"] == cls_name].iloc[0]
        for cls_name in ckpt["class_names"]
    ]
    assert len(sample_rows) == 4

    for row in sample_rows:
        img_path = config.DATA_DIR / row["filepath"]
        with Image.open(img_path) as img:
            result = predict_and_explain(model, img, device=device, preprocess_version="v2")

        heatmap = result["heatmap"]
        original_rgb = result["original_rgb"]
        overlay = result["overlay_rgb"]
        probs = result["probs"]

        expected_hw = (config.IMAGE_SIZE, config.IMAGE_SIZE)
        assert heatmap.shape == expected_hw
        assert np.isfinite(heatmap).all()
        assert float(heatmap.min()) >= 0.0
        assert float(heatmap.max()) <= 1.0
        assert float(heatmap.max() - heatmap.min()) > 1e-3, "Heatmap should not be constant"
        assert float(heatmap.std()) > 1e-4

        assert original_rgb.shape == (*expected_hw, 3)
        assert overlay.shape == (*expected_hw, 3)
        assert overlay.dtype == np.uint8
        assert np.isclose(float(probs.sum()), 1.0, atol=1e-5)

        # Verify original_rgb panel has black masked pixels outside the 0.92 circle.
        h, w = expected_hw
        yy, xx = np.ogrid[:h, :w]
        outside = ((xx - (w - 1) / 2.0) ** 2 + (yy - (h - 1) / 2.0) ** 2) > (
            (config.CIRCULAR_MASK_RADIUS_RATIO * (w / 2.0)) ** 2
        )
        assert np.all(original_rgb[outside] == 0)


def test_gradcam_works_after_no_grad_context() -> None:
    device = get_device()
    model, _ = load_checkpoint(config.CHECKPOINT_PATH, device=device)
    test_df = pd.read_csv(config.SPLITS_DIR / "test.csv")
    img_path = config.DATA_DIR / test_df.iloc[0]["filepath"]

    with torch.no_grad():
        _ = model(torch.randn(1, 3, config.IMAGE_SIZE, config.IMAGE_SIZE, device=device))

    with Image.open(img_path) as img:
        result = predict_and_explain(model, img, device=device)

    assert float(result["heatmap"].max()) > float(result["heatmap"].min())


def test_outer_ring_audit_uniform_heatmap_equals_one() -> None:
    from scripts.audit_gradcam import compute_outer_ring_metrics

    ref_rgb = np.full((224, 224, 3), 120, dtype=np.uint8)
    uniform_heatmap = np.ones((224, 224), dtype=np.float32)
    metrics = compute_outer_ring_metrics(uniform_heatmap, ref_rgb)
    assert np.isclose(metrics["outer_ring_ratio"], 1.0, atol=1e-5)
