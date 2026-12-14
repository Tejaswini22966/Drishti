"""Tests for OpenCV image quality checks on synthetic and corrupt images."""

from __future__ import annotations

import cv2
import numpy as np
from PIL import Image

from src.quality import check_image_bytes, check_pil_image


def _make_synthetic_fundus(
    size: int = 512,
    brightness: int = 120,
    textured: bool = True,
    blur_ksize: int = 0,
) -> Image.Image:
    """Create a synthetic retinal-style circle on a black background."""
    img = np.zeros((size, size, 3), dtype=np.uint8)
    center = (size // 2, size // 2)
    radius = int(size * 0.42)
    cv2.circle(img, center, radius, (brightness, int(brightness * 0.65), int(brightness * 0.45)), -1)

    if textured:
        # Draw simulated retinal vessels and optic-disc-like details inside the circle.
        cv2.circle(img, (int(size * 0.38), size // 2), max(8, size // 18), (min(255, brightness + 50), min(255, brightness + 40), min(255, brightness + 20)), -1)
        for angle in range(0, 360, 30):
            rad = np.deg2rad(angle)
            end_x = int(center[0] + np.cos(rad) * radius * 0.85)
            end_y = int(center[1] + np.sin(rad) * radius * 0.85)
            cv2.line(img, center, (end_x, end_y), (max(12, brightness - 40), max(12, int(brightness * 0.4)), max(12, int(brightness * 0.3))), 3)

    if blur_ksize and blur_ksize > 1:
        img = cv2.GaussianBlur(img, (blur_ksize, blur_ksize), 0)

    return Image.fromarray(img, mode="RGB")


def test_quality_passes_normal_synthetic_fundus() -> None:
    normal_img = _make_synthetic_fundus(size=512, brightness=120, textured=True)
    res = check_pil_image(normal_img)
    assert res.passed is True
    assert res.reasons == []


def test_quality_rejects_blurry_image() -> None:
    # Un-textured / heavily blurred fundus interior gives very low Laplacian variance.
    blurry_img = _make_synthetic_fundus(size=512, brightness=120, textured=False, blur_ksize=51)
    res = check_pil_image(blurry_img)
    assert res.passed is False
    assert any("blurry" in r.lower() for r in res.reasons)


def test_quality_rejects_dark_image() -> None:
    dark_img = _make_synthetic_fundus(size=512, brightness=18, textured=True)
    res = check_pil_image(dark_img)
    assert res.passed is False
    assert any("dark" in r.lower() for r in res.reasons)


def test_quality_rejects_bright_image() -> None:
    # Overexposed near-white retinal region (grayscale brightness ~245 > MAX_BRIGHTNESS=225)
    img = np.zeros((512, 512, 3), dtype=np.uint8)
    cv2.circle(img, (256, 256), 215, (248, 245, 240), -1)
    cv2.line(img, (150, 256), (360, 256), (230, 225, 220), 4)
    bright_img = Image.fromarray(img, mode="RGB")
    res = check_pil_image(bright_img)
    assert res.passed is False
    assert any("bright" in r.lower() or "overexposed" in r.lower() for r in res.reasons)


def test_quality_rejects_small_dimensions() -> None:
    small_img = _make_synthetic_fundus(size=96, brightness=120, textured=True)
    res = check_pil_image(small_img)
    assert res.passed is False
    assert any("resolution" in r.lower() or "small" in r.lower() for r in res.reasons)


def test_quality_rejects_corrupt_and_empty_bytes() -> None:
    corrupt_res = check_image_bytes(b"this is definitely not a valid png or jpg")
    assert corrupt_res.passed is False
    assert any("decoded" in r.lower() for r in corrupt_res.reasons)

    empty_res = check_image_bytes(b"")
    assert empty_res.passed is False
    assert any("empty" in r.lower() for r in empty_res.reasons)
