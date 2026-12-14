"""OpenCV image quality checks calibrated on the retinal fundus dataset."""

from __future__ import annotations

import io
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, UnidentifiedImageError

from config import config


@dataclass
class QualityResult:
    """Outcome of the pre-screening image quality checks."""

    passed: bool
    reasons: list[str]
    width: int
    height: int
    retina_mask_ratio: float
    mean_brightness: float
    blur_variance: float


def check_pil_image(
    image: Image.Image,
    min_dim: int = config.MIN_IMAGE_DIMENSION,
    resize_dim: int = config.QUALITY_RESIZE_DIM,
    mask_threshold: int = config.RETINA_MASK_THRESHOLD,
    min_mask_ratio: float = config.MIN_RETINA_MASK_RATIO,
    min_brightness: float = config.MIN_BRIGHTNESS,
    max_brightness: float = config.MAX_BRIGHTNESS,
    min_blur_variance: float = config.MIN_BLUR_VARIANCE,
) -> QualityResult:
    """Evaluate dimensions, retina-region brightness, and retina-region sharpness."""
    rgb_img = image.convert("RGB")
    width, height = rgb_img.size
    reasons: list[str] = []

    if width < min_dim or height < min_dim:
        reasons.append(
            f"Image resolution is too small ({width}x{height} px). "
            f"Minimum required dimension is {min_dim} px on each side."
        )

    np_rgb = np.array(rgb_img)
    resized_rgb = cv2.resize(np_rgb, (resize_dim, resize_dim), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(resized_rgb, cv2.COLOR_RGB2GRAY)

    retina_mask = gray > mask_threshold
    mask_ratio = float(retina_mask.mean())

    if mask_ratio < min_mask_ratio or not np.any(retina_mask):
        reasons.append(
            "Image is too dark or contains too little visible retinal area "
            f"(visible region {mask_ratio:.1%} < {min_mask_ratio:.0%})."
        )
        return QualityResult(
            passed=False,
            reasons=reasons,
            width=width,
            height=height,
            retina_mask_ratio=mask_ratio,
            mean_brightness=0.0,
            blur_variance=0.0,
        )

    mean_brightness = float(gray[retina_mask].mean())
    laplacian = cv2.Laplacian(gray, cv2.CV_64F)
    blur_variance = float(laplacian[retina_mask].var())

    if mean_brightness < min_brightness:
        reasons.append(
            f"Image is too dark inside the retina region "
            f"(brightness {mean_brightness:.1f} < {min_brightness:.1f})."
        )
    elif mean_brightness > max_brightness:
        reasons.append(
            f"Image is too bright or overexposed inside the retina region "
            f"(brightness {mean_brightness:.1f} > {max_brightness:.1f})."
        )

    if blur_variance < min_blur_variance:
        reasons.append(
            f"Image appears too blurry or out of focus inside the retina region "
            f"(sharpness {blur_variance:.1f} < {min_blur_variance:.1f})."
        )

    return QualityResult(
        passed=len(reasons) == 0,
        reasons=reasons,
        width=width,
        height=height,
        retina_mask_ratio=mask_ratio,
        mean_brightness=mean_brightness,
        blur_variance=blur_variance,
    )


def check_image_bytes(image_bytes: bytes, **kwargs) -> QualityResult:
    """Decode uploaded image bytes in memory and run image quality checks."""
    if not image_bytes:
        return QualityResult(
            passed=False,
            reasons=["Uploaded file is empty."],
            width=0,
            height=0,
            retina_mask_ratio=0.0,
            mean_brightness=0.0,
            blur_variance=0.0,
        )
    try:
        with Image.open(io.BytesIO(image_bytes)) as img:
            img.verify()
        with Image.open(io.BytesIO(image_bytes)) as img:
            rgb_img = img.convert("RGB")
            rgb_img.load()
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
        return QualityResult(
            passed=False,
            reasons=[f"File could not be decoded as a valid image ({type(exc).__name__})."],
            width=0,
            height=0,
            retina_mask_ratio=0.0,
            mean_brightness=0.0,
            blur_variance=0.0,
        )

    return check_pil_image(rgb_img, **kwargs)


def check_image_path(image_path: Path | str, **kwargs) -> QualityResult:
    """Read an image file and run image quality checks."""
    path = Path(image_path)
    try:
        raw_bytes = path.read_bytes()
    except OSError as exc:
        return QualityResult(
            passed=False,
            reasons=[f"Could not read image file ({type(exc).__name__})."],
            width=0,
            height=0,
            retina_mask_ratio=0.0,
            mean_brightness=0.0,
            blur_variance=0.0,
        )
    return check_image_bytes(raw_bytes, **kwargs)
