"""Grad-CAM visual explanation targeting EfficientNet-B0's last convolutional block."""

from __future__ import annotations

from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

from config import config
from src.data import prepare_retina_rgb_v2, preprocess_v1, preprocess_v2


def generate_gradcam(
    model: nn.Module,
    input_tensor: torch.Tensor,
    target_class: int,
    original_size: tuple[int, int],
    device: torch.device,
) -> np.ndarray:
    """Compute a normalized [0, 1] Grad-CAM heatmap resized to original_size (width, height)."""
    model.eval()
    tensor = input_tensor.to(device)
    if tensor.ndim == 3:
        tensor = tensor.unsqueeze(0)

    target_layers = [model.features[-1]]
    targets = [ClassifierOutputTarget(int(target_class))]

    # Grad-CAM requires gradients; do not run inside torch.no_grad() or inference_mode().
    with torch.enable_grad():
        with GradCAM(model=model, target_layers=target_layers) as cam:
            raw_cam = cam(input_tensor=tensor, targets=targets)[0]

    raw_cam = np.asarray(raw_cam, dtype=np.float32)
    cam_min = float(raw_cam.min())
    cam_max = float(raw_cam.max())
    if cam_max - cam_min > 1e-8:
        norm_cam = (raw_cam - cam_min) / (cam_max - cam_min)
    else:
        norm_cam = np.zeros_like(raw_cam, dtype=np.float32)

    orig_w, orig_h = int(original_size[0]), int(original_size[1])
    resized_cam = cv2.resize(norm_cam, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
    return np.clip(resized_cam, 0.0, 1.0).astype(np.float32)


def overlay_gradcam(
    original_rgb: np.ndarray,
    heatmap: np.ndarray,
    alpha: float = 0.45,
) -> np.ndarray:
    """Overlay a [0, 1] heatmap onto an RGB uint8 image using a jet colormap."""
    heatmap_uint8 = np.uint8(np.clip(heatmap, 0.0, 1.0) * 255.0)
    colormap_bgr = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
    colormap_rgb = cv2.cvtColor(colormap_bgr, cv2.COLOR_BGR2RGB)
    blended = (1.0 - alpha) * original_rgb.astype(np.float32) + alpha * colormap_rgb.astype(np.float32)
    return np.clip(blended, 0, 255).astype(np.uint8)


def predict_and_explain(
    model: nn.Module,
    pil_image: Image.Image,
    device: torch.device,
    image_size: int = config.IMAGE_SIZE,
    mean: tuple[float, float, float] = config.IMAGENET_MEAN,
    std: tuple[float, float, float] = config.IMAGENET_STD,
    preprocess_version: str = "v2",
) -> dict:
    """Run prediction under torch.no_grad() and Grad-CAM separately with gradients enabled."""
    rgb_image = pil_image.convert("RGB")
    if preprocess_version == "v1":
        original_rgb = np.array(rgb_image)
        input_tensor = preprocess_v1(rgb_image, image_size=image_size, mean=mean, std=std)
        target_size = rgb_image.size
    elif preprocess_version == "v2":
        cropped_pil = prepare_retina_rgb_v2(rgb_image, image_size=image_size)
        original_rgb = np.array(cropped_pil)
        input_tensor = preprocess_v2(rgb_image, image_size=image_size, mean=mean, std=std)
        target_size = (image_size, image_size)
    else:
        raise ValueError(f"Unsupported preprocess_version: {preprocess_version}")

    batch_tensor = input_tensor.unsqueeze(0).to(device)

    model.eval()
    with torch.no_grad():
        logits = model(batch_tensor)
        probs = torch.softmax(logits, dim=1).squeeze(0).cpu().numpy()

    top1_idx = int(np.argmax(probs))
    heatmap = generate_gradcam(
        model=model,
        input_tensor=batch_tensor,
        target_class=top1_idx,
        original_size=target_size,
        device=device,
    )
    overlay_rgb = overlay_gradcam(original_rgb, heatmap)

    return {
        "probs": probs,
        "top1_idx": top1_idx,
        "original_rgb": original_rgb,
        "heatmap": heatmap,
        "overlay_rgb": overlay_rgb,
    }


def save_gradcam_comparison(
    original_rgb: np.ndarray,
    overlay_rgb: np.ndarray,
    heatmap: np.ndarray,
    title: str,
    output_path: Path | str,
) -> Path:
    """Save side-by-side original image and Grad-CAM overlay with colorbar legend and note."""
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    axes[0].imshow(original_rgb)
    axes[0].set_title("Original Retinal Image")
    axes[0].axis("off")

    axes[1].imshow(overlay_rgb)
    axes[1].set_title("Grad-CAM Overlay (Top-1 Class)")
    axes[1].axis("off")

    sm = plt.cm.ScalarMappable(cmap="jet", norm=plt.Normalize(vmin=0.0, vmax=1.0))
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=axes[1], fraction=0.046, pad=0.04)
    cbar.set_label("Relative Model Attention (0-1)")

    fig.suptitle(title, fontsize=12, fontweight="bold")
    fig.text(
        0.5,
        0.02,
        config.GRADCAM_NOTE,
        ha="center",
        fontsize=9,
        color="#344054",
    )
    fig.tight_layout(rect=[0.0, 0.05, 1.0, 0.93])
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path
