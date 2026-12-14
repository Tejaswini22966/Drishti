"""EfficientNet-B0 model builder, device selection helper, and safe checkpoint persistence."""

from __future__ import annotations

import shutil
from datetime import datetime
from pathlib import Path

import torch
import torch.nn as nn
from torchvision import models
from torchvision.models import EfficientNet_B0_Weights

from config import config


def get_device() -> torch.device:
    """Select compute device in order: CUDA, then Apple MPS, then CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def get_num_workers(device: torch.device) -> int:
    """Use 0 DataLoader workers on macOS/CPU/MPS to avoid multiprocessing issues; 2 on CUDA."""
    return 2 if device.type == "cuda" else 0


def build_model(
    num_classes: int = config.NUM_CLASSES,
    pretrained: bool = True,
) -> nn.Module:
    """Build EfficientNet-B0 with Dropout preserved and final linear layer sized to num_classes."""
    weights = EfficientNet_B0_Weights.DEFAULT if pretrained else None
    model = models.efficientnet_b0(weights=weights)
    in_features = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(in_features, num_classes)
    return model


def backup_checkpoint(checkpoint_path: Path) -> Path | None:
    """Create a timestamped backup if checkpoint_path already exists so it is never overwritten silently."""
    if not checkpoint_path.exists():
        return None
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup_path = checkpoint_path.with_name(
        f"{checkpoint_path.stem}_backup_{timestamp}{checkpoint_path.suffix}"
    )
    shutil.copy2(checkpoint_path, backup_path)
    return backup_path


def save_checkpoint(
    model: nn.Module,
    class_names: list[str],
    checkpoint_path: Path = config.CHECKPOINT_PATH,
    image_size: int = config.IMAGE_SIZE,
    mean: tuple[float, float, float] = config.IMAGENET_MEAN,
    std: tuple[float, float, float] = config.IMAGENET_STD,
    architecture: str = config.ARCHITECTURE,
    preprocess_version: str = "v2",
    backup_existing: bool = True,
) -> Path:
    """Save model weights and preprocessing metadata in a weights_only-compatible dictionary."""
    checkpoint_path = Path(checkpoint_path)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    if backup_existing and checkpoint_path.exists():
        backup_checkpoint(checkpoint_path)

    payload = {
        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "class_names": list(class_names),
        "image_size": int(image_size),
        "mean": [float(x) for x in mean],
        "std": [float(x) for x in std],
        "architecture": str(architecture),
        "preprocess_version": str(preprocess_version),
    }
    torch.save(payload, checkpoint_path)
    return checkpoint_path


def load_checkpoint(
    checkpoint_path: Path | str = config.CHECKPOINT_PATH,
    device: torch.device | None = None,
) -> tuple[nn.Module, dict]:
    """Load model and metadata from checkpoint safely (compatible with torch.load defaults)."""
    ckpt_path = Path(checkpoint_path)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Model checkpoint not found: {ckpt_path}")

    target_device = device or get_device()
    checkpoint = torch.load(ckpt_path, map_location=target_device)

    required_keys = {"state_dict", "class_names", "image_size", "mean", "std", "architecture"}
    missing = required_keys - set(checkpoint.keys())
    if missing:
        raise ValueError(f"Checkpoint is missing required keys: {sorted(missing)}")
    if checkpoint["architecture"] != config.ARCHITECTURE:
        raise ValueError(
            f"Unsupported checkpoint architecture '{checkpoint['architecture']}' "
            f"(expected '{config.ARCHITECTURE}')."
        )

    class_names = list(checkpoint["class_names"])
    model = build_model(num_classes=len(class_names), pretrained=False)
    model.load_state_dict(checkpoint["state_dict"])
    model.to(target_device)
    model.eval()
    return model, checkpoint
