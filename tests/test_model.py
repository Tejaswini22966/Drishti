"""Tests for EfficientNet-B0 model, device helper, and checkpoint save/load."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from config import config
from src.model import (
    build_model,
    get_device,
    get_num_workers,
    load_checkpoint,
    save_checkpoint,
)


def test_model_output_shape_and_probabilities_sum_to_one() -> None:
    model = build_model(num_classes=config.NUM_CLASSES, pretrained=False)
    model.eval()

    x = torch.randn(1, 3, config.IMAGE_SIZE, config.IMAGE_SIZE)
    with torch.no_grad():
        logits = model(x)
        probs = torch.softmax(logits, dim=1)

    assert logits.shape == (1, config.NUM_CLASSES)
    assert probs.shape == (1, config.NUM_CLASSES)
    assert torch.isclose(probs.sum(), torch.tensor(1.0), atol=1e-5)


def test_device_and_num_workers_helper() -> None:
    device = get_device()
    assert device.type in {"cuda", "mps", "cpu"}
    assert get_num_workers(torch.device("cpu")) == 0
    assert get_num_workers(torch.device("mps")) == 0
    assert get_num_workers(torch.device("cuda")) == 2


def test_checkpoint_save_load_and_backup(tmp_path: Path) -> None:
    model = build_model(num_classes=4, pretrained=False)
    class_names = ["cataract", "diabetic_retinopathy", "glaucoma", "normal"]
    ckpt_path = tmp_path / "best_model.pt"

    save_checkpoint(model, class_names=class_names, checkpoint_path=ckpt_path, backup_existing=True)
    assert ckpt_path.exists()

    # Overwriting with backup_existing=True must create a backup file.
    save_checkpoint(model, class_names=class_names, checkpoint_path=ckpt_path, backup_existing=True)
    backups = list(tmp_path.glob("best_model_backup_*.pt"))
    assert len(backups) == 1

    loaded_model, payload = load_checkpoint(ckpt_path, device=torch.device("cpu"))
    assert payload["class_names"] == class_names
    assert payload["architecture"] == config.ARCHITECTURE
    assert payload["image_size"] == config.IMAGE_SIZE

    x = torch.randn(1, 3, config.IMAGE_SIZE, config.IMAGE_SIZE)
    model.eval()
    with torch.no_grad():
        assert torch.allclose(model(x), loaded_model(x), atol=1e-6)


def test_missing_and_incompatible_checkpoint_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_checkpoint(tmp_path / "does_not_exist.pt", device=torch.device("cpu"))

    bad_ckpt = tmp_path / "bad.pt"
    torch.save({"foo": "bar"}, bad_ckpt)
    with pytest.raises(ValueError):
        load_checkpoint(bad_ckpt, device=torch.device("cpu"))
