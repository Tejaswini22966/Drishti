"""Two-stage EfficientNet-B0 training with early stopping, checkpointing, and training curves."""

from __future__ import annotations

import json
import logging
import random
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from config import config
from src.data import (
    RetinalDataset,
    get_eval_transform,
    get_train_transform,
    load_class_mapping,
)
from src.model import (
    backup_checkpoint,
    build_model,
    get_device,
    get_num_workers,
    save_checkpoint,
)


def seed_everything(seed: int = config.RANDOM_SEED) -> None:
    """Set deterministic seeds across Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _setup_logger(log_path: Path) -> logging.Logger:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("drishti.train")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    file_handler = logging.FileHandler(log_path, mode="w", encoding="utf-8")
    file_handler.setFormatter(formatter)
    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)

    logger.addHandler(file_handler)
    logger.addHandler(stream_handler)
    return logger


def _run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
) -> tuple[float, float]:
    """Run one training or validation epoch and return (mean_loss, accuracy)."""
    is_train = optimizer is not None
    model.train() if is_train else model.eval()

    running_loss = 0.0
    correct = 0
    total = 0

    context = torch.enable_grad() if is_train else torch.no_grad()
    with context:
        for images, labels in loader:
            images = images.to(device, non_blocking=(device.type == "cuda"))
            labels = labels.to(device, non_blocking=(device.type == "cuda"))

            if is_train:
                optimizer.zero_grad()

            logits = model(images)
            loss = criterion(logits, labels)

            if is_train:
                loss.backward()
                optimizer.step()

            batch_size = labels.size(0)
            running_loss += loss.item() * batch_size
            preds = logits.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += batch_size

    return running_loss / max(total, 1), correct / max(total, 1)


def _save_training_curves(history_df: pd.DataFrame, output_path: Path) -> None:
    """Plot train/val loss and accuracy across both training stages."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    epochs = range(1, len(history_df) + 1)

    stage1_count = int((history_df["stage"] == "stage1_head").sum())

    axes[0].plot(epochs, history_df["train_loss"], marker="o", label="Train Loss")
    axes[0].plot(epochs, history_df["val_loss"], marker="s", label="Validation Loss")
    if 0 < stage1_count < len(history_df):
        axes[0].axvline(stage1_count + 0.5, color="gray", linestyle="--", label="Unfreeze Backbone")
    axes[0].set_title("Training & Validation Loss")
    axes[0].set_xlabel("Global Epoch")
    axes[0].set_ylabel("Cross-Entropy Loss")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(epochs, history_df["train_acc"], marker="o", label="Train Accuracy")
    axes[1].plot(epochs, history_df["val_acc"], marker="s", label="Validation Accuracy")
    if 0 < stage1_count < len(history_df):
        axes[1].axvline(stage1_count + 0.5, color="gray", linestyle="--", label="Unfreeze Backbone")
    axes[1].set_title("Training & Validation Accuracy")
    axes[1].set_xlabel("Global Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].set_ylim(0.0, 1.05)
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    fig.suptitle("Drishti EfficientNet-B0 Training History", fontsize=13)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def train_model(
    data_dir: Path | str = config.DATA_DIR,
    splits_dir: Path | str = config.SPLITS_DIR,
    classes_path: Path | str = config.CLASSES_PATH,
    output_dir: Path | str = config.CHECKPOINTS_DIR,
    epochs_head: int = config.EPOCHS_HEAD,
    epochs_finetune: int = config.EPOCHS_FINETUNE,
    lr_head: float = config.LR_HEAD,
    lr_finetune: float = config.LR_FINETUNE,
    batch_size: int = config.BATCH_SIZE,
    patience: int = config.EARLY_STOPPING_PATIENCE,
    subset: int = 0,
    seed: int = config.RANDOM_SEED,
    pretrained: bool = True,
) -> dict:
    """Run two-stage EfficientNet-B0 training using existing split manifests."""
    seed_everything(seed)
    device = get_device()
    num_workers = get_num_workers(device)
    pin_memory = device.type == "cuda"

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    logger = _setup_logger(output_path / "training.log")

    class_mapping = load_class_mapping(Path(classes_path))
    class_names = class_mapping["classes"]

    splits_path = Path(splits_dir)
    train_dataset = RetinalDataset(
        csv_path=splits_path / "train.csv",
        data_dir=data_dir,
        transform=get_train_transform(),
        subset=subset,
        seed=seed,
    )
    val_dataset = RetinalDataset(
        csv_path=splits_path / "val.csv",
        data_dir=data_dir,
        transform=get_eval_transform(),
        subset=subset,
        seed=seed,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )

    logger.info(
        "Device: %s | num_workers: %d | train samples: %d | val samples: %d | subset: %d",
        device,
        num_workers,
        len(train_dataset),
        len(val_dataset),
        subset,
    )

    model = build_model(num_classes=len(class_names), pretrained=pretrained).to(device)
    criterion = nn.CrossEntropyLoss()

    checkpoint_path = output_path / "best_model.pt"
    if checkpoint_path.exists():
        backup_path = backup_checkpoint(checkpoint_path)
        logger.info("Backed up pre-existing checkpoint to %s", backup_path)

    best_val_loss = float("inf")
    history: list[dict] = []

    # Stage 1: Freeze backbone, train classification head only.
    if epochs_head > 0:
        for param in model.features.parameters():
            param.requires_grad = False
        for param in model.classifier.parameters():
            param.requires_grad = True

        optimizer_head = torch.optim.AdamW(
            filter(lambda p: p.requires_grad, model.parameters()),
            lr=lr_head,
        )
        logger.info("=== Stage 1: Head Training (%d epochs, lr=%.1e) ===", epochs_head, lr_head)
        for epoch in range(1, epochs_head + 1):
            train_loss, train_acc = _run_epoch(model, train_loader, criterion, device, optimizer_head)
            val_loss, val_acc = _run_epoch(model, val_loader, criterion, device, optimizer=None)
            history.append(
                {
                    "stage": "stage1_head",
                    "epoch": epoch,
                    "train_loss": round(train_loss, 6),
                    "train_acc": round(train_acc, 6),
                    "val_loss": round(val_loss, 6),
                    "val_acc": round(val_acc, 6),
                    "lr": lr_head,
                }
            )
            logger.info(
                "Stage 1 Epoch %d/%d | train_loss=%.4f train_acc=%.4f | val_loss=%.4f val_acc=%.4f",
                epoch,
                epochs_head,
                train_loss,
                train_acc,
                val_loss,
                val_acc,
            )
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                save_checkpoint(
                    model=model,
                    class_names=class_names,
                    checkpoint_path=checkpoint_path,
                    backup_existing=False,
                )
                logger.info("Saved best checkpoint (val_loss=%.4f)", best_val_loss)

    # Stage 2: Unfreeze all layers and fine-tune with early stopping on validation loss.
    if epochs_finetune > 0:
        for param in model.parameters():
            param.requires_grad = True

        optimizer_finetune = torch.optim.AdamW(model.parameters(), lr=lr_finetune)
        epochs_without_improvement = 0
        logger.info(
            "=== Stage 2: Full Fine-Tuning (%d max epochs, lr=%.1e, patience=%d) ===",
            epochs_finetune,
            lr_finetune,
            patience,
        )
        for epoch in range(1, epochs_finetune + 1):
            train_loss, train_acc = _run_epoch(
                model, train_loader, criterion, device, optimizer_finetune
            )
            val_loss, val_acc = _run_epoch(model, val_loader, criterion, device, optimizer=None)
            history.append(
                {
                    "stage": "stage2_finetune",
                    "epoch": epoch,
                    "train_loss": round(train_loss, 6),
                    "train_acc": round(train_acc, 6),
                    "val_loss": round(val_loss, 6),
                    "val_acc": round(val_acc, 6),
                    "lr": lr_finetune,
                }
            )
            logger.info(
                "Stage 2 Epoch %d/%d | train_loss=%.4f train_acc=%.4f | val_loss=%.4f val_acc=%.4f",
                epoch,
                epochs_finetune,
                train_loss,
                train_acc,
                val_loss,
                val_acc,
            )
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                epochs_without_improvement = 0
                save_checkpoint(
                    model=model,
                    class_names=class_names,
                    checkpoint_path=checkpoint_path,
                    backup_existing=False,
                )
                logger.info("Saved best checkpoint (val_loss=%.4f)", best_val_loss)
            else:
                epochs_without_improvement += 1
                if epochs_without_improvement >= patience:
                    logger.info(
                        "Early stopping triggered at Stage 2 epoch %d (no val_loss improvement for %d epochs).",
                        epoch,
                        patience,
                    )
                    break

    history_df = pd.DataFrame(history)
    history_csv = output_path / "training_history.csv"
    history_df.to_csv(history_csv, index=False)

    curves_png = output_path / "training_curves.png"
    _save_training_curves(history_df, curves_png)

    config_used = {
        "architecture": config.ARCHITECTURE,
        "preprocess_version": "v2",
        "pretrained": pretrained,
        "data_dir": str(data_dir),
        "splits_dir": str(splits_dir),
        "classes": class_names,
        "image_size": config.IMAGE_SIZE,
        "mean": list(config.IMAGENET_MEAN),
        "std": list(config.IMAGENET_STD),
        "epochs_head": epochs_head,
        "epochs_finetune": epochs_finetune,
        "lr_head": lr_head,
        "lr_finetune": lr_finetune,
        "batch_size": batch_size,
        "patience": patience,
        "subset": subset,
        "seed": seed,
        "device": str(device),
        "num_workers": num_workers,
        "train_samples": len(train_dataset),
        "val_samples": len(val_dataset),
        "best_val_loss": round(best_val_loss, 6),
    }
    config_json = output_path / "config_used.json"
    with config_json.open("w", encoding="utf-8") as f:
        json.dump(config_used, f, indent=2)

    logger.info("Training complete. Best val_loss=%.4f", best_val_loss)
    return config_used
