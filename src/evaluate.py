"""Held-out test-set evaluation: metrics JSON, classification report, and charts."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
from sklearn.metrics import (
    accuracy_score,
    auc,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    roc_curve,
)
from sklearn.preprocessing import label_binarize
from torch.utils.data import DataLoader

from config import config
from src.data import RetinalDataset, get_eval_transform_v1, get_eval_transform_v2
from src.model import get_device, get_num_workers, load_checkpoint


def _save_confusion_matrix(
    cm: np.ndarray,
    display_names: list[str],
    output_path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(7, 5.5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=display_names,
        yticklabels=display_names,
        cbar_kws={"label": "Image Count"},
        ax=ax,
    )
    ax.set_title("Confusion Matrix (Held-Out Test Split)")
    ax.set_xlabel("Predicted Category")
    ax.set_ylabel("True Category")
    plt.xticks(rotation=20, ha="right")
    plt.yticks(rotation=0)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def _save_per_class_metrics_chart(
    per_class: dict[str, dict[str, float]],
    display_names: list[str],
    class_names: list[str],
    output_path: Path,
) -> None:
    precision = [per_class[c]["precision"] for c in class_names]
    recall = [per_class[c]["recall"] for c in class_names]
    f1 = [per_class[c]["f1"] for c in class_names]

    x = np.arange(len(class_names))
    width = 0.25

    fig, ax = plt.subplots(figsize=(8.5, 5))
    ax.bar(x - width, precision, width, label="Precision", color="#155EEF")
    ax.bar(x, recall, width, label="Recall", color="#0D9488")
    ax.bar(x + width, f1, width, label="F1-score", color="#F59E0B")

    ax.set_title("Per-Class Precision, Recall, and F1-Score (Test Split)")
    ax.set_xlabel("Dataset Category")
    ax.set_ylabel("Score")
    ax.set_xticks(x)
    ax.set_xticklabels(display_names, rotation=15, ha="right")
    ax.set_ylim(0.0, 1.08)
    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def _save_roc_curves(
    y_true: np.ndarray,
    y_probs: np.ndarray,
    class_names: list[str],
    display_names: list[str],
    output_path: Path,
) -> tuple[dict[str, float | None], float | None]:
    n_classes = len(class_names)
    y_bin = label_binarize(y_true, classes=list(range(n_classes)))

    fig, ax = plt.subplots(figsize=(7.5, 6))
    colors = ["#155EEF", "#0D9488", "#F59E0B", "#DC2626"]
    roc_aucs: dict[str, float | None] = {}

    for idx, (cls_name, disp_name) in enumerate(zip(class_names, display_names)):
        positives = int(y_bin[:, idx].sum())
        negatives = int((1 - y_bin[:, idx]).sum())
        if positives == 0 or negatives == 0:
            roc_aucs[cls_name] = None
            continue
        fpr, tpr, _ = roc_curve(y_bin[:, idx], y_probs[:, idx])
        score = float(auc(fpr, tpr))
        roc_aucs[cls_name] = round(score, 6)
        ax.plot(
            fpr,
            tpr,
            color=colors[idx % len(colors)],
            lw=2,
            label=f"{disp_name} (AUC = {score:.3f})",
        )

    ax.plot([0, 1], [0, 1], color="gray", linestyle="--", lw=1.2, label="Random Baseline (AUC = 0.500)")
    ax.set_title("One-vs-Rest ROC Curves (Held-Out Test Split)")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.02)
    ax.legend(loc="lower right")
    ax.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)

    valid_scores = [v for v in roc_aucs.values() if v is not None]
    macro_roc_auc = round(float(np.mean(valid_scores)), 6) if valid_scores else None
    return roc_aucs, macro_roc_auc


def evaluate_model(
    data_dir: Path | str = config.DATA_DIR,
    checkpoint_path: Path | str = config.CHECKPOINT_PATH,
    splits_dir: Path | str = config.SPLITS_DIR,
    output_dir: Path | str = config.METRICS_DIR,
    batch_size: int = config.BATCH_SIZE,
    subset: int = 0,
    seed: int = config.RANDOM_SEED,
) -> dict:
    """Evaluate a trained checkpoint strictly on the held-out test split."""
    device = get_device()
    num_workers = get_num_workers(device)
    pin_memory = device.type == "cuda"

    model, checkpoint = load_checkpoint(checkpoint_path=checkpoint_path, device=device)
    class_names = list(checkpoint["class_names"])
    display_names = [config.DISPLAY_NAMES.get(c, c) for c in class_names]
    preprocess_version = checkpoint.get("preprocess_version", "v1")
    transform_fn = get_eval_transform_v2 if preprocess_version == "v2" else get_eval_transform_v1

    eval_transform = transform_fn(
        image_size=int(checkpoint["image_size"]),
        mean=tuple(checkpoint["mean"]),
        std=tuple(checkpoint["std"]),
    )
    test_dataset = RetinalDataset(
        csv_path=Path(splits_dir) / "test.csv",
        data_dir=data_dir,
        transform=eval_transform,
        subset=subset,
        seed=seed,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )

    all_labels: list[int] = []
    all_preds: list[int] = []
    all_probs: list[np.ndarray] = []

    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device, non_blocking=(device.type == "cuda"))
            logits = model(images)
            probs = torch.softmax(logits, dim=1).cpu().numpy()
            preds = probs.argmax(axis=1)

            all_probs.append(probs)
            all_preds.extend(preds.tolist())
            all_labels.extend(labels.numpy().tolist())

    y_true = np.array(all_labels, dtype=int)
    y_pred = np.array(all_preds, dtype=int)
    y_probs = np.vstack(all_probs)

    label_indices = list(range(len(class_names)))
    accuracy = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))

    precisions, recalls, f1s, supports = precision_recall_fscore_support(
        y_true, y_pred, labels=label_indices, zero_division=0
    )

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    cm = confusion_matrix(y_true, y_pred, labels=label_indices)
    _save_confusion_matrix(cm, display_names, out_path / "confusion_matrix.png")

    per_class: dict[str, dict] = {}
    for idx, cls_name in enumerate(class_names):
        per_class[cls_name] = {
            "display_name": display_names[idx],
            "precision": round(float(precisions[idx]), 6),
            "recall": round(float(recalls[idx]), 6),
            "f1": round(float(f1s[idx]), 6),
            "support": int(supports[idx]),
        }

    roc_aucs, macro_roc_auc = _save_roc_curves(
        y_true, y_probs, class_names, display_names, out_path / "roc_curves.png"
    )
    for cls_name in class_names:
        per_class[cls_name]["roc_auc"] = roc_aucs[cls_name]

    _save_per_class_metrics_chart(
        per_class, display_names, class_names, out_path / "per_class_metrics.png"
    )

    disclaimer_note = (
        "These evaluation results apply to this held-out dataset split only and do NOT "
        "represent clinical performance or clinical validation."
    )

    metrics_payload = {
        "num_samples": int(len(y_true)),
        "subset": int(subset),
        "accuracy": round(accuracy, 6),
        "macro_f1": round(macro_f1, 6),
        "weighted_f1": round(weighted_f1, 6),
        "macro_roc_auc": macro_roc_auc,
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
        "class_names": class_names,
        "note": disclaimer_note,
    }
    with (out_path / "metrics.json").open("w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2)

    cls_report_text = classification_report(
        y_true,
        y_pred,
        labels=label_indices,
        target_names=display_names,
        digits=4,
        zero_division=0,
    )
    report_content = (
        "Drishti - Held-Out Test Split Evaluation\n"
        f"Samples evaluated: {len(y_true)} (subset={subset})\n"
        f"Accuracy: {accuracy:.4f} | Macro F1: {macro_f1:.4f} | Weighted F1: {weighted_f1:.4f} | "
        f"Macro ROC-AUC: {macro_roc_auc if macro_roc_auc is not None else 'N/A'}\n\n"
        f"{cls_report_text}\n"
        f"IMPORTANT: {disclaimer_note}\n"
    )
    with (out_path / "classification_report.txt").open("w", encoding="utf-8") as f:
        f.write(report_content)

    return metrics_payload
