"""Audit Grad-CAM outer-ring edge bias across the held-out test split."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import config
from src.data import (
    prepare_retina_rgb_v2,
    preprocess_v1,
    preprocess_v2,
    resolve_dataset_root,
)
from src.model import get_device, load_checkpoint
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget


def compute_outer_ring_metrics(
    heatmap: np.ndarray,
    ref_rgb: np.ndarray,
    mask_threshold: int = config.RETINA_MASK_THRESHOLD,
    ring_ratio: float = config.OUTER_RING_RADIUS_RATIO,
) -> dict[str, float]:
    """Measure outer-ring heatmap energy share divided by outer-ring area share."""
    h, w = heatmap.shape[:2]
    gray = cv2.cvtColor(ref_rgb, cv2.COLOR_RGB2GRAY)
    retina_mask = gray > mask_threshold

    if np.any(retina_mask):
        ys, xs = np.where(retina_mask)
        cx = (float(xs.min()) + float(xs.max())) / 2.0
        cy = (float(ys.min()) + float(ys.max())) / 2.0
        retina_radius = max(
            float(xs.max() - xs.min() + 1),
            float(ys.max() - ys.min() + 1),
        ) / 2.0
    else:
        cx = (w - 1) / 2.0
        cy = (h - 1) / 2.0
        retina_radius = min(w, h) / 2.0

    yy, xx = np.ogrid[:h, :w]
    dist = np.hypot(xx - cx, yy - cy)
    outer_mask = dist > (ring_ratio * retina_radius)

    area_share = float(outer_mask.mean())
    total_energy = float(heatmap.sum())
    energy_share = float(heatmap[outer_mask].sum() / total_energy) if total_energy > 1e-12 else 0.0
    edge_bias_ratio = (energy_share / area_share) if area_share > 1e-12 else 0.0

    return {
        "energy_share": energy_share,
        "area_share": area_share,
        "outer_ring_ratio": edge_bias_ratio,
    }


def audit_gradcam(
    model_path: Path,
    preprocess_version: str,
    data_dir: Path,
    splits_dir: Path,
    output_path: Path,
) -> dict:
    """Run Grad-CAM audit over all test-split images and save per-class summary JSON."""
    device = get_device()
    model, ckpt = load_checkpoint(checkpoint_path=model_path, device=device)
    image_size = int(ckpt["image_size"])
    mean = tuple(ckpt["mean"])
    std = tuple(ckpt["std"])
    class_names = list(ckpt["class_names"])

    dataset_root = resolve_dataset_root(data_dir)
    test_df = pd.read_csv(splits_dir / "test.csv")

    records: list[dict] = []
    batch_size = 32
    total_images = len(test_df)

    with GradCAM(model=model, target_layers=[model.features[-1]]) as cam:
        for start in range(0, total_images, batch_size):
            chunk = test_df.iloc[start : start + batch_size]
            tensors: list[torch.Tensor] = []
            ref_rgbs: list[np.ndarray] = []

            for _, row in chunk.iterrows():
                img_path = dataset_root / row["filepath"]
                with Image.open(img_path) as img:
                    rgb_img = img.convert("RGB")
                    if preprocess_version == "v1":
                        tensor = preprocess_v1(rgb_img, image_size=image_size, mean=mean, std=std)
                        ref_rgb = np.array(
                            rgb_img.resize((image_size, image_size), Image.Resampling.BILINEAR)
                        )
                    elif preprocess_version == "v2":
                        tensor = preprocess_v2(rgb_img, image_size=image_size, mean=mean, std=std)
                        ref_rgb = np.array(prepare_retina_rgb_v2(rgb_img, image_size=image_size))
                    else:
                        raise ValueError(f"Unsupported preprocess version: {preprocess_version}")
                tensors.append(tensor)
                ref_rgbs.append(ref_rgb)

            batch_tensor = torch.stack(tensors, dim=0).to(device)
            with torch.no_grad():
                logits = model(batch_tensor)
                probs = torch.softmax(logits, dim=1).cpu().numpy()
            top1_indices = probs.argmax(axis=1).tolist()

            targets = [ClassifierOutputTarget(int(idx)) for idx in top1_indices]
            with torch.enable_grad():
                raw_cams = cam(input_tensor=batch_tensor, targets=targets)

            for i, (_, row) in enumerate(chunk.iterrows()):
                raw_cam = np.asarray(raw_cams[i], dtype=np.float32)
                c_min, c_max = float(raw_cam.min()), float(raw_cam.max())
                norm_cam = (raw_cam - c_min) / (c_max - c_min) if (c_max - c_min) > 1e-8 else np.zeros_like(raw_cam)
                heatmap = np.clip(
                    cv2.resize(norm_cam, (image_size, image_size), interpolation=cv2.INTER_LINEAR),
                    0.0,
                    1.0,
                ).astype(np.float32)

                metrics = compute_outer_ring_metrics(heatmap, ref_rgbs[i])
                pred_idx = top1_indices[i]
                records.append(
                    {
                        "filepath": row["filepath"],
                        "true_class": row["class"],
                        "pred_class": class_names[pred_idx],
                        "correct": bool(class_names[pred_idx] == row["class"]),
                        "energy_share": metrics["energy_share"],
                        "area_share": metrics["area_share"],
                        "outer_ring_ratio": metrics["outer_ring_ratio"],
                    }
                )

            done = min(start + batch_size, total_images)
            print(f"Processed {done}/{total_images} test images...", flush=True)

    rdf = pd.DataFrame(records)
    per_class: dict[str, dict[str, float | int]] = {}
    for cls_name in class_names:
        grp = rdf[rdf["true_class"] == cls_name]
        per_class[cls_name] = {
            "count": int(len(grp)),
            "mean_outer_ring_ratio": round(float(grp["outer_ring_ratio"].mean()), 4),
            "median_outer_ring_ratio": round(float(grp["outer_ring_ratio"].median()), 4),
            "mean_energy_share": round(float(grp["energy_share"].mean()), 4),
            "mean_area_share": round(float(grp["area_share"].mean()), 4),
            "pct_edge_biased_gt_1": round(float((grp["outer_ring_ratio"] > 1.0).mean() * 100.0), 2),
        }

    summary = {
        "model_path": str(model_path),
        "preprocess": preprocess_version,
        "num_test_images": int(len(rdf)),
        "outer_ring_radius_threshold": config.OUTER_RING_RADIUS_RATIO,
        "interpretation": "1.0 = uniform attention; > 1.0 = edge-biased; < 1.0 = center-focused",
        "overall": {
            "mean_outer_ring_ratio": round(float(rdf["outer_ring_ratio"].mean()), 4),
            "median_outer_ring_ratio": round(float(rdf["outer_ring_ratio"].median()), 4),
            "mean_energy_share": round(float(rdf["energy_share"].mean()), 4),
            "mean_area_share": round(float(rdf["area_share"].mean()), 4),
            "pct_edge_biased_gt_1": round(float((rdf["outer_ring_ratio"] > 1.0).mean() * 100.0), 2),
        },
        "per_class": per_class,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit Grad-CAM outer-ring attention on the test split.")
    parser.add_argument("--model", type=Path, default=config.CHECKPOINT_PATH, help="Path to checkpoint (.pt).")
    parser.add_argument("--preprocess", choices=["v1", "v2"], default="v2", help="Preprocessing version.")
    parser.add_argument("--data-dir", type=Path, default=config.DATA_DIR, help="Dataset root directory.")
    parser.add_argument("--splits-dir", type=Path, default=config.SPLITS_DIR, help="Directory containing test.csv.")
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output JSON path (default: artifacts/metrics/gradcam_audit_<preprocess>.json).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_path = args.output or (config.METRICS_DIR / f"gradcam_audit_{args.preprocess}.json")
    summary = audit_gradcam(
        model_path=args.model,
        preprocess_version=args.preprocess,
        data_dir=args.data_dir,
        splits_dir=args.splits_dir,
        output_path=output_path,
    )
    print(f"\n=== Grad-CAM Outer-Ring Audit ({args.preprocess}) ===")
    print(f"Model: {summary['model_path']} | Test images: {summary['num_test_images']}")
    ov = summary["overall"]
    print(
        f"Overall mean ratio: {ov['mean_outer_ring_ratio']:.4f} "
        f"(median: {ov['median_outer_ring_ratio']:.4f}, >1.0: {ov['pct_edge_biased_gt_1']:.1f}%)"
    )
    print("\nMean outer-ring ratio per class (1.0 = uniform, >1.0 = edge-biased):")
    for cls_name, vals in summary["per_class"].items():
        print(
            f"  {cls_name:22s}: mean={vals['mean_outer_ring_ratio']:.4f} "
            f"(median={vals['median_outer_ring_ratio']:.4f}, energy={vals['mean_energy_share']:.3f}, "
            f"area={vals['mean_area_share']:.3f}, >1.0={vals['pct_edge_biased_gt_1']:.1f}%, n={vals['count']})"
        )
    print(f"\nSaved audit JSON to: {output_path}")


if __name__ == "__main__":
    main()
