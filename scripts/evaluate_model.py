"""CLI script to evaluate a trained checkpoint on the held-out test split."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import config
from src.evaluate import evaluate_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate trained Drishti model on held-out test split.")
    parser.add_argument("--data-dir", type=Path, default=config.DATA_DIR, help="Dataset root directory.")
    parser.add_argument("--checkpoint", type=Path, default=config.CHECKPOINT_PATH, help="Path to best_model.pt.")
    parser.add_argument("--splits-dir", type=Path, default=config.SPLITS_DIR, help="Directory with test.csv.")
    parser.add_argument("--output-dir", type=Path, default=config.METRICS_DIR, help="Directory to save metrics and charts.")
    parser.add_argument("--batch-size", type=int, default=config.BATCH_SIZE, help="DataLoader batch size.")
    parser.add_argument("--subset", type=int, default=0, help="If > 0, evaluate only N test samples (smoke tests).")
    parser.add_argument("--seed", type=int, default=config.RANDOM_SEED, help="Random seed for subsetting.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    metrics = evaluate_model(
        data_dir=args.data_dir,
        checkpoint_path=args.checkpoint,
        splits_dir=args.splits_dir,
        output_dir=args.output_dir,
        batch_size=args.batch_size,
        subset=args.subset,
        seed=args.seed,
    )
    print("\n=== Held-Out Test Evaluation ===")
    print(f"Samples evaluated: {metrics['num_samples']} (subset={metrics['subset']})")
    print(
        f"Accuracy: {metrics['accuracy']:.4f} | Macro F1: {metrics['macro_f1']:.4f} | "
        f"Weighted F1: {metrics['weighted_f1']:.4f} | Macro ROC-AUC: {metrics['macro_roc_auc']}"
    )
    print("\nPer-class metrics:")
    for cls_name, vals in metrics["per_class"].items():
        print(
            f"  {cls_name:22s} | P={vals['precision']:.4f} R={vals['recall']:.4f} "
            f"F1={vals['f1']:.4f} ROC-AUC={vals['roc_auc']} (n={vals['support']})"
        )
    print(f"\nSaved metrics and charts to: {args.output_dir}")
    print(f"Notice: {metrics['note']}")


if __name__ == "__main__":
    main()
