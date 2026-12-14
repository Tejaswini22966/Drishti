"""CLI script for two-stage EfficientNet-B0 training on existing split manifests."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import config
from src.train import train_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train EfficientNet-B0 on retinal fundus splits.")
    parser.add_argument("--data-dir", type=Path, default=config.DATA_DIR, help="Dataset root directory.")
    parser.add_argument("--splits-dir", type=Path, default=config.SPLITS_DIR, help="Directory with train/val/test CSVs.")
    parser.add_argument("--classes-path", type=Path, default=config.CLASSES_PATH, help="Path to classes.json.")
    parser.add_argument("--output-dir", type=Path, default=config.CHECKPOINTS_DIR, help="Checkpoint and log output dir.")
    parser.add_argument("--epochs-head", type=int, default=config.EPOCHS_HEAD, help="Stage 1 frozen-backbone epochs.")
    parser.add_argument("--epochs-finetune", type=int, default=config.EPOCHS_FINETUNE, help="Stage 2 full fine-tune epochs.")
    parser.add_argument("--lr-head", type=float, default=config.LR_HEAD, help="Stage 1 learning rate.")
    parser.add_argument("--lr-finetune", type=float, default=config.LR_FINETUNE, help="Stage 2 learning rate.")
    parser.add_argument("--batch-size", type=int, default=config.BATCH_SIZE, help="DataLoader batch size.")
    parser.add_argument("--patience", type=int, default=config.EARLY_STOPPING_PATIENCE, help="Stage 2 early stopping patience.")
    parser.add_argument("--subset", type=int, default=0, help="If > 0, use only N images per split for smoke tests.")
    parser.add_argument("--seed", type=int, default=config.RANDOM_SEED, help="Random seed.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = train_model(
        data_dir=args.data_dir,
        splits_dir=args.splits_dir,
        classes_path=args.classes_path,
        output_dir=args.output_dir,
        epochs_head=args.epochs_head,
        epochs_finetune=args.epochs_finetune,
        lr_head=args.lr_head,
        lr_finetune=args.lr_finetune,
        batch_size=args.batch_size,
        patience=args.patience,
        subset=args.subset,
        seed=args.seed,
        pretrained=True,
    )
    print("\n=== Training Summary ===")
    print(f"Device: {summary['device']} | num_workers: {summary['num_workers']}")
    print(f"Train samples: {summary['train_samples']} | Val samples: {summary['val_samples']}")
    print(f"Best validation loss: {summary['best_val_loss']:.4f}")
    print(f"Artifacts saved to: {args.output_dir}")


if __name__ == "__main__":
    main()
