"""Prepare dataset: discover images, validate, deduplicate, save classes.json and splits."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import config
from src.data import (
    create_stratified_splits,
    discover_dataset,
    extract_patient_id,
    save_class_mapping,
    validate_and_deduplicate,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate, deduplicate, and split the retinal dataset.")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=config.DATA_DIR,
        help="Path to raw dataset directory (default: Data/raw/dataset).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dataset_root, class_files, ignored_files = discover_dataset(args.data_dir)

    print("=== Dataset Discovery ===")
    print(f"Dataset root: {dataset_root}")
    print("Class folders found:", sorted(class_files.keys()))
    print(f"Non-image / ignored files skipped ({len(ignored_files)}):")
    for p in ignored_files:
        print(f"  - {p.relative_to(dataset_root)}")

    results = validate_and_deduplicate(dataset_root, class_files)
    classes_payload = save_class_mapping(list(class_files.keys()), config.CLASSES_PATH)

    train_df, val_df, test_df = create_stratified_splits(
        clean_records=results["clean_records"],
        class_to_idx=classes_payload["class_to_idx"],
        splits_dir=config.SPLITS_DIR,
    )

    pattern_counts: dict[str, dict[str, int]] = {}
    unique_ids: set[str] = set()
    for cls_name in sorted(results["clean_counts"].keys()):
        cls_records = [r for r in results["clean_records"] if r["class"] == cls_name]
        matched_ids = [extract_patient_id(r["filepath"]) for r in cls_records]
        matched_only = [pid for pid in matched_ids if pid is not None]
        unique_ids.update(matched_only)
        pattern_counts[cls_name] = {
            "total": len(cls_records),
            "matched_id_pattern": len(matched_only),
            "unmatched": len(cls_records) - len(matched_only),
        }

    summary = {
        "dataset_root": str(dataset_root.relative_to(PROJECT_ROOT))
        if dataset_root.is_relative_to(PROJECT_ROOT)
        else str(dataset_root),
        "raw_counts": results["raw_counts"],
        "total_raw": sum(results["raw_counts"].values()),
        "corrupt_files": results["corrupt_files"],
        "corrupt_count": len(results["corrupt_files"]),
        "duplicates_removed": results["duplicates_removed"],
        "total_duplicates_removed": sum(results["duplicates_removed"].values()),
        "cross_class_duplicates": results["cross_class_duplicates"],
        "clean_counts": results["clean_counts"],
        "total_clean": sum(results["clean_counts"].values()),
        "filename_id_pattern_counts": pattern_counts,
        "unique_filename_ids": len(unique_ids),
        "splits": {
            "train": {
                "total": len(train_df),
                "by_class": train_df["class"].value_counts().sort_index().to_dict(),
            },
            "val": {
                "total": len(val_df),
                "by_class": val_df["class"].value_counts().sort_index().to_dict(),
            },
            "test": {
                "total": len(test_df),
                "by_class": test_df["class"].value_counts().sort_index().to_dict(),
            },
        },
        "note": (
            "Splitting is based on filename IDs (<number>_left / <number>_right), which are "
            "assumed to be patient identifiers. Files without that pattern are treated as "
            "individual groups, so complete patient-level separation across all images cannot be guaranteed."
        ),
    }

    summary_path = config.ARTIFACTS_DIR / "dataset_summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n=== Validation & Deduplication ===")
    print(f"Raw image counts per class: {results['raw_counts']} (total: {summary['total_raw']})")
    print(f"Corrupt files found: {summary['corrupt_count']}")
    for item in results["corrupt_files"]:
        print(f"  - [{item['class']}] {item['filepath']}: {item['reason']}")
    print(
        f"Exact duplicates removed per class: {results['duplicates_removed']} "
        f"(total: {summary['total_duplicates_removed']})"
    )
    if results["cross_class_duplicates"]:
        print(f"Cross-class exact duplicates found: {len(results['cross_class_duplicates'])}")
        for item in results["cross_class_duplicates"]:
            print(
                f"  - kept [{item['kept_class']}] {item['kept_filepath']} | "
                f"removed [{item['removed_class']}] {item['removed_filepath']}"
            )
    print(f"Clean image counts per class: {results['clean_counts']} (total: {summary['total_clean']})")

    print("\n=== Class Mapping (artifacts/classes.json) ===")
    print(json.dumps(classes_payload["class_to_idx"], indent=2))

    print("\n=== Filename ID Pattern (<number>_left / <number>_right) ===")
    for cls_name, counts in pattern_counts.items():
        print(
            f"  {cls_name}: {counts['matched_id_pattern']} matched, "
            f"{counts['unmatched']} unmatched (total {counts['total']})"
        )
    print(f"  Unique matched IDs: {len(unique_ids)}")

    print("\n=== Stratified Grouped Splits (~70% / 15% / 15%, random_state=42) ===")
    for split_name, split_df in [("train", train_df), ("val", val_df), ("test", test_df)]:
        counts = split_df["class"].value_counts().sort_index().to_dict()
        print(f"  {split_name}: {len(split_df)} images -> {counts}")

    print(f"\nSaved class mapping to: {config.CLASSES_PATH}")
    print(f"Saved split manifests to: {config.SPLITS_DIR}")
    print(f"Saved dataset summary to: {summary_path}")
    print(f"\nNote: {summary['note']}")


if __name__ == "__main__":
    main()
