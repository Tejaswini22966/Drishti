"""Dataset discovery, validation, deduplication, stratified splitting, and shared preprocessing."""

from __future__ import annotations

import hashlib
import json
import random
import re
from collections import defaultdict
from pathlib import Path
from typing import Callable

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image, UnidentifiedImageError
from sklearn.model_selection import StratifiedGroupKFold, train_test_split
from torch.utils.data import Dataset
from torchvision import transforms
from torchvision.transforms import functional as TF

from config import config

EXPECTED_CLASSES = ("cataract", "diabetic_retinopathy", "glaucoma", "normal")
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
PATIENT_ID_PATTERN = re.compile(r"^(\d+)_(left|right)$", re.IGNORECASE)


def extract_patient_id(filepath: str) -> str | None:
    """Return numeric ID from '<number>_left' / '<number>_right' filenames, else None."""
    match = PATIENT_ID_PATTERN.match(Path(filepath).stem)
    return match.group(1) if match else None


def extract_group_id(filepath: str) -> str:
    """Group by filename ID across all classes when present; otherwise use the file path."""
    patient_id = extract_patient_id(filepath)
    if patient_id is not None:
        return f"id:{patient_id}"
    return f"file:{filepath}"


def resolve_dataset_root(data_dir: Path | str) -> Path:
    """Find the directory containing the four expected class folders."""
    base = Path(data_dir)
    if not base.exists():
        raise FileNotFoundError(f"Dataset directory does not exist: {base}")

    expected = set(EXPECTED_CLASSES)
    direct_dirs = {p.name for p in base.iterdir() if p.is_dir() and not p.name.startswith(".")}
    if expected.issubset(direct_dirs):
        return base

    # Check one level deeper in case there is an extra parent folder (e.g., Data/raw/dataset).
    for child in sorted(base.iterdir()):
        if child.is_dir() and not child.name.startswith("."):
            child_dirs = {p.name for p in child.iterdir() if p.is_dir() and not p.name.startswith(".")}
            if expected.issubset(child_dirs):
                return child

    raise FileNotFoundError(
        f"Could not find class folders {sorted(EXPECTED_CLASSES)} inside {base}"
    )


def discover_dataset(data_dir: Path | str) -> tuple[Path, dict[str, list[Path]], list[Path]]:
    """Discover image files per class folder while ignoring non-image files (e.g., SPEC.md, .DS_Store)."""
    dataset_root = resolve_dataset_root(data_dir)
    class_files: dict[str, list[Path]] = {}
    ignored_files: list[Path] = []

    for item in sorted(dataset_root.iterdir()):
        if item.is_file():
            ignored_files.append(item)
            continue
        if not item.is_dir() or item.name.startswith("."):
            continue
        if item.name not in EXPECTED_CLASSES:
            continue

        images: list[Path] = []
        for file_path in sorted(item.rglob("*")):
            if not file_path.is_file():
                continue
            if file_path.name.startswith(".") or file_path.suffix.lower() not in IMAGE_EXTENSIONS:
                ignored_files.append(file_path)
                continue
            images.append(file_path)
        class_files[item.name] = images

    return dataset_root, class_files, ignored_files


def _sha256_file(path: Path, chunk_size: int = 65536) -> str:
    """Compute SHA-256 hash of a file's raw bytes."""
    digest = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def _verify_image_opens(path: Path) -> None:
    """Verify an image file can be decoded completely as RGB."""
    with Image.open(path) as img:
        img.verify()
    with Image.open(path) as img:
        img.convert("RGB").load()


def validate_and_deduplicate(
    dataset_root: Path,
    class_files: dict[str, list[Path]],
) -> dict:
    """Validate all discovered images and remove exact byte-identical duplicates."""
    raw_counts: dict[str, int] = {}
    corrupt_files: list[dict[str, str]] = []
    duplicates_removed_per_class: dict[str, int] = defaultdict(int)
    cross_class_duplicates: list[dict[str, str]] = []
    clean_records: list[dict[str, str]] = []

    seen_hashes: dict[str, tuple[str, str]] = {}

    for class_name in sorted(class_files.keys()):
        files = class_files[class_name]
        raw_counts[class_name] = len(files)

        for file_path in files:
            rel_path = file_path.relative_to(dataset_root).as_posix()
            try:
                _verify_image_opens(file_path)
            except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
                corrupt_files.append(
                    {
                        "filepath": rel_path,
                        "class": class_name,
                        "reason": f"{type(exc).__name__}: {exc}",
                    }
                )
                continue

            file_hash = _sha256_file(file_path)
            if file_hash in seen_hashes:
                first_class, first_path = seen_hashes[file_hash]
                duplicates_removed_per_class[class_name] += 1
                if first_class != class_name:
                    cross_class_duplicates.append(
                        {
                            "kept_filepath": first_path,
                            "kept_class": first_class,
                            "removed_filepath": rel_path,
                            "removed_class": class_name,
                        }
                    )
                continue

            seen_hashes[file_hash] = (class_name, rel_path)
            clean_records.append(
                {
                    "filepath": rel_path,
                    "class": class_name,
                    "sha256": file_hash,
                }
            )

    clean_counts = {c: 0 for c in sorted(class_files.keys())}
    for rec in clean_records:
        clean_counts[rec["class"]] += 1

    duplicates_removed = {
        c: int(duplicates_removed_per_class.get(c, 0)) for c in sorted(class_files.keys())
    }

    return {
        "raw_counts": raw_counts,
        "corrupt_files": corrupt_files,
        "duplicates_removed": duplicates_removed,
        "cross_class_duplicates": cross_class_duplicates,
        "clean_counts": clean_counts,
        "clean_records": clean_records,
    }


def save_class_mapping(
    class_names: list[str] | tuple[str, ...],
    classes_path: Path = config.CLASSES_PATH,
) -> dict:
    """Create and save sorted class-to-index mapping once to artifacts/classes.json."""
    sorted_classes = sorted(class_names)
    class_to_idx = {name: idx for idx, name in enumerate(sorted_classes)}
    idx_to_class = {str(idx): name for idx, name in enumerate(sorted_classes)}

    payload = {
        "classes": sorted_classes,
        "class_to_idx": class_to_idx,
        "idx_to_class": idx_to_class,
        "display_names": {name: config.DISPLAY_NAMES[name] for name in sorted_classes},
    }
    classes_path.parent.mkdir(parents=True, exist_ok=True)
    with classes_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    return payload


def load_class_mapping(classes_path: Path = config.CLASSES_PATH) -> dict:
    """Load the saved class mapping from artifacts/classes.json without re-deriving it."""
    if not classes_path.exists():
        raise FileNotFoundError(
            f"Class mapping not found at {classes_path}. Run scripts/prepare_dataset.py first."
        )
    with classes_path.open("r", encoding="utf-8") as f:
        return json.load(f)


def create_stratified_splits(
    clean_records: list[dict[str, str]],
    class_to_idx: dict[str, int],
    splits_dir: Path = config.SPLITS_DIR,
    train_ratio: float = config.TRAIN_RATIO,
    val_ratio: float = config.VAL_RATIO,
    test_ratio: float = config.TEST_RATIO,
    random_state: int = config.RANDOM_SEED,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Create grouped stratified ~70/15/15 train/val/test CSV manifests and assert zero ID/file overlap."""
    if abs((train_ratio + val_ratio + test_ratio) - 1.0) > 1e-6:
        raise ValueError("Split ratios must sum to 1.0")

    df = pd.DataFrame(clean_records)
    df["label"] = df["class"].map(class_to_idx)
    df = df[["filepath", "class", "label"]].sort_values("filepath").reset_index(drop=True)
    groups = df["filepath"].apply(extract_group_id)

    # Stage 1: 10-fold StratifiedGroupKFold -> 7 folds train (~70%), 3 folds temp (~30%).
    sgkf_outer = StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=random_state)
    outer_folds = list(sgkf_outer.split(df, df["label"], groups))
    n_train_folds = round(train_ratio * 10)
    train_indices = [idx for fold_idx in range(n_train_folds) for idx in outer_folds[fold_idx][1]]
    temp_indices = [idx for fold_idx in range(n_train_folds, 10) for idx in outer_folds[fold_idx][1]]

    train_df = df.iloc[train_indices].copy()
    temp_df = df.iloc[temp_indices].reset_index(drop=True)
    temp_groups = temp_df["filepath"].apply(extract_group_id)

    # Stage 2: 2-fold StratifiedGroupKFold on temp (~30%) -> ~15% val, ~15% test.
    sgkf_inner = StratifiedGroupKFold(n_splits=2, shuffle=True, random_state=random_state)
    val_rel_idx, test_rel_idx = next(sgkf_inner.split(temp_df, temp_df["label"], temp_groups))

    val_df = temp_df.iloc[val_rel_idx].copy()
    test_df = temp_df.iloc[test_rel_idx].copy()

    train_df = train_df.sort_values("filepath").reset_index(drop=True)
    val_df = val_df.sort_values("filepath").reset_index(drop=True)
    test_df = test_df.sort_values("filepath").reset_index(drop=True)

    train_paths = set(train_df["filepath"])
    val_paths = set(val_df["filepath"])
    test_paths = set(test_df["filepath"])
    assert train_paths.isdisjoint(val_paths), "Train and val splits share filepaths!"
    assert train_paths.isdisjoint(test_paths), "Train and test splits share filepaths!"
    assert val_paths.isdisjoint(test_paths), "Val and test splits share filepaths!"

    train_ids = {pid for fp in train_df["filepath"] if (pid := extract_patient_id(fp)) is not None}
    val_ids = {pid for fp in val_df["filepath"] if (pid := extract_patient_id(fp)) is not None}
    test_ids = {pid for fp in test_df["filepath"] if (pid := extract_patient_id(fp)) is not None}
    assert train_ids.isdisjoint(val_ids), "Train and val splits share filename IDs!"
    assert train_ids.isdisjoint(test_ids), "Train and test splits share filename IDs!"
    assert val_ids.isdisjoint(test_ids), "Val and test splits share filename IDs!"

    assert len(train_df) + len(val_df) + len(test_df) == len(df), "Split sizes do not match total!"

    splits_dir.mkdir(parents=True, exist_ok=True)
    train_df.to_csv(splits_dir / "train.csv", index=False)
    val_df.to_csv(splits_dir / "val.csv", index=False)
    test_df.to_csv(splits_dir / "test.csv", index=False)

    return train_df, val_df, test_df


def get_eval_transform_v1(
    image_size: int = config.IMAGE_SIZE,
    mean: tuple[float, float, float] = config.IMAGENET_MEAN,
    std: tuple[float, float, float] = config.IMAGENET_STD,
) -> transforms.Compose:
    """Legacy v1 deterministic preprocessing (kept only for auditing the v1 baseline model)."""
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    )


def preprocess_v1(
    image: Image.Image,
    image_size: int = config.IMAGE_SIZE,
    mean: tuple[float, float, float] = config.IMAGENET_MEAN,
    std: tuple[float, float, float] = config.IMAGENET_STD,
) -> torch.Tensor:
    """Legacy v1 preprocessing (resize + ImageNet norm), used only for auditing v1."""
    rgb_image = image.convert("RGB")
    return get_eval_transform_v1(image_size=image_size, mean=mean, std=std)(rgb_image)


class CropRetinaSquare:
    """Find the retina with grayscale > threshold and crop a centered square (pad with black if needed)."""

    def __init__(self, mask_threshold: int = config.RETINA_MASK_THRESHOLD) -> None:
        self.mask_threshold = int(mask_threshold)

    def __call__(self, image: Image.Image) -> Image.Image:
        rgb = np.array(image.convert("RGB"))
        h, w = rgb.shape[:2]
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        mask = gray > self.mask_threshold

        if np.any(mask):
            ys, xs = np.where(mask)
            y_min, y_max = int(ys.min()), int(ys.max()) + 1
            x_min, x_max = int(xs.min()), int(xs.max()) + 1
            box_h = y_max - y_min
            box_w = x_max - x_min
            side = max(box_h, box_w)
            cx = (x_min + x_max) / 2.0
            cy = (y_min + y_max) / 2.0
            x0 = int(round(cx - side / 2.0))
            y0 = int(round(cy - side / 2.0))
        else:
            side = max(h, w)
            x0 = (w - side) // 2
            y0 = (h - side) // 2

        x1 = x0 + side
        y1 = y0 + side

        canvas = np.zeros((side, side, 3), dtype=np.uint8)
        src_x0 = max(0, x0)
        src_y0 = max(0, y0)
        src_x1 = min(w, x1)
        src_y1 = min(h, y1)

        if src_x1 > src_x0 and src_y1 > src_y0:
            dst_x0 = src_x0 - x0
            dst_y0 = src_y0 - y0
            dst_x1 = dst_x0 + (src_x1 - src_x0)
            dst_y1 = dst_y0 + (src_y1 - src_y0)
            canvas[dst_y0:dst_y1, dst_x0:dst_x1] = rgb[src_y0:src_y1, src_x0:src_x1]

        return Image.fromarray(canvas, mode="RGB")

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(mask_threshold={self.mask_threshold})"


class ApplyCircularMask:
    """Zero out pixels outside a circle of radius_ratio * half_width (LAST spatial step)."""

    def __init__(self, radius_ratio: float = config.CIRCULAR_MASK_RADIUS_RATIO) -> None:
        self.radius_ratio = float(radius_ratio)

    def __call__(self, image: Image.Image) -> Image.Image:
        rgb = np.array(image.convert("RGB"))
        h, w = rgb.shape[:2]
        cx = (w - 1) / 2.0
        cy = (h - 1) / 2.0
        radius = self.radius_ratio * (min(w, h) / 2.0)
        yy, xx = np.ogrid[:h, :w]
        circle_mask = ((xx - cx) ** 2 + (yy - cy) ** 2) <= (radius ** 2)
        masked = np.where(circle_mask[:, :, None], rgb, 0).astype(np.uint8)
        return Image.fromarray(masked, mode="RGB")

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(radius_ratio={self.radius_ratio})"


class RandomGamma:
    """Randomly adjust gamma within [min_gamma, max_gamma]."""

    def __init__(self, gamma_range: tuple[float, float] = (0.7, 1.4)) -> None:
        self.gamma_range = (float(gamma_range[0]), float(gamma_range[1]))

    def __call__(self, image: Image.Image) -> Image.Image:
        gamma = random.uniform(self.gamma_range[0], self.gamma_range[1])
        return TF.adjust_gamma(image, gamma=gamma)

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(gamma_range={self.gamma_range})"


def get_v2_postprocess(
    mean: tuple[float, float, float] = config.IMAGENET_MEAN,
    std: tuple[float, float, float] = config.IMAGENET_STD,
    radius_ratio: float = config.CIRCULAR_MASK_RADIUS_RATIO,
) -> transforms.Compose:
    """Shared final steps for both v2 training and inference: circular mask -> tensor -> ImageNet norm."""
    return transforms.Compose(
        [
            ApplyCircularMask(radius_ratio=radius_ratio),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    )


def prepare_retina_rgb_v2(
    image: Image.Image,
    image_size: int = config.IMAGE_SIZE,
    mask_threshold: int = config.RETINA_MASK_THRESHOLD,
    radius_ratio: float = config.CIRCULAR_MASK_RADIUS_RATIO,
) -> Image.Image:
    """Return the square-cropped, resized, circular-masked 224x224 RGB PIL image (before normalization)."""
    cropped = CropRetinaSquare(mask_threshold=mask_threshold)(image.convert("RGB"))
    resized = cropped.resize((image_size, image_size), Image.Resampling.BILINEAR)
    return ApplyCircularMask(radius_ratio=radius_ratio)(resized)


def get_eval_transform_v2(
    image_size: int = config.IMAGE_SIZE,
    mean: tuple[float, float, float] = config.IMAGENET_MEAN,
    std: tuple[float, float, float] = config.IMAGENET_STD,
    mask_threshold: int = config.RETINA_MASK_THRESHOLD,
    radius_ratio: float = config.CIRCULAR_MASK_RADIUS_RATIO,
) -> transforms.Compose:
    """Shared v2 preprocessing used for validation, test, inference, Grad-CAM, and the app."""
    return transforms.Compose(
        [
            CropRetinaSquare(mask_threshold=mask_threshold),
            transforms.Resize((image_size, image_size)),
            get_v2_postprocess(mean=mean, std=std, radius_ratio=radius_ratio),
        ]
    )


def get_train_transform_v2(
    image_size: int = config.IMAGE_SIZE,
    mean: tuple[float, float, float] = config.IMAGENET_MEAN,
    std: tuple[float, float, float] = config.IMAGENET_STD,
    mask_threshold: int = config.RETINA_MASK_THRESHOLD,
    radius_ratio: float = config.CIRCULAR_MASK_RADIUS_RATIO,
) -> transforms.Compose:
    """Stronger v2 training augmentations with circular mask applied LAST before tensor/normalisation."""
    return transforms.Compose(
        [
            CropRetinaSquare(mask_threshold=mask_threshold),
            transforms.RandomResizedCrop(size=(image_size, image_size), scale=(0.8, 1.0)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.5),
            transforms.RandomRotation(degrees=20),
            transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.2, hue=0.02),
            RandomGamma(gamma_range=(0.7, 1.4)),
            transforms.RandomApply([transforms.GaussianBlur(kernel_size=5, sigma=(0.1, 2.0))], p=0.3),
            get_v2_postprocess(mean=mean, std=std, radius_ratio=radius_ratio),
        ]
    )


def preprocess_v2(
    image: Image.Image,
    image_size: int = config.IMAGE_SIZE,
    mean: tuple[float, float, float] = config.IMAGENET_MEAN,
    std: tuple[float, float, float] = config.IMAGENET_STD,
) -> torch.Tensor:
    """Convert any PIL image to RGB and apply the shared v2 evaluation/inference transform."""
    rgb_image = image.convert("RGB")
    return get_eval_transform_v2(image_size=image_size, mean=mean, std=std)(rgb_image)


# Default aliases point to v2 everywhere in training, evaluation, inference, Grad-CAM, and app.
get_eval_transform = get_eval_transform_v2
get_train_transform = get_train_transform_v2
preprocess_image = preprocess_v2


class RetinalDataset(Dataset):
    """PyTorch Dataset backed by a split CSV manifest."""

    def __init__(
        self,
        csv_path: Path | str,
        data_dir: Path | str,
        transform: Callable[[Image.Image], torch.Tensor] | None = None,
        subset: int = 0,
        seed: int = config.RANDOM_SEED,
    ) -> None:
        self.dataset_root = resolve_dataset_root(data_dir)
        df = pd.read_csv(csv_path)
        if subset and subset > 0 and subset < len(df):
            n_classes = df["label"].nunique()
            if subset >= n_classes:
                df, _ = train_test_split(
                    df,
                    train_size=subset,
                    stratify=df["label"],
                    random_state=seed,
                )
                df = df.reset_index(drop=True)
            else:
                df = df.sample(n=subset, random_state=seed).reset_index(drop=True)
        self.df = df
        self.transform = transform or get_eval_transform()

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        row = self.df.iloc[idx]
        img_path = self.dataset_root / row["filepath"]
        with Image.open(img_path) as img:
            rgb_img = img.convert("RGB")
            tensor = self.transform(rgb_img)
        return tensor, int(row["label"])
