"""Tests for dataset discovery, class mapping, split integrity, and preprocessing."""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from PIL import Image

from config import config
from src.data import (
    EXPECTED_CLASSES,
    discover_dataset,
    extract_patient_id,
    get_eval_transform,
    get_train_transform,
    load_class_mapping,
    prepare_retina_rgb_v2,
    preprocess_image,
    preprocess_v1,
    preprocess_v2,
)


def test_dataset_discovery_and_class_mapping() -> None:
    dataset_root, class_files, _ = discover_dataset(config.DATA_DIR)
    assert dataset_root.exists()
    assert tuple(sorted(class_files.keys())) == tuple(sorted(EXPECTED_CLASSES))
    for cls_name, files in class_files.items():
        assert len(files) > 0, f"Class {cls_name} has no images"

    mapping = load_class_mapping(config.CLASSES_PATH)
    assert mapping["classes"] == sorted(EXPECTED_CLASSES)
    assert mapping["class_to_idx"] == {
        name: idx for idx, name in enumerate(sorted(EXPECTED_CLASSES))
    }


def test_split_integrity_and_proportions() -> None:
    mapping = load_class_mapping(config.CLASSES_PATH)
    class_to_idx = mapping["class_to_idx"]

    train_df = pd.read_csv(config.SPLITS_DIR / "train.csv")
    val_df = pd.read_csv(config.SPLITS_DIR / "val.csv")
    test_df = pd.read_csv(config.SPLITS_DIR / "test.csv")

    expected_cols = ["filepath", "class", "label"]
    for df in (train_df, val_df, test_df):
        assert list(df.columns) == expected_cols
        assert not df.isna().any().any()
        assert (df["class"].map(class_to_idx) == df["label"]).all()

    train_paths = set(train_df["filepath"])
    val_paths = set(val_df["filepath"])
    test_paths = set(test_df["filepath"])

    assert len(train_paths) == len(train_df)
    assert len(val_paths) == len(val_df)
    assert len(test_paths) == len(test_df)
    assert train_paths.isdisjoint(val_paths)
    assert train_paths.isdisjoint(test_paths)
    assert val_paths.isdisjoint(test_paths)

    # Ensure no filename ID (<number>_left / <number>_right) appears in more than one split.
    train_ids = {pid for fp in train_df["filepath"] if (pid := extract_patient_id(fp)) is not None}
    val_ids = {pid for fp in val_df["filepath"] if (pid := extract_patient_id(fp)) is not None}
    test_ids = {pid for fp in test_df["filepath"] if (pid := extract_patient_id(fp)) is not None}
    assert len(train_ids) > 0 and len(val_ids) > 0 and len(test_ids) > 0
    assert train_ids.isdisjoint(val_ids)
    assert train_ids.isdisjoint(test_ids)
    assert val_ids.isdisjoint(test_ids)

    total = len(train_df) + len(val_df) + len(test_df)
    assert abs(len(train_df) / total - config.TRAIN_RATIO) < 0.01
    assert abs(len(val_df) / total - config.VAL_RATIO) < 0.01
    assert abs(len(test_df) / total - config.TEST_RATIO) < 0.01

    # Verify every class appears in each split in roughly 70/15/15 proportion.
    for cls_name in mapping["classes"]:
        cls_total = (
            (train_df["class"] == cls_name).sum()
            + (val_df["class"] == cls_name).sum()
            + (test_df["class"] == cls_name).sum()
        )
        assert abs((train_df["class"] == cls_name).sum() / cls_total - config.TRAIN_RATIO) < 0.01
        assert abs((val_df["class"] == cls_name).sum() / cls_total - config.VAL_RATIO) < 0.01
        assert abs((test_df["class"] == cls_name).sum() / cls_total - config.TEST_RATIO) < 0.01


def test_preprocessing_shape_normalisation_and_shared_pipeline() -> None:
    # Square grayscale image tests RGB conversion, circular mask, and ImageNet normalisation.
    gray_img = Image.new("L", (256, 256), color=128)
    tensor = preprocess_v2(gray_img)

    assert isinstance(tensor, torch.Tensor)
    assert tensor.shape == (3, config.IMAGE_SIZE, config.IMAGE_SIZE)

    # Default preprocess_image must be identical to preprocess_v2.
    assert torch.allclose(preprocess_image(gray_img), tensor, atol=1e-6)

    # Check circular mask (radius = 0.92 * half_width) on both cropped RGB and normalized tensor.
    masked_rgb = np.array(prepare_retina_rgb_v2(gray_img))
    assert masked_rgb.shape == (config.IMAGE_SIZE, config.IMAGE_SIZE, 3)

    h, w = config.IMAGE_SIZE, config.IMAGE_SIZE
    cx = (w - 1) / 2.0
    cy = (h - 1) / 2.0
    radius = config.CIRCULAR_MASK_RADIUS_RATIO * (w / 2.0)
    yy, xx = np.ogrid[:h, :w]
    outside_mask = ((xx - cx) ** 2 + (yy - cy) ** 2) > (radius ** 2)
    inside_mask = ((xx - cx) ** 2 + (yy - cy) ** 2) <= ((radius - 2.0) ** 2)

    assert np.all(masked_rgb[outside_mask] == 0), "Pixels outside circular mask must be zero"
    assert np.all(masked_rgb[inside_mask] == 128), "Pixels inside circular mask should retain retina value"

    for c in range(3):
        expected_zero_norm = (0.0 - config.IMAGENET_MEAN[c]) / config.IMAGENET_STD[c]
        expected_inside_norm = (128.0 / 255.0 - config.IMAGENET_MEAN[c]) / config.IMAGENET_STD[c]
        assert torch.allclose(
            tensor[c][torch.from_numpy(outside_mask)],
            torch.full((int(outside_mask.sum()),), expected_zero_norm),
            atol=1e-4,
        )
        assert torch.allclose(
            tensor[c][torch.from_numpy(inside_mask)],
            torch.full((int(inside_mask.sum()),), expected_inside_norm),
            atol=1e-4,
        )

    # Non-square image with off-center bright retina region must crop/pad cleanly to (3, 224, 224) with zero corners.
    rect = np.zeros((240, 360, 3), dtype=np.uint8)
    rect[40:200, 120:280] = 160
    rect_tensor = preprocess_v2(Image.fromarray(rect, mode="RGB"))
    assert rect_tensor.shape == (3, config.IMAGE_SIZE, config.IMAGE_SIZE)
    for c in range(3):
        expected_zero_norm = (0.0 - config.IMAGENET_MEAN[c]) / config.IMAGENET_STD[c]
        assert torch.allclose(
            rect_tensor[c][torch.from_numpy(outside_mask)],
            torch.full((int(outside_mask.sum()),), expected_zero_norm),
            atol=1e-4,
        )

    # Legacy preprocess_v1 still works for auditing v1 baseline.
    v1_tensor = preprocess_v1(gray_img)
    assert v1_tensor.shape == (3, config.IMAGE_SIZE, config.IMAGE_SIZE)

    # Confirm train and eval transforms share the exact same CropRetinaSquare start and v2 postprocess end.
    eval_t = get_eval_transform()
    train_t = get_train_transform()
    assert repr(train_t.transforms[0]) == repr(eval_t.transforms[0])
    assert repr(train_t.transforms[-1]) == repr(eval_t.transforms[-1])
