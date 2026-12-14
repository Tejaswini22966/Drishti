# Drishti — Explainable AI Retinal Screening-Support Prototype

**Drishti** is an experimental, explainable deep learning screening-support prototype that analyzes retinal fundus photographs across four dataset-defined categories (**Normal**, **Cataract**, **Glaucoma**, **Diabetic Retinopathy**) using EfficientNet-B0, OpenCV image quality gating, Grad-CAM visual explanations, uncertainty handling, and plain-language care guidance.

> **Medical Disclaimer:** Drishti is an experimental AI screening-support prototype and is **not** clinically validated. It does **not** provide a diagnosis, medical advice, or treatment recommendations, and does not replace a qualified eye-care professional.

---

## Problem Statement

Cataract, glaucoma, and diabetic retinopathy are leading causes of vision impairment and blindness. Glaucoma and early diabetic retinopathy can progress with minimal early symptoms, meaning delayed care can lead to irreversible vision loss. Drishti demonstrates how explainable AI—paired with strict pre-screening quality gates, uncertainty abstention, and human-centered safety guidance—can support screening awareness and encourage timely professional eye examinations.

---

## Key Features

- **Pre-Screening Image Quality Gate (OpenCV):** Verifies file readability, minimum dimensions (`>= 128 px`), retina mask coverage (`>= 5%`), retina-region brightness (`25.0–225.0`), and Laplacian sharpness (`>= 10.0`), blocking blurry, dark, overexposed, undersized, or corrupt inputs (`99.34%` pass rate across the `4,215`-image dataset).
- **4-Class Screening Classification (EfficientNet-B0):** Transfer learning from ImageNet with shared `preprocess_v2` (retina square crop, `224×224` resize, `0.92` circular mask, ImageNet normalization) across training, validation, test, Grad-CAM, and the app.
- **Grad-CAM Visual Explanations:** Targets `model.features[-1]` with gradients enabled (`torch.enable_grad()`) separately from `torch.no_grad()` prediction, aligned directly on the `224×224` cropped, circular-masked retina.
- **Uncertainty Handling:** Flags predictions below `0.60` top-1 model probability as `Uncertain Result: Please Consult an Eye-Care Professional`.
- **Safety Guidance & Urgent Symptom Checklist:** Approved static medical text, urgent-symptom checkboxes that override care guidance to **Urgent**, and local in-memory processing (uploads are never saved to disk or logged).
- **Downloadable Screening Summary (`.txt`):** Includes timestamp, outcome, probabilities, Grad-CAM note, guidance, and disclaimer—with zero image data, file paths, or personal data.
- **Model Performance & Audit Dashboard:** Displays real held-out test metrics, confusion matrix, per-class chart, ROC curves, and v1-vs-v2 comparison including Grad-CAM outer-ring attention audits.

---

## Dataset (`Data/raw/dataset`)

Source: Kaggle *Eye Diseases Classification* (`gunavenkatdoddi/eye-diseases-classification`).

- **Raw files discovered:** `4,217` images (`1` non-image `.DS_Store` skipped)
- **Corrupt files:** `0`
- **Exact SHA-256 duplicates removed:** `2` (cross-class duplicates removed from `glaucoma`: `1415_right.jpg`, `625_left.jpg`)
- **Clean dataset total:** **`4,215`** images
  - `cataract`: `1,038`
  - `diabetic_retinopathy`: `1,098`
  - `glaucoma`: `1,005`
  - `normal`: `1,074`
- **Grouped Stratified Split (`StratifiedGroupKFold`, ~70% / 15% / 15%, `random_state=42`):**
  - `2,774 / 4,215` (`65.8%`) images follow `<number>_left` / `<number>_right` across `1,539` unique IDs. Grouping by numeric ID across all classes reduced cross-split ID overlap from `580` IDs to **`0`**:
  - **Train:** `2,952` (`cataract`: 726, `diabetic_retinopathy`: 770, `glaucoma`: 704, `normal`: 752)
  - **Validation:** `632` (`cataract`: 156, `diabetic_retinopathy`: 164, `glaucoma`: 151, `normal`: 161)
  - **Test:** `631` (`cataract`: 156, `diabetic_retinopathy`: 164, `glaucoma`: 150, `normal`: 161)

---

## Model & Training

- **Architecture:** `torchvision.models.efficientnet_b0` (ImageNet pretrained weights, Dropout preserved, `classifier[1]` replaced with `Linear(1280, 4)`).
- **Two-Stage Training (`CrossEntropyLoss`, `AdamW`, batch size `32`, seed `42`):**
  - **Stage 1:** Freeze backbone (`model.features`), train classifier head for `3` epochs (`lr = 1e-3`).
  - **Stage 2:** Unfreeze all layers, fine-tune up to `15` epochs (`lr = 1e-4`) with early stopping (`patience = 4`) on validation loss.
- **Stronger v2 Training Augmentations (train split only):** `CropRetinaSquare` → `RandomResizedCrop(224, scale=(0.8, 1.0))` → horizontal & vertical flips (`p=0.5`) → rotation (`±20°`) → `ColorJitter(brightness=0.4, contrast=0.4, saturation=0.2, hue=0.02)` → `RandomGamma(0.7, 1.4)` → `GaussianBlur(p=0.3, sigma=(0.1, 2.0))` → `ApplyCircularMask(0.92)` (last spatial step) → `ToTensor()` → ImageNet normalization.

---

## How the v1 Shortcut Was Found & Fixed

During Phase 5 Grad-CAM inspection on the **v1** baseline model (trained on uncropped `224×224` full-frame images), heatmaps for `diabetic_retinopathy` images concentrated on image corners/border notches rather than central retinal pathology.

To quantify this, [`scripts/audit_gradcam.py`](scripts/audit_gradcam.py) measures the **outer-ring attention ratio** across all `631` test images: the share of Grad-CAM energy outside `0.80 × retina_radius` divided by that ring's area share (`1.0` = uniform attention; `> 1.0` = edge-biased; `< 1.0` = center-focused).

- **v1 Audit (`preprocess_v1`):** `diabetic_retinopathy` had a mean outer-ring ratio of **`1.3294`** (`90.85%` of test images edge-biased `> 1.0`), confirming heavy corner/border reliance.
- **v2 Fix (`preprocess_v2` + stronger augmentations):** Tightly square-crops the retina (`grayscale > 10`), resizes to `224×224`, masks everything outside radius `0.92 × half_width` to black as the last spatial step, and retrains with stronger color/gamma/blur/geometric augmentations.
- **v2 Audit (`preprocess_v2`):** Overall edge-biased images dropped from `29.95%` to **`0.79%`**, and `diabetic_retinopathy` outer-ring ratio dropped from `1.3294` (`90.85%`) to **`0.5751`** (`1.22%`).

### Real v1 vs. v2 Evaluation & Audit Results (`631` Held-Out Test Images)

| Metric | v1 Baseline | v2 (Crop + Mask + Aug) |
| --- | ---: | ---: |
| **Test Accuracy** | `92.39%` (`0.9239`) | `88.59%` (`0.8859`) |
| **Macro F1** | `0.9215` | `0.8853` |
| **Weighted F1** | `0.9226` | `0.8851` |
| **Macro ROC-AUC** | `0.9882` | `0.9797` |
| **Overall Grad-CAM Outer-Ring Ratio (`%>1.0`)** | `0.7916` (`29.95%`) | `0.5591` (`0.79%`) |

| Class (`support`) | v1 Prec / Rec / F1 | v2 Prec / Rec / F1 | v2 ROC-AUC | v1 → v2 Outer-Ring Ratio (`%>1.0`) |
| --- | :---: | :---: | ---: | :---: |
| **Cataract** (`156`) | `0.9012 / 0.9936 / 0.9451` | `0.9557 / 0.9679 / 0.9618` | `0.9988` | `0.4778 (1.28%)` → `0.5747 (0.00%)` |
| **Diabetic Retinopathy** (`164`) | `0.9820 / 1.0000 / 0.9909` | `0.8889 / 0.9268 / 0.9075` | `0.9848` | **`1.3294 (90.85%)`** → **`0.5751 (1.22%)`** |
| **Glaucoma** (`150`) | `0.9242 / 0.8133 / 0.8652` | `0.8667 / 0.8667 / 0.8667` | `0.9778` | `0.4934 (4.67%)` → `0.5029 (0.00%)` |
| **Normal** (`161`) | `0.8875 / 0.8820 / 0.8847` | `0.8289 / 0.7826 / 0.8051` | `0.9576` | `0.8256 (19.25%)` → `0.5800 (1.86%)` |

*(Caution: The audit ratio is not directly comparable across versions because v2 masks the image corners by design. These metrics apply strictly to this held-out split and do not represent clinical performance.)*

---

## Installation & Setup

Requires Python `3.11` (or `3.12`).

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

> **Note:** The first training or model download run fetches EfficientNet-B0 ImageNet pretrained weights from the internet and caches them locally for subsequent runs.

---

## Usage Commands

### 1. Launch the Streamlit App
```bash
.venv/bin/streamlit run app.py
```

### 2. Prepare Dataset Splits (already run; do not overwrite existing splits unless regenerating)
```bash
.venv/bin/python scripts/prepare_dataset.py --data-dir Data/raw/dataset
```

### 3. Train Locally (Smoke Test Only on CPU) or Full Training on GPU
```bash
# Local smoke test (64 images, 1 epoch per stage)
.venv/bin/python scripts/train_model.py --data-dir Data/raw/dataset --epochs-head 1 --epochs-finetune 1 --subset 64

# Full training (recommended on GPU / Colab / Kaggle)
python scripts/train_model.py --data-dir /path/to/dataset --epochs-head 3 --epochs-finetune 15 --batch-size 32 --subset 0
```

#### Training on Google Colab / Kaggle (GPU)
1. Select a **T4 GPU** runtime (`Accelerator: GPU` and `Internet: On` in Kaggle).
2. Upload the project code (`config/`, `src/`, `scripts/`, `artifacts/classes.json`, `artifacts/splits/*.csv`) without dataset images.
3. Ensure `grad-cam` is installed (`!pip install -q grad-cam`; Colab/Kaggle already provide CUDA PyTorch and the rest of the training stack).
4. Point `--data-dir` to the downloaded Kaggle dataset directory (`gunavenkatdoddi/eye-diseases-classification`) and run:
   ```bash
   python scripts/train_model.py --data-dir "<DATASET_PATH>" --epochs-head 3 --epochs-finetune 15 --batch-size 32 --subset 0
   python scripts/evaluate_model.py --data-dir "<DATASET_PATH>"
   python scripts/audit_gradcam.py --model artifacts/checkpoints/best_model.pt --preprocess v2 --data-dir "<DATASET_PATH>"
   ```
5. Copy `artifacts/checkpoints/` (`best_model.pt`, `training_history.csv`, `training_curves.png`, `config_used.json`, `training.log`) and `artifacts/metrics/` back into the local `artifacts/` folder.

### 4. Evaluate Held-Out Test Split & Run Grad-CAM Audit
```bash
.venv/bin/python scripts/evaluate_model.py --data-dir Data/raw/dataset
.venv/bin/python scripts/audit_gradcam.py --model artifacts/checkpoints/best_model.pt --preprocess v2 --data-dir Data/raw/dataset
```

### 5. Run Test Suite
```bash
.venv/bin/python -m pytest -v
```

---

## Limitations

- **Not clinically validated:** Experimental academic prototype; cannot diagnose disease or guide treatment.
- **Four categories only:** Recognizes only `Normal`, `Cataract`, `Glaucoma`, and `Diabetic Retinopathy` as defined by this dataset.
- **Source & lighting differences:** Filename patterns differ by class, indicating likely multi-source origins; the model may still partly rely on source-specific colour or uneven lighting cues.
- **Partial patient-level grouping:** Splitting groups images by `<number>_left`/`<number>_right` filename IDs, assumed to be patient identifiers; images lacking that pattern could not be grouped by patient.
- **Cataract & modality limits:** Cataract primarily clouds the eye's lens rather than the retina, so fundus photography has inherent limits; fundus images also cannot detect every eye condition.
- **Uncalibrated probabilities & OOD limits:** Softmax probabilities are not clinically calibrated, and a 4-class classifier cannot reliably detect non-retinal / out-of-distribution images.
- **Grad-CAM interpretation:** Highlights influential image regions for the model's prediction and is not proof of clinical pathology.

---

## Future Scope

- External validation on independent, multi-center clinical datasets with verified patient IDs and camera metadata.
- Post-hoc probability calibration (e.g., temperature scaling) and explicit out-of-distribution detection.
- Ophthalmologist-annotated region alignment checks for Grad-CAM / interpretability evaluation.
- Support for multi-label co-occurring eye conditions and standardized clinical fundus quality scoring.
# Drishti
