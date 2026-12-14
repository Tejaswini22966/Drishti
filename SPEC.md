# SPEC.md: DRISHTI, AI-BASED EYE DISEASE SCREENING FROM RETINAL IMAGES

You are a senior AI/ML engineer. Build the project below inside this workspace folder (`Drishti/`). Read this ENTIRE file before doing anything, and re-read the relevant section before each phase.

The builder is a third-year engineering student who must explain every file in an interview. Keep code simple, modular, and commented in plain English.

---

## 0. HOW TO WORK (HIGHEST PRIORITY, THESE RULES WIN OVER EVERYTHING ELSE)

1. **Work in phases (Section 12). After each phase, STOP.** Give a short report: what you built, what you ran, the REAL output, and what passed or failed. Then wait for me to say "continue". Never start the next phase on your own.
2. **Never fabricate anything.** No fake predictions, metrics, charts, heatmaps, counts, or "success" messages. Every number must come from a real run. If something cannot be done in this environment, say so clearly.
3. **Do only what the current phase asks.** Do not add features, files, libraries or pages that are not in this spec.
4. **Run what you write.** After writing code, run it and show the real output. Do not tell me to run things you can run yourself.
5. **Do NOT run full model training on this machine.** Write the training and evaluation scripts, and run only a smoke test (1 epoch on a small subset, for example 64 images) to prove they work. I will do the full training on Google Colab or a Kaggle Notebook (free GPU) and copy the results back into `artifacts/`.
6. **Fix errors yourself.** If something fails, debug it. If you cannot fix it, tell me exactly what is wrong and what you need.
7. **Deferred (DO NOT IMPLEMENT unless I explicitly ask):** English/Hindi/Marathi toggle, batch mode, test-time augmentation, SVM/Random Forest comparison, heavy animations, near-duplicate image detection, Docker, authentication, any database, any external API.
8. **Keep the stack exactly as specified.** Do not swap EfficientNet-B0, PyTorch, or Streamlit.

---

## 1. PROJECT SUMMARY

**Drishti** is a responsible, explainable deep learning screening-support prototype. A user uploads a retinal fundus image. The app:

1. Checks image quality.
2. Predicts one of four dataset-defined categories: **Normal, Cataract, Glaucoma, Diabetic Retinopathy**, using EfficientNet-B0 transfer learning.
3. Shows probabilities for all four classes and the top-2 classes.
4. Shows a real **Grad-CAM** heatmap of where the model looked.
5. Warns when the model is uncertain.
6. Shows plain-language information and general care guidance.
7. Lets the user download a text report.
8. Has a Model Performance page built from REAL test-set evaluation artifacts.

Drishti is **NOT a medical diagnostic tool**. It must never claim diagnosis, clinical validation, treatment advice, or to replace an eye doctor.

**Why it matters (for the About page):** cataract, glaucoma and diabetic retinopathy are important causes of vision loss, and glaucoma and early diabetic retinopathy can have few early symptoms. Drishti demonstrates how explainable AI could support early screening and encourage people to seek professional eye care.

---

## 2. TECH STACK (use exactly this)

- Python 3.11 or 3.12 in a virtual environment (`.venv`). Do not use a newer version if PyTorch wheels are unavailable.
- PyTorch + torchvision (`efficientnet_b0`, ImageNet pretrained weights).
- Grad-CAM: pip package `grad-cam` (imported as `pytorch_grad_cam`). If it is incompatible with the installed torch, write a correct hook-based Grad-CAM yourself.
- OpenCV (`opencv-python-headless`), Pillow, NumPy, pandas.
- scikit-learn, Matplotlib, Seaborn.
- Streamlit (latest stable). Avoid deprecated parameters, and fix any deprecation warnings you see.
- pytest.
- Device selection order: CUDA, then Apple MPS, then CPU. Use one helper function everywhere. Use `num_workers=0` in DataLoaders unless on CUDA, to avoid Windows/Mac multiprocessing problems.
- Note: the first run downloads ImageNet weights from the internet (cached afterwards). Mention this in the README.

---

## 3. DATASET

- Kaggle "Eye Diseases Classification" (uploader: gunavenkatdoddi). Expected about 4,200 images in 4 classes: normal, cataract, glaucoma, diabetic_retinopathy.
- Location: `data/raw/`. The layout may have an extra parent folder. Inspect the real layout and adapt. **Do not hardcode expected counts; report the actual counts.**
- Class names used everywhere: `normal`, `cataract`, `glaucoma`, `diabetic_retinopathy`. Display names: Normal, Cataract, Glaucoma, Diabetic Retinopathy.
- Class-to-index mapping is created ONCE in the data step (sorted class names), saved to `artifacts/classes.json`, and reused by training, evaluation, inference and the app. Never re-derive it elsewhere.
- Steps: verify every image opens, list corrupt files with the reason, remove exact duplicates using a file hash (keep one copy, and report how many were removed per class), report class distribution.
- Split: 70% train, 15% validation, 15% test. Stratified by class, `random_state=42`. Save the split as CSV manifests (`artifacts/splits/train.csv`, `val.csv`, `test.csv`, with columns: filepath, class, label). Assert that the three splits share no file.
- Document honestly: no patient IDs exist, so patient-level leakage cannot be ruled out and test accuracy may be optimistic.

---

## 4. MODEL AND TRAINING

- `torchvision.models.efficientnet_b0` with ImageNet weights. Replace `classifier[1]` with `Linear(1280, 4)`. Keep the Dropout.
- Input: RGB, 224x224, ImageNet normalisation (mean 0.485, 0.456, 0.406; std 0.229, 0.224, 0.225).
- **One shared preprocessing function** for validation, test, and the app. Training adds augmentation before this same function. Training and inference preprocessing must be identical. Add a test that proves it.
- Training augmentation (train split ONLY): horizontal flip, rotation of at most 15 degrees, small brightness and contrast jitter (about 0.1). No strong colour changes.
- Stage 1: freeze the backbone, train only the head. AdamW, lr 1e-3, 3 epochs.
- Stage 2: unfreeze all, lr 1e-4 (configurable), up to 15 epochs, early stopping on validation loss (patience 4), save the best checkpoint by validation loss.
- Loss: CrossEntropy. Batch size 32 (configurable). Seed everything (python, numpy, torch).
- Training script CLI: `python scripts/train_model.py --data-dir data/raw --epochs-head 3 --epochs-finetune 15 --subset 0`. `--subset N` uses only N images for smoke tests. Everything must also work on Colab by passing a different `--data-dir`.
- Checkpoint (`artifacts/checkpoints/best_model.pt`) is a dict containing: `state_dict`, `class_names`, `image_size`, `mean`, `std`, `architecture`. Load it safely (compatible with `torch.load` defaults). Never overwrite an existing best checkpoint without keeping a backup.
- Save: `training_history.csv`, training curves PNG, `config_used.json`, and logs.
- Never train at app start. The app only loads the saved checkpoint.

---

## 5. EVALUATION

Separate script: `python scripts/evaluate_model.py`.

- Use ONLY the held-out test split, evaluated once after training is finished. Never tune anything on the test set.
- Save to `artifacts/metrics/`: `metrics.json` (accuracy, macro and weighted F1, per-class precision/recall/F1, support), `classification_report.txt`, `confusion_matrix.png`, `per_class_metrics.png`, and `roc_curves.png` with one-vs-rest ROC-AUC.
- All charts need titles, axis labels and legends.
- State clearly in the output that results apply to this dataset only and are not clinical performance.

---

## 6. GRAD-CAM

- Target layer: the last convolutional block of EfficientNet-B0 (`model.features[-1]`).
- **Important:** Grad-CAM needs gradients. Do NOT run it inside `torch.inference_mode()` or `torch.no_grad()`. Run normal prediction under `torch.no_grad()` and the Grad-CAM pass separately with gradients enabled (model in `eval()` mode).
- Target class = the model's top-1 class. Normalise the heatmap to 0-1, resize to the original image size, and overlay with a colormap. Show the original and the overlay side by side with a legend.
- Add a test on 4 sample images: heatmap shape is correct, values are in 0-1, and it is not constant. Save the 4 overlays to `artifacts/gradcam_checks/` so I can look at them.
- Required text next to the heatmap: "The heatmap highlights image regions that influenced the model's prediction. It does not represent a confirmed disease location or clinical diagnosis."

---

## 7. IMAGE QUALITY CHECK (OpenCV)

- Checks: file can be decoded, minimum dimensions (for example at least 128 px on each side), blur, too dark, too bright.
- Fundus images have a black border. **Compute brightness and sharpness only inside the retina region**: build a mask of pixels brighter than a small threshold (for example grayscale > 10) and measure inside it. Resize to a fixed size (for example 512x512) before computing the Laplacian variance, so results do not depend on image resolution.
- **Calibrate the thresholds on the real dataset.** Compute the metrics over the dataset images, set thresholds so that at least 99% of real dataset images pass, store them in `config/config.py`, and report the pass rate. Otherwise good images would be wrongly blocked.
- If quality is unacceptable, show the specific message and block prediction until another image is uploaded.
- Do not claim these checks establish clinical image quality.

---

## 8. INFERENCE LOGIC AND SAFETY RULES

- Softmax probabilities for 4 classes. Show top-1 and top-2. Describe them as "model probability", never as clinical confidence (they are not calibrated).
- **Uncertainty:** `UNCERTAINTY_THRESHOLD = 0.60` in config. If top-1 probability is below it, show "Uncertain Result: Please Consult an Eye-Care Professional" and do NOT present the class as a conclusion. You may still show the probability bars and the heatmap, labelled "for the model's top-1 class (uncertain)".
- A 4-class softmax cannot reliably detect non-retinal images. Do not claim out-of-distribution detection. For low-probability or poor-quality inputs show: "This image could not be reliably classified by the screening model. Please upload a suitable retinal fundus image or consult an eye-care professional."
- If the checkpoint is missing or incompatible, show a clear error and make NO prediction. Never use a random or fallback prediction.
- Upload validation: JPG, JPEG, PNG only, maximum 10 MB (set `server.maxUploadSize` in `.streamlit/config.toml`), handle corrupt files gracefully.
- **Privacy:** process images in memory only. Never write uploads to disk, never log image content, never put the image or file path in reports. Say in the app that processing is designed to be local and in-memory.

### Approved static medical text (use exactly this wording, no invented medical claims)

- **Normal:** "None of the four categories this prototype recognises was flagged. This does not rule out eye disease. Regular eye check-ups are still recommended." Guidance level: Routine.
- **Cataract:** "A cataract is a clouding of the eye's natural lens, which can make vision blurry or dim. Common symptoms include cloudy or blurred vision, glare from lights and faded colours. An eye-care professional can assess it with an eye examination. (Note: cataract mainly affects the lens, so classifying it from retinal photographs has limits.)" Guidance level: Soon.
- **Glaucoma:** "Glaucoma is a group of conditions that damage the optic nerve, often linked with raised pressure inside the eye. It can progress without early symptoms, and side vision may be lost gradually, which is why regular eye examinations matter." Guidance level: Soon.
- **Diabetic Retinopathy:** "Diabetic retinopathy is damage to the small blood vessels of the retina linked with long-term high blood sugar. Early stages may cause no symptoms. Later signs can include blurred vision, floaters or dark patches. People with diabetes are generally advised to have regular dilated eye examinations." Guidance level: Soon.
- **Uncertain or poor quality:** "Please consult an eye-care professional." Guidance level: Soon.
- **Urgent symptoms box (always visible on results):** "If you have sudden vision loss, sudden severe eye pain, a sudden shower of floaters or flashes of light, or a curtain-like shadow over your vision, seek prompt evaluation from an eye-care professional or emergency care."
- **Guidance indicator:** show Routine / Soon / Urgent, labelled "General Care Guidance, Not a Diagnosis". Level comes from the table above. If the user ticks any urgent-symptom checkbox on the Screening page (sudden vision loss, severe eye pain, sudden floaters/flashes, curtain-like shadow), show Urgent regardless of the AI result. Never derive urgency from probability alone.
- **Required disclaimer on every result:** "Drishti is an experimental AI screening-support prototype and is not clinically validated. It does not provide a diagnosis, medical advice, or treatment recommendations. A qualified ophthalmologist should evaluate any concerns. A normal or uncertain result does not rule out eye disease."
- Never: claim the user has a disease, give disease severity, mention medications or treatments, or promise that a normal result means healthy eyes.

---

## 9. STREAMLIT APP

Use `st.navigation` with `st.Page`, and `st.switch_page` for buttons. Cache the model with `st.cache_resource`. Keep results in `st.session_state` so widget reruns do not lose them. Use a clean, calm medical look: custom CSS kept small, rounded cards, subtle shadows, system sans-serif font (Inter optional with fallback), no heavy animation (a simple fade-in is enough).

Palette: background #F6F8FC, cards #FFFFFF, brand blue #155EEF, navy text #101828, secondary text #667085, border #E4E7EC, teal accent #0D9488, success #16A34A, warning #F59E0B, error #DC2626. Result colours must not imply a confirmed diagnosis.

**Pages**

1. **Home:** logo (simple original eye-style icon), headline "AI-Powered Retinal Screening. Visualized with Clarity.", subheading "Explore an explainable deep learning screening prototype that analyzes retinal fundus images and highlights patterns that may require professional eye care.", buttons "Start Screening" (goes to Screening) and "Explore Model Performance" (goes to Model Performance), a four-step "How it works" (Upload, Quality check, AI analysis, Explainable results), a six-item feature list (4-class classification, Grad-CAM, probability bars, image quality check, uncertainty handling, model performance), and the disclaimer: "Drishti is an experimental AI-based screening-support prototype. It is not a medical diagnostic system and does not replace professional eye examination. Predictions may be inaccurate. Consult a qualified eye-care professional for medical advice." One or two real sample images from the dataset may be used as a hero visual, captioned as dataset samples. Never create fake clinical images.
2. **Screening:** instructions (only retinal fundus images from retinal imaging equipment, not ordinary phone photos), urgent-symptom checkboxes, uploader, preview with dimensions and format, quality result, then "Analyze" button. Results: predicted category (or uncertain message), top-1 and top-2, four probability bars, Grad-CAM side by side, disease information, guidance indicator, urgent symptoms box, disclaimer, and a working "Download report (.txt)" button. A "Clear" button resets the page.
3. **Model Performance:** load the real files from `artifacts/metrics/` and show accuracy, per-class precision/recall/F1, macro and weighted F1, confusion matrix, per-class chart, ROC-AUC and curves. If the files do not exist yet, show "Training and evaluation have not been completed yet." Include: "Recall is an important metric for screening because false negatives may cause potentially concerning cases to be missed. However, precision, specificity, calibration, and clinical validation are also important." Never hardcode metrics.
4. **About:** purpose, dataset (actual counts from the data step), model and training explanation, privacy statement, and limitations: not clinically validated; only four dataset-defined categories; dataset quality and composition affect generalisation; patient-level separation not guaranteed; fundus photos cannot diagnose every condition; cataract mainly affects the lens so retinal-image classification has limits; external validation is required; Grad-CAM is an explanation aid, not proof of medical reasoning.

**Report (.txt)** contains: project name, timestamp, predicted category (only if the result was not uncertain), top-1 probability, top-2, all four probabilities, quality status, Grad-CAM note, general guidance, and the disclaimer. It must NOT contain the image, file path, or personal data.

---

## 10. FOLDER STRUCTURE (keep it lean; do not add files just to look bigger)

```
Drishti/
  SPEC.md
  README.md
  requirements.txt
  .gitignore
  .streamlit/config.toml
  app.py                      (navigation entry point)
  config/config.py            (thresholds, paths, hyperparameters)
  src/
    data.py                   (discovery, validation, duplicates, splits, datasets, shared preprocessing)
    model.py                  (build model, save/load checkpoint, device helper)
    train.py                  (two-stage training)
    evaluate.py               (metrics and charts)
    gradcam.py
    quality.py                (image quality)
    inference.py              (predict, uncertainty rules)
    guidance.py               (approved static text)
    report.py                 (txt report)
  pages/ or ui/               (home, screening, performance, about, shared styles)
  scripts/
    prepare_dataset.py
    train_model.py
    evaluate_model.py
  data/raw/                   (dataset, already present, do not modify)
  artifacts/                  (classes.json, splits, checkpoints, metrics, gradcam_checks)
  tests/
```

---

## 11. TESTS (pytest, keep focused)

dataset discovery and class mapping; split integrity (no overlap, correct proportions); preprocessing (RGB, 224x224, tensor shape, normalisation, identical for train-time and inference path); model output shape is (1, 4) and probabilities sum to 1; uncertainty rule; Grad-CAM shape, range and not-constant; quality check on synthetic blurry, dark, bright and normal images plus a corrupt file; report contains required fields and no image data.

---

## 12. PHASES (stop after each one and wait for "continue")

**Phase 1: Setup.** Inspect the OS, Python version and workspace. Create the `.venv`, folder structure, `requirements.txt` (installed versions pinned), `config/config.py`, `.gitignore`, `.streamlit/config.toml`, starter `README.md`. Confirm torch imports and print the selected device.
*Done when:* all imports work and the folder tree is shown.

**Phase 2: Dataset.** Implement and run `prepare_dataset.py`. Report the real folder layout, class counts, corrupt files, duplicates removed, and the train/val/test counts. Save `classes.json` and the split CSVs.
*Done when:* counts are printed and the split-integrity test passes.

**Phase 3: Training and evaluation scripts.** Implement model, training, evaluation. Run the smoke test only (`--subset 64`, 1 epoch each stage) and the evaluation on its output. Then give me exact step-by-step Colab/Kaggle instructions, including what to zip, the install and train commands, and which files to copy back into `artifacts/`.
*Done when:* smoke test runs end to end without errors.

(I train on Colab and copy `best_model.pt` and the results back. Then I say "continue".)

**Phase 4: Real evaluation.** Run `evaluate_model.py` on the real checkpoint and show the real metrics and charts.
*Done when:* all metric files exist in `artifacts/metrics/`.

**Phase 5: Grad-CAM and quality check.** Implement both. Calibrate the quality thresholds on the dataset and report the pass rate. Save 4 Grad-CAM checks.
*Done when:* tests pass and the overlays are saved.

**Phase 6: Streamlit app.** Build the four pages with the real model and real artifacts. Launch it, open every page, upload a real dataset image from the test split, and verify prediction, heatmap, report download, uncertainty and quality-block behaviour.
*Done when:* every button works and no errors appear in the terminal.

**Phase 7: Tests, polish, README.** Run all tests, fix problems, check missing-checkpoint and corrupt-image behaviour, finish README (overview, problem, features, dataset, model, training steps incl. Colab, evaluation, install, run commands, limitations, disclaimer, future scope).

**Final report (after Phase 7):** features implemented; files created; dataset status with real counts; training status; REAL metrics; test results; known limitations; exact commands to launch, train and evaluate; remaining work.

---

## 13. DEFINITION OF DONE

- Real EfficientNet-B0 checkpoint trained and loaded; class mapping consistent everywhere.
- Real test-set metrics shown on the Performance page, none hardcoded.
- Real Grad-CAM; working quality check; working uncertainty handling.
- Working report download; disclaimers and approved medical text in place.
- Uploaded images never saved.
- Tests pass; README complete; limitations honestly documented.

Begin with Phase 1 only. Then STOP and report.