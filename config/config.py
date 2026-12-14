"""Central configuration for paths, hyperparameters, and safety thresholds."""

from pathlib import Path

# Project directories
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "Data" / "raw" / "dataset"

ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
SPLITS_DIR = ARTIFACTS_DIR / "splits"
CHECKPOINTS_DIR = ARTIFACTS_DIR / "checkpoints"
METRICS_DIR = ARTIFACTS_DIR / "metrics"
GRADCAM_CHECKS_DIR = ARTIFACTS_DIR / "gradcam_checks"

CLASSES_PATH = ARTIFACTS_DIR / "classes.json"
CHECKPOINT_PATH = CHECKPOINTS_DIR / "best_model.pt"

# Dataset & display labels (class-to-index mapping comes from artifacts/classes.json)
DISPLAY_NAMES = {
    "normal": "Normal",
    "cataract": "Cataract",
    "glaucoma": "Glaucoma",
    "diabetic_retinopathy": "Diabetic Retinopathy",
}

# Data splitting
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15
RANDOM_SEED = 42

# Model & preprocessing
ARCHITECTURE = "efficientnet_b0"
NUM_CLASSES = 4
IMAGE_SIZE = 224
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# Training hyperparameters
BATCH_SIZE = 32
EPOCHS_HEAD = 3
LR_HEAD = 1e-3
EPOCHS_FINETUNE = 15
LR_FINETUNE = 1e-4
EARLY_STOPPING_PATIENCE = 4

# Inference & upload rules
UNCERTAINTY_THRESHOLD = 0.60
ALLOWED_EXTENSIONS = ("jpg", "jpeg", "png")
MAX_UPLOAD_MB = 10

# Image quality check parameters (calibrated on Data/raw/dataset: 99.34% overall pass rate)
QUALITY_RESIZE_DIM = 512
MIN_IMAGE_DIMENSION = 128
RETINA_MASK_THRESHOLD = 10
MIN_RETINA_MASK_RATIO = 0.05
MIN_BLUR_VARIANCE = 10.0
MIN_BRIGHTNESS = 25.0
MAX_BRIGHTNESS = 225.0

# Preprocess v2 & Grad-CAM audit parameters
CIRCULAR_MASK_RADIUS_RATIO = 0.92
OUTER_RING_RADIUS_RATIO = 0.80

# Grad-CAM required explanation note
GRADCAM_NOTE = (
    "The heatmap highlights image regions that influenced the model's prediction. "
    "It does not represent a confirmed disease location or clinical diagnosis."
)

# Dataset & splitting limitations (shared with README and the About page)
ABOUT_DATASET_LIMITATIONS = (
    "The four classes appear to come from different image sources (filename styles differ by class), "
    "so the model may partly learn source-specific image characteristics. "
    "Splitting groups images by filename IDs (<number>_left / <number>_right) across all classes; "
    "images without a recognisable patient ID could not be grouped by patient, so complete "
    "patient-level separation is not guaranteed."
)
