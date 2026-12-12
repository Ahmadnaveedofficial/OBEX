"""Shared project settings; class indices remain stable across training and UI."""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CLASS_NAMES = ["Glioma", "Meningioma", "Pituitary Tumor", "No Tumor"]
FOLDER_TO_CLASS = {
    "glioma_tumor": "Glioma",
    "meningioma_tumor": "Meningioma",
    "pituitary_tumor": "Pituitary Tumor",
    "no_tumor": "No Tumor",
    "glioma": "Glioma",
    "meningioma": "Meningioma",
    "pituitary": "Pituitary Tumor",
    "notumor": "No Tumor",
    "no tumor": "No Tumor",
}
CLASS_TO_INDEX = {name: index for index, name in enumerate(CLASS_NAMES)}
IMAGE_SIZE = (224, 224)
SEED = 42
BATCH_SIZE = 32
EPOCHS = 30
AUTOTUNE = "AUTOTUNE"
SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
