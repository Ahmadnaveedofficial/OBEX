"""Shared project settings; class indices remain stable across training and UI."""

# The order matters, it must match the model output
CLASS_NAMES = ["Glioma", "Meningioma", "Pituitary Tumor", "No Tumor"]
# Dataset folder names mapped to class names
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
# Input size and seed used in training
IMAGE_SIZE = (224, 224)
SEED = 42
# Image types we accept
SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
