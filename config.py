import os
import torch

# ==========================================================
# Project Paths
# ==========================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATASET_DIR = os.path.join(BASE_DIR, "dataset", "classification_data")

TRAIN_DIR = os.path.join(DATASET_DIR, "train")
VALID_DIR = os.path.join(DATASET_DIR, "valid")
TEST_DIR = os.path.join(DATASET_DIR, "test")

MODEL_DIR = os.path.join(BASE_DIR, "models")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")

# ==========================================================
# Image Parameters
# ==========================================================

IMAGE_SIZE = 224

BATCH_SIZE = 32

NUM_CLASSES = 2

# ==========================================================
# Training Parameters
# ==========================================================

EPOCHS = 15

PATIENCE = 3

LEARNING_RATE = 0.001

# ==========================================================
# Device
# ==========================================================

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ==========================================================
# Create folders automatically
# ==========================================================

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ==========================================================
# Model Save Paths
# ==========================================================

CUSTOM_MODEL_PATH = os.path.join(
    MODEL_DIR,
    "custom_cnn.pth"
)

MOBILENET_MODEL_PATH = os.path.join(
    MODEL_DIR,
    "mobilenetv2.pth"
)

