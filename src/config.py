from pathlib import Path
import torch

ROOT_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = ROOT_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
TRAIN_DIR = DATA_DIR / "train"
VAL_DIR = DATA_DIR / "validation"

MODEL_DIR = ROOT_DIR / "models"
OUTPUT_DIR = ROOT_DIR / "outputs"

CLASSES = ["standing", "walking"]
NUM_CLASSES = 2

IMAGES_PER_CLASS = 100
TRAIN_IMAGES_PER_CLASS = 80

IMAGE_SIZE = 224
BATCH_SIZE = 8
EPOCHS = 15
LEARNING_RATE = 0.0001
RANDOM_SEED = 42

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

MODEL_PATH = MODEL_DIR / "best_model.pth"
