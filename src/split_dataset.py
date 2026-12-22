import random
import shutil
from pathlib import Path
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
SOURCE = ROOT / "data" / "source" / "polar"
TRAIN = ROOT / "data" / "train"
VAL = ROOT / "data" / "validation"

CLASSES = ["standing", "walking"]
SEED = 42

random.seed(SEED)

def get_valid_images(folder):
    images = sorted(folder.glob("*.jpg"))
    valid = []

    for path in images:
        try:
            with Image.open(path) as image:
                image.verify()
            valid.append(path)
        except Exception:
            continue

    return valid

def prepare():
    for class_name in CLASSES:
        train_source = SOURCE / "train" / class_name
        val_source = SOURCE / "val" / class_name

        train_images = get_valid_images(train_source)
        val_images = get_valid_images(val_source)

        if len(train_images) < 80 or len(val_images) < 20:
            raise ValueError(f"Insufficient valid images for {class_name}")

        selected_train = random.sample(train_images, 80)
        selected_val = random.sample(val_images, 20)

        for destination in [TRAIN / class_name, VAL / class_name]:
            if destination.exists():
                shutil.rmtree(destination)
            destination.mkdir(parents=True)

        for image in selected_train:
            shutil.copy2(image, TRAIN / class_name / image.name)

        for image in selected_val:
            shutil.copy2(image, VAL / class_name / image.name)

        print(f"{class_name}: Training={len(selected_train)}, Validation={len(selected_val)}")

    print("Dataset preparation completed.")

if __name__ == "__main__":
    prepare()
