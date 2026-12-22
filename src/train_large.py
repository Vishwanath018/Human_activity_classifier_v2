import random
import shutil
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent.parent
SOURCE = ROOT / "data" / "source" / "polar"
WORK = ROOT / "data" / "training_work"
MODEL_DIR = ROOT / "models"

CLASSES = ["standing", "walking"]
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

random.seed(42)
torch.manual_seed(42)

def prepare_data():
    if WORK.exists():
        shutil.rmtree(WORK)

    for split, source_split, count in [
        ("train", "train", 1000),
        ("validation", "val", 100)
    ]:
        for class_name in CLASSES:
            source_folder = SOURCE / source_split / class_name
            destination = WORK / split / class_name
            destination.mkdir(parents=True, exist_ok=True)

            files = [
                p for p in source_folder.iterdir()
                if p.suffix.lower() in [".jpg", ".jpeg", ".png"]
            ]

            selected = random.sample(files, count)

            for index, file in enumerate(selected):
                shutil.copy2(file, destination / f"{index:04d}{file.suffix.lower()}")

            print(f"{split}/{class_name}: {len(selected)} images")

def main():
    prepare_data()

    train_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ColorJitter(brightness=0.15, contrast=0.15),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    val_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    train_data = datasets.ImageFolder(WORK / "train", transform=train_transform)
    val_data = datasets.ImageFolder(WORK / "validation", transform=val_transform)

    train_loader = DataLoader(train_data, batch_size=16, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_data, batch_size=16, shuffle=False, num_workers=0)

    model = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.DEFAULT)

    for parameter in model.features.parameters():
        parameter.requires_grad = False

    input_features = model.classifier[1].in_features
    model.classifier[1] = nn.Sequential(
        nn.Dropout(0.35),
        nn.Linear(input_features, 2)
    )

    model = model.to(DEVICE)

    criterion = nn.CrossEntropyLoss()
    optimizer = AdamW(model.classifier.parameters(), lr=0.0005, weight_decay=0.01)
    scheduler = ReduceLROnPlateau(optimizer, mode="min", patience=2, factor=0.5)

    best_loss = float("inf")
    MODEL_DIR.mkdir(exist_ok=True)

    for epoch in range(12):
        model.train()
        train_correct = 0
        train_total = 0
        train_loss = 0

        progress = tqdm(train_loader, desc=f"Epoch {epoch + 1}/12")

        for images, labels in progress:
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            train_loss += loss.item() * labels.size(0)
            train_correct += (outputs.argmax(1) == labels).sum().item()
            train_total += labels.size(0)

            progress.set_postfix(loss=f"{loss.item():.4f}")

        model.eval()
        val_correct = 0
        val_total = 0
        val_loss = 0

        with torch.no_grad():
            for images, labels in val_loader:
                images = images.to(DEVICE)
                labels = labels.to(DEVICE)

                outputs = model(images)
                loss = criterion(outputs, labels)

                val_loss += loss.item() * labels.size(0)
                val_correct += (outputs.argmax(1) == labels).sum().item()
                val_total += labels.size(0)

        train_loss /= train_total
        val_loss /= val_total
        train_accuracy = train_correct / train_total
        val_accuracy = val_correct / val_total

        scheduler.step(val_loss)

        print(
            f"Epoch {epoch + 1}: "
            f"Train Loss={train_loss:.4f}, "
            f"Train Accuracy={train_accuracy:.2%}, "
            f"Validation Loss={val_loss:.4f}, "
            f"Validation Accuracy={val_accuracy:.2%}"
        )

        if val_loss < best_loss:
            best_loss = val_loss

            torch.save({
                "model_state_dict": model.state_dict(),
                "classes": train_data.classes,
                "best_val_loss": best_loss,
                "epoch": epoch + 1
            }, MODEL_DIR / "best_model_large.pth")

            print("Best checkpoint saved.")

    print("\nTraining completed.")
    print("Best validation loss:", best_loss)
    print("Checkpoint:", MODEL_DIR / "best_model_large.pth")
    print("Training work folder retained temporarily for verification.")

if __name__ == "__main__":
    main()
