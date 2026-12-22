import sys
from pathlib import Path

import torch
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import VAL_DIR, MODEL_PATH, DEVICE, IMAGE_SIZE, OUTPUT_DIR
from model import build_model

def evaluate():
    transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])

    dataset = datasets.ImageFolder(VAL_DIR, transform=transform)
    loader = DataLoader(dataset, batch_size=8, shuffle=False)

    checkpoint = torch.load(MODEL_PATH, map_location=DEVICE, weights_only=False)

    model = build_model()
    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(DEVICE)
    model.eval()

    actual = []
    predicted = []

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(DEVICE)
            outputs = model(images)
            predictions = outputs.argmax(dim=1)

            actual.extend(labels.numpy())
            predicted.extend(predictions.cpu().numpy())

    accuracy = accuracy_score(actual, predicted)

    print("\nEvaluation Results")
    print("=" * 45)
    print(f"Accuracy: {accuracy * 100:.2f}%")
    print("\nClassification Report")
    print(classification_report(
        actual,
        predicted,
        target_names=dataset.classes,
        zero_division=0
    ))

    matrix = confusion_matrix(actual, predicted)

    OUTPUT_DIR.joinpath("graphs").mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(7, 5))
    sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=dataset.classes,
        yticklabels=dataset.classes
    )
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title("Confusion Matrix")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "graphs" / "confusion_matrix.png", dpi=150)
    plt.close()

    print("Confusion matrix saved.")

if __name__ == "__main__":
    evaluate()
