import sys
from pathlib import Path

import torch
import torch.nn as nn
import matplotlib.pyplot as plt

from tqdm import tqdm
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau

sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import DEVICE, EPOCHS, LEARNING_RATE, MODEL_DIR, MODEL_PATH, OUTPUT_DIR
from dataset import get_dataloaders
from model import build_model


def run_epoch(model, loader, criterion, optimizer=None, epoch=1, phase="Training", total_epochs=1):
    training = optimizer is not None
    model.train(training)

    total_loss = 0.0
    correct = 0
    total = 0

    progress = tqdm(
        loader,
        desc=f"Epoch {epoch}/{total_epochs} | {phase}",
        unit="batch"
    )

    for batch_index, (images, labels) in enumerate(progress):
        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        if training:
            optimizer.zero_grad()

        with torch.set_grad_enabled(training):
            outputs = model(images)
            loss = criterion(outputs, labels)

            if training:
                loss.backward()
                optimizer.step()

        total_loss += loss.item() * images.size(0)
        predictions = outputs.argmax(dim=1)
        correct += (predictions == labels).sum().item()
        total += labels.size(0)

        progress.set_postfix(
            loss=f"{total_loss / total:.4f}",
            accuracy=f"{100 * correct / total:.2f}%"
        )

    return total_loss / total, correct / total


def train():
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    (OUTPUT_DIR / "graphs").mkdir(parents=True, exist_ok=True)

    train_loader, val_loader, classes = get_dataloaders()

    model = build_model().to(DEVICE)

    criterion = nn.CrossEntropyLoss()

    optimizer = AdamW(
        model.classifier.parameters(),
        lr=LEARNING_RATE,
        weight_decay=0.01
    )

    scheduler = ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=2
    )

    best_loss = float("inf")

    history = {
        "train_loss": [],
        "val_loss": [],
        "train_accuracy": [],
        "val_accuracy": []
    }

    total_steps = EPOCHS * (len(train_loader) + len(val_loader))
    completed_steps = 0

    print(f"Device: {DEVICE}")
    print(f"Classes: {classes}")
    print(f"Total epochs: {EPOCHS}")
    print(f"Total training and validation steps: {total_steps}")

    overall_progress = tqdm(
        total=total_steps,
        desc="Overall Training Progress",
        unit="batch"
    )

    for epoch in range(EPOCHS):
        train_loss, train_accuracy = run_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            epoch + 1,
            "Training",
            EPOCHS
        )

        overall_progress.update(len(train_loader))
        completed_steps += len(train_loader)

        val_loss, val_accuracy = run_epoch(
            model,
            val_loader,
            criterion,
            None,
            epoch + 1,
            "Validation",
            EPOCHS
        )

        overall_progress.update(len(val_loader))
        completed_steps += len(val_loader)

        scheduler.step(val_loss)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_accuracy"].append(train_accuracy)
        history["val_accuracy"].append(val_accuracy)

        print(
            f"\nEpoch {epoch + 1}/{EPOCHS} | "
            f"Training Loss: {train_loss:.4f} | "
            f"Training Accuracy: {train_accuracy * 100:.2f}% | "
            f"Validation Loss: {val_loss:.4f} | "
            f"Validation Accuracy: {val_accuracy * 100:.2f}% | "
            f"Overall Progress: {100 * completed_steps / total_steps:.2f}%"
        )

        if val_loss < best_loss:
            best_loss = val_loss

            torch.save({
                "model_state_dict": model.state_dict(),
                "classes": classes,
                "best_val_loss": best_loss,
                "epoch": epoch + 1
            }, MODEL_PATH)

            print("Best model saved.")

    overall_progress.close()

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].plot(history["train_loss"], label="Training")
    axes[0].plot(history["val_loss"], label="Validation")
    axes[0].set_title("Loss")
    axes[0].legend()

    axes[1].plot(history["train_accuracy"], label="Training")
    axes[1].plot(history["val_accuracy"], label="Validation")
    axes[1].set_title("Accuracy")
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "graphs" / "training_history.png", dpi=150)
    plt.close()

    print("\nTraining completed.")
    print(f"Best validation loss: {best_loss:.4f}")
    print(f"Model saved at: {MODEL_PATH}")


if __name__ == "__main__":
    train()
