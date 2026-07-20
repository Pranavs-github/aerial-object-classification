import os

import torch
import torch.nn as nn

import matplotlib.pyplot as plt

from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    ConfusionMatrixDisplay
)

import config

from src.dataset import get_dataloaders
from src.model import get_model

# ==========================================================
# Load Trained Model
# ==========================================================

def load_trained_model(model_name):

    model = get_model(model_name)

    if model_name.lower() == "cnn":

        model_path = config.CUSTOM_MODEL_PATH

    elif model_name.lower() == "mobilenet":

        model_path = config.MOBILENET_MODEL_PATH

    else:

        raise ValueError("Invalid model name.")

    checkpoint = torch.load(
        model_path,
        map_location=config.DEVICE
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    classes = checkpoint["classes"]

    model.eval()

    return model, classes

# ==========================================================
# Load Training History
# ==========================================================

def load_history(model_name):

    history_path = os.path.join(
        config.OUTPUT_DIR,
        "reports",
        f"{model_name}_history.pth"
    )

    history = torch.load(history_path)

    return history
# ==========================================================
# Test Data Loader
# ==========================================================

def get_test_loader():

    _, _, test_loader, _ = get_dataloaders()

    return test_loader

# ==========================================================
# Evaluate Model
# ==========================================================

def evaluate_model(model, test_loader, classes):

    criterion = nn.CrossEntropyLoss()

    running_loss = 0.0

    all_labels = []
    all_predictions = []

    model.eval()

    with torch.no_grad():

        for images, labels in test_loader:

            images = images.to(config.DEVICE)
            labels = labels.to(config.DEVICE)

            outputs = model(images)

            loss = criterion(outputs, labels)

            running_loss += loss.item() * images.size(0)

            _, predicted = torch.max(outputs, 1)

            all_labels.extend(labels.cpu().numpy())
            all_predictions.extend(predicted.cpu().numpy())

    test_loss = running_loss / len(test_loader.dataset)

    accuracy = accuracy_score(
        all_labels,
        all_predictions
    )

    precision = precision_score(
        all_labels,
        all_predictions,
        average="weighted"
    )

    recall = recall_score(
        all_labels,
        all_predictions,
        average="weighted"
    )

    f1 = f1_score(
        all_labels,
        all_predictions,
        average="weighted"
    )

    print("\n" + "=" * 60)
    print("TEST RESULTS")
    print("=" * 60)

    print(f"Test Loss      : {test_loss:.4f}")
    print(f"Accuracy       : {accuracy * 100:.2f}%")
    print(f"Precision      : {precision:.4f}")
    print(f"Recall         : {recall:.4f}")
    print(f"F1 Score       : {f1:.4f}")

    print("\nClassification Report\n")

    print(
        classification_report(
            all_labels,
            all_predictions,
            target_names=classes
        )
    )

    return all_labels, all_predictions

# ==========================================================
# Plot Confusion Matrix
# ==========================================================

def plot_confusion_matrix(all_labels,
                          all_predictions,
                          classes):

    cm = confusion_matrix(
        all_labels,
        all_predictions
    )

    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=classes
    )

    plt.figure(figsize=(6, 6))

    disp.plot(cmap="Blues")

    plt.title("Confusion Matrix")

    plt.tight_layout()

    plt.show()
    
# ==========================================================
# Plot Loss Curve
# ==========================================================

def plot_loss_curve(history):

    plt.figure(figsize=(8, 5))

    plt.plot(
        history["train_loss"],
        label="Training Loss",
        linewidth=2
    )

    plt.plot(
        history["valid_loss"],
        label="Validation Loss",
        linewidth=2
    )

    plt.xlabel("Epoch")

    plt.ylabel("Loss")

    plt.title("Training vs Validation Loss")

    plt.legend()

    plt.grid(True)

    plt.tight_layout()

    save_path = os.path.join(
        config.OUTPUT_DIR,
        "reports",
        "loss_curve.png"
    )

    plt.savefig(save_path)

    plt.show()
    
# ==========================================================
# Plot Accuracy Curve
# ==========================================================

def plot_accuracy_curve(history):

    plt.figure(figsize=(8, 5))

    plt.plot(
        history["train_accuracy"],
        label="Training Accuracy",
        linewidth=2
    )

    plt.plot(
        history["valid_accuracy"],
        label="Validation Accuracy",
        linewidth=2
    )

    plt.xlabel("Epoch")

    plt.ylabel("Accuracy (%)")

    plt.title("Training vs Validation Accuracy")

    plt.legend()

    plt.grid(True)

    plt.tight_layout()

    save_path = os.path.join(
        config.OUTPUT_DIR,
        "reports",
        "accuracy_curve.png"
    )

    plt.savefig(save_path)

    plt.show()
    
# ==========================================================
# Main
# ==========================================================

if __name__ == "__main__":

    # ------------------------------------------------------
    # Choose Model
    # ------------------------------------------------------

    MODEL_NAME = "mobilenet"

    # MODEL_NAME = "cnn"

    model, classes = load_trained_model(
        MODEL_NAME
    )

    history = load_history(
        MODEL_NAME
    )

    test_loader = get_test_loader()

    labels, predictions = evaluate_model(
        model,
        test_loader,
        classes
    )

    plot_confusion_matrix(
        labels,
        predictions,
        classes
    )

    plot_loss_curve(history)

    plot_accuracy_curve(history)
    
