import os
import time
import copy

import torch
import torch.nn as nn
import torch.optim as optim

from tqdm import tqdm

import config
from src.dataset import get_dataloaders
from src.model import get_model


# ==========================================================
# Loss Function
# ==========================================================

criterion = nn.CrossEntropyLoss()


# ==========================================================
# Optimizer
# ==========================================================

def get_optimizer(model):

    # optimizer = optim.Adam(
    #     model.parameters(),
    #     lr=config.LEARNING_RATE
    # )
    optimizer = optim.Adam(
    filter(lambda p: p.requires_grad, model.parameters()),
    lr=config.LEARNING_RATE,
    weight_decay=1e-4
    )

    return optimizer


# ==========================================================
# Learning Rate Scheduler
# ==========================================================

def get_scheduler(optimizer):

    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.1,
        patience=2
    )

    return scheduler


# ==========================================================
# Train One Epoch
# ==========================================================

def train_one_epoch(model,
                    dataloader,
                    criterion,
                    optimizer):

    model.train()

    running_loss = 0.0
    correct = 0
    total = 0

    progress_bar = tqdm(
        dataloader,
        desc="Training",
        leave=False
    )

    for images, labels in progress_bar:

        images = images.to(config.DEVICE)
        labels = labels.to(config.DEVICE)

        optimizer.zero_grad()

        outputs = model(images)

        loss = criterion(outputs, labels)

        loss.backward()

        optimizer.step()

        running_loss += loss.item() * images.size(0)

        _, predicted = torch.max(outputs, 1)

        total += labels.size(0)

        correct += (predicted == labels).sum().item()

        progress_bar.set_postfix({
            "Loss": f"{loss.item():.4f}"
        })

    epoch_loss = running_loss / total

    epoch_accuracy = (correct / total) * 100

    return epoch_loss, epoch_accuracy

# ==========================================================
# Validate One Epoch
# ==========================================================

def validate_one_epoch(model,
                       dataloader,
                       criterion):

    model.eval()

    running_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():

        progress_bar = tqdm(
            dataloader,
            desc="Validation",
            leave=False
        )

        for images, labels in progress_bar:

            images = images.to(config.DEVICE)
            labels = labels.to(config.DEVICE)

            outputs = model(images)

            loss = criterion(outputs, labels)

            running_loss += loss.item() * images.size(0)

            _, predicted = torch.max(outputs, 1)

            total += labels.size(0)

            correct += (predicted == labels).sum().item()

            progress_bar.set_postfix({
                "Loss": f"{loss.item():.4f}"
            })

    epoch_loss = running_loss / total

    epoch_accuracy = (correct / total) * 100

    return epoch_loss, epoch_accuracy


# ==========================================================
# Save Best Model
# ==========================================================

def save_model(model, model_name):

    if model_name.lower() == "cnn":

        save_path = config.CUSTOM_MODEL_PATH

    elif model_name.lower() == "mobilenet":

        save_path = config.MOBILENET_MODEL_PATH

    else:

        raise ValueError("Invalid model name.")

    #torch.save(model.state_dict(), save_path)
    torch.save(
    {
        "model_state_dict": model.state_dict(),
        "classes": ["bird", "drone"]
    },
    save_path
    )

    print(f"\nBest model saved to:\n{save_path}\n")


# ==========================================================
# Early Stopping
# ==========================================================

class EarlyStopping:

    def __init__(self, patience=config.PATIENCE):

        self.patience = patience

        self.best_loss = float("inf")

        self.counter = 0

        self.stop = False

    def __call__(self, validation_loss):

        if validation_loss < self.best_loss:

            self.best_loss = validation_loss

            self.counter = 0

        else:

            self.counter += 1

            print(
                f"EarlyStopping Counter : "
                f"{self.counter}/{self.patience}"
            )

            if self.counter >= self.patience:

                self.stop = True


# ==========================================================
# Training History
# ==========================================================

def initialize_history():

    history = {

        "train_loss": [],
        "train_accuracy": [],

        "valid_loss": [],
        "valid_accuracy": []

    }

    return history

# ==========================================================
# Train Model
# ==========================================================

def train_model(model_name):

    print("=" * 60)
    print(f"Training Model : {model_name.upper()}")
    print("=" * 60)

    # Load Dataset
    train_loader, valid_loader, _, classes = get_dataloaders()

    print(f"Classes : {classes}")

    # Load Model
    model = get_model(model_name)

    optimizer = get_optimizer(model)

    scheduler = get_scheduler(optimizer)

    early_stopping = EarlyStopping()

    history = initialize_history()

    best_model_weights = copy.deepcopy(model.state_dict())

    best_validation_loss = float("inf")

    start_time = time.time()

    # ======================================================
    # Epoch Loop
    # ======================================================

    for epoch in range(config.EPOCHS):

        print("\n" + "=" * 60)
        print(f"Epoch [{epoch + 1}/{config.EPOCHS}]")
        print("=" * 60)

        train_loss, train_accuracy = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer
        )

        valid_loss, valid_accuracy = validate_one_epoch(
            model,
            valid_loader,
            criterion
        )

        scheduler.step(valid_loss)

        history["train_loss"].append(train_loss)
        history["train_accuracy"].append(train_accuracy)

        history["valid_loss"].append(valid_loss)
        history["valid_accuracy"].append(valid_accuracy)

        print(f"\nTrain Loss      : {train_loss:.4f}")
        print(f"Train Accuracy  : {train_accuracy:.2f}%")

        print(f"Valid Loss      : {valid_loss:.4f}")
        print(f"Valid Accuracy  : {valid_accuracy:.2f}%")

        # Save Best Model
        if valid_loss < best_validation_loss:

            best_validation_loss = valid_loss

            best_model_weights = copy.deepcopy(model.state_dict())

            save_model(model, model_name)

        # Early Stopping
        early_stopping(valid_loss)

        if early_stopping.stop:

            print("\nEarly Stopping Triggered.\n")

            break

    # ======================================================
    # Load Best Model
    # ======================================================

    model.load_state_dict(best_model_weights)

    total_time = time.time() - start_time

    print("\n" + "=" * 60)
    print("Training Completed")
    print("=" * 60)

    print(f"Best Validation Loss : {best_validation_loss:.4f}")

    print(f"Training Time : {total_time/60:.2f} minutes")

    # ======================================================
    # Save History
    # ======================================================

    history_path = os.path.join(
        config.OUTPUT_DIR,
        "reports",
        f"{model_name}_history.pth"
    )

    torch.save(history, history_path)

    print(f"\nTraining history saved to:\n{history_path}")

    return model, history


# ==========================================================
# Main
# ==========================================================

if __name__ == "__main__":

    # ------------------------------------------------------
    # Choose Model
    # ------------------------------------------------------

    #MODEL_NAME = "cnn"

    MODEL_NAME = "mobilenet"

    train_model(MODEL_NAME)
    
    