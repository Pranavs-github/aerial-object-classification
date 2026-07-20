import os

from torchvision import datasets, transforms
from torch.utils.data import DataLoader

import config


# ==========================================================
# Image Transformations
# ==========================================================

train_transform = transforms.Compose([
    transforms.Resize((config.IMAGE_SIZE, config.IMAGE_SIZE)),

    transforms.RandomHorizontalFlip(p=0.5),

    transforms.RandomRotation(15),

    transforms.ColorJitter(
        brightness=0.2,
        contrast=0.2,
        saturation=0.2,
        hue=0.1
    ),

    transforms.ToTensor(),

    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


valid_test_transform = transforms.Compose([
    transforms.Resize((config.IMAGE_SIZE, config.IMAGE_SIZE)),

    transforms.ToTensor(),

    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# ==========================================================
# Load Dataset
# ==========================================================

train_dataset = datasets.ImageFolder(
    root=config.TRAIN_DIR,
    transform=train_transform
)

valid_dataset = datasets.ImageFolder(
    root=config.VALID_DIR,
    transform=valid_test_transform
)

test_dataset = datasets.ImageFolder(
    root=config.TEST_DIR,
    transform=valid_test_transform
)


# ==========================================================
# DataLoaders
# ==========================================================

train_loader = DataLoader(
    train_dataset,
    batch_size=config.BATCH_SIZE,
    shuffle=True
)

valid_loader = DataLoader(
    valid_dataset,
    batch_size=config.BATCH_SIZE,
    shuffle=False
)

test_loader = DataLoader(
    test_dataset,
    batch_size=config.BATCH_SIZE,
    shuffle=False
)


# ==========================================================
# Function
# ==========================================================

def get_dataloaders():

    return (
        train_loader,
        valid_loader,
        test_loader,
        train_dataset.classes
    )
    
    