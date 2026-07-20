import torch
import torch.nn as nn
from torchvision import models

import config


# ==========================================================
# Custom CNN Model
# ==========================================================

class CustomCNN(nn.Module):

    def __init__(self):
        super(CustomCNN, self).__init__()

        self.features = nn.Sequential(

            # Block 1
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),

            # Block 2
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),

            # Block 3
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2),

            # Block 4
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )

        self.classifier = nn.Sequential(

            nn.Flatten(),

            nn.Linear(256 * 14 * 14, 512),
            nn.ReLU(),

            nn.Dropout(0.5),

            nn.Linear(512, config.NUM_CLASSES)
        )

    def forward(self, x):

        x = self.features(x)

        x = self.classifier(x)

        return x


# ==========================================================
# MobileNetV2 Transfer Learning
# ==========================================================

class MobileNetV2Model(nn.Module):

    def __init__(self):

        super(MobileNetV2Model, self).__init__()

        self.model = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.DEFAULT)

        # Freeze feature extractor
        for param in self.model.features.parameters():
            param.requires_grad = False
        
        # Fine-tune the last feature block
        for param in self.model.features[-1].parameters():
            param.requires_grad = True
        
        # Replace classifier
        # self.model.classifier = nn.Sequential(

        #     nn.Dropout(0.3),

        #     nn.Linear(
        #         self.model.last_channel,
        #         config.NUM_CLASSES
        #     )
        # )
        
        self.model.classifier = nn.Sequential(

            nn.Dropout(0.4),

            nn.Linear(
                self.model.last_channel,
                256
            ),

            nn.ReLU(),

            nn.Dropout(0.3),

            nn.Linear(
                256,
                config.NUM_CLASSES
            )
        )

    def forward(self, x):

        return self.model(x)


# ==========================================================
# Model Factory
# ==========================================================

def get_model(model_name):

    model_name = model_name.lower()

    if model_name == "cnn":
        return CustomCNN().to(config.DEVICE)

    elif model_name == "mobilenet":
        return MobileNetV2Model().to(config.DEVICE)

    else:
        raise ValueError(
            "Model must be either 'cnn' or 'mobilenet'"
        )
        
        
        