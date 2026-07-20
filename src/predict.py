import os

import torch
import torch.nn.functional as F

from PIL import Image

import matplotlib.pyplot as plt

from torchvision import transforms

import config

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
# Image Transform
# ==========================================================

predict_transform = transforms.Compose([

    transforms.Resize(
        (
            config.IMAGE_SIZE,
            config.IMAGE_SIZE
        )
    ),

    transforms.ToTensor(),

    transforms.Normalize(

        mean=[0.485, 0.456, 0.406],

        std=[0.229, 0.224, 0.225]

    )

])

# ==========================================================
# Load Image
# ==========================================================

def preprocess_image(image_path):

    image = Image.open(image_path)

    image = image.convert("RGB")

    tensor = predict_transform(image)

    tensor = tensor.unsqueeze(0)

    tensor = tensor.to(config.DEVICE)

    return image, tensor

# ==========================================================
# Predict Image
# ==========================================================

def predict_image(model,
                  image_tensor,
                  classes):

    with torch.no_grad():

        outputs = model(image_tensor)

        probabilities = F.softmax(
            outputs,
            dim=1
        )

        confidence, predicted = torch.max(
            probabilities,
            1
        )

    predicted_class = classes[predicted.item()]

    confidence = confidence.item() * 100

    return predicted_class, confidence

# ==========================================================
# Display Prediction
# ==========================================================

def display_prediction(image,
                       predicted_class,
                       confidence):

    plt.figure(figsize=(6, 6))

    plt.imshow(image)

    plt.axis("off")

    plt.title(

        f"Prediction : {predicted_class}\n"
        f"Confidence : {confidence:.2f}%"

    )

    plt.tight_layout()

    plt.show()
    
# ==========================================================
# Save Prediction Result
# ==========================================================

def save_prediction(image,
                    predicted_class,
                    confidence):

    plt.figure(figsize=(6, 6))

    plt.imshow(image)

    plt.axis("off")

    plt.title(

        f"Prediction : {predicted_class}\n"
        f"Confidence : {confidence:.2f}%"

    )

    save_path = os.path.join(

        config.OUTPUT_DIR,

        "reports",

        "prediction_result.png"

    )

    plt.tight_layout()

    plt.savefig(save_path)

    plt.close()

    print(f"\nPrediction image saved to:\n{save_path}")
    
# ==========================================================
# Main
# ==========================================================

if __name__ == "__main__":

    # ------------------------------------------------------
    # Choose Model
    # ------------------------------------------------------

    MODEL_NAME = "mobilenet"

    # MODEL_NAME = "cnn"

    # ------------------------------------------------------
    # Choose folder to test
    # ------------------------------------------------------

    IMAGE_FOLDER = r"dataset/classification_data/test/bird"

    # IMAGE_FOLDER = r"dataset/classification_data/test/drone"

    if not os.path.exists(IMAGE_FOLDER):

        raise FileNotFoundError(
            f"Folder not found:\n{IMAGE_FOLDER}"
        )

    # ------------------------------------------------------
    # Pick the first image automatically
    # ------------------------------------------------------

    supported_extensions = (
        ".jpg",
        ".jpeg",
        ".png",
        ".bmp"
    )

    image_files = [

        file

        for file in os.listdir(IMAGE_FOLDER)

        if file.lower().endswith(supported_extensions)

    ]

    if len(image_files) == 0:

        raise FileNotFoundError(
            "No images found in the selected folder."
        )

    IMAGE_PATH = os.path.join(
        IMAGE_FOLDER,
        image_files[0]
    )

    # ------------------------------------------------------
    # Load Model
    # ------------------------------------------------------

    model, classes = load_trained_model(
        MODEL_NAME
    )

    # ------------------------------------------------------
    # Preprocess Image
    # ------------------------------------------------------

    image, image_tensor = preprocess_image(
        IMAGE_PATH
    )

    # ------------------------------------------------------
    # Prediction
    # ------------------------------------------------------

    predicted_class, confidence = predict_image(
        model,
        image_tensor,
        classes
    )

    # ------------------------------------------------------
    # Print Result
    # ------------------------------------------------------

    print("\n" + "=" * 60)
    print("PREDICTION RESULT")
    print("=" * 60)

    print(f"Image       : {IMAGE_PATH}")
    print(f"Prediction  : {predicted_class}")
    print(f"Confidence  : {confidence:.2f}%")

    # ------------------------------------------------------
    # Display Result
    # ------------------------------------------------------

    display_prediction(
        image,
        predicted_class,
        confidence
    )

    # ------------------------------------------------------
    # Save Result
    # ------------------------------------------------------

    save_prediction(
        image,
        predicted_class,
        confidence
    )