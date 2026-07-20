import os
import tempfile
import config

import streamlit as st
from PIL import Image

from src.predict import (
    load_trained_model,
    preprocess_image,
    predict_image
)

# ==========================================================
# Streamlit Page Configuration
# ==========================================================

st.set_page_config(

    page_title="Aerial Object Classification",

    page_icon="🛩️",

    layout="centered"

)

# ==========================================================
# Sidebar
# ==========================================================

st.sidebar.title("Project Information")

st.sidebar.markdown(
    """
### Aerial Object Classification

This project uses Deep Learning models to classify aerial images.

### Available Models

- MobileNetV2 (Transfer Learning)
- Custom CNN

### Classes

- 🐦 Bird
- 🚁 Drone
"""
)

st.sidebar.divider()

st.sidebar.write("Framework : PyTorch")

st.sidebar.write("Frontend : Streamlit")

st.sidebar.write(f"Device : {config.DEVICE}")



# ==========================================================
# Title
# ==========================================================

st.title("🛩️ Aerial Object Classification")

st.markdown(
    """
Upload an aerial image and classify it as:

- 🐦 Bird
- 🚁 Drone
"""
)

# ==========================================================
# Model Selection
# ==========================================================

MODEL_NAME = st.selectbox(

    "Select Deep Learning Model",

    (

        "mobilenet",

        "cnn"

    )

)

if MODEL_NAME == "mobilenet":

    st.info("Using MobileNetV2 (Transfer Learning)")

else:

    st.info("Using Custom CNN")
    
    

# ==========================================================
# Load Selected Model
# ==========================================================

model, classes = load_trained_model(MODEL_NAME)

# ==========================================================
# Image Upload
# ==========================================================

uploaded_file = st.file_uploader(

    "Upload an Image",

    type=["jpg", "jpeg", "png"]

)

# ==========================================================
# Prediction
# ==========================================================

if uploaded_file is not None:

    # ------------------------------------------------------
    # Display Uploaded Image
    # ------------------------------------------------------

    image = Image.open(uploaded_file)

    st.image(

        image,

        caption="Uploaded Image",

        use_container_width=True

    )

    # ------------------------------------------------------
    # Save Uploaded Image Temporarily
    # ------------------------------------------------------

    with tempfile.NamedTemporaryFile(

        delete=False,

        suffix=".jpg"

    ) as temp_file:

        temp_file.write(uploaded_file.getbuffer())

        image_path = temp_file.name

    # ------------------------------------------------------
    # Preprocess Image
    # ------------------------------------------------------

    original_image, image_tensor = preprocess_image(

        image_path

    )

    # ------------------------------------------------------
    # Predict
    # ------------------------------------------------------

    predicted_class, confidence = predict_image(

        model,

        image_tensor,

        classes

    )

    # ------------------------------------------------------
    # Display Results
    # ------------------------------------------------------

    st.success("Prediction Completed Successfully!")

    st.divider()

    st.subheader("Prediction Result")

    col1, col2 = st.columns(2)

    with col1:

        if predicted_class.lower() == "bird":

            st.success("🐦 Bird")

        else:

            st.success("🚁 Drone")

    with col2:

        st.metric(

            label="Confidence",

            value=f"{confidence:.2f}%"

        )

    st.progress(confidence / 100)
    # ------------------------------------------------------
    # Remove Temporary File
    # ------------------------------------------------------

    if os.path.exists(image_path):

        os.remove(image_path)
        
