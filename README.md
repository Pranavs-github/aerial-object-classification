# 🛩️ Aerial Object Classification using Deep Learning

## 📌 Project Overview

This project focuses on **Aerial Object Classification** using Deep Learning techniques. The objective is to accurately classify aerial images into one of the following categories:

- 🐦 Bird
- 🚁 Drone

The project implements and compares two different deep learning approaches:

1. **Custom Convolutional Neural Network (CNN)**
2. **MobileNetV2 using Transfer Learning**

Both models are trained using the PyTorch framework and evaluated on a separate test dataset. A Streamlit web application is also developed to allow users to upload an aerial image and obtain real-time predictions.

---

## 🎯 Objectives

The main objectives of this project are:

- Build a complete deep learning image classification pipeline.
- Compare the performance of a Custom CNN and MobileNetV2.
- Perform training, validation, and testing using PyTorch.
- Evaluate the trained models using multiple performance metrics.
- Develop an interactive Streamlit application for real-time prediction.
- Organize the project using a modular and maintainable architecture.

---

## ✨ Features

- Image Classification using Deep Learning
- Custom CNN Architecture
- MobileNetV2 Transfer Learning
- PyTorch Implementation
- Early Stopping
- Model Checkpoint Saving
- Accuracy and Loss Visualization
- Confusion Matrix
- Classification Report
- Prediction Script
- Streamlit Web Application
- Modular Project Structure

---

## 🛠️ Technologies Used

| Category | Technology |
|----------|------------|
| Programming Language | Python |
| Deep Learning | PyTorch |
| Computer Vision | Torchvision, Pillow |
| Image Processing | OpenCV |
| Data Handling | NumPy, Pandas |
| Visualization | Matplotlib |
| Evaluation | Scikit-learn |
| Web Application | Streamlit |

---

## 📂 Project Structure

```text
PROJECT_5/
│
├── dataset/
│   ├── classification_data/
│   │   ├── train/
│   │   ├── valid/
│   │   └── test/
│   │
│   └── object_detection_data/
│
├── models/
│   ├── custom_cnn.pth
│   └── mobilenetv2.pth
│
├── outputs/
│   ├── reports/
│   ├── graphs/
│   ├── confusion_matrix/
│   └── predictions/
│
├── src/
│   ├── dataset.py
│   ├── model.py
│   ├── train.py
│   ├── evaluate.py
│   └── predict.py
│
├── app.py
├── config.py
├── requirements.txt
└── README.md
```

---

## 📊 Dataset

The dataset contains aerial images belonging to two different classes:

| Class | Description |
|--------|-------------|
| 🐦 Bird | Images containing birds captured from aerial viewpoints |
| 🚁 Drone | Images containing drones captured from aerial viewpoints |

The dataset is divided into:

- Training Set
- Validation Set
- Testing Set

This organization ensures proper model training and unbiased evaluation.

---

# 🧠 Model Architecture

This project implements and compares two different deep learning models for aerial image classification.

## 1. Custom Convolutional Neural Network (CNN)

A custom CNN architecture was designed and implemented from scratch using PyTorch. The network consists of multiple convolutional layers followed by batch normalization, ReLU activation, max-pooling, and fully connected layers for classification.

### Architecture

- Input Image Size: **224 × 224 × 3**
- Convolution Blocks
  - Conv2D
  - Batch Normalization
  - ReLU
  - Max Pooling
- Fully Connected Layers
- Dropout Regularization
- Output Layer (2 Classes)

### Advantages

- Lightweight architecture
- Easy to understand
- Suitable for learning CNN fundamentals
- Fully customizable

---

## 2. MobileNetV2 (Transfer Learning)

MobileNetV2 is a lightweight deep learning architecture pretrained on the ImageNet dataset. Instead of training an entire network from scratch, transfer learning was used by fine-tuning the final layers for the Bird vs Drone classification task.

### Transfer Learning Strategy

- Pretrained ImageNet weights
- Feature extractor reused
- Final classifier replaced
- Last feature block fine-tuned
- Output layer modified for 2 classes

### Advantages

- Faster convergence
- Higher classification accuracy
- Lower training time
- Better generalization on small datasets

---

# 🏋️ Model Training

Both models were trained using the same dataset and preprocessing pipeline.

### Training Configuration

| Parameter | Value |
|-----------|------:|
| Image Size | 224 × 224 |
| Batch Size | 32 |
| Optimizer | Adam |
| Learning Rate | 0.001 |
| Loss Function | Cross Entropy Loss |
| Early Stopping | Enabled |
| Learning Rate Scheduler | ReduceLROnPlateau |
| Epochs | 15 (Maximum) |

---

## Training Pipeline

```text
Dataset
     │
     ▼
DataLoader
     │
     ▼
Data Augmentation
     │
     ▼
Model Training
     │
     ▼
Validation
     │
     ▼
Early Stopping
     │
     ▼
Best Model Saved
```

---

## Custom CNN Training

Insert your **Custom CNN training output screenshot** below.

```markdown
![Custom CNN Training](images/custom_cnn_training.png)
```

---

## MobileNetV2 Training

Insert your **MobileNetV2 training output screenshot** below.

```markdown
![MobileNetV2 Training](images/mobilenet_training.png)
```

---

# 📈 Training Performance

The following graphs were generated during training.

## Loss Curve

```markdown
![Loss Curve](images/loss_curve.png)
```

The loss curve shows the decrease in training and validation loss across epochs. Early stopping prevented overfitting by saving the best-performing model based on validation loss.

---

## Accuracy Curve

```markdown
![Accuracy Curve](images/accuracy_curve.png)
```

The accuracy curve demonstrates the improvement in model performance throughout training and indicates successful convergence.

---

# 📊 Evaluation

The trained models were evaluated on the unseen test dataset.

The following evaluation metrics were calculated:

- Accuracy
- Precision
- Recall
- F1 Score
- Classification Report
- Confusion Matrix

---

## Confusion Matrix

```markdown
![Confusion Matrix](images/confusion_matrix.png)
```

The confusion matrix illustrates the number of correctly and incorrectly classified Bird and Drone images, providing a clear visualization of model performance.

---

# 📋 Model Performance Comparison

| Metric | Custom CNN | MobileNetV2 |
|--------|-----------:|------------:|
| Validation Accuracy | 84.62% | 98.64% |
| Test Accuracy | 84% (Approx.) | 98.14% |
| Validation Loss | 0.3808 | 0.0509 |
| Training Time | 75.85 Minutes | 33.36 Minutes |
| Transfer Learning | No | Yes |
| Best Model | ❌ | ✅ |

---

## MobileNetV2 Test Results

| Metric | Value |
|--------|------:|
| Test Accuracy | **98.14%** |
| Precision | **98.20%** |
| Recall | **98.14%** |
| F1 Score | **98.13%** |

The MobileNetV2 model achieved the best overall performance, providing high classification accuracy with significantly lower training time compared to the custom CNN.

---

# 🚀 How to Run the Project

## 1. Clone the Repository

```bash
git clone <repository_url>
```

---

## 2. Navigate to the Project Directory

```bash
cd PROJECT_5
```

---

## 3. Create a Virtual Environment

```bash
python -m venv .myenv
```

---

## 4. Activate the Virtual Environment

### Windows

```bash
.myenv\Scripts\activate
```

### Linux / macOS

```bash
source .myenv/bin/activate
```

---

## 5. Install Dependencies

```bash
pip install -r requirements.txt
```

---

## 6. Train the Model

```bash
python -m src.train
```

---

## 7. Evaluate the Model

```bash
python -m src.evaluate
```

---

## 8. Predict a Single Image

```bash
python -m src.predict
```

---

## 9. Launch the Streamlit Application

```bash
streamlit run app.py
```

---

# 📸 Prediction Examples

The trained model correctly classifies both Bird and Drone images.

## Bird Prediction

```markdown
![Bird Prediction](images/bird_prediction.png)
```

---

## Drone Prediction

```markdown
![Drone Prediction](images/drone_prediction.png)
```

---

# 🌐 Streamlit Web Application

The project includes an interactive Streamlit application that allows users to:

- Upload an aerial image
- Select the trained model (Custom CNN or MobileNetV2)
- View the uploaded image
- Predict whether the image contains a Bird or a Drone
- Display the prediction confidence

## Streamlit Interface

```markdown
![Streamlit Application](images/streamlit_app.png)
```

---

# 📈 Project Results

The MobileNetV2 model achieved the best overall performance.

### Final Results

| Metric | Value |
|---------|-------|
| Validation Accuracy | **98.64%** |
| Test Accuracy | **98.14%** |
| Precision | **98.20%** |
| Recall | **98.14%** |
| F1 Score | **98.13%** |

### Key Observations

- MobileNetV2 significantly outperformed the Custom CNN.
- Transfer Learning reduced training time while improving accuracy.
- Early Stopping successfully prevented overfitting.
- The Streamlit application enables real-time image classification.

---

# 🔮 Future Scope

This project currently focuses on **image classification**.

Future enhancements include:

- Object Detection using YOLO
- Real-time video inference
- Webcam-based aerial object detection
- Deployment using Docker
- Cloud deployment (AWS / Azure / GCP)
- Mobile application integration
- Multi-class aerial object classification
- Model optimization for edge devices

---

# 📚 References

- PyTorch Documentation
- Torchvision Documentation
- Streamlit Documentation
- MobileNetV2 Research Paper
- ImageNet Dataset
- Scikit-learn Documentation

---

# 🙏 Acknowledgements

This project was developed as part of a Deep Learning and Computer Vision learning journey.

Special thanks to:

- PyTorch Community
- Streamlit Team
- Open Source Community
- Dataset providers

---

# 👨‍💻 Author

**Pranav S**

Computer Science Engineering Student

Deep Learning | Computer Vision | Machine Learning | Python

---

# ⭐ Conclusion

This project demonstrates a complete Deep Learning workflow for aerial object classification, including data preprocessing, model development, training, evaluation, prediction, and deployment through a Streamlit web application.

The comparison between a Custom CNN and MobileNetV2 highlights the effectiveness of Transfer Learning in achieving high accuracy with reduced training time. The modular project structure and interactive interface make the solution scalable, maintainable, and suitable for further enhancements such as YOLO-based object detection.

---

⭐ If you found this project useful, consider giving it a star on GitHub.

