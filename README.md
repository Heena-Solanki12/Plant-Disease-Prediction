# 🌿 PlantSense AI — Plant Disease Prediction

> **An AI-powered plant disease classifier** built with a Convolutional Neural Network (CNN) and served through a modern Streamlit web interface. Upload a photo of a plant leaf and receive an instant diagnosis in under 2 seconds.

---

## 📋 Table of Contents

- [Demo](#-demo)
- [Features](#-features)
- [Project Structure](#-project-structure)
- [Dataset](#-dataset)
- [Model Architecture](#-model-architecture)
- [Supported Plants & Diseases](#-supported-plants--diseases)
- [Getting Started](#-getting-started)
  - [Prerequisites](#prerequisites)
  - [Local Setup](#local-setup)
  - [Docker Setup](#docker-setup)
- [Usage](#-usage)
- [Model Training](#-model-training)
- [Pre-trained Model](#-pre-trained-model)
- [Tech Stack](#-tech-stack)
- [Contributing](#-contributing)
- [License](#-license)

---

## 🎥 Demo

Launch the app locally and navigate to `http://localhost:8501`:

1. Upload a JPG/PNG image of a plant leaf.
2. Click **Analyze Plant**.
3. Receive an instant AI diagnosis.

---

## ✨ Features

| Feature | Details |
|---|---|
| 🧠 Deep Learning Model | ResNet-based CNN trained on 87,000+ images |
| ⚡ Instant Results | Sub-2-second inference time |
| 🌿 Multi-Crop Support | 14 crop types covered |
| 🎯 High Accuracy | 97%+ validation accuracy |
| 🖼️ Simple UI | Modern dark-themed Streamlit interface |
| 🐳 Docker Ready | One-command containerized deployment |
| 📦 38 Classes | Covers both diseased and healthy plant states |

---

## 📁 Project Structure

```
plant-disease-prediction/
│
├── app/                          # Streamlit web application
│   ├── main.py                   # Main app entry point
│   ├── class_indices.json        # Label index → class name mapping (38 classes)
│   ├── requirements.txt          # Python dependencies
│   ├── Dockerfile                # Docker image configuration
│   ├── config.toml               # Streamlit theme/server config
│   ├── credentials.toml          # Streamlit credentials
│   └── trained_model/
│       └── plant_disease_prediction_model.h5  # Saved Keras model
│
├── model_training_notebook/
│   └── Plant Disease Prediction-CNN-Image Classifier.ipynb  # Training notebook
│
├── test_images/                  # Sample leaf images for testing
└── README.md
```

---

## 📊 Dataset

- **Source:** [PlantVillage Dataset on Kaggle](https://www.kaggle.com/datasets/abdallahalidev/plantvillage-dataset)
- **Size:** 87,000+ images
- **Classes:** 38 (disease + healthy combinations across 14 crop types)
- **Format:** RGB leaf images at various resolutions

---

## 🧠 Model Architecture

The model is a **ResNet-based Convolutional Neural Network (CNN)**:

- **Input:** 224 × 224 × 3 RGB image
- **Backbone:** ResNet-style architecture with residual connections
- **Output:** Softmax over 38 classes
- **Framework:** TensorFlow / Keras
- **Format:** Saved as `.h5` (HDF5)

**Preprocessing pipeline:**
1. Resize image to `224 × 224`
2. Normalize pixel values to `[0, 1]`
3. Expand dimensions for batch input
4. Argmax on softmax predictions → class label

---

## 🌱 Supported Plants & Diseases

The model classifies **38 conditions** across **14 crop types**:

| Crop | Conditions Detected |
|---|---|
| 🍎 Apple | Apple Scab, Black Rot, Cedar Apple Rust, Healthy |
| 🫐 Blueberry | Healthy |
| 🍒 Cherry | Powdery Mildew, Healthy |
| 🌽 Corn (Maize) | Cercospora Leaf Spot, Common Rust, Northern Leaf Blight, Healthy |
| 🍇 Grape | Black Rot, Esca (Black Measles), Leaf Blight, Healthy |
| 🍊 Orange | Huanglongbing (Citrus Greening) |
| 🍑 Peach | Bacterial Spot, Healthy |
| 🫑 Pepper (Bell) | Bacterial Spot, Healthy |
| 🥔 Potato | Early Blight, Late Blight, Healthy |
| 🫐 Raspberry | Healthy |
| 🫘 Soybean | Healthy |
| 🎃 Squash | Powdery Mildew |
| 🍓 Strawberry | Leaf Scorch, Healthy |
| 🍅 Tomato | Bacterial Spot, Early Blight, Late Blight, Leaf Mold, Septoria Leaf Spot, Spider Mites, Target Spot, Yellow Leaf Curl Virus, Mosaic Virus, Healthy |

---

## 🚀 Getting Started

### Prerequisites

- Python **3.10+**
- pip
- *(Optional)* Docker

---

### Local Setup

**1. Clone the repository**

```bash
git clone https://github.com/your-username/plant-disease-prediction.git
cd plant-disease-prediction
```

**2. Create and activate a virtual environment**

```bash
# Windows
python -m venv venv
venv\Scripts\activate

# macOS / Linux
python -m venv venv
source venv/bin/activate
```

**3. Install dependencies**

```bash
pip install -r app/requirements.txt
```

**4. Download the trained model**

Download the pre-trained `.h5` model from the link below and place it at:

```
app/trained_model/plant_disease_prediction_model.h5
```

📥 [Download Trained Model (Google Drive)](https://drive.google.com/file/d/1rKh-IElSdHTqax7XdfSdZTn-r8T_qWPf/view?usp=drive_link)

**5. Run the app**

```bash
streamlit run app/main.py
```

Open your browser at **http://localhost:8501**

---

### Docker Setup

**1. Build the image**

```bash
cd app
docker build -t plantsense-ai .
```

**2. Run the container**

```bash
docker run -p 80:80 plantsense-ai
```

Open your browser at **http://localhost:80**

---

## 🖥️ Usage

1. Open the app in your browser.
2. Click **Upload Your Plant Image** and select a `.jpg`, `.jpeg`, or `.png` file.
3. A preview of the image will appear.
4. Click the **🔍 Analyze Plant** button.
5. The AI diagnosis will display instantly below the image.

> **Tip:** Use a clear, well-lit, close-up photo of the affected leaf for the most accurate results.

---

## 🔬 Model Training

The full training pipeline is documented in the Jupyter notebook:

```
model_training_notebook/Plant Disease Prediction-CNN-Image Classifier.ipynb
```

**Key steps in the notebook:**
- Data loading and augmentation from the PlantVillage dataset
- Model definition (ResNet-based CNN)
- Training with categorical cross-entropy loss
- Validation and accuracy evaluation
- Saving the final model as `plant_disease_prediction_model.h5`
- Exporting `class_indices.json` for label mapping

To run the notebook, it is recommended to use **Kaggle** or **Google Colab** for GPU acceleration.

---

## 📥 Pre-trained Model

| Resource | Link |
|---|---|
| Trained Model (`.h5`) | [Google Drive](https://drive.google.com/file/d/1rKh-IElSdHTqax7XdfSdZTn-r8T_qWPf/view?usp=drive_link) |
| Dataset | [Kaggle – PlantVillage](https://www.kaggle.com/datasets/abdallahalidev/plantvillage-dataset) |

---

## 🛠️ Tech Stack

| Layer | Technology |
|---|---|
| **Deep Learning** | TensorFlow 2.16.1, Keras |
| **Image Processing** | Pillow (PIL), NumPy 1.26.3 |
| **Web Framework** | Streamlit 1.30.0 |
| **Containerization** | Docker (python:3.10-slim) |
| **Training Environment** | Kaggle / Google Colab (GPU) |
| **Dataset** | PlantVillage (Kaggle) |

---

## 🤝 Contributing

Contributions are welcome! To contribute:

1. Fork the repository.
2. Create a feature branch: `git checkout -b feature/your-feature`
3. Commit your changes: `git commit -m "Add your feature"`
4. Push to the branch: `git push origin feature/your-feature`
5. Open a Pull Request.

Please ensure your code follows the existing style and includes appropriate comments.

---

## 📄 License

This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for details.

---

<div align="center">
  <strong>🌿 PlantSense AI</strong> — Built with TensorFlow &amp; Streamlit · PlantVillage Dataset
</div>
