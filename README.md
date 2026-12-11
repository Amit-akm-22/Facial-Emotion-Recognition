# AI-Based Facial Emotion Recognition System

A full-stack Deep Learning and Computer Vision web application that detects faces in uploaded images or live webcam streams, classifies visible facial expressions across seven categories using a custom Convolutional Neural Network (CNN) trained on FER-2013, and visualizes model spatial attention with Grad-CAM.

---

## Table of Contents

- [Problem Statement](#problem-statement)
- [Features](#features)
- [Technology Stack](#technology-stack)
- [Dataset Description](#dataset-description)
- [CNN Architecture Explanation](#cnn-architecture-explanation)
- [Project Architecture & Folder Structure](#project-architecture--folder-structure)
- [Installation & Setup (Windows PowerShell)](#installation--setup-windows-powershell)
- [Training & Evaluation Commands](#training--evaluation-commands)
- [Observed Model Results](#observed-model-results)
- [Running the Web Application](#running-the-web-application)
- [API Documentation](#api-documentation)
- [Visualizations & Screenshots](#visualizations--screenshots)
- [Limitations](#limitations)
- [Future Improvements](#future-improvements)

---

## Problem Statement

Automatic Facial Expression Recognition (FER) aims to classify visible facial muscle patterns (such as smiling, furrowed brows, or wide eyes) from low-resolution grayscale images into discrete expression labels. Key real-world challenges include:
- Severe class imbalance in benchmark datasets (for example, `disgust` has 436 training images vs. 7,215 for `happy`).
- Subtle visual overlap between negative expressions such as `fear`, `sad`, `angry`, and `disgust`.
- Reliable multi-face localization and preprocessing before passing crops into a neural network.
- Transparent, explainable outputs that clearly communicate model uncertainty and avoid overclaiming psychological intent.

---

## Features

- **Safe Dataset Pipeline**: Loads `Data/train` and `Data/test` in `48 × 48` grayscale, verifies integrity, applies `[0, 1]` normalization, creates a stratified `85% / 15%` train/validation split (keeping `Data/test` strictly isolated), computes class weights, and generates EDA charts.
- **Custom Baseline CNN + Optional MobileNetV2 Experiment**: Modular Keras 3 CNN with `BatchNormalization`, `MaxPooling2D`, `Dropout`, and `GlobalAveragePooling2D`, plus an optional `--arch mobilenetv2` CLI experiment that never overwrites the baseline.
- **Multi-Face & No-Face Prediction Engine**: OpenCV Haar Cascade face detection supporting 0, 1, or multiple faces per image, plus an explicit pre-cropped `48 × 48` mode for testing aligned FER-2013 samples.
- **Explainable AI (Grad-CAM)**: Generates side-by-side original face crops and spatial activation heatmaps showing which regions influenced the CNN's prediction.
- **FastAPI Backend**: Loads the model and detector once during lifespan startup, validates image uploads with Pydantic schemas, configures CORS, and serves training/evaluation artifacts.
- **React + Tailwind + Recharts Frontend**: Responsive AI dashboard with Dark/Light mode, Drag-and-Drop Image Upload, interactive probability bar charts, throttled Real-Time Webcam detection (without storing frames), Model Analytics charts, and About Project documentation.

---

## Technology Stack

| Layer | Technologies |
|---|---|
| **Deep Learning** | Python 3.12, TensorFlow 2.19, Keras 3, Custom CNN |
| **Computer Vision & EDA** | OpenCV (`opencv-python < 5.0`), NumPy, Matplotlib, Pillow |
| **Evaluation** | Scikit-learn (Accuracy, Precision, Recall, F1-score, Confusion Matrix, Classification Report) |
| **Backend API** | FastAPI, Uvicorn, Pydantic v2, Python-Multipart |
| **Frontend UI** | React.js 18, Vite, JavaScript, Tailwind CSS, Recharts, Lucide Icons |
| **Testing** | Pytest, FastAPI TestClient, HTTPX |

---

## Dataset Description

This project uses the existing **FER-2013** dataset located in `Data/train` and `Data/test` (`35,887` total `.jpg` images, all `48 × 48` single-channel grayscale, `0` corrupted files):

| Emotion | `Data/train` (Total: 28,709) | Train (85%) | Validation (15%) | `Data/test` (Total: 7,178) |
|---|---:|---:|---:|---:|
| `angry` | 3,995 | 3,396 | 599 | 958 |
| `disgust` | 436 | 371 | 65 | 111 |
| `fear` | 4,097 | 3,482 | 615 | 1,024 |
| `happy` | 7,215 | 6,133 | 1,082 | 1,774 |
| `neutral` | 4,965 | 4,220 | 745 | 1,233 |
| `sad` | 4,830 | 4,105 | 725 | 1,247 |
| `surprise` | 3,171 | 2,695 | 476 | 831 |

To handle the ~16.5:1 imbalance between `happy` and `disgust`, the pipeline applies stratified train/validation splitting and softened balanced class weights ($w_c^{0.5}$, mean-normalized) during training. `Data/` is never modified or duplicated into raw image copies; an optional gitignored `.npz` array cache (`results/cache/fer2013_uint8.npz`) accelerates repeated training and evaluation runs.

---

## CNN Architecture Explanation

Defined in `ml/model.py` (`build_custom_cnn`, **617,895 total parameters**):

1. **Input Layer**: `(48, 48, 1)` normalized grayscale image (`[0.0, 1.0]`).
2. **Block 1 (`48×48 → 24×24`)**: Two `Conv2D(32, 3×3)` + `BatchNormalization` + `ReLU` layers, `MaxPooling2D(2×2)`, `Dropout(0.20)`.
3. **Block 2 (`24×24 → 12×12`)**: Two `Conv2D(64, 3×3)` + `BatchNormalization` + `ReLU` layers, `MaxPooling2D(2×2)`, `Dropout(0.25)`.
4. **Block 3 (`12×12 → 6×6`)**: Two `Conv2D(128, 3×3)` + `BatchNormalization` + `ReLU` layers, `MaxPooling2D(2×2)`, `Dropout(0.25)`.
5. **Block 4 (`6×6` Spatial Map)**: `Conv2D(256, 3×3, name="last_conv")` + `BatchNormalization` + `ReLU` (`last_conv_relu`)—kept at `6×6` resolution without pooling so **Grad-CAM** produces localized spatial attention maps.
6. **Classification Head**: `GlobalAveragePooling2D` → `Dropout(0.35)` → `Dense(128)` + `BatchNormalization` + `ReLU` → `Dropout(0.30)` → `Dense(7, activation="softmax")`.

Training uses **Adam** (`lr=1e-3`), **Categorical Cross-Entropy**, training-only augmentation (`RandomFlip`, `RandomRotation`, `RandomTranslation`, `RandomZoom`), `ModelCheckpoint` (`models/emotion_model.keras`), `EarlyStopping` (patience 7 on `val_loss`), and `ReduceLROnPlateau` (factor 0.5, patience 3).

---

## Project Architecture & Folder Structure

```text
Facial-Emotion-Recognition/
├── Data/                         # Original FER-2013 train/ and test/ folders (untouched, gitignored)
├── notebooks/
│   └── dataset_exploration.ipynb # Exploratory dataset & preprocessing notebook
├── ml/
│   ├── __init__.py
│   ├── config.py                 # Relative paths, canonical emotion labels, constants
│   ├── data_loader.py            # Safe grayscale image loading & EDA plotting
│   ├── preprocessing.py          # Normalization, stratified split, class weights, optional .npz cache
│   ├── model.py                  # Baseline Custom CNN + optional MobileNetV2 experiment
│   ├── train.py                  # Training loop, callbacks, training curves & JSON history
│   ├── evaluate.py               # Held-out test evaluation, confusion matrix & error analysis
│   ├── predict.py                # OpenCV Haar Cascade face detection & batch CNN inference
│   └── gradcam.py                # Grad-CAM spatial attention heatmaps
├── models/
│   └── emotion_model.keras       # Trained baseline CNN checkpoint (gitignored)
├── results/
│   ├── graphs/                   # dataset_distribution.png, sample_images.png, accuracy/loss/per-class charts
│   ├── confusion_matrix.png
│   ├── dataset_summary.json
│   ├── training_history.json
│   └── classification_report.json
├── backend/
│   ├── main.py                   # FastAPI app, lifespan model loader, CORS, static /api/artifacts
│   ├── config.py                 # Env-configurable settings
│   ├── requirements.txt
│   ├── routes/                   # health.py, predict.py, analytics.py
│   ├── schemas/                  # prediction.py (Pydantic schemas)
│   └── services/                 # emotion_service.py (singleton inference & Grad-CAM service)
├── frontend/
│   ├── src/
│   │   ├── api/client.js         # Fetch wrappers for FastAPI endpoints
│   │   ├── components/           # Navbar, ProbabilityChart, DisclaimerBanner
│   │   ├── constants/            # Emotion color & badge styles
│   │   ├── pages/                # Dashboard, Predict (Upload + Grad-CAM), Webcam, Analytics, About
│   │   ├── App.jsx
│   │   └── main.jsx
│   ├── package.json
│   ├── tailwind.config.js
│   └── vite.config.js
├── tests/
│   ├── test_ml_pipeline.py
│   └── test_api.py
├── check_data.py
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

---

## Installation & Setup (Windows PowerShell)

### 1. Python Virtual Environment & Dependencies

Create and activate a dedicated Python 3.12 virtual environment (avoiding conflicts with global Python packages):

```powershell
# Using Python 3.12 (adjust path if python is already in PATH)
C:\Users\ABC\AppData\Local\Programs\Python\Python312\python.exe -m venv .venv
.\.venv\Scripts\Activate.ps1

pip install -r requirements.txt
```

### 2. Frontend Dependencies

```powershell
npm --prefix frontend install
```

### 3. Verify Existing Dataset (`Data/`)

```powershell
.\.venv\Scripts\python.exe check_data.py
```

---

## Training & Evaluation Commands

### Dataset Analysis, Preprocessing & EDA Charts

```powershell
.\.venv\Scripts\python.exe -m ml.preprocessing
```

Outputs `results/dataset_summary.json`, `results/graphs/dataset_distribution.png`, `results/graphs/sample_images.png`, and `results/cache/fer2013_uint8.npz`.

### Train Baseline CNN

```powershell
.\.venv\Scripts\python.exe -m ml.train --epochs 25 --batch-size 128
```

Optional separate transfer-learning comparison experiment (saves to `models/mobilenetv2_experiment.keras`, keeping the baseline intact):

```powershell
.\.venv\Scripts\python.exe -m ml.train --arch mobilenetv2 --epochs 15 --batch-size 64
```

### Evaluate on Held-Out Test Dataset (`Data/test`)

```powershell
.\.venv\Scripts\python.exe -m ml.evaluate
```

### Run CLI Single-Image Prediction

```powershell
# Standard portrait/group image (runs OpenCV face detector)
.\.venv\Scripts\python.exe -m ml.predict path\to\image.jpg

# Pre-cropped 48x48 FER-2013 test image
.\.venv\Scripts\python.exe -m ml.predict Data\test\happy\PrivateTest_10077120.jpg --assume-cropped-face
```

---

## Observed Model Results

All metrics below were measured directly from running `ml/train.py` (25 epochs on CPU) and `ml/evaluate.py` on the `7,178` unseen images in `Data/test`:

- **Validation Split (`4,307` images — used for model selection)**:
  - Best Checkpoint (Epoch 22): **58.28%** validation accuracy (`val_loss: 1.1193`)
- **Held-Out Test Split (`Data/test`, `7,178` images)**:
  - **Test Accuracy**: **57.94%** (`test_loss: 1.1120`)
  - **Macro Average**: Precision `0.5450`, Recall `0.5296`, F1-score `0.5230`
  - **Weighted Average**: Precision `0.5835`, Recall `0.5794`, F1-score `0.5692`

| Category | Precision | Recall | F1-Score | Test Support |
|---|---:|---:|---:|---:|
| `happy` | 0.8485 | 0.8145 | 0.8312 | 1,774 |
| `surprise` | 0.5600 | 0.8255 | 0.6673 | 831 |
| `neutral` | 0.5784 | 0.4874 | 0.5290 | 1,233 |
| `angry` | 0.5022 | 0.4770 | 0.4893 | 958 |
| `sad` | 0.4126 | 0.5758 | 0.4807 | 1,247 |
| `disgust` | 0.4667 | 0.3153 | 0.3763 | 111 |
| `fear` | 0.4465 | 0.2119 | 0.2874 | 1,024 |

**Hardest Categories**: `fear` (F1 `0.2874`, frequently confused with `sad` on 333 samples), `disgust` (F1 `0.3763`, low training representation and confused with `angry` on 36 samples), and `sad` (F1 `0.4807`, confused with `neutral` on 173 samples).

---

## Running the Web Application

### 1. Start the FastAPI Backend

```powershell
.\.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8001
```

> **Note:** Port `8001` is configured as the default so it avoids conflicts with services commonly listening on port `8000`. If you run on a different port, create `frontend/.env` with `VITE_API_BASE_URL=http://127.0.0.1:<PORT>`.

### 2. Start the React Frontend

In a second PowerShell terminal:

```powershell
npm --prefix frontend run dev
```

Open the printed Vite URL (default: `http://127.0.0.1:5173`).

### 3. Run Automated Tests

```powershell
.\.venv\Scripts\python.exe -m pytest -v
npm --prefix frontend run build
```

---

## API Documentation

Interactive Swagger documentation is available at `http://127.0.0.1:8001/docs` when running the backend.

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/api/health` | Checks backend availability, model load status, and face detector status. |
| `GET` | `/api/emotions` | Returns the 7 supported expression categories and usage disclaimer. |
| `GET` | `/api/model-info` | Returns model name, `(48, 48, 1)` input shape, parameter count, Grad-CAM layer, and saved accuracy summary. |
| `GET` | `/api/analytics` | Returns real JSON payloads from `results/` and URLs to generated plots under `/api/artifacts/...`. |
| `POST` | `/api/predict` | Accepts multipart `file` plus optional `assume_cropped_face`, `include_visuals`, and `include_gradcam`. Returns bounding boxes, expression label, confidence, 7-class probabilities, and optional base64 crops/Grad-CAM. |
| `POST` | `/api/gradcam` | Accepts multipart `file` plus optional `assume_cropped_face` and `target_emotion`. Returns original face crop, Grad-CAM heatmap overlay, and side-by-side comparison. |

---

## Visualizations & Screenshots

Generated figures are saved automatically and served in the React **Model Analytics** dashboard:

- Class Distribution: `results/graphs/dataset_distribution.png`
- Sample Grayscale Images: `results/graphs/sample_images.png`
- Accuracy & Loss Curves: `results/graphs/performance_over_epochs.png`
- Test Confusion Matrix: `results/confusion_matrix.png`
- Per-Class Precision/Recall/F1: `results/graphs/per_class_metrics.png`

---

## Limitations

1. **Visible Expression vs. Internal Emotion**: The model classifies visible facial expression patterns based on FER-2013 labels—it does **not** measure or prove internal psychological or emotional states.
2. **Low Input Resolution & Label Noise**: FER-2013 contains `48 × 48` grayscale crops with known label ambiguity (literature human agreement is ~65 ± 5%), bounding baseline CNN accuracy.
3. **Class Imbalance**: `disgust` represents only ~1.5% of training images, making minority negative classes harder than `happy` or `surprise`.
4. **Haar Cascade Constraints**: OpenCV Haar Cascade detection works best on front-facing, evenly lit faces and can miss profile poses, occlusions, or pre-cropped `48 × 48` images unless pre-cropped mode is enabled.

---

## Future Improvements

- Train deeper residual or attention-augmented architectures on GPU for more epochs with focal loss or label smoothing.
- Upgrade face localization from Haar Cascades to RetinaFace / MediaPipe / YuNet for rotated and occluded faces.
- Benchmark and fine-tune the optional MobileNetV2 transfer-learning baseline against the custom CNN on the held-out test set.
- Export ONNX / TFLite models for even lower-latency CPU webcam inference.
